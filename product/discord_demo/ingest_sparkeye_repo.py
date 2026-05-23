"""
One-shot ingest of the SparkEye GitHub repo into the `sparkeye`
Driftgraph database. Uses ``gh`` to fetch file contents (the repo
is private), chunks each markdown file by H2 heading, and writes
each section as an :Episode tagged ``source="sparkeye_repo_<file>"``,
kind="authoritative".

Idempotent: episode_id is derived from `(file, section_slug, blob_sha)`,
so re-running after a repo push only adds new sections / new shas
without duplicating existing ones.

Run:
    sdr-benchmark/Scripts/python.exe product/discord_demo/ingest_sparkeye_repo.py

Why this script and not the GitHub Action yet? The Action requires
either a self-hosted runner with Ollama (since the extractor calls
local llama3.1:8b) or an extractor swap to a hosted model. Both are
real but heavier work. This script is the manual equivalent — run it
once now to load the repo, run it again whenever the repo changes
until the Action lands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from base64 import b64decode
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdr-benchmark"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.v03.embed import Embedder                    # noqa
from experiments.v03.extract import ClaimExtractor            # noqa
from experiments.v03.conflict import StructuralPlusOllama     # noqa
from experiments.v03.ingest import Ingestor                   # noqa
from experiments.v03.schema import (                          # noqa
    DEFAULT_AUTH, DEFAULT_URI, connect, init_schema,
)
from projects import ProjectRegistry, DEFAULT_PROJECTS_YAML   # noqa


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("neo4j").setLevel(logging.WARNING)
log = logging.getLogger("ingest_sparkeye")


REPO = "jsuppe/sparkeye"

# Files to ingest, with where to look in the repo. Top-level files
# are fetched directly; everything under docs/ is fetched and tagged
# with its relative path.
FILES = [
    "README.md",
    "PLAN.md",
    "REQUIREMENTS.md",
    "TEST_SPEC.md",
    "docs/architecture.md",
    "docs/features-and-integrations.md",
    "docs/roadmap.md",
]


def gh_api_json(endpoint: str) -> dict:
    """Run `gh api <endpoint>` and parse JSON. Bubbles up the gh
    process's stderr on failure."""
    r = subprocess.run(
        ["gh", "api", endpoint],
        capture_output=True, text=True, check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"gh api {endpoint!r} failed (exit {r.returncode}): "
            f"{r.stderr.strip()}"
        )
    return json.loads(r.stdout)


def fetch_file(repo: str, path: str) -> tuple[str, str]:
    """Returns (content, blob_sha)."""
    data = gh_api_json(f"repos/{repo}/contents/{path}")
    if data.get("encoding") != "base64":
        raise RuntimeError(f"unexpected encoding for {path}: {data.get('encoding')!r}")
    content = b64decode(data["content"]).decode("utf-8", errors="replace")
    return content, data["sha"]


# ────────────────────────────────────────────────────────────────────
#  Markdown chunking
# ────────────────────────────────────────────────────────────────────

H2_RE = re.compile(r"^## (.+)$", re.MULTILINE)

# mxbai-embed-large in Ollama has a ~512-token context. Empirically:
#   * Plain prose: fails over ~1500 chars
#   * Code blocks: fails over ~1300 chars
#   * Markdown tables: fails at exactly 1200 chars
# The practical safe threshold is 900 chars — fits even table-heavy
# sections within the 512-token cap. More sub-chunks, zero embed
# failures.
MAX_CHUNK_CHARS = 900


def _hard_split_paragraph(text: str, max_chars: int) -> list[str]:
    """Last-resort splitter: a single paragraph (no blank lines)
    that's still too big after paragraph chunking. Splits on
    whitespace, max_chars per piece."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for tok in re.split(r"(\s+)", text):
        if not tok:
            continue
        if cur and cur_len + len(tok) > max_chars:
            pieces.append("".join(cur).strip())
            cur = [tok]
            cur_len = len(tok)
        else:
            cur.append(tok)
            cur_len += len(tok)
    if cur:
        pieces.append("".join(cur).strip())
    return [p for p in pieces if p]


def pack_subchunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Greedy paragraph-pack a long section into <= max_chars pieces.
    Splits on blank lines first; any single paragraph that's still
    too big gets word-split as a fallback. Returns the original text
    as a single-element list when it fits."""
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    expanded: list[str] = []
    for p in paragraphs:
        expanded.extend(_hard_split_paragraph(p, max_chars))
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for p in expanded:
        joiner_len = 2 if cur else 0  # cost of `\n\n` between pieces
        if cur and cur_len + len(p) + joiner_len > max_chars:
            chunks.append(cur)
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + joiner_len
    if cur:
        chunks.append(cur)
    return ["\n\n".join(c) for c in chunks]


def slugify(heading: str) -> str:
    """GitHub-style anchor slug from a markdown heading. Lowercases,
    strips punctuation other than hyphens and spaces, collapses
    whitespace to single hyphens."""
    s = heading.lower()
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE)
    s = re.sub(r"\s+", "-", s.strip())
    return s


def chunk_by_h2(text: str) -> list[tuple[str, str]]:
    """Split a markdown doc on H2 headings. Returns [(slug, content),
    ...] where content INCLUDES the heading line. If the doc has no
    H2 (e.g. a short README), returns a single (slug='__root', text)
    chunk so the whole doc still ingests."""
    matches = list(H2_RE.finditer(text))
    if not matches:
        return [("__root", text.strip())]
    chunks: list[tuple[str, str]] = []
    # Preamble before the first H2 — usually the H1 + intro paragraph.
    pre = text[: matches[0].start()].strip()
    if pre:
        # Use the H1 if present; otherwise call it preamble.
        h1 = re.search(r"^# (.+)$", pre, re.MULTILINE)
        chunks.append(((slugify(h1.group(1)) if h1 else "preamble"), pre))
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = text[start:end].strip()
        chunks.append((slugify(m.group(1)), section))
    return chunks


def episode_id_for(repo: str, path: str, slug: str, sha: str) -> str:
    """Deterministic per-section episode id. Hash includes the blob
    sha so a re-ingest after the section changes produces a NEW
    episode_id (preserving history) rather than overwriting."""
    base = f"{repo}/{path}#{slug}@{sha}".encode("utf-8")
    h = hashlib.sha1(base).hexdigest()[:16]
    return f"sparkeye_repo_{h}"


def github_anchor_url(repo: str, path: str, slug: str) -> str:
    return f"https://github.com/{repo}/blob/main/{path}#{slug}"


# ────────────────────────────────────────────────────────────────────
#  Reusable pipeline (called from CLI and from the bot's /sync slash)
# ────────────────────────────────────────────────────────────────────


def prepare_sections(
    repo: str = REPO,
    files: list[str] = None,
    *,
    log_fn=None,
) -> list[dict]:
    """Fetch each file via gh and slice into ingest-ready section
    dicts. Pure: no Neo4j, no Ollama. Each dict carries everything
    ``run_ingest`` needs to write the Episode."""
    files = files if files is not None else FILES
    log_fn = log_fn or (lambda msg: None)
    sections: list[dict] = []
    for path in files:
        log_fn(f"fetching {repo}/{path}")
        try:
            content, sha = fetch_file(repo, path)
        except Exception as exc:
            log_fn(f"  failed: {exc}")
            continue
        chunks = chunk_by_h2(content)
        log_fn(f"  -> {len(chunks)} sections (blob sha {sha[:8]})")
        for slug, section_text in chunks:
            pieces = pack_subchunks(section_text)
            for i, piece in enumerate(pieces):
                # Single-piece sections keep the parent slug, so their
                # episode_id matches what was computed pre-subchunking
                # (= idempotent re-runs skip them). Multi-piece
                # sections get a deterministic part suffix.
                if len(pieces) == 1:
                    sub_slug = slug
                else:
                    sub_slug = f"{slug}~p{i + 1}of{len(pieces)}"
                sections.append({
                    "path": path,
                    "slug": sub_slug,
                    "parent_slug": slug,
                    "part": i + 1,
                    "n_parts": len(pieces),
                    "sha": sha,
                    "text": piece,
                    "source": f"sparkeye_repo_{Path(path).name}",
                    "source_id": f"{path}#{sub_slug}",
                    "episode_id": episode_id_for(repo, path, sub_slug, sha),
                    # Anchor URLs only resolve for whole H2 slugs, not
                    # sub-parts — so cite the parent section.
                    "url": github_anchor_url(repo, path, slug),
                })
    return sections


def run_ingest(
    ingestor,
    project_name: str,
    sections: list[dict],
    *,
    repo: str = REPO,
    progress_cb=None,
    extra_metadata: Optional[dict] = None,
) -> dict:
    """Ingest the prepared sections into the project's Neo4j database
    via ``ingestor``. Idempotent — sections whose ``episode_id``
    already exists are skipped.

    ``progress_cb(stage, payload)`` (optional) gets called as work
    moves: ``("start", {n})``, ``("section", {i, n, slug, status})``
    where status is "ingested"|"skipped"|"failed", and
    ``("done", result_dict)`` at the end. The bot's slash command
    uses this to update its Discord followup message.

    Returns a dict with counts + elapsed time + the per-section log,
    suitable for posting back to Discord."""
    cb = progress_cb or (lambda *args, **kwargs: None)
    cb("start", {"n": len(sections)})

    n_ingested = 0
    n_skipped = 0
    n_failed = 0
    failed_slugs: list[str] = []
    t0 = time.time()
    for i, s in enumerate(sections, start=1):
        with ingestor.session() as sess:
            row = sess.run(
                "MATCH (e:Episode {episode_id: $eid}) RETURN e LIMIT 1",
                eid=s["episode_id"],
            ).single()
        if row:
            n_skipped += 1
            cb("section", {"i": i, "n": len(sections),
                           "slug": s["slug"], "status": "skipped"})
            continue
        metadata = {
            "project": project_name,
            "repo": repo,
            "repo_path": s["path"],
            "section_slug": s["slug"],
            "parent_section_slug": s["parent_slug"],
            "section_part": s["part"],
            "section_n_parts": s["n_parts"],
            "blob_sha": s["sha"],
            "url": s["url"],
        }
        if extra_metadata:
            # Caller-supplied fields (e.g. triggering commit SHA from
            # GitHub Actions) merge in. Don't overwrite the per-section
            # fields above.
            for k, v in extra_metadata.items():
                metadata.setdefault(k, v)
        try:
            ingestor.ingest_episode(
                text=s["text"],
                source=s["source"],
                source_id=s["source_id"],
                metadata=metadata,
                kind="authoritative",
                episode_id=s["episode_id"],
            )
            n_ingested += 1
            cb("section", {"i": i, "n": len(sections),
                           "slug": s["slug"], "status": "ingested"})
        except Exception:
            log.exception(f"  ingest failed for {s['path']}#{s['slug']}")
            n_failed += 1
            failed_slugs.append(s["slug"])
            cb("section", {"i": i, "n": len(sections),
                           "slug": s["slug"], "status": "failed"})
    elapsed = time.time() - t0
    result = {
        "n_total": len(sections),
        "n_ingested": n_ingested,
        "n_skipped": n_skipped,
        "n_failed": n_failed,
        "failed_slugs": failed_slugs,
        "elapsed_s": elapsed,
        "stats": dict(ingestor.stats),
    }
    cb("done", result)
    return result


# ────────────────────────────────────────────────────────────────────
#  CLI driver
# ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="sparkeye",
                    help="Project name from projects.yaml. The script "
                         "ingests into that project's Neo4j database.")
    ap.add_argument("--projects-yaml", default=str(DEFAULT_PROJECTS_YAML))
    ap.add_argument("--dry-run", action="store_true",
                    help="Fetch + chunk but skip Neo4j writes.")
    ap.add_argument("--limit-sections", type=int, default=0,
                    help="Cap total sections (debugging).")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress per-section progress lines. The "
                         "final 'done' summary still prints. Used by "
                         "the GitHub Actions auto-sync workflow.")
    ap.add_argument("--summary-webhook", default="",
                    help="Discord webhook URL. When set, post the "
                         "final summary to that channel as a 🔄 "
                         "auto-sync message.")
    ap.add_argument("--commit",
                    default=os.environ.get("GITHUB_SHA", ""),
                    help="Triggering commit SHA, recorded in episode "
                         "metadata for provenance. Defaults to "
                         "GITHUB_SHA env (set by GH Actions) when "
                         "unset.")
    args = ap.parse_args()
    if args.quiet:
        logging.getLogger("ingest_sparkeye").setLevel(logging.WARNING)

    registry = ProjectRegistry.from_yaml(args.projects_yaml)
    try:
        cfg = registry.by_name(args.project)
    except KeyError:
        sys.exit(f"--project {args.project!r} not in {args.projects_yaml}.")

    extract_model = os.environ.get("EXTRACT_MODEL", "llama3.1:8b")
    embed_model = os.environ.get("EMBED_MODEL", "mxbai-embed-large")
    uri = os.environ.get("NEO4J_URI", DEFAULT_URI)
    user = os.environ.get("NEO4J_USER", DEFAULT_AUTH[0])
    pw = os.environ.get("NEO4J_PASSWORD", DEFAULT_AUTH[1])

    sections = prepare_sections(REPO, FILES, log_fn=log.info)
    if args.limit_sections > 0:
        sections = sections[: args.limit_sections]
    log.info(f"prepared {len(sections)} sections to ingest into "
             f"db={cfg.neo4j_database}")

    if args.dry_run:
        for s in sections:
            log.info(f"  [dry] {s['path']}#{s['slug']} "
                     f"({len(s['text'])} chars)")
        return

    drv = connect(uri=uri, auth=(user, pw))
    init_schema(drv, database=cfg.neo4j_database)
    embedder = Embedder(model=embed_model)
    extractor = ClaimExtractor(model=extract_model)
    judge = StructuralPlusOllama(model=extract_model)
    ingestor = Ingestor(
        drv,
        embedder=embedder,
        extractor=extractor,
        conflict_judge=judge,
        episode_judge=None,
        database=cfg.neo4j_database,
    )

    def _cli_progress(stage, payload):
        if stage == "section":
            status = payload["status"]
            slug = payload["slug"]
            i, n = payload["i"], payload["n"]
            tag = {"ingested": "ingesting", "skipped": "skip",
                   "failed": "FAILED"}[status]
            log.info(f"[{i}/{n}] {tag}: {slug}")

    extra_meta: dict = {}
    if args.commit:
        extra_meta["triggering_commit"] = args.commit
        extra_meta["ingest_trigger"] = "github_action"
    result = run_ingest(
        ingestor, cfg.name, sections,
        repo=REPO,
        progress_cb=(None if args.quiet else _cli_progress),
        extra_metadata=extra_meta or None,
    )
    log.warning(  # use WARNING so --quiet still prints the summary
        f"done: {result['n_ingested']} ingested, "
        f"{result['n_skipped']} skipped, "
        f"{result['n_failed']} failed, "
        f"in {result['elapsed_s']:.0f}s "
        f"({(result['elapsed_s'] / max(result['n_ingested'], 1)):.1f}s/section). "
        f"Stats: claims={result['stats']['claims']} "
        f"entities_created={result['stats']['entities_created']} "
        f"predicates_created={result['stats']['predicates_created']}"
    )
    if args.summary_webhook:
        _post_summary_webhook(
            args.summary_webhook,
            project=cfg.name,
            result=result,
            commit=args.commit,
        )
    drv.close()


def _post_summary_webhook(
    url: str, *, project: str, result: dict, commit: str = "",
) -> None:
    """POST a one-line summary to a Discord webhook URL after an
    auto-sync. Used by the GH Actions workflow to surface 🔄
    notifications in the project's Discord channel without needing
    the bot to have an inbound endpoint."""
    import requests
    short_sha = (commit[:7] if commit else "")
    n_new = result["n_ingested"]
    n_curr = result["n_skipped"]
    n_failed = result["n_failed"]
    elapsed = result["elapsed_s"]
    # Quiet mode: when nothing changed AND nothing failed, skip the
    # post. Auto-sync runs on every push, but if the only change was
    # a non-markdown file, no episodes change → no point pinging.
    if n_new == 0 and n_failed == 0:
        log.warning("auto-sync: no new sections; skipping webhook post")
        return
    sha_part = f"  ·  commit `{short_sha}`" if short_sha else ""
    fail_part = (f"  ·  ⚠️ {n_failed} failed" if n_failed else "")
    content = (
        f"🔄 **{project} auto-synced** ({elapsed:.0f}s){sha_part}\n"
        f"• {n_new} new section(s) ingested\n"
        f"• {n_curr} already current"
        + fail_part
    )
    try:
        r = requests.post(url, json={"content": content}, timeout=15)
        r.raise_for_status()
        log.warning("auto-sync: posted summary to webhook")
    except Exception:
        log.exception("auto-sync: webhook post failed")


if __name__ == "__main__":
    main()
