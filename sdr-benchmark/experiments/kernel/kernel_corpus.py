#!/usr/bin/env python3
"""
Linux kernel commit scraper.

Paginates `gh api` for commits touching a path on torvalds/linux in a
date range, extracts subject + body + metadata + trailer references
(`Fixes:`, `Reverts:`, `Link:`), caches the result to JSON.

Usage:
    python kernel_corpus.py --subsystem drivers/net \\
        --since 2024-06-01 --until 2025-01-01 \\
        --out data/drivers_net_2024h2.json

Requires `gh` on PATH and an authenticated GitHub account (any free
token works — the kernel repo is public). 5000 requests/hour at 100
commits/page = ~500k commits/hour limit, plenty for any realistic
window.

Output format is a list of:
    {sha, short_sha, date, author, subject, body, fixes: [sha], reverts: [sha], links: [url]}

`fixes` and `reverts` are SHAs pulled from trailer lines that match
    ^Fixes:\\s+([0-9a-f]{7,40})\\b
    ^Reverts:\\s+([0-9a-f]{7,40})\\b

Typical kernel practice — these are the free ground-truth cross-references
we'll evaluate against in Tier-1 and Tier-2.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent

# Windows: MiKTeX is in Program Files; gh is also typically in Program Files
# on first install and might not be on PATH until a new shell.
GH_CANDIDATES = [
    "gh",
    r"C:\Program Files\GitHub CLI\gh.exe",
    r"C:\Program Files (x86)\GitHub CLI\gh.exe",
]


def find_gh() -> str:
    for c in GH_CANDIDATES:
        if shutil.which(c) or Path(c).exists():
            return c
    raise RuntimeError("gh not found; install GitHub CLI or add to PATH")


# ──────────────────────────────────────────────────────────────────────
#  Trailer parsing
# ──────────────────────────────────────────────────────────────────────

RE_FIXES = re.compile(
    r"^\s*Fixes:\s*([0-9a-fA-F]{7,40})\b", re.MULTILINE)
RE_REVERTS = re.compile(
    r'^\s*Reverts?:?\s*(?:commit\s+)?["\']?([0-9a-fA-F]{7,40})',
    re.MULTILINE)
RE_LINK = re.compile(
    r"^\s*Link:\s*(https?://\S+)", re.MULTILINE)

# Sometimes "This reverts commit <sha>" appears in the body.
RE_REVERTS_PROSE = re.compile(
    r"[Tt]his reverts commit\s+([0-9a-fA-F]{7,40})")


def parse_trailers(body: str) -> dict:
    fixes   = sorted(set(s.lower() for s in RE_FIXES.findall(body or "")))
    reverts = sorted(set(s.lower() for s in (
                    RE_REVERTS.findall(body or "") +
                    RE_REVERTS_PROSE.findall(body or ""))))
    links   = sorted(set(RE_LINK.findall(body or "")))
    return {"fixes": fixes, "reverts": reverts, "links": links}


# ──────────────────────────────────────────────────────────────────────
#  Scrape via gh api
# ──────────────────────────────────────────────────────────────────────

def scrape(subsystem: str, since: str, until: str, page_size: int = 100) -> list[dict]:
    """
    If subsystem is empty or '*', scrape the full tree (no path filter).
    """
    gh = find_gh()
    commits: list[dict] = []
    page = 1
    path_param = "" if (not subsystem or subsystem == "*") else f"path={subsystem}&"

    while True:
        q = (f"repos/torvalds/linux/commits?"
             f"{path_param}since={since}T00:00:00Z&"
             f"until={until}T00:00:00Z&per_page={page_size}&page={page}")
        print(f"  [page {page}] GET {q}", flush=True)

        proc = subprocess.run(
            [gh, "api", q],
            capture_output=True, text=True, encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"gh api failed (page {page}):\n{proc.stderr.strip()}")

        batch = json.loads(proc.stdout)
        if not isinstance(batch, list) or len(batch) == 0:
            break

        for c in batch:
            sha = c.get("sha", "")
            if not sha:
                continue
            commit = c.get("commit", {})
            message = commit.get("message", "") or ""
            subject, _, body = message.partition("\n")
            author = (commit.get("author") or {}).get("name", "")
            date = (commit.get("author") or {}).get("date", "")
            trailers = parse_trailers(body)
            commits.append({
                "sha": sha,
                "short_sha": sha[:12],
                "date": date,
                "author": author,
                "subject": subject.strip(),
                "body": body.strip(),
                "fixes": trailers["fixes"],
                "reverts": trailers["reverts"],
                "links": trailers["links"],
            })

        print(f"    got {len(batch)} commits  (running total: {len(commits)})",
              flush=True)

        if len(batch) < page_size:
            break
        page += 1
        time.sleep(0.1)   # polite rate-limit buffer

    # GitHub returns in reverse-chronological order; normalize to forward.
    commits.sort(key=lambda x: x["date"])
    return commits


# ──────────────────────────────────────────────────────────────────────
#  Summary stats
# ──────────────────────────────────────────────────────────────────────

def summarize(commits: list[dict]):
    n = len(commits)
    if not n:
        print("  (empty corpus)")
        return
    n_fixes = sum(1 for c in commits if c["fixes"])
    n_reverts = sum(1 for c in commits if c["reverts"])
    n_both = sum(1 for c in commits if c["fixes"] and c["reverts"])

    # Build a SHA-prefix → full SHA map to see how many cross-refs resolve
    # inside the corpus.
    prefix_index = {}
    for c in commits:
        sha = c["sha"].lower()
        for L in range(7, 13):
            prefix_index.setdefault(sha[:L], []).append(sha)

    resolved_fixes = 0
    total_fix_refs = 0
    for c in commits:
        for f in c["fixes"]:
            total_fix_refs += 1
            if f.lower() in prefix_index:
                resolved_fixes += 1

    print(f"\n  Corpus: {n} commits")
    print(f"    with Fixes:   {n_fixes}")
    print(f"    with Reverts: {n_reverts}")
    print(f"    with both:    {n_both}")
    print(f"    total Fixes refs: {total_fix_refs}")
    print(f"    resolved in-corpus: {resolved_fixes} "
          f"({100*resolved_fixes/max(1,total_fix_refs):.0f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsystem", default="drivers/net",
                        help="Path under kernel root, or '' / '*' for the "
                             "full tree (default: drivers/net)")
    parser.add_argument("--since", required=True,
                        help="ISO date (YYYY-MM-DD)")
    parser.add_argument("--until", required=True,
                        help="ISO date (YYYY-MM-DD, exclusive)")
    parser.add_argument("--out", default=None,
                        help="Output JSON path "
                             "(default: data/<subsystem>_<since>_<until>.json)")
    args = parser.parse_args()

    if args.out is None:
        if not args.subsystem or args.subsystem == "*":
            safe = "fulltree"
        else:
            safe = args.subsystem.replace("/", "_")
        args.out = str(HERE / "data" /
                       f"{safe}_{args.since}_{args.until}.json")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Scraping torvalds/linux {args.subsystem} "
          f"from {args.since} to {args.until}...")
    commits = scrape(args.subsystem, args.since, args.until)
    summarize(commits)

    out_path.write_text(json.dumps(commits, indent=2), encoding="utf-8")
    print(f"\n  → {out_path}  ({out_path.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
