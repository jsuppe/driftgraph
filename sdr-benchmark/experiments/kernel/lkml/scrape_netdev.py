"""Scrape linux-netdev mailing list from lore.kernel.org public-inbox mirrors.

Approach: git clone each shard of https://lore.kernel.org/netdev/{0,1,2,...},
then iterate commits in the 2023-01-01 .. 2025-01-01 window. Each commit has a
blob named `m` that contains one raw RFC 5322 message.

Output: JSONL at ../data/lkml_netdev_2023-01-01_2025-01-01.jsonl  (chosen over
monolithic JSON because the full set is a few GB and JSONL streams cleanly).
A final small JSON stats file with the sanity-check counts is also written.

Usage:
    python scrape_netdev.py --stage clone        # clone shards
    python scrape_netdev.py --stage parse        # parse into JSONL
    python scrape_netdev.py --stage stats        # print sanity counts
    python scrape_netdev.py --stage all          # clone + parse + stats
"""

from __future__ import annotations

import argparse
import email
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from email import policy
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL_DIR = HERE.parent
DATA_DIR = KERNEL_DIR / "data"
SHARD_ROOT = HERE / "shards"
OUTPUT_JSONL = DATA_DIR / "lkml_netdev_2023-01-01_2025-01-01.jsonl"
OUTPUT_JSON = DATA_DIR / "lkml_netdev_2023-01-01_2025-01-01.json"
STATS_JSON = DATA_DIR / "lkml_netdev_2023-01-01_2025-01-01.stats.json"

SINCE = "2023-01-01"
UNTIL = "2025-01-01"
# git log --until is inclusive on the day; keep a one-day safety margin and
# filter strictly in Python by comparing parsed UTC dates.
GIT_UNTIL = "2025-01-02"
SINCE_DT = datetime(2023, 1, 1, tzinfo=timezone.utc)
UNTIL_DT = datetime(2025, 1, 1, tzinfo=timezone.utc)
LIST_URL = "https://lore.kernel.org/netdev"


def log(msg: str) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Stage 1: clone shards
# ---------------------------------------------------------------------------

def discover_shards(max_probe: int = 10) -> list[int]:
    """Probe shard URLs with ls-remote; stop at first failure."""
    found = []
    for i in range(max_probe):
        url = f"{LIST_URL}/{i}"
        try:
            subprocess.run(
                ["git", "ls-remote", url, "HEAD"],
                capture_output=True, check=True, timeout=30,
            )
            found.append(i)
        except subprocess.CalledProcessError:
            break
        except subprocess.TimeoutExpired:
            log(f"  shard {i}: timeout, retrying once")
            try:
                subprocess.run(
                    ["git", "ls-remote", url, "HEAD"],
                    capture_output=True, check=True, timeout=60,
                )
                found.append(i)
            except Exception:
                break
    return found


def clone_shards(shards: list[int]) -> None:
    SHARD_ROOT.mkdir(parents=True, exist_ok=True)
    for i in shards:
        dest = SHARD_ROOT / f"shard{i}.git"
        if dest.exists() and (dest / "HEAD").exists():
            log(f"shard {i}: already cloned, skipping")
            continue
        url = f"{LIST_URL}/{i}"
        log(f"shard {i}: cloning {url} -> {dest}")
        # --bare keeps it compact; --depth= NOT used because public-inbox commits
        # stretch across the whole history and we want date filtering via log.
        subprocess.run(
            ["git", "clone", "--bare", "--quiet", url, str(dest)],
            check=True,
        )
        log(f"shard {i}: clone complete")


# ---------------------------------------------------------------------------
# Stage 2: parse
# ---------------------------------------------------------------------------

QUOTE_RE = re.compile(r"^\s*>", re.MULTILINE)
DIFF_MARKERS = ("diff --git ", "--- a/", "+++ b/", "diff -u ", "diff -r ")


def looks_like_patch(body: str) -> bool:
    """Heuristic: body contains unified-diff markers."""
    if not body:
        return False
    # Fast check: first 4000 chars only (patches are usually front-loaded).
    head = body[:8000]
    if "\ndiff --git " in head or head.startswith("diff --git "):
        return True
    if "\n--- a/" in head or "\n+++ b/" in head:
        return True
    return False


def strip_quoted(body: str) -> str:
    """Remove lines starting with '>' (possibly indented). Keeps everything else."""
    if not body:
        return ""
    out_lines = []
    for line in body.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(">"):
            continue
        out_lines.append(line)
    # Strip common reply-intro line 'On ... wrote:' that precedes a quoted block
    # only if it's immediately followed by nothing (i.e. the quoted block was
    # removed).  Low-risk heuristic.
    return "\n".join(out_lines).strip()


def _hdr(msg, name: str) -> str:
    """Get a header value as a clean decoded str (compat32 may return Header)."""
    v = msg.get(name)
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    # email.header.Header or similar; decode properly.
    try:
        from email.header import decode_header, make_header
        return str(make_header(decode_header(v)))
    except Exception:
        try:
            return str(v)
        except Exception:
            return ""


def parse_raw_message(raw_bytes: bytes) -> dict | None:
    """Parse one raw message; return dict or None if unrecoverable."""
    try:
        # Use compat32 parsing with explicit bytes-first path; then adapt.
        msg = email.message_from_bytes(raw_bytes, policy=policy.compat32)
    except Exception:
        return None

    message_id = (_hdr(msg, "Message-Id") or _hdr(msg, "Message-ID")).strip()
    if not message_id:
        return None

    in_reply_to = _hdr(msg, "In-Reply-To").strip() or None
    refs_raw = _hdr(msg, "References").strip()
    references = re.findall(r"<[^>\s]+>", refs_raw) if refs_raw else []

    # Date -> ISO (UTC).  If missing or unparseable, skip — we rely on date
    # for window filtering.
    date_iso = None
    dt_utc = None
    try:
        date_hdr = _hdr(msg, "Date")
        if date_hdr:
            dt = parsedate_to_datetime(date_hdr)
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                dt_utc = dt.astimezone(timezone.utc)
                date_iso = dt_utc.isoformat().replace("+00:00", "Z")
    except Exception:
        dt_utc = None
        date_iso = _hdr(msg, "Date") or None

    # Strict window filter.
    if dt_utc is not None:
        if dt_utc < SINCE_DT or dt_utc >= UNTIL_DT:
            return None

    # From -> (name, email)
    from_hdr = _hdr(msg, "From")
    author_name, author_email = parseaddr(from_hdr)
    author_name = author_name or None
    author_email = author_email or None

    subject = _hdr(msg, "Subject").strip() or None
    # collapse header line wraps
    if subject:
        subject = re.sub(r"\s+", " ", subject)

    # Body: prefer text/plain walk
    body_text = None
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = (part.get("Content-Disposition") or "").lower()
            if ctype == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload is None:
                    continue
                charset = part.get_content_charset() or "utf-8"
                try:
                    body_text = payload.decode(charset, errors="replace")
                except LookupError:
                    body_text = payload.decode("utf-8", errors="replace")
                break
    else:
        payload = msg.get_payload(decode=True)
        if payload is not None:
            charset = msg.get_content_charset() or "utf-8"
            try:
                body_text = payload.decode(charset, errors="replace")
            except LookupError:
                body_text = payload.decode("utf-8", errors="replace")
        elif isinstance(msg.get_payload(), str):
            body_text = msg.get_payload()

    body_text = body_text or ""
    is_patch = looks_like_patch(body_text)
    # Keep raw body for patches (they're useful signal); strip quoted lines
    # otherwise.
    if is_patch:
        body_out = body_text.strip()
    else:
        body_out = strip_quoted(body_text)

    return {
        "message_id": message_id,
        "in_reply_to": in_reply_to,
        "references": references,
        "date": date_iso,
        "author": author_name,
        "author_email": author_email,
        "subject": subject,
        "body": body_out,
        "is_patch": is_patch,
        # thread_root filled in second pass
    }


def iter_commits_in_window(shard_dir: Path) -> list[str]:
    """Return list of commit SHAs whose commit date lies in [SINCE, UNTIL)."""
    # public-inbox uses commit date == message date, so --since/--until works.
    result = subprocess.run(
        ["git", "-C", str(shard_dir),
         "log",
         f"--since={SINCE}",
         f"--until={GIT_UNTIL}",
         "--pretty=format:%H"],
        capture_output=True, check=True, text=True,
    )
    return [s for s in result.stdout.splitlines() if s]


def parse_shard(shard_dir: Path, out_fh, stats: dict) -> int:
    """Parse all in-window messages from shard; append JSONL lines; return count."""
    log(f"  enumerating in-window commits in {shard_dir.name}...")
    shas = iter_commits_in_window(shard_dir)
    log(f"  {shard_dir.name}: {len(shas):,} commits in window")
    stats.setdefault("filtered_out_of_window", 0)
    stats.setdefault("parse_failed", 0)
    if not shas:
        return 0

    # Use `git cat-file --batch` for speed.  A background writer thread feeds
    # queries so we never deadlock when stdout fills the pipe before stdin
    # finishes draining.
    proc = subprocess.Popen(
        ["git", "-C", str(shard_dir), "cat-file", "--batch"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
    )

    writer_exc: list[BaseException] = []

    def _writer() -> None:
        try:
            for sha in shas:
                proc.stdin.write(f"{sha}:m\n".encode())
            proc.stdin.flush()
            proc.stdin.close()
        except BaseException as e:  # noqa
            writer_exc.append(e)

    writer = threading.Thread(target=_writer, daemon=True)
    writer.start()

    count = 0
    try:
        for _ in shas:
            header = proc.stdout.readline()
            if not header:
                break
            header = header.decode(errors="replace").strip()
            parts = header.split()
            if len(parts) >= 2 and parts[1] == "missing":
                continue
            if len(parts) < 3:
                continue
            size = int(parts[2])
            # read(size) can return short reads on pipes on Windows.  Loop.
            buf = bytearray()
            remaining = size
            while remaining > 0:
                chunk_bytes = proc.stdout.read(remaining)
                if not chunk_bytes:
                    break
                buf.extend(chunk_bytes)
                remaining -= len(chunk_bytes)
            # consume trailing newline
            proc.stdout.read(1)

            try:
                parsed = parse_raw_message(bytes(buf))
            except Exception as e:  # noqa: BLE001
                stats["parse_failed"] += 1
                stats.setdefault("parse_failed_examples", [])
                if len(stats["parse_failed_examples"]) < 5:
                    stats["parse_failed_examples"].append(str(e)[:200])
                continue
            if parsed is None:
                stats["parse_failed"] += 1
                continue
            out_fh.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            count += 1
            if count % 25000 == 0:
                log(f"    ...{count:,} messages parsed in this shard so far")
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        writer.join(timeout=5)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    if writer_exc:
        log(f"  writer thread error (benign if near end): {writer_exc[0]}")
    return count


def parse_all_shards(shards: list[int]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"parse_failed": 0, "per_shard": {}}
    total = 0
    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

    # Write to a .tmp first, rename at the end.
    tmp_path = OUTPUT_JSONL.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as out:
        for i in shards:
            shard_dir = SHARD_ROOT / f"shard{i}.git"
            if not shard_dir.exists():
                log(f"shard {i}: not cloned, skipping")
                continue
            log(f"=== parsing shard {i} ===")
            n = parse_shard(shard_dir, out, stats)
            stats["per_shard"][str(i)] = n
            total += n
            log(f"=== shard {i} done: {n:,} messages ===")

    # second-pass: resolve thread_root
    log(f"first-pass parse complete: {total:,} messages. Resolving thread_root...")
    resolve_thread_roots(tmp_path, OUTPUT_JSONL)
    tmp_path.unlink(missing_ok=True)
    stats["total"] = total
    with STATS_JSON.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    log(f"wrote {OUTPUT_JSONL}")


def resolve_thread_roots(src_jsonl: Path, dst_jsonl: Path) -> None:
    """Second pass: compute thread_root by chasing in_reply_to/references.

    Rule:
      - if `references` is non-empty, thread_root = references[0]
      - elif `in_reply_to` is set and that id is present in the corpus,
        follow up the chain (with cycle guard) until a message with no parent.
      - else thread_root = message_id (self-root).
    """
    # First pass: collect id -> in_reply_to mapping AND a set of known ids.
    parent = {}  # message_id -> in_reply_to (or None)
    with src_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            mid = rec.get("message_id")
            if mid:
                # prefer references[0] when present, because IRT sometimes
                # points to nearest reply not the actual root.
                refs = rec.get("references") or []
                if refs:
                    parent[mid] = refs[0]
                else:
                    parent[mid] = rec.get("in_reply_to")

    log(f"  parent map built: {len(parent):,} entries")

    def root_of(mid: str) -> str:
        seen = set()
        cur = mid
        while True:
            if cur in seen:  # cycle
                return cur
            seen.add(cur)
            p = parent.get(cur)
            if not p:
                return cur
            # if parent is outside the corpus, use the first references[0] we
            # saw, which is p itself -- that's the best we can do.
            if p not in parent:
                return p
            cur = p

    n = 0
    with src_jsonl.open("r", encoding="utf-8") as src, \
         dst_jsonl.open("w", encoding="utf-8") as dst:
        for line in src:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            mid = rec.get("message_id") or ""
            rec["thread_root"] = root_of(mid) if mid else None
            dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 100000 == 0:
                log(f"    thread_root: {n:,} written")
    log(f"  thread_root resolution done: {n:,} lines")


# ---------------------------------------------------------------------------
# Stage 3: sanity stats
# ---------------------------------------------------------------------------

def compute_stats() -> dict:
    n = 0
    n_irt = 0
    n_patch = 0
    total_body = 0
    earliest = None
    latest = None
    with OUTPUT_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            n += 1
            if rec.get("in_reply_to"):
                n_irt += 1
            if rec.get("is_patch"):
                n_patch += 1
            body = rec.get("body") or ""
            total_body += len(body)
            d = rec.get("date")
            if d:
                if earliest is None or d < earliest:
                    earliest = d
                if latest is None or d > latest:
                    latest = d
    return {
        "n_messages": n,
        "n_with_in_reply_to": n_irt,
        "n_is_patch": n_patch,
        "mean_body_length": (total_body / n) if n else 0,
        "earliest_date": earliest,
        "latest_date": latest,
    }


def print_stats(stats: dict) -> None:
    log("=== SANITY STATS ===")
    for k, v in stats.items():
        log(f"  {k}: {v}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["clone", "parse", "stats", "all"],
                    default="all")
    ap.add_argument("--shards", type=str, default="",
                    help="comma-separated shard ids; default = auto-discover")
    args = ap.parse_args()

    if args.shards:
        shards = [int(s) for s in args.shards.split(",") if s.strip()]
    else:
        log("discovering shards...")
        shards = discover_shards()
        log(f"discovered shards: {shards}")

    if args.stage in ("clone", "all"):
        clone_shards(shards)
    if args.stage in ("parse", "all"):
        parse_all_shards(shards)
    if args.stage in ("stats", "all"):
        stats = compute_stats()
        print_stats(stats)
        with STATS_JSON.open("w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)
        if stats["n_messages"] < 50000:
            log("WARNING: fewer than 50k messages — investigate before trusting output!")


if __name__ == "__main__":
    main()
