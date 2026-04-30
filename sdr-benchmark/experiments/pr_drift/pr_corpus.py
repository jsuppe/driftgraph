#!/usr/bin/env python3
"""
PR-revert corpus scraper.

Finds merged pull requests on a GitHub repository whose role is to
revert an earlier PR (labeled drift events). For each such revert
PR we try to resolve the target PR it refers to, producing pairs
(original_pr, revert_pr) that mirror the kernel revert-pair dataset
in `experiments/kernel/`.

Identification of revert PRs uses two signals:
  1. Title starts with "Revert " (GitHub's own "revert" button
     generates this form), OR
  2. Body contains "Reverts #<num>" / "reverts #<num>" /
     "This reverts commit <sha>" / "/kind revert" (kubernetes bot).

The target PR number is extracted via regex from title and body.

Scale note: kubernetes/kubernetes has ~50–200 such PRs per year.
A 1-year window completes in ~10 minutes against an authenticated
GitHub REST API. Unauthenticated (60 req/hr) will rate-limit long
before that — set GITHUB_TOKEN.

Usage:
    export GITHUB_TOKEN=ghp_...
    python pr_corpus.py --repo kubernetes/kubernetes \\
                        --since 2024-01-01 --until 2025-01-01
    # → data/pr_kubernetes_kubernetes_2024-01-01_2025-01-01.jsonl

Each output line is one revert-pair record:
  {
    "revert_pr":   {"number": int, "title": str, "body": str,
                    "author": str, "merged_at": str, "labels": [str, ...]},
    "original_pr": {...same fields...} | null,
    "cite_text":   str   # the matched substring linking them
  }
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

try:
    import requests
except ImportError:
    print("ERROR: pip install requests", file=sys.stderr)
    sys.exit(1)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


GH_API = "https://api.github.com"

REVERT_TITLE_RE = re.compile(r"^\s*Revert\b", re.IGNORECASE)
REVERT_PR_BODY_RES = [
    # "Reverts #12345" / "Reverts kubernetes/kubernetes#12345" /
    # "Reverts of [owner/repo]#12345".
    re.compile(r"Reverts?\s+(?:of\s+)?(?:[\w.-]+/[\w.-]+)?#(\d+)",
               re.IGNORECASE),
    # "Revert of PR #12345" / "Revert PR 12345" / "This reverts PR #12345".
    re.compile(r"(?:This\s+)?Reverts?\s+(?:of\s+)?PR\s*#?(\d+)",
               re.IGNORECASE),
    # PR URL form, scoped to "revert" language somewhere in the line,
    # e.g. "Revert of https://github.com/.../pull/NNNN" or
    # "It reverts https://github.com/.../pull/NNNN" or
    # "Revert https://github.com/.../pull/NNNN".
    re.compile(
        r"(?:Reverts?|Revert(?:s|ing)|It reverts)\s+(?:of\s+|PR\s+)?"
        r"https?://github\.com/[\w.-]+/[\w.-]+/pull/(\d+)",
        re.IGNORECASE,
    ),
    # Free-text "...regressing change to ... in https://.../pull/NNNN"
    # form — only trust it if the surrounding context contains "revert".
    # We match the URL if "revert" appears within 120 chars to the left.
    re.compile(
        r"(?is)revert[^\n]{0,120}?https?://github\.com/[\w.-]+/[\w.-]+/pull/(\d+)"
    ),
]


# ──────────────────────────────────────────────────────────────────────
#  HTTP helpers
# ──────────────────────────────────────────────────────────────────────

def gh_headers() -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def get_with_backoff(url: str, params: dict | None = None,
                     max_retries: int = 5) -> requests.Response:
    for attempt in range(max_retries):
        r = requests.get(url, headers=gh_headers(), params=params, timeout=30)
        if r.status_code == 200:
            return r
        if r.status_code in (403, 429):
            # Rate-limited or secondary-limited. Honour Retry-After / reset.
            reset = r.headers.get("X-RateLimit-Reset")
            retry_after = r.headers.get("Retry-After")
            sleep = 30
            if retry_after:
                sleep = int(retry_after) + 1
            elif reset:
                sleep = max(5, int(reset) - int(time.time()) + 1)
            print(f"    rate-limited (HTTP {r.status_code}); "
                  f"sleeping {sleep}s", flush=True)
            time.sleep(sleep)
            continue
        if r.status_code == 404:
            return r  # let caller decide
        print(f"    HTTP {r.status_code} on {url}: {r.text[:200]}",
              file=sys.stderr, flush=True)
        time.sleep(2 ** attempt)
    r.raise_for_status()
    return r  # unreachable


# ──────────────────────────────────────────────────────────────────────
#  Search for revert PRs
# ──────────────────────────────────────────────────────────────────────

def search_revert_prs(repo: str, since: str, until: str,
                      max_pages: int = 20) -> list[dict]:
    """
    GitHub's Search API returns max 1000 results per query. We scope by
    merged date window so we stay well under that for kubernetes-sized
    repos. Two passes: title:"Revert" and body:"Reverts" — the union
    deduped by PR number is our candidate set.
    """
    candidates: dict[int, dict] = {}

    queries = [
        # Merged PRs with "Revert" in the title.
        f'repo:{repo} is:pr is:merged merged:{since}..{until} "Revert" in:title',
        # Merged PRs mentioning "Reverts #" in the body. "Reverts" in:body
        # is too broad; the + URL-encoded exact phrase is what actually
        # works for GitHub's search.
        f'repo:{repo} is:pr is:merged merged:{since}..{until} "Reverts #" in:body',
    ]
    for q in queries:
        for page in range(1, max_pages + 1):
            r = get_with_backoff(
                f"{GH_API}/search/issues",
                params={"q": q, "per_page": 100, "page": page},
            )
            data = r.json()
            items = data.get("items", [])
            if not items:
                break
            for it in items:
                candidates[it["number"]] = it
            if len(items) < 100:
                break
            # Search API secondary rate limit — breathe between pages.
            time.sleep(1.1)
    print(f"  Search found {len(candidates)} candidate revert PRs",
          flush=True)
    return list(candidates.values())


# ──────────────────────────────────────────────────────────────────────
#  Per-PR details and original-PR resolution
# ──────────────────────────────────────────────────────────────────────

def fetch_pr(repo: str, number: int) -> dict | None:
    r = get_with_backoff(f"{GH_API}/repos/{repo}/pulls/{number}")
    if r.status_code != 200:
        return None
    return r.json()


def _extract_target_pr(title: str, body: str) -> tuple[int | None, str]:
    """Return (target_pr_number, matched_text)."""
    text = f"{title or ''}\n{body or ''}"
    for rx in REVERT_PR_BODY_RES:
        m = rx.search(text)
        if m:
            return int(m.group(1)), m.group(0)
    # Title form: Revert "original subject" (#NNNN)
    m = re.search(r"\(#(\d+)\)", title or "")
    if m:
        return int(m.group(1)), m.group(0)
    return None, ""


def distill_pr(d: dict) -> dict:
    """Shrink the giant GitHub PR payload to just what we need downstream."""
    return {
        "number": d["number"],
        "title": d.get("title") or "",
        "body": d.get("body") or "",
        "author": (d.get("user") or {}).get("login") or "",
        "merged_at": d.get("merged_at"),
        "created_at": d.get("created_at"),
        "labels": [lbl.get("name") for lbl in (d.get("labels") or [])],
        "state": d.get("state"),
        "html_url": d.get("html_url"),
    }


# ──────────────────────────────────────────────────────────────────────
#  Main scrape
# ──────────────────────────────────────────────────────────────────────

def scrape(repo: str, since: str, until: str, out_path: Path,
           limit: int | None = None) -> dict:
    print(f"Scraping revert PRs on {repo} {since}..{until}", flush=True)
    candidates = search_revert_prs(repo, since, until)
    if limit:
        candidates = candidates[:limit]

    n_with_target = 0
    n_no_target = 0
    written = 0
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as fh:
        for i, cand in enumerate(candidates):
            if not (REVERT_TITLE_RE.match(cand.get("title") or "") or
                    any(rx.search((cand.get("body") or ""))
                        for rx in REVERT_PR_BODY_RES)):
                continue
            # cand is a lightweight search hit; fetch full PR for merged_at
            revert_full = fetch_pr(repo, cand["number"])
            if revert_full is None or not revert_full.get("merged_at"):
                continue
            target_num, cite_text = _extract_target_pr(
                revert_full.get("title") or "",
                revert_full.get("body") or "",
            )
            original_full = None
            if target_num:
                original_full = fetch_pr(repo, target_num)
                if original_full is not None and original_full.get("merged_at"):
                    n_with_target += 1
                else:
                    # Cited PR didn't merge (e.g., closed) — skip pair.
                    original_full = None
            if original_full is None:
                n_no_target += 1
                continue

            rec = {
                "revert_pr":   distill_pr(revert_full),
                "original_pr": distill_pr(original_full),
                "cite_text": cite_text,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            if (i + 1) % 25 == 0:
                print(f"  [{i+1}/{len(candidates)}] pairs={written}  "
                      f"elapsed={time.time() - t0:.0f}s",
                      flush=True)
            time.sleep(0.1)  # be polite

    summary = {
        "repo": repo,
        "since": since, "until": until,
        "candidates": len(candidates),
        "with_resolved_target": n_with_target,
        "without_resolved_target": n_no_target,
        "pairs_written": written,
        "out_path": str(out_path),
        "elapsed_seconds": time.time() - t0,
    }
    print(f"\n  Wrote {written} revert-pair records to {out_path}")
    return summary


def main(args):
    DATA.mkdir(exist_ok=True)
    repo_slug = args.repo.replace("/", "_")
    out = DATA / f"pr_{repo_slug}_{args.since}_{args.until}.jsonl"
    summary = scrape(args.repo, args.since, args.until, out, args.limit)
    (out.with_suffix(".summary.json")).write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True,
                    help="owner/repo, e.g., kubernetes/kubernetes")
    ap.add_argument("--since", required=True,
                    help="YYYY-MM-DD (merged date lower bound)")
    ap.add_argument("--until", required=True,
                    help="YYYY-MM-DD (merged date upper bound, exclusive)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap candidates for a smoke test.")
    main(ap.parse_args())
