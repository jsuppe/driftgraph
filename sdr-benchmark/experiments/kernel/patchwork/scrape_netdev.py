#!/usr/bin/env python3
"""Scrape Patchwork metadata for the netdev (netdevbpf) project.

Patchwork's public REST API lives at https://patchwork.kernel.org/api/1.2/ .
The plain "netdev" project was merged into "netdevbpf" (project id 399), so
we scrape that. Both netdev and bpf patches live there; callers who want to
restrict to strictly "netdev" can filter on the `delegate` field
(delegate in {"netdev", "kuba", "davem", ...}) downstream.

The `since` query param filters on date ascending; `until` is NOT honored by
the server, so we paginate and stop client-side once we pass the cutoff.

Usage
-----
    python scrape_netdev.py --since 2023-01-01 --until 2025-01-01 \
        --out ../data/patchwork_netdev.json

Output is a JSON list (one object per patch) with the shape documented in the
kernel experiment README.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator

import requests

API_BASE = "https://patchwork.kernel.org/api/1.2"
PROJECT_LINKNAME = "netdevbpf"  # the merged netdev+bpf project
PROJECT_ID = 399
USER_AGENT = "sdr-research-scraper/0.1 (+https://github.com/; research use)"
SLEEP_BETWEEN_REQUESTS = 1.1  # seconds -- patchwork.kernel.org is ~60 req/min
PER_PAGE = 100
MAX_RETRIES = 5
BACKOFF_BASE = 5.0


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return s


def _get(sess: requests.Session, url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(MAX_RETRIES):
        try:
            r = sess.get(url, params=params, timeout=60)
        except requests.RequestException as e:
            print(f"  transport error: {e!r}; sleep {BACKOFF_BASE * (attempt + 1):.0f}s", file=sys.stderr)
            time.sleep(BACKOFF_BASE * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            wait = BACKOFF_BASE * (2 ** attempt)
            print(f"  HTTP {r.status_code}; backoff {wait:.0f}s (attempt {attempt+1}/{MAX_RETRIES})", file=sys.stderr)
            time.sleep(wait)
            continue
        r.raise_for_status()
    r.raise_for_status()
    raise RuntimeError(f"unreachable: exhausted retries for {url}")


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    # Patchwork dates look like "2024-01-01T14:07:13" (no tz; treat as UTC)
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        # last resort: ISO w/ tz
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def _normalize(patch: dict[str, Any]) -> dict[str, Any]:
    """Flatten a Patchwork API record into our target schema."""
    submitter = patch.get("submitter") or {}
    delegate = patch.get("delegate") or {}
    series_list = patch.get("series") or []
    # A patch can technically belong to multiple series, but >99% of the time
    # there's exactly one; take the first and keep the rest in extras.
    series0 = series_list[0] if series_list else {}
    proj = patch.get("project") or {}
    return {
        "id": patch.get("id"),
        "msgid": patch.get("msgid"),
        "subject": patch.get("name"),
        "submitter": submitter.get("name"),
        "submitter_email": submitter.get("email"),
        "date": patch.get("date"),
        "state": patch.get("state"),
        "delegate": delegate.get("username") if delegate else None,
        "series_id": series0.get("id"),
        "series_name": series0.get("name"),
        "series_version": series0.get("version"),
        "project": proj.get("link_name") or PROJECT_LINKNAME,
        "commit_ref": patch.get("commit_ref"),
        "archived": patch.get("archived"),
        "list_archive_url": patch.get("list_archive_url"),
        "web_url": patch.get("web_url"),
        "extra_series_ids": [s.get("id") for s in series_list[1:]] if len(series_list) > 1 else [],
    }


def iter_patches(
    sess: requests.Session,
    since: datetime,
    until: datetime,
    verbose: bool = True,
) -> Iterator[dict[str, Any]]:
    """Yield raw Patchwork patch dicts in [since, until)."""
    # Query ordered by date ascending (server default). Paginate via page=.
    params = {
        "project": PROJECT_ID,
        "since": since.strftime("%Y-%m-%dT%H:%M:%S"),
        "per_page": PER_PAGE,
        "order": "date",
    }
    page = 1
    total = 0
    while True:
        params["page"] = page
        if verbose:
            print(f"[page {page}] GET /patches/ since={params['since']} ...", file=sys.stderr)
        r = _get(sess, f"{API_BASE}/patches/", params=params)
        batch = r.json()
        if not batch:
            if verbose:
                print("  empty batch; stop", file=sys.stderr)
            break
        stop = False
        kept = 0
        for p in batch:
            dt = _parse_date(p.get("date"))
            if dt is None:
                continue
            if dt < since:
                continue
            if dt >= until:
                stop = True
                break
            yield p
            kept += 1
            total += 1
        if verbose:
            print(f"  batch={len(batch)} kept={kept} total={total}", file=sys.stderr)
        if stop:
            if verbose:
                print("  hit until boundary; stop", file=sys.stderr)
            break
        # If server returned fewer than per_page, we're at the end
        if len(batch) < PER_PAGE:
            if verbose:
                print("  short batch; stop", file=sys.stderr)
            break
        page += 1
        time.sleep(SLEEP_BETWEEN_REQUESTS)


def scrape(since_iso: str, until_iso: str, out_path: str, raw_path: str | None = None) -> dict[str, Any]:
    since = datetime.fromisoformat(since_iso).replace(tzinfo=timezone.utc)
    until = datetime.fromisoformat(until_iso).replace(tzinfo=timezone.utc)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sess = _session()
    count = 0
    state_hist: dict[str, int] = {}
    first_date: str | None = None
    last_date: str | None = None
    records: list[dict[str, Any]] = []
    # stream raw jsonl for debugging / restart
    raw_f = open(raw_path, "w", encoding="utf-8") if raw_path else None
    try:
        for raw in iter_patches(sess, since, until):
            if raw_f is not None:
                raw_f.write(json.dumps(raw) + "\n")
            rec = _normalize(raw)
            records.append(rec)
            count += 1
            st = rec.get("state") or "none"
            state_hist[st] = state_hist.get(st, 0) + 1
            if first_date is None:
                first_date = rec.get("date")
            last_date = rec.get("date")
            if count % 1000 == 0:
                print(f"  ... scraped {count} patches (latest date: {last_date})", file=sys.stderr)
    finally:
        if raw_f is not None:
            raw_f.close()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f)
    summary = {
        "count": count,
        "state_histogram": state_hist,
        "first_date": first_date,
        "last_date": last_date,
        "out_path": out_path,
        "since": since_iso,
        "until": until_iso,
        "project": PROJECT_LINKNAME,
        "project_id": PROJECT_ID,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--since", default="2023-01-01", help="inclusive start (ISO date)")
    ap.add_argument("--until", default="2025-01-01", help="exclusive end (ISO date)")
    ap.add_argument(
        "--out",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "data", "patchwork_netdev.json",
        ),
        help="output JSON path",
    )
    ap.add_argument(
        "--raw-jsonl",
        default=None,
        help="optional JSONL dump of raw API records (for debugging)",
    )
    args = ap.parse_args(argv)
    summary = scrape(args.since, args.until, args.out, args.raw_jsonl)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
