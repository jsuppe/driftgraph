#!/usr/bin/env python
"""Scrape the Linux kernel CVE corpus from cve.kernel.org's canonical git repo.

Source of truth:  https://git.kernel.org/pub/scm/linux/security/vulns.git/
Published records live under  cve/published/YYYY/CVE-YYYY-NNNN.{json,sha1,dyad,mbox}

Approach:
    1. Sparse-clone the vulns repo (done once externally; see README).
    2. Walk cve/published/*/*.json.
    3. For each record, pull:
         - cveMetadata.cveID                        -> cve_id
         - containers.cna.title                     -> title (and subsystem prefix)
         - containers.cna.descriptions[0].value     -> description
         - affected[*].programFiles                 -> subsystem path (shortest)
         - sibling .sha1 file                       -> commit_sha (the mainline fix)
         - earliest semver "unaffected" version     -> fixed_in
         - earliest git-range version.version       -> introduced_in (approx)
         - references[*].url matching /stable/c/    -> url (canonical)
    4. Dates come from git log --diff-filter=A (first commit that added the JSON).

Writes the final JSON list to experiments/kernel/data/cve_kernel.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# --- Paths ---------------------------------------------------------------
HERE = Path(__file__).resolve().parent                     # .../kernel/cve
VULNS = HERE / "vulns"                                     # cloned repo
DATA_OUT = HERE.parent / "data" / "cve_kernel.json"


# --- Helpers -------------------------------------------------------------

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SEMVER_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")


def read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        return ""


def extract_subsystem(title: str, program_files: list[str]) -> str | None:
    """Prefer the shortest affected path (usually the subsystem header file).

    Falls back to the "subsys:" prefix of the CVE title if no programFiles.
    """
    if program_files:
        # shortest path tends to be the "primary" file touched
        pf = sorted(set(program_files), key=lambda s: (s.count("/"), len(s)))[0]
        # keep up to three directory components for compactness
        parts = pf.split("/")
        if len(parts) > 1:
            return "/".join(parts[:-1])  # drop the file, keep the dir path
        return pf
    if title and ":" in title:
        return title.split(":", 1)[0].strip()
    return None


def pick_fixed_and_introduced(affected: list[dict]) -> tuple[str | None, str | None]:
    """Best-effort: scan semver rows to pick fixed_in / introduced_in.

    The JSON schema marks the eventual fix as status="unaffected" on a semver
    version; the earliest such row (sorted ascending) is the fixed_in.  The
    introduced_in is the LOWEST semver with status="affected" and no
    lessThan — an approximation, since many CVEs were introduced via a git
    range rather than a release number.
    """
    fixed = []
    introduced = []
    for a in affected:
        for v in a.get("versions", []) or []:
            ver = v.get("version", "")
            vt = v.get("versionType")
            status = v.get("status")
            if vt != "semver":
                continue
            if not SEMVER_RE.match(ver):
                continue
            if status == "unaffected" and v.get("lessThanOrEqual"):
                fixed.append(ver)
            elif status == "affected":
                introduced.append(ver)
    # dedupe + version-sort
    def semver_key(s: str) -> tuple[int, ...]:
        parts = s.split(".")
        return tuple(int(p) for p in parts)

    fixed = sorted(set(fixed), key=semver_key) if fixed else []
    introduced = sorted(set(introduced), key=semver_key) if introduced else []
    return (fixed[0] if fixed else None, introduced[0] if introduced else None)


def load_publish_dates(repo: Path) -> dict[str, str]:
    """Parse `git log --diff-filter=A` once to map each CVE json -> first add date."""
    print("[dates] running git log to discover first-added dates ...", file=sys.stderr)
    out = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "log",
            "--all",
            "--name-only",
            "--diff-filter=A",
            "--format=COMMIT %ai",
            "--",
            "cve/published/",
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    cur_date: str | None = None
    first: dict[str, str] = {}
    for line in out.splitlines():
        if line.startswith("COMMIT "):
            # 'COMMIT 2024-02-23 10:15:22 +0100'
            cur_date = line.split()[1]  # YYYY-MM-DD
        else:
            line = line.strip()
            if not line.startswith("cve/published/"):
                continue
            # accept any related CVE-*.{json,sha1,dyad,mbox,vulnerable} file
            name = Path(line).name
            if not name.startswith("CVE-"):
                continue
            # strip extension to get CVE id (filename w/o trailing dot-suffix)
            cve = name.split(".", 1)[0]
            if cur_date and (cve not in first or cur_date < first[cve]):
                first[cve] = cur_date
    print(f"[dates] mapped {len(first)} CVE -> first-add date", file=sys.stderr)
    return first


def url_for_commit(sha: str) -> str:
    return f"https://git.kernel.org/stable/c/{sha}"


def build_record(
    cve_id: str,
    json_path: Path,
    sha1_path: Path,
    publish_date: str | None,
) -> dict[str, Any] | None:
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    except Exception as e:  # malformed JSON — skip
        print(f"[warn] bad json {json_path.name}: {e}", file=sys.stderr)
        return None

    cna = (doc.get("containers") or {}).get("cna") or {}
    title = (cna.get("title") or "").strip()

    descs = cna.get("descriptions") or []
    description = ""
    for d in descs:
        if d.get("lang") == "en":
            description = (d.get("value") or "").strip()
            break
    if not description and descs:
        description = (descs[0].get("value") or "").strip()

    # All affected groups; collect programFiles across them.
    affected = cna.get("affected") or []
    program_files: list[str] = []
    for a in affected:
        pfs = a.get("programFiles") or []
        program_files.extend(pfs)

    subsystem = extract_subsystem(title, program_files)

    # Primary fix SHA: the sibling .sha1 file is the mainline fix. Fall back
    # to the first /stable/c/<sha> reference, which is also the mainline fix
    # by bippy's convention.
    sha_text = read_text(sha1_path)
    commit_sha: str | None = None
    if sha_text and SHA1_RE.match(sha_text.lower()):
        commit_sha = sha_text.lower()
    if commit_sha is None:
        for ref in cna.get("references") or []:
            u = ref.get("url", "")
            m = re.search(r"/stable/c/([0-9a-f]{40})", u)
            if m:
                commit_sha = m.group(1).lower()
                break

    fixed_in, introduced_in = pick_fixed_and_introduced(affected)

    # Use the title as a commit_message surrogate (bippy derives it from the
    # fix commit's subject line).
    commit_message = title or None

    url = url_for_commit(commit_sha) if commit_sha else f"https://cve.org/CVERecord/?id={cve_id}"

    return {
        "cve_id": cve_id,
        "date": publish_date,
        "subsystem": subsystem,
        "commit_sha": commit_sha,
        "commit_message": commit_message,
        "description": description,
        "fixed_in": fixed_in,
        "introduced_in": introduced_in,
        "url": url,
    }


# --- Sanity gates --------------------------------------------------------

def sanity_check(records: list[dict]) -> list[str]:
    problems: list[str] = []
    n = len(records)
    if n <= 100:
        problems.append(f"only {n} records (gate: >100)")
    with_sha = sum(1 for r in records if r.get("commit_sha"))
    if n and with_sha / n < 0.80:
        problems.append(f"only {with_sha}/{n} ({with_sha/n:.1%}) have commit_sha (gate: >=80%)")
    dates = sorted([r["date"] for r in records if r.get("date")])
    if not dates:
        problems.append("no records have dates")
    else:
        if dates[0] > "2024-12-31":
            problems.append(f"no records from 2024 (earliest={dates[0]})")
        if dates[-1] < "2025-01-01":
            problems.append(f"no records from 2025+ (latest={dates[-1]})")
    return problems


# --- Main ----------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(VULNS), help="path to the vulns.git clone")
    ap.add_argument("--out", default=str(DATA_OUT), help="output JSON path")
    ap.add_argument("--limit", type=int, default=0, help="cap records (debug)")
    args = ap.parse_args()

    repo = Path(args.repo)
    if not (repo / "cve" / "published").is_dir():
        print(f"error: {repo} is not a vulns.git checkout", file=sys.stderr)
        return 2

    pub = repo / "cve" / "published"
    years = sorted([p for p in pub.iterdir() if p.is_dir()])

    # Date map (one git call total)
    dates = load_publish_dates(repo)

    records: list[dict] = []
    skipped = 0
    per_year: dict[str, int] = defaultdict(int)

    for ydir in years:
        json_files = sorted(ydir.glob("CVE-*.json"))
        for jf in json_files:
            cve_id = jf.stem
            sha1 = jf.with_suffix(".sha1")
            rec = build_record(cve_id, jf, sha1, dates.get(cve_id))
            if rec is None:
                skipped += 1
                continue
            records.append(rec)
            per_year[ydir.name] += 1
            if args.limit and len(records) >= args.limit:
                break
        if args.limit and len(records) >= args.limit:
            break

    # Sort by (date, cve_id) for deterministic output
    records.sort(key=lambda r: (r.get("date") or "", r["cve_id"]))

    problems = sanity_check(records)
    if problems:
        print("SANITY GATES FAILED:", file=sys.stderr)
        for p in problems:
            print("  -", p, file=sys.stderr)
        # Still write the file — the README documents the gate state.
    else:
        print("sanity gates: OK", file=sys.stderr)

    # Summary
    n = len(records)
    with_sha = sum(1 for r in records if r.get("commit_sha"))
    with_sub = sum(1 for r in records if r.get("subsystem"))
    with_fix = sum(1 for r in records if r.get("fixed_in"))
    dates_seen = [r["date"] for r in records if r.get("date")]
    print(f"records: {n}", file=sys.stderr)
    print(f"  with commit_sha : {with_sha} ({with_sha/n:.1%})", file=sys.stderr)
    print(f"  with subsystem  : {with_sub} ({with_sub/n:.1%})", file=sys.stderr)
    print(f"  with fixed_in   : {with_fix} ({with_fix/n:.1%})", file=sys.stderr)
    print(f"  skipped (bad)   : {skipped}", file=sys.stderr)
    print(f"  by year         : {dict(per_year)}", file=sys.stderr)
    if dates_seen:
        print(f"  date range      : {min(dates_seen)} .. {max(dates_seen)}", file=sys.stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)", file=sys.stderr)
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
