# Linux Kernel CVE corpus

CVE -> commit mapping for the kernel CVE program (started Feb 2024,
led by Greg Kroah-Hartman). The primary signal we want is the edge
`cve_id -> commit_sha` for cross-reference against kernel commit data.

## Source

Canonical git repo:
  https://git.kernel.org/pub/scm/linux/security/vulns.git/

Published CVE records live under `cve/published/<year>/CVE-<year>-<num>.*`
with five sibling files per CVE:

| file | purpose |
|---|---|
| `CVE-*.json`       | full CVE JSON 5.1 record                          |
| `CVE-*.sha1`       | mainline fix commit SHA (one 40-char hex line)    |
| `CVE-*.dyad`       | vulnerable:fixed (version:sha) pairs              |
| `CVE-*.mbox`       | announcement email sent to linux-cve-announce     |
| `CVE-*.vulnerable` | introduced-in metadata (newer records)            |
| `CVE-*`            | empty placeholder                                 |

## Approach

1. Sparse-clone the vulns repo (only `cve/published/` is checked out) to
   `./vulns/`.  This is ~229 MB of trees + ~95 MB of pack — well below the
   1 GB budget.
2. Walk every `cve/published/*/*.json`.
3. For each record, extract:
   - `cve_id`        from `cveMetadata.cveID`
   - `commit_sha`    from the sibling `.sha1` file (falls back to the first
                     `/stable/c/<sha>` reference in the JSON)
   - `commit_message` from `containers.cna.title` (bippy copies the fix
                     commit subject line into the title)
   - `description`   from `containers.cna.descriptions[].value` (English)
   - `subsystem`     derived from the shortest `programFiles` entry
                     (parent directory; the subsystem header), falling
                     back to the `foo:` prefix of the title
   - `fixed_in`      earliest `unaffected` semver version row
   - `introduced_in` earliest `affected` semver version row
                     (often absent — kernel CVEs are typically introduced
                      by a git commit, not by a release number)
   - `url`           `https://git.kernel.org/stable/c/<commit_sha>`
4. `date` comes from `git log --diff-filter=A` over any file whose name
   starts with `CVE-<id>.*` in `cve/published/`. The earliest add date is
   taken as the publication date. (Shallow clones lose this — the scraper
   assumes a full-history clone, so run `git fetch --unshallow` if the repo
   was cloned shallowly.)

## Re-run

```bash
# 1. Sparse-clone and fetch full history (one time)
cd experiments/kernel/cve
git clone --sparse https://git.kernel.org/pub/scm/linux/security/vulns.git vulns
cd vulns
git sparse-checkout set cve/published
# if the clone was shallow:
git fetch --unshallow
cd ..

# 2. Run the scraper
python scrape_cve.py --out ../data/cve_kernel.json
```

The scraper is idempotent; it rewrites the output JSON from scratch.

## Sanity counts (most recent run)

- records: **10,827**
- with `commit_sha` set: **10,827 (100.0%)**  — gate >= 80%: PASS
- with subsystem: 10,827 (100.0%)
- with fixed_in: 10,638 (98.3%)
- with introduced_in: 175 (1.6%)  — sparse by design, see above
- date range: **2024-02-12 .. 2026-04-22**  — gate covers mid-2024..present: PASS

Records by CVE year:

| year | n |
|------|-----|
| 2019 |    2 |
| 2020 |   17 |
| 2021 |  732 |
| 2022 | 2122 |
| 2023 | 1615 |
| 2024 | 3063 |
| 2025 | 2636 |
| 2026 |  640 |

Note: the CVE year in the ID does **not** match publish date. The kernel
CVE team back-filled IDs for pre-2024 vulnerabilities after the program
launched in February 2024, so e.g. `CVE-2021-47001` may have a `date` in
2024/2025. `date` in the output reflects actual publication.

## Output

Written to `experiments/kernel/data/cve_kernel.json` as a JSON array of
records matching the shape documented at the top of `scrape_cve.py`.
File size: ~18 MB.
