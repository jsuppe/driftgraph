# patchwork/ — netdev patch-tracker metadata

Scraped metadata from [patchwork.kernel.org](https://patchwork.kernel.org) for
the **netdevbpf** project (id=399). Patchwork tracks the state machine of a
patch through review — New / Under Review / Changes Requested / Superseded /
Accepted / Rejected / RFC / Deferred / etc. — plus series grouping and
version numbers. That structure isn't visible from git history alone, and
it's the signal we want in our SDR graph memory kernel experiments (series →
versions → accepted revision forms a DAG).

## Files

| path                                        | description                                      |
| ------------------------------------------- | ------------------------------------------------ |
| `scrape_netdev.py`                          | the scraper (runnable with `--since` / `--until`)|
| `scrape.log`                                | last-run stderr log                              |
| `../data/patchwork_netdev.json`             | main output: list of normalized patch records    |
| `../data/patchwork_netdev.raw.jsonl`        | raw patchwork API records (one per line)         |

## Why "netdevbpf" instead of "netdev"?

The plain `netdev` project was retired and merged into `netdevbpf` on
patchwork.kernel.org. All patches posted to `netdev@vger.kernel.org` land
there, alongside BPF patches. Downstream consumers who want strictly netdev
patches can filter on the `delegate` field — `delegate in {"netdev", "kuba",
"davem", "netdrv", ...}` for netdev maintainers versus `"bpf"` for BPF.

## Schema (per record)

```json
{
  "id": 13508627,
  "msgid": "<20240101140724.26232-1-darinzon@amazon.com>",
  "subject": "[v1,net-next,00/11] ENA driver XDP changes",
  "submitter": "Arinzon, David",
  "submitter_email": "darinzon@amazon.com",
  "date": "2024-01-01T14:07:13",
  "state": "accepted",
  "delegate": "kuba",
  "series_id": 814123,
  "series_name": "ENA driver XDP changes",
  "series_version": 1,
  "project": "netdevbpf",
  "commit_ref": "4ebb1f95e0c3c3e0eec5bb21aa43097580c4b6e4",
  "archived": false,
  "list_archive_url": "https://lore.kernel.org/r/20240101140724.26232-1-darinzon@amazon.com",
  "web_url": "https://patchwork.kernel.org/project/netdevbpf/patch/...",
  "extra_series_ids": []
}
```

`state` values observed so far: `accepted`, `superseded`, `rejected`,
`changes-requested`, `not-applicable`, `awaiting-upstream`, `rfc`,
`deferred`, `under-review`, `new`, and `null`/`none` (server did not set it).

## Re-running

```bash
# default: 2023-01-01 .. 2025-01-01 (matches the commit corpus)
python scrape_netdev.py

# custom window
python scrape_netdev.py --since 2023-06-01 --until 2024-06-01 \
    --out ../data/patchwork_netdev_year.json \
    --raw-jsonl ../data/patchwork_netdev_year.raw.jsonl
```

The scraper paginates the API ordered by date ascending, sleeps 1.1s between
requests (Patchwork rate-limits anonymous clients to ~60 req/min), and
retries 5xx/429 with exponential backoff. Runtime for a 2-year window is
roughly 10-20 minutes.

## API notes (for future maintainers)

- Base URL: `https://patchwork.kernel.org/api/1.2/` — versioning the URL
  matters, plain `/api/projects/netdev/` returns 404.
- `since` param filters `date >= since`; the `until` param is **not** honored
  server-side. We paginate and stop client-side when `date >= until`.
- `per_page` caps at 100. Responses have a `Link:` header with `rel="next"`
  but we use explicit `page=N` incrementing because the `rel="last"` total is
  unreliable (it reports the global project count, ignoring filters).
- `state` comes back as a lowercase string like `"accepted"`, not the
  capitalized form the task spec used. We preserve whatever the API returns.
- A patch's `series` field is a **list**, empty for standalone patches and
  cover letters. Nearly always length 1; we keep the first series in
  `series_id`/`series_name`/`series_version` and stash any additional IDs in
  `extra_series_ids`.

## Sanity gates (verified after scrape)

See the tail of `scrape.log` and the summary JSON dumped to stdout for:

- total count (expect > 5,000 for netdev over 2 years; actual ≈ tens of thousands)
- state histogram (must include `accepted` and `superseded`)
- date range (must lie strictly in `[since, until)`)
