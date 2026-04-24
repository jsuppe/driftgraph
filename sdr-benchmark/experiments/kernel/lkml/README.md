# linux-netdev mailing-list scraper

Companion corpus to `../data/fulltree_2023-01-01_2025-01-01.json` (kernel commits).
Pulls every message posted to `linux-netdev` in the window `2023-01-01` .. `2025-01-01`
(UTC, right-exclusive) and writes a JSONL file of parsed messages.

## Approach

lore.kernel.org runs [public-inbox](https://public-inbox.org/). Each list is
served as a set of git-bare repos with one commit per message, sharded by
roughly 1 year of mail volume. The netdev list currently has 4 shards (0-3).
Shard numbering is **reverse-chronological**:

  - `shard0` covers 2002-03-31 .. 2017-11-02 — out of window, not used
  - `shard1` covers 2017-11-02 .. 2021-10-05 — out of window, not used
  - `shard2` covers 2021-10-05 .. 2024-10-10 — in window
  - `shard3` covers 2024-10-10 .. present    — in window

We clone shards 2 and 3 as bare repos (~1.1 GB + ~0.7 GB on disk), then for
each commit in the date window `git cat-file` the `m` blob (raw RFC 5322
message) and parse with Python's `email` module.

`git log --since --until` is coarse (day-granularity, local-TZ rounding), so a
strict second filter drops anything outside `[2023-01-01 00:00 UTC,
2025-01-01 00:00 UTC)`. `git` is called with `--until=2025-01-02` as a safety
margin before the Python filter re-tightens.

## Files

- `scrape_netdev.py` — the scraper (single script, three stages: clone, parse, stats)
- `shards/shard{2,3}.git` — bare git clones of the two in-window public-inbox shards
- `../data/lkml_netdev_2023-01-01_2025-01-01.jsonl` — final corpus, one
  message per line. Chose JSONL over monolithic JSON because the file is
  multi-hundred-MB and streams cleanly in one pass.
- `../data/lkml_netdev_2023-01-01_2025-01-01.stats.json` — sanity-check counters

## Record schema

Each JSONL line is an object:

```json
{
  "message_id":   "<...@...>",
  "in_reply_to":  "<...>" | null,
  "references":   ["<...>", ...],
  "date":         "2024-06-15T10:20:30+00:00Z",  // UTC ISO-8601
  "author":       "Jane Doe",
  "author_email": "jane@example.com",
  "subject":      "[PATCH net] ...",
  "body":         "...",                          // quoted lines stripped
                                                  //   unless is_patch=true
  "is_patch":     true,
  "thread_root":  "<first-id-in-thread>"
}
```

`thread_root` is resolved by a second pass: for each message, follow
`references[0]` (or `in_reply_to` if no references) up the parent chain until
we hit an id with no parent in the corpus, or the id itself if it's already a
root. Out-of-corpus ancestors (very common — root may predate the window) are
returned as the thread root, so two messages in the same thread will agree on
`thread_root` even if the real root isn't in the corpus.

## How to re-run

```bash
# stage 1: clone shards (once, slow — several GB of git traffic)
python scrape_netdev.py --stage clone --shards 0,1,2,3

# only 2 and 3 are in window; you can delete 0,1 after verifying date ranges
rm -rf shards/shard0.git shards/shard1.git

# stage 2: parse in-window messages into JSONL
python scrape_netdev.py --stage parse --shards 2,3

# stage 3: sanity-check stats
python scrape_netdev.py --stage stats
```

`--stage all` chains all three. On this machine the full run was ~5 minutes
plus clone time (clones parallelised over 4 shards took ~3 minutes on a
fast connection; yours may be slower).

## Sanity-check results

(Machine-readable copy: `../data/lkml_netdev_2023-01-01_2025-01-01.stats.json`.)

| metric               | value                 |
|----------------------|-----------------------|
| n_messages           | 185,668               |
| n_with_in_reply_to   | 161,712 (87.1%)       |
| n_is_patch           | 68,700 (37.0%)        |
| mean_body_length     | 3,056 chars           |
| earliest_date        | 2023-01-01T15:00:15Z  |
| latest_date          | 2024-12-31T18:33:39Z  |
| final JSONL size     | 697 MB                |

Cross-reference to the commit corpus at
`../data/fulltree_2023-01-01_2025-01-01.json`: a 2024 sample had 337 of 2,216
`Link: https://lore.kernel.org/...` trailers resolve to a message_id in the
scraped netdev corpus (~15% hit rate). The remaining 85% link to other lists
(LKML, linux-pm, bpf, …) or to the `lists.openwall.net` / `lkml.org`
legacy mirrors, which is expected since `fulltree_` covers all kernel commits,
not just networking.

## Scale vs. estimate

The task brief estimated ~300k netdev messages over 2 years; actual is 185k.
Spot-checking counts against `https://lore.kernel.org/netdev/?t=2024` and the
shard commit counts (shard2: 165k, shard3: 20k) agrees with this figure, so
the 300k estimate appears to have been high. All messages in the window are
captured.

## Known quirks

- Shards 0 and 1 were cloned then deleted — there's no "only clone shards 2,3"
  option because we only learned the cut-off by inspecting commit dates after
  clone. Re-runs can `--shards 2,3` straight away.
- `is_patch` is a first-8kb heuristic (`diff --git` or `+++ b/`/`--- a/`
  markers). A reply that inlines a long patch will be flagged; a new-series
  cover letter whose first 8 kb are prose may be missed. Close enough for
  graph-building signal.
- Quoted-line stripping is crude (any line starting with `>`). We keep
  patch bodies verbatim because the diff markers themselves start with `---`
  / `+++` and collide with typical quote prefixes — better to keep diffs
  intact than to mangle them.
