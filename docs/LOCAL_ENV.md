# Local environment and committed placeholders

Scripts, evidence and operational notes in this repository need the machine
they were written on: the Linux box that runs Neo4j, Postgres and Ollama, and
the Windows box the Discord bot runs from. Those values live in `local.env` at
the checkout root, which is gitignored, and a git filter keeps them out of
commits:

| `local.env` key | placeholder in commits | example |
|---|---|---|
| `FL_LINUX_HOME` | `<linux-home>` | `/home/you` |
| `FL_LINUX_HOST` | `<linux-host>` | `linux-box`, as in `bolt://linux-box:7687` |
| `FL_WIN_HOME`   | `<win-home>`   | `C:\Users\you`, matched in `\`, `\\` and `/` spellings |
| `FL_WIN_USER`   | `<win-user>`   | `you`, as in `ssh you@windows-box` |
| `FL_WIN_HOST`   | `<win-host>`   | unset here — see below |

Set up once per clone (the filter config is shared by its worktrees):

```
python3 tools/setup_local_env.py      # creates local.env from local.env.example
$EDITOR local.env                     # this machine's values
python3 tools/setup_local_env.py --check
```

On commit (`clean`), local values become placeholders; on checkout (`smudge`),
placeholders become this machine's values, so `product/discord_demo/*.ps1`,
the docker compose file and the eval scripts run unchanged.

## Why `FL_WIN_HOST` is empty

The substitution rules are plain word matches, and in this repository the
Windows host's name is not only a host name:

- it is the Discord bot's persona, in prose, in `ANSWER_PROMPT` and in log
  lines (`Logged in as ...`), where a placeholder would be nonsense;
- it appears in `sdr-benchmark/experiments/hallucination/data/qa_data.json` as
  part of a person's name in the benchmark corpus, which must stay verbatim.

Host-meaning mentions were therefore reworded by hand once, to "the Windows
host" or similar, rather than filtered. Keep that convention: write about the
Windows machine generically, and leave the bot's name alone.

## UTF-16

UTF-16 text is filtered too. PowerShell redirection writes logs as UTF-16 with
a byte-order mark, which is full of NUL bytes; treating that as binary would
pass through exactly the evidence that carries Windows home paths, so the
filter and the checker decode it, rewrite it and re-encode it in place.

## Backstop

Without `local.env` the filter passes content through, so
`python3 tools/check_local_identity.py` runs in CI and fails on any
`/home/<name>` or `C:\Users\<name>` path. It checks staged content, not the
working tree, so run it before committing; with `local.env` present it also
checks the exact user and host names it lists.

History before the filter landed still carries the real values. Flipping this
repository public exposes that history as well; rewriting it is a separate
decision.

Never commit a whole-machine snapshot (process lists, environment dumps,
registry caches), and never commit a secret: the loom webhook HMAC is read
from `~/.driftgraph/loom-webhook-secret` at run time and must stay there.
