# Phase 6 — GitHub Actions auto-sync setup

This doc covers how to wire `jsuppe/sparkeye` to auto-sync into the
prototype's `sparkeye` Neo4j database whenever a markdown file is
pushed to `main`. After setup, the manual `/sync` slash command in
Discord becomes a fallback rather than the primary way to refresh
the graph.

## How it works

```
push to jsuppe/sparkeye main (markdown change)
       │
       ▼
GitHub queues a "Driftgraph auto-sync" workflow run
       │
       ▼
Self-hosted runner on Jon's machine claims the job
       │
       ▼
Runner invokes:
   sdr-benchmark/Scripts/python.exe \
     product/discord_demo/ingest_sparkeye_repo.py \
     --quiet --commit <sha> --summary-webhook <url>
       │
       ▼
Script idempotently re-runs ingest. New/changed sections (those
whose blob_sha changed since last ingest) get NEW episode_ids and
ingest. Unchanged sections skip in milliseconds.
       │
       ▼
Script POSTs a 🔄 summary to the configured Discord webhook URL.
Channel sees: "🔄 sparkeye auto-synced (12s) · commit abc1234
                · 2 new section(s) ingested · 217 already current"
```

The workflow runs on a **self-hosted runner**, NOT a public GitHub
runner. This is intentional — the runner needs access to local
Ollama, local Neo4j, and the prototype repo. None of that is
available on GitHub-hosted runners without bringing it up
ourselves, so the runner lives on the same Windows machine the bot
runs on.

## One-time setup

### Step 1 — Register a self-hosted runner against `jsuppe/sparkeye`

1. In a browser: <https://github.com/jsuppe/sparkeye/settings/actions/runners/new>
   - Pick: **Windows**, x64.
2. GitHub shows a copy-paste block with three commands:
   - `mkdir actions-runner` → creates a runner directory
   - `Invoke-WebRequest -Uri … -OutFile …zip` → downloads runner package
   - `tar -xf …zip` → extracts
   - `./config.cmd --url https://github.com/jsuppe/sparkeye --token <TOKEN>` → registers
3. Run those in PowerShell. Recommended directory:
   `<win-home>\actions-runner-sparkeye\`
4. When `config.cmd` prompts:
   - **Runner labels:** add `sparkeye` to the default `self-hosted,windows,x64` (the workflow uses these).
   - **Work folder:** accept default (`_work`).
5. Install the runner as a service so it auto-starts:
   ```powershell
   .\svc.cmd install
   .\svc.cmd start
   ```
6. Confirm it's online: <https://github.com/jsuppe/sparkeye/settings/actions/runners> should show your runner with a green dot.

### Step 2 — Create a Discord webhook for auto-sync notifications

1. In Discord, open `#sparkeye-demo` → ⚙️ → Integrations → Webhooks → New Webhook.
2. Name it `Driftgraph auto-sync`.
3. Copy the webhook URL.
4. **Don't paste it here** — keep it secret.

### Step 3 — Add the webhook URL to repo secrets

1. <https://github.com/jsuppe/sparkeye/settings/secrets/actions>
2. New repository secret:
   - **Name:** `DRIFTGRAPH_DISCORD_WEBHOOK`
   - **Value:** the URL from Step 2.
3. Save.

### Step 4 — Add the workflow file via PR

The workflow YAML lives at:
`product/discord_demo/artifacts/sparkeye-driftgraph-ingest.yml` in
this repo. To install it in `jsuppe/sparkeye`:

1. Copy that file's contents.
2. In `jsuppe/sparkeye`, create the path
   `.github/workflows/driftgraph-ingest.yml` with that content.
3. Open a PR. Title: `Add Driftgraph auto-sync workflow`.
4. Review + merge.

(The setup PR does not itself trigger the workflow — the workflow
filters on `paths: ["**.md"]`, and the PR adds a `.yml` file.)

### Step 5 — Verify

1. Make a trivial markdown change in `jsuppe/sparkeye` — e.g., add a blank line to `README.md`. Commit + push to main.
2. Within ~5 seconds, GitHub queues the workflow run. Check
   <https://github.com/jsuppe/sparkeye/actions>.
3. The runner picks it up. The job logs should show the ingest
   script's "done:" summary line.
4. Within ~30 seconds total, a 🔄 message appears in
   `#sparkeye-demo`.

## Troubleshooting

- **Workflow queues forever with "Waiting for a runner."** → runner
  isn't online. Check `Get-Service "actions.runner.*"`. Restart
  with `.\svc.cmd start` from the runner directory.
- **Workflow runs but the script fails on import.** → the runner is
  using a different Python than the prototype venv. The workflow
  hardcodes the venv path; if the venv moves, update
  `sparkeye-driftgraph-ingest.yml` and re-PR.
- **Workflow runs, ingest succeeds, but no Discord post.** → check
  `DRIFTGRAPH_DISCORD_WEBHOOK` secret is set. Re-test by running
  the script locally with `--summary-webhook <URL>`.
- **Repeated webhook posts of "0 new sections."** → the script
  silences zero-change posts by default, so this shouldn't happen.
  If it does, the trigger filter (`paths: ["**.md"]`) probably
  isn't matching what you expect — check the workflow run's "Set
  up job" output.

## Why not webhook-on-bot

The original Phase 6 plan considered (b) — public GitHub runner
posts to a webhook on Jon's machine. We didn't take that path:

- It requires the bot host to be publicly reachable, which means
  a tunnel (cloudflared, ngrok) or port-forward + dynamic DNS.
- Either choice adds another always-on service to babysit.
- Self-hosted runner does outbound HTTPS only — no inbound, no
  tunnels.

If the prototype ever leaves Jon's local machine and runs in a
data center with public IPs, the webhook-on-bot path becomes
viable and possibly preferable.

## How auto-sync interacts with `/decide`

The `/decide` flow already opens a PR, doesn't merge it. After a
human merges that PR, the workflow's `paths: ["**.md"]` filter
fires — the ADR is a markdown file. The auto-sync ingests it as a
new `sparkeye_repo_<file>` Episode. From there, the existing
claim-conflict path detects any contradictions with prior live
claims and writes SUPERSEDES edges. So a `/decide` with `supersede:N`
becomes a SUPERSEDES edge in Neo4j without any manual `/sync`.

## Calendar coupling

Note: this feature depends on Neo4j being running on the same host
as the runner. The Phase 0 calendar item (Neo4j Enterprise license
expires ~2026-06-01) applies here too — if Neo4j stops, auto-sync
fails. Watch the Phase 0 calendar item.
