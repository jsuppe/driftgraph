# Launch the Driftgraph Discord bot against the AGE substrate on
# <linux-host>. Brings up the SSH tunnel to <linux-host>'s Ollama if it's
# not already running, then runs the bot in the foreground so its
# logs print to this terminal. Ctrl-C stops the bot; the tunnel
# survives (close it with `stop_bot.ps1` or `Stop-Process` on the
# ssh.exe PID if you need to free port 11435).
#
# Usage:
#     .\product\discord_demo\start_bot.ps1
#
# One-time PowerShell setup (only if you've never run a local .ps1
# before — execution policy blocks unsigned scripts by default):
#     Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#
# Pre-flight:
#   * product/discord_demo/.env exists with at minimum
#     DISCORD_TOKEN, DRIFTGRAPH_DB_URL, OLLAMA_URL=http://localhost:11435
#     (copy from .env.example and fill in).
#   * sdr-benchmark/.venv exists with the v03 dependencies installed.
#   * SSH config to <linux-host> works passwordlessly (key-based auth).

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
$VenvPython = Join-Path $RepoRoot "sdr-benchmark\.venv\Scripts\python.exe"
$BotEntry = Join-Path $ScriptDir "driftgraph_bot.py"
$EnvFile = Join-Path $ScriptDir ".env"

if (-not (Test-Path $VenvPython)) {
    throw "venv python not found at $VenvPython. Activate or recreate the sdr-benchmark venv first."
}
if (-not (Test-Path $BotEntry)) {
    throw "bot entry not found at $BotEntry."
}
if (-not (Test-Path $EnvFile)) {
    throw "No .env at $EnvFile. Copy .env.example and fill in DISCORD_TOKEN + DRIFTGRAPH_DB_URL + LOOM_WEBHOOK_SECRET."
}

# Bring up the SSH tunnel to <linux-host>'s Ollama if port 11435 is free.
$TunnelPort = 11435
$existing = Get-NetTCPConnection -LocalPort $TunnelPort -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "[start_bot] SSH tunnel already listening on localhost:$TunnelPort"
} else {
    Write-Host "[start_bot] Starting SSH tunnel: localhost:$TunnelPort -> <linux-host>:11434"
    $sshArgs = @(
        "-fN",
        "-L", "${TunnelPort}:localhost:11434",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "<linux-host>"
    )
    & ssh @sshArgs
    if ($LASTEXITCODE -ne 0) {
        throw "ssh tunnel failed to start (exit $LASTEXITCODE). Test with 'ssh <linux-host> echo ok' first."
    }
    # Give the tunnel a beat to bind.
    Start-Sleep -Seconds 2
}

# Probe Ollama through the tunnel.
try {
    $resp = Invoke-WebRequest -Uri "http://localhost:$TunnelPort/api/tags" `
        -TimeoutSec 10 -UseBasicParsing
    if ($resp.StatusCode -ne 200) {
        throw "unexpected status $($resp.StatusCode)"
    }
    Write-Host "[start_bot] Ollama reachable through tunnel (HTTP $($resp.StatusCode))"
} catch {
    throw "Could not reach Ollama via tunnel localhost:${TunnelPort}: $_"
}

Write-Host "[start_bot] Launching driftgraph_bot.py (Ctrl-C to stop)..."
Write-Host ""
& $VenvPython $BotEntry
