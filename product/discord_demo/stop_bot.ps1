# Kill any SSH tunnel listening on localhost:11435 (the one
# start_bot.ps1 brings up to reach <linux-host>'s Ollama). Doesn't
# touch the bot process itself — that's a foreground process
# you Ctrl-C in its own terminal.
#
# Usage:
#     .\product\discord_demo\stop_bot.ps1

$ErrorActionPreference = "Stop"

$TunnelPort = 11435
$listeners = Get-NetTCPConnection -LocalPort $TunnelPort -State Listen `
    -ErrorAction SilentlyContinue
if (-not $listeners) {
    Write-Host "[stop_bot] No process listening on localhost:$TunnelPort."
    return
}
$pids = $listeners.OwningProcess | Sort-Object -Unique
foreach ($p in $pids) {
    $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
    if (-not $proc) { continue }
    Write-Host "[stop_bot] Killing $($proc.ProcessName) (pid $p) on port $TunnelPort"
    Stop-Process -Id $p -Force
}
Write-Host "[stop_bot] Tunnel down."
