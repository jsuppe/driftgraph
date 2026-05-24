# run_ablation_overnight.ps1
#
# Drive a 3-seed × 7-config ablation. Designed to run unattended via
# Windows Scheduled Task (so it survives this Claude session ending).

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    Write-Error "Venv python not found at $py"
    exit 2
}

$outDir = Join-Path $root 'results\ablation_3seed'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$log  = Join-Path $outDir 'run.log'
$flag = Join-Path $outDir 'done.flag'

if (Test-Path $flag) {
    Write-Output "[ablation] done.flag exists, skipping"
    exit 0
}

$start = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
Write-Output "[ablation] starting at $start"

$cmd = '"' + $py + '" -X utf8 run_ablation_multiseed.py --seeds 42 43 44 --tasks 10 --samples 500 --out-dir results\ablation_3seed > "' + $log + '" 2>&1'
& cmd.exe /c $cmd
$exit = $LASTEXITCODE
$end = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
Write-Output "[ablation] exit=$exit at $end"

if ($exit -eq 0) {
    Set-Content -Path $flag -Value $end -Encoding utf8
}
