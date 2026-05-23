# run_phase1b_overnight.ps1
#
# Runs the full Phase 1b reproducibility workload:
#   1. 5-seed Split-CIFAR-100  -> results/cifar100_5seed/
#   2. 3-seed Tiny-ImageNet    -> results/tinyimagenet_3seed/
#
# Designed for unattended overnight execution (Windows Task Scheduler).
# Per-seed results are persisted, so an interrupted run resumes from the
# last completed seed on the next launch.
#
# Output: results/<job>/run.log (UTF-8) and results/<job>/done.flag on success.

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    Write-Error "Venv python not found at $py"
    exit 2
}

$overallLog = Join-Path $root 'results\phase1b_overnight.log'
New-Item -ItemType Directory -Force -Path (Split-Path $overallLog) | Out-Null
$startMsg = "=== Phase 1b overnight launched at " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') + " ==="
$startMsg | Out-File -FilePath $overallLog -Encoding utf8

function Run-Job {
    param(
        [string]$Name,
        [string]$OutDir,
        [string[]]$JobArgs
    )
    $absOut = Join-Path $root $OutDir
    New-Item -ItemType Directory -Force -Path $absOut | Out-Null
    $log  = Join-Path $absOut 'run.log'
    $flag = Join-Path $absOut 'done.flag'

    if (Test-Path $flag) {
        $msg = "[$Name] done.flag exists, skipping"
        Write-Output $msg
        Add-Content -Path $overallLog -Value $msg -Encoding utf8
        return
    }

    $startStamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    $msg = "[$Name] starting at $startStamp"
    Write-Output $msg
    Add-Content -Path $overallLog -Value $msg -Encoding utf8

    # cmd.exe-based redirect avoids PowerShell's UTF-16 default on stdout
    $argStr = ($JobArgs -join ' ')
    $cmd = '"' + $py + '" -X utf8 run_multi_seed.py ' + $argStr + ' > "' + $log + '" 2>&1'
    & cmd.exe /c $cmd
    $exit = $LASTEXITCODE

    $endStamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    $msg = "[$Name] exit code = $exit at $endStamp"
    Write-Output $msg
    Add-Content -Path $overallLog -Value $msg -Encoding utf8

    if ($exit -eq 0) {
        Set-Content -Path $flag -Value $endStamp -Encoding utf8
    } else {
        Write-Warning "[$Name] failed with exit $exit - see $log"
    }
}

Run-Job -Name 'CIFAR-100 5-seed' -OutDir 'results\cifar100_5seed' -JobArgs @('--dataset', 'cifar100', '--n-seeds', '5', '--out-dir', 'results\cifar100_5seed')

Run-Job -Name 'Tiny-ImageNet 3-seed' -OutDir 'results\tinyimagenet_3seed' -JobArgs @('--dataset', 'tinyimagenet', '--n-seeds', '3', '--out-dir', 'results\tinyimagenet_3seed')

$endMsg = "=== Phase 1b overnight finished at " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') + " ==="
Add-Content -Path $overallLog -Value $endMsg -Encoding utf8
