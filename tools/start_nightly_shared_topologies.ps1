<#
Search new DFTHC shared-product loader topologies against the public 33.40
chemistry table.  This is not a repeat of the closed Tensor/Four/RM grids:
it varies output-bit topology and cross-output product sharing on the public
3,304-CCX loader's exact word table.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_shared_topologies.ps1" -Lane safe

Use the other machine for the disjoint explore lane:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_shared_topologies.ps1" -Lane explore

For a six-hour-ish exhaustive run on a second machine, use max with two search
trials per topology.  It contains explore plus a disjoint seed-71 portfolio:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_shared_topologies.ps1" -Lane max -Trials 2 -Detached

A one-shot official screen is run only when a complete family is statically
below 3,304 CCX and stays within the 128-qubit cap.  The imported public
baseline and submission/ are never overwritten.
#>
[CmdletBinding()]
param(
    [ValidateSet('safe', 'explore', 'max')][string]$Lane = 'safe',
    [string]$InputFactorization = 'data\external\imports\public-33.40294-fffb91fe\dfthcsos\submission.npz',
    [ValidateRange(1, 8)][int]$Jobs = 2,
    [ValidateRange(1, 16)][int]$Trials = 1,
    [switch]$Detached,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$input = if ([IO.Path]::IsPathRooted($InputFactorization)) { $InputFactorization } else { Join-Path $packageRoot $InputFactorization }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$gauge = Join-Path $packageRoot 'optimizer\gauge_words.py'
$sweep = Join-Path $packageRoot 'optimizer\experiments\sweep_shared_topologies.py'
$runRoot = Join-Path $packageRoot "runs\shared-topology-$Lane-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($input, $python, $gauge, $sweep, (Join-Path $packageRoot 'kickmix'), (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$inputWsl = To-WslPath $input
$pythonWsl = To-WslPath $python
$gaugeWsl = To-WslPath $gauge
$sweepWsl = To-WslPath $sweep
$runWsl = To-WslPath $runRoot
$commandFile = Join-Path $runRoot 'command.sh'
$stdout = Join-Path $runRoot 'nightly.log'
$stderr = Join-Path $runRoot 'nightly.stderr.log'

$linuxCommand = @"
set -euo pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/optimizer:$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
echo '=== exact signed-gauge proof ==='
'$pythonWsl' -u '$gaugeWsl' '$inputWsl' '$runWsl/public-signed.npz' --brot 7 --report '$runWsl/gauge.json'
echo '=== shared topology lane: $Lane ==='
'$pythonWsl' -u '$sweepWsl' '$runWsl/public-signed.npz' '$runWsl/results' --preset '$Lane' --brot 7 --trials $Trials --jobs $Jobs --target-static 3304 --screen
echo '=== shared topology night complete ==='
"@

"lane=$Lane`ninput=$input`njobs=$Jobs`ntrials=$Trials`nstatic_promotion=3304`nofficial_screen=one-shot-if-static-winner" |
    Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
Write-Host "Run directory: $runRoot"
Write-Host "Log: $stdout"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}

if ($Detached) {
    $arguments = "-d Ubuntu -- bash $commandWsl"
    $process = Start-Process -FilePath 'wsl.exe' -ArgumentList $arguments -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
    "pid=$($process.Id)" | Set-Content -LiteralPath (Join-Path $runRoot 'pid.txt')
    Write-Host "Started detached WSL process $($process.Id)."
    Write-Host "Watch: Get-Content '$stdout' -Wait"
    exit 0
}

& wsl.exe -d Ubuntu -- bash $commandWsl 2>&1 | Tee-Object -FilePath $stdout
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "Shared-topology night stopped with exit code $wslExitCode. Check $stdout and $stderr." }
