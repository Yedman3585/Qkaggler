<#
Resume official screens for KMBs emitted by a completed invsqrt branch census.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\screen_invsqrt_branch_candidates.ps1" -RunName nightly-20261205-branch-census -FullVerify

Fast verifier rejections are expected during this screening stage. They are
retained per candidate and never stop the remaining candidate screens.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$RunName,
    [switch]$PlanOnly,
    [switch]$Rescreen,
    [switch]$FullVerify
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$runRoot = if ([IO.Path]::IsPathRooted($RunName)) { $RunName } else { Join-Path $packageRoot "runs\invsqrt-branch-census-$RunName" }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$verifier = Join-Path $packageRoot 'verifiers\invsqrt\verify_submission_invsqrt.py'
$kickmix = Join-Path $packageRoot 'kickmix\kickmix.so'

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($runRoot, $python, $verifier, $kickmix)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
if (-not (Get-ChildItem -LiteralPath $runRoot -Filter 'candidate-*.kmb' -File | Select-Object -First 1)) {
    throw "No census candidates in: $runRoot"
}

$packageWsl = To-WslPath $packageRoot
$pythonWsl = To-WslPath $python
$verifierWsl = To-WslPath $verifier
$runWsl = To-WslPath $runRoot
$commandFile = Join-Path $runRoot 'resume-screen.sh'
$log = Join-Path $runRoot 'resume-screen.log'
$full = if ($FullVerify) { '1' } else { '0' }
$rescreenEnabled = if ($Rescreen) { '1' } else { '0' }

$linuxCommand = @"
set -uo pipefail
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
screen_root='$runWsl'
shopt -s nullglob
candidates=("`${screen_root}"/candidate-*.kmb)
echo "=== resuming official screens for `${#candidates[@]} census candidates ==="
for candidate in "`${candidates[@]}"; do
  stem=`$(basename "`$candidate" .kmb)
  fast="`${screen_root}/`${stem}-fast.json"
  if [ -f "`$fast" ] && [ '$rescreenEnabled' != '1' ]; then
    echo "=== `$stem already has a fast-screen record; skipping ==="
    continue
  fi
  echo "=== `$stem / fast official screen ==="
  set +e
  '$pythonWsl' -u '$verifierWsl' "`$candidate" --max-x 16384 --shots-per-x 64 --batch-size 256 --max-workers 1 | tee "`$fast"
  fast_status=`${PIPESTATUS[0]}
  set -e
  if [ "`$fast_status" -ne 0 ]; then
    echo "=== `$stem rejected during fast screen; continuing ==="
    continue
  fi
  if [ '$full' = '1' ]; then
    full_result="`${screen_root}/`${stem}-full-default.json"
    echo "=== `$stem / full official default salt ==="
    set +e
    '$pythonWsl' -u '$verifierWsl' "`$candidate" --batch-size 256 --max-workers 1 | tee "`$full_result"
    full_status=`${PIPESTATUS[0]}
    set -e
    if [ "`$full_status" -ne 0 ]; then
      echo "=== `$stem rejected during full default screen; continuing ==="
    fi
  fi
done
echo '=== resumed candidate screens complete ==='
"@

[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}
& wsl.exe -d Ubuntu -- bash $commandWsl 2>&1 | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "Candidate screen stopped with exit code $wslExitCode. Check $log." }
