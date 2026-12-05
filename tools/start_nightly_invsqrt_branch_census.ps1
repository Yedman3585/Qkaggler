<#
Screen independent measured invsqrt branches for direct removable work.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_invsqrt_branch_census.ps1" -FullVerify

Each branch is tested both as a whole and with only its conditional Toffoli-like
gates removed while preserving existing phase corrections.  Only variants that
preserve value, scratch, and sampled phase produce a KMB. Official verification
is then conditional on a fast screen.
#>
[CmdletBinding()]
param(
    [string]$InputCircuit = 'data\external\imports\public-33.40294-fffb91fe\invsqrt.kmb',
    [ValidateRange(256, 4096)][int]$Inputs = 2048,
    [ValidateRange(2, 16)][int]$Repeats = 8,
    [ValidateRange(1, 128)][int]$MaxBranches = 64,
    [ValidateRange(1, 64)][int]$MinToffolis = 1,
    [switch]$FullVerify,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$input = if ([IO.Path]::IsPathRooted($InputCircuit)) { $InputCircuit } else { Join-Path $packageRoot $InputCircuit }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$census = Join-Path $packageRoot 'optimizer\experiments\invsqrt_branch_census.py'
$verifier = Join-Path $packageRoot 'verifiers\invsqrt\verify_submission_invsqrt.py'
$kickmix = Join-Path $packageRoot 'kickmix\kickmix.so'
$runRoot = Join-Path $packageRoot "runs\invsqrt-branch-census-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($input, $python, $census, $verifier, $kickmix)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
if (($Inputs * $Repeats) % 256 -ne 0) { throw 'Inputs * Repeats must be divisible by 256.' }
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$inputWsl = To-WslPath $input
$pythonWsl = To-WslPath $python
$censusWsl = To-WslPath $census
$verifierWsl = To-WslPath $verifier
$runWsl = To-WslPath $runRoot
$commandFile = Join-Path $runRoot 'command.sh'
$log = Join-Path $runRoot 'nightly.log'
$full = if ($FullVerify) { '1' } else { '0' }

$linuxCommand = @"
set -euo pipefail
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
echo '=== invsqrt independent-branch census ==='
'$pythonWsl' -u '$censusWsl' '$inputWsl' '$runWsl' --inputs $Inputs --repeats $Repeats --max-branches $MaxBranches --min-toffolis $MinToffolis
shopt -s nullglob
census_root='$runWsl'
candidates=("`${census_root}"/candidate-*.kmb)
for candidate in "`${candidates[@]}"; do
  stem=`$(basename "`$candidate" .kmb)
  fast="`${census_root}/`${stem}-fast.json"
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
    full_result="`${census_root}/`${stem}-full-default.json"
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
echo '=== invsqrt branch census complete ==='
"@

"input=$input`ninputs=$Inputs`nrepeats=$Repeats`nmax_branches=$MaxBranches`nmin_toffolis=$MinToffolis`nfull_verify=$FullVerify" |
    Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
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
if ($wslExitCode -ne 0) { throw "Invsqrt branch census stopped with exit code $wslExitCode. Check $log." }
