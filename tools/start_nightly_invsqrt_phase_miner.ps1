<#
Search a time-indexed Z/CZ repayment for the phase-only b1408 invsqrt branch.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_invsqrt_phase_miner.ps1" -FullVerify

The miner writes a KMB only when a sampled GF(2) expression also matches held-
out inputs.  Full official verification is conditional on a fast verifier pass.
#>
[CmdletBinding()]
param(
    [string]$InputCircuit = 'data\external\imports\public-33.40294-fffb91fe\invsqrt.kmb',
    [ValidateRange(256, 4096)][int]$Inputs = 1536,
    [ValidateRange(2, 16)][int]$Repeats = 8,
    [ValidateRange(4, 64)][int]$MaxCuts = 32,
    [ValidateRange(8, 256)][int]$MaxTerms = 96,
    [switch]$FullVerify,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$input = if ([IO.Path]::IsPathRooted($InputCircuit)) { $InputCircuit } else { Join-Path $packageRoot $InputCircuit }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$miner = Join-Path $packageRoot 'optimizer\experiments\invsqrt_phase_miner.py'
$verifier = Join-Path $packageRoot 'verifiers\invsqrt\verify_submission_invsqrt.py'
$kickmix = Join-Path $packageRoot 'kickmix\kickmix.so'
$runRoot = Join-Path $packageRoot "runs\invsqrt-phase-miner-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($input, $python, $miner, $verifier, $kickmix)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
if (($Inputs * $Repeats) % 256 -ne 0) { throw 'Inputs * Repeats must be divisible by 256.' }
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$inputWsl = To-WslPath $input
$pythonWsl = To-WslPath $python
$minerWsl = To-WslPath $miner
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
echo '=== invsqrt b1408 time-indexed phase miner ==='
'$pythonWsl' -u '$minerWsl' '$inputWsl' '$runWsl' --inputs $Inputs --repeats $Repeats --max-cuts $MaxCuts --max-terms $MaxTerms
if [ -f '$runWsl/candidate.kmb' ]; then
  echo '=== candidate / fast official screen ==='
  '$pythonWsl' -u '$verifierWsl' '$runWsl/candidate.kmb' --max-x 16384 --shots-per-x 64 --batch-size 256 --max-workers 1 | tee '$runWsl/fast-verifier.json'
  if grep -q '"status"[[:space:]]*:[[:space:]]*"PASS"' '$runWsl/fast-verifier.json' && [ '$full' = '1' ]; then
    echo '=== candidate / full official default salt ==='
    '$pythonWsl' -u '$verifierWsl' '$runWsl/candidate.kmb' --batch-size 256 --max-workers 1 | tee '$runWsl/full-default.json'
    echo '=== candidate / full official salt phase-s1 ==='
    '$pythonWsl' -u '$verifierWsl' '$runWsl/candidate.kmb' --batch-size 256 --max-workers 1 --salt phase-s1 | tee '$runWsl/full-phase-s1.json'
    echo '=== candidate / full official salt phase-s2 ==='
    '$pythonWsl' -u '$verifierWsl' '$runWsl/candidate.kmb' --batch-size 256 --max-workers 1 --salt phase-s2 | tee '$runWsl/full-phase-s2.json'
  fi
else
  echo '=== no held-out candidate: official verifier intentionally skipped ==='
fi
echo '=== invsqrt phase miner complete ==='
"@

"input=$input`ninputs=$Inputs`nrepeats=$Repeats`nmax_cuts=$MaxCuts`nmax_terms=$MaxTerms`nfull_verify=$FullVerify" |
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
if ($wslExitCode -ne 0) { throw "Invsqrt phase miner stopped with exit code $wslExitCode. Check $log." }
