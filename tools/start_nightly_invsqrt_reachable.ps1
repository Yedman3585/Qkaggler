<#
Run an exact reachable-domain simplification screen on the imported public
36-qubit invsqrt circuit.  The scanner works over every permitted x and
multiple measurement branches; it writes a candidate only for transformations
that survive all of them.  The official verifier is then used as the phase and
scratch-cleanup gate.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_invsqrt_reachable.ps1" -FullVerify

It needs only the imported public invsqrt.kmb and the repository's kickmix.so;
it does not need the large competition factorisation dataset or DQI artifact.
#>
[CmdletBinding()]
param(
    [string]$InputCircuit = 'data\external\imports\public-33.40294-fffb91fe\invsqrt.kmb',
    [ValidateRange(1, 16)][int]$Seeds = 8,
    [ValidateRange(1, 3133452)][int]$MaxX = 3133452,
    [switch]$FullVerify,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$input = if ([IO.Path]::IsPathRooted($InputCircuit)) { $InputCircuit } else { Join-Path $packageRoot $InputCircuit }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$scanner = Join-Path $packageRoot 'optimizer\experiments\invsqrt_reachable_scan.py'
$verifier = Join-Path $packageRoot 'verifiers\invsqrt\verify_submission_invsqrt.py'
$kickmix = Join-Path $packageRoot 'kickmix\kickmix.so'
$runRoot = Join-Path $packageRoot "runs\invsqrt-reachable-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($input, $python, $scanner, $verifier, $kickmix)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$inputWsl = To-WslPath $input
$pythonWsl = To-WslPath $python
$scannerWsl = To-WslPath $scanner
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
echo '=== invsqrt reachable-domain scan ==='
'$pythonWsl' -u '$scannerWsl' '$inputWsl' '$runWsl' --max-x $MaxX --seeds $Seeds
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
  echo '=== no candidate: official verifier intentionally skipped ==='
fi
echo '=== invsqrt reachable night complete ==='
"@

"input=$input`nseeds=$Seeds`nmax_x=$MaxX`nfull_verify=$FullVerify" |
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
if ($wslExitCode -ne 0) { throw "Invsqrt reachable scan stopped with exit code $wslExitCode. Check $log." }
