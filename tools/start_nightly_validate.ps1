<#
Promote two saved shrink candidates through 7-bit quantisation, refinement,
weight refit and a one-shot official verifier screen.

Run from the repository root:
  .\Qkaggler\tools\start_nightly_validate.ps1
#>
[CmdletBinding()]
param(
    [string]$SourceRun = 'nightly-20261127-013727',
    [ValidateSet('safe', 'aggressive')][string]$Lane = 'safe',
    [ValidateSet('all', 'precision', 'compact')][string]$Family = 'all',
    [ValidateRange(7, 12)][int]$Brot = 8,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$sourceRoot = Join-Path $packageRoot "runs\$SourceRun"
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$optimizer = Join-Path $packageRoot 'optimizer'
$runRoot = Join-Path $packageRoot "runs\validate-$Lane-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

$relativeCandidates = if ($Lane -eq 'safe') {
    @('precision/9x127x45.npz', 'compact/9x126x45.npz')
} else {
    @('precision/9x127x44.npz', 'compact/9x125x44.npz', 'compact/9x123x43.npz')
}
if ($Family -ne 'all') {
    $relativeCandidates = @($relativeCandidates | Where-Object { $_ -like "$Family/*" })
}
if ($relativeCandidates.Count -eq 0) { throw "No $Family candidates in lane $Lane." }
foreach ($required in @($sourceRoot, $python, $optimizer, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
foreach ($relative in $relativeCandidates) {
    if (-not (Test-Path -LiteralPath (Join-Path $sourceRoot $relative))) { throw "Missing candidate: $relative" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$sourceWsl = To-WslPath $sourceRoot
$pythonWsl = To-WslPath $python
$optimizerWsl = To-WslPath $optimizer
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'validate.log'
$commandFile = Join-Path $runRoot 'command.sh'

$steps = foreach ($relative in $relativeCandidates) {
    $id = [IO.Path]::GetFileNameWithoutExtension($relative)
    $raw = "$sourceWsl/$($relative.Replace('\\', '/'))"
    @"
(
  echo "=== $id / brot $Brot ==="
  mkdir -p '$runWsl/$id' || exit `$?
  '$pythonWsl' -u '$optimizerWsl/quantize.py' '$raw' '$runWsl/$id/quantized.npz' --brot $Brot --fit-steps 6000 --stage-steps 1500 --final-steps 5000 --smart || exit `$?
  '$pythonWsl' -u '$optimizerWsl/refine.py' '$runWsl/$id/quantized.npz' '$runWsl/$id/refined.npz' --brot $Brot --rounds 2 --maxiter 1500 || exit `$?
  '$pythonWsl' -u '$optimizerWsl/refit_weights.py' '$runWsl/$id/refined.npz' '$runWsl/$id/refit.npz' --target 19.8 --rounds 2 --maxiter 2000 || exit `$?
  '$pythonWsl' -u '$optimizerWsl/build.py' '$runWsl/$id/refit.npz' '$runWsl/$id/submission' --brot $Brot --qrom reference --shots 1 --json '$runWsl/$id/screen.json' || exit `$?
)
rc=`$?
if [ `"`$rc`" -ne 0 ]; then
  echo "=== $id FAILED at brot $Brot (continuing) ==="
else
  echo "=== $id PASSED screen at brot $Brot ==="
fi
"@
}

$linuxCommand = @"
set +e
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
$($steps -join "`n")
echo '=== validation complete ==='
"@

"source=$SourceRun`nlane=$Lane`nfamily=$Family`nbrot=$Brot`ncandidates=$($relativeCandidates -join ',')" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}
# Redirect the child process's stderr inside WSL.  XLA emits routine diagnostics
# there; letting PowerShell consume them directly can terminate the pipeline.
$wslCommand = "bash '$commandWsl' 2>&1"
& wsl.exe -d Ubuntu -- bash -c $wslCommand | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "Validation stopped with exit code $wslExitCode. Check $log." }
