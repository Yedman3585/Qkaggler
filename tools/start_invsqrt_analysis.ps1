<#
Cost breakdown, qubit pressure and redundant-AND screen for an invsqrt circuit.
Read-only, CPU only.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_invsqrt_analysis.ps1"

-Official additionally runs the official verifier on all inputs (slow: it
simulates 200 million shots on every CPU core).
#>
[CmdletBinding()]
param(
    [string]$Circuit = '..\milestone_extracted\invsqrt.kmb',
    [int]$Samples = 16384,
    [switch]$Official,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$analyzer = Join-Path $packageRoot 'tools\analyze_invsqrt.py'
$circuitPath = if ([IO.Path]::IsPathRooted($Circuit)) { $Circuit } else { Join-Path $packageRoot $Circuit }
$runRoot = Join-Path $packageRoot "runs\invsqrt-analysis-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($python, $analyzer, $circuitPath, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$pythonWsl = To-WslPath $python
$analyzerWsl = To-WslPath $analyzer
$circuitWsl = To-WslPath $circuitPath
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'invsqrt.log'
$commandFile = Join-Path $runRoot 'command.sh'

$officialStep = if ($Official) {
    "echo '=== official verifier, all inputs ==='`n'$pythonWsl' -u '$packageWsl/verifiers/invsqrt/verify_submission_invsqrt.py' '$circuitWsl' | tee '$runWsl/official.json'"
} else { '' }

$linuxCommand = @"
set -e
set -o pipefail
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
sha256sum '$circuitWsl'
'$pythonWsl' -u '$analyzerWsl' '$circuitWsl' --samples $Samples --confirm --json '$runWsl/analysis.json'
$officialStep
"@

"circuit=$circuitPath`nsamples=$Samples`nofficial=$($Official.IsPresent)" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, ($linuxCommand -replace "`r`n", "`n"), [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}
$wslCommand = "bash '$commandWsl' 2>&1"
& wsl.exe -d Ubuntu -- bash -c $wslCommand | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "invsqrt analysis stopped with exit code $wslExitCode. Check $log." }
