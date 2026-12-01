<#
Hypothesis B, step 1: test distribution, price of failures, and the cost of
simulating the DQI circuit.  Read-only, CPU only.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_dqi_probe.ps1"
#>
[CmdletBinding()]
param(
    [string]$Circuit = '..\milestone_extracted\dqi.kmb',
    [int]$Batches = 2,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$probe = Join-Path $packageRoot 'tools\probe_dqi.py'
$circuitPath = if ([IO.Path]::IsPathRooted($Circuit)) { $Circuit } else { Join-Path $packageRoot $Circuit }
$runRoot = Join-Path $packageRoot "runs\dqi-probe-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($python, $probe, $circuitPath, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$pythonWsl = To-WslPath $python
$probeWsl = To-WslPath $probe
$circuitWsl = To-WslPath $circuitPath
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'probe.log'
$commandFile = Join-Path $runRoot 'command.sh'

$linuxCommand = @"
set -e
set -o pipefail
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
'$pythonWsl' -u '$probeWsl' '$circuitWsl' --batches $Batches --json '$runWsl/probe.json'
"@

"circuit=$circuitPath`nbatches=$Batches" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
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
if ($wslExitCode -ne 0) { throw "DQI probe stopped with exit code $wslExitCode. Check $log." }
