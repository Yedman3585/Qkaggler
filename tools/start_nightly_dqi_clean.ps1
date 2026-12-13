<#
Clean-slate DQI architecture budget sweep.

This run needs no 4b57.ops and no external KMB. It is a model-level gate for
new decoder ideas. It finishes when the exhaustive grid is complete.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_dqi_clean.ps1" -Hours 6
#>
[CmdletBinding()]
param(
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [ValidateRange(0,12)][double]$Hours = 6,
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$sweep = Join-Path $packageRoot 'tools\dqi_clean_sweep.py'
$runRoot = Join-Path $packageRoot "runs\dqi-clean-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($python, $sweep)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
$pythonWsl = To-WslPath $python
$sweepWsl = To-WslPath $sweep
$runWsl = To-WslPath $runRoot
$json = Join-Path $runRoot 'report.json'
$log = Join-Path $runRoot 'nightly.log'
$command = "'$pythonWsl' -u '$sweepWsl' --hours $Hours --json '$runWsl/report.json'"
[IO.File]::WriteAllText((Join-Path $runRoot 'command.sh'), $command + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
@("hours=$Hours", "mode=clean-slate-budget-sweep") -join [Environment]::NewLine | Set-Content (Join-Path $runRoot 'run.txt')

Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) { Write-Host 'Plan written; no computation started.'; exit 0 }
& wsl.exe -d Ubuntu -- bash -lc "$command" 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Clean DQI sweep stopped with exit code $LASTEXITCODE. Check $log." }
