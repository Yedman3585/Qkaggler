<#
Exact toy-field DQI gate.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_dqi_toy_gate.ps1"
#>
[CmdletBinding()]
param(
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [string]$Degrees = '4,5',
    [string]$Shorten = '0,2,4',
    [switch]$Full,
    [switch]$NoVerify,
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$runner = Join-Path $packageRoot 'tools\dqi_toy_gate.py'
$runRoot = Join-Path $packageRoot "runs\dqi-toy-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($python, $runner, (Join-Path $packageRoot 'verifiers\dqi\verify_submission_dqi.py'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
$pythonWsl = To-WslPath $python
$runnerWsl = To-WslPath $runner
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'toy.log'
$fullArg = if ($Full) { '--full' } else { '' }
$verifyArg = if ($NoVerify) { '--no-verify' } else { '' }
$command = "'$pythonWsl' -u '$runnerWsl' --out '$runWsl' --degrees '$Degrees' --shorten '$Shorten' $fullArg $verifyArg"
[IO.File]::WriteAllText((Join-Path $runRoot 'command.sh'), $command + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
@("degrees=$Degrees", "shorten=$Shorten", "full=$Full", "verify=$(-not $NoVerify)") -join [Environment]::NewLine | Set-Content (Join-Path $runRoot 'run.txt')

Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) { Write-Host 'Plan written; no computation started.'; exit 0 }
& wsl.exe -d Ubuntu -- bash -lc "$command" 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Toy DQI gate stopped with exit code $LASTEXITCODE. Check $log." }
