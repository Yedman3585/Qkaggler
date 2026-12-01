<#
Profile the public milestone ANGLE loader against the saved b7 tensor screen.
This is read-only and normally completes quickly.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_loader_profile.ps1"
#>
[CmdletBinding()]
param(
    [string]$Incumbent = 'reference\milestone_32_86114\work\final\dfthcsos',
    [string]$Candidate = 'runs\qrom-20261201-165005\tensor\screen-submission',
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$profiler = Join-Path $packageRoot 'tools\profile_angle_family.py'
$incumbentPath = if ([IO.Path]::IsPathRooted($Incumbent)) { $Incumbent } else { Join-Path $packageRoot $Incumbent }
$candidatePath = if ([IO.Path]::IsPathRooted($Candidate)) { $Candidate } else { Join-Path $packageRoot $Candidate }
$runRoot = Join-Path $packageRoot "runs\loader-profile-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($python, $profiler, $incumbentPath, $candidatePath, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$pythonWsl = To-WslPath $python
$profilerWsl = To-WslPath $profiler
$incumbentWsl = To-WslPath $incumbentPath
$candidateWsl = To-WslPath $candidatePath
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'profile.log'
$commandFile = Join-Path $runRoot 'command.sh'
$json = Join-Path $runRoot 'profile.json'

$linuxCommand = @"
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
'$pythonWsl' -u '$profilerWsl' '$incumbentWsl' '$candidateWsl' --json '$runWsl/profile.json'
"@

"incumbent=$incumbentPath`ncandidate=$candidatePath" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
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
if ($wslExitCode -ne 0) { throw "Loader profile stopped with exit code $wslExitCode. Check $log." }
