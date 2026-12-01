<#
Hypothesis A: retune (and optionally drop) the rotation angles of an invsqrt
circuit, then verify the candidate with the official verifier.  CPU only.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_invsqrt_retune.ps1"

-NoDrop only retunes.  -Official runs the full verifier (all inputs, 64 shots
each, up to about 45 minutes); without it a 1-shot pass over all inputs is not
available (batch size), so a partial 262144-input screen runs instead.
#>
[CmdletBinding()]
param(
    [string]$Circuit = '..\milestone_extracted\invsqrt.kmb',
    [switch]$NoDrop,
    [switch]$Official,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$retune = Join-Path $packageRoot 'tools\retune_invsqrt.py'
$circuitPath = if ([IO.Path]::IsPathRooted($Circuit)) { $Circuit } else { Join-Path $packageRoot $Circuit }
$runRoot = Join-Path $packageRoot "runs\invsqrt-retune-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($python, $retune, $circuitPath, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$pythonWsl = To-WslPath $python
$retuneWsl = To-WslPath $retune
$circuitWsl = To-WslPath $circuitPath
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'retune.log'
$commandFile = Join-Path $runRoot 'command.sh'

$dropFlag = if ($NoDrop) { '' } else { '--drop' }
$verifyArgs = if ($Official) { '' } else { '--max-x 262144 --shots-per-x 1' }
$linuxCommand = @"
set -e
set -o pipefail
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
'$pythonWsl' -u '$retuneWsl' '$circuitWsl' '$runWsl/invsqrt.kmb' $dropFlag --json '$runWsl/retune.json'
echo '=== official verifier $verifyArgs ==='
'$pythonWsl' -u '$packageWsl/verifiers/invsqrt/verify_submission_invsqrt.py' '$runWsl/invsqrt.kmb' $verifyArgs | tee '$runWsl/official.json'
"@

"circuit=$circuitPath`ndrop=$(-not $NoDrop)`nofficial=$($Official.IsPresent)" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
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
if ($wslExitCode -ne 0) { throw "Retune stopped with exit code $wslExitCode. Check $log." }
