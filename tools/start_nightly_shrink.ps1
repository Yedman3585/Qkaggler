<#
Run two GPU factorisation-shrink hypotheses from the public milestone seed.

Run from a Windows PowerShell terminal (including PyCharm's terminal):
  .\Qkaggler\tools\start_nightly_shrink.ps1

Every completed stage writes an NPZ checkpoint. This launcher never reads or
overwrites Qkaggler\submission\.
#>
[CmdletBinding()]
param(
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$seed = Join-Path $packageRoot 'reference\milestone_32_86114\work\final\dfthcsos\submission.npz'
$linuxPython = Join-Path $workspaceRoot '.venv-linux\bin\python'
$shrink = Join-Path $packageRoot 'optimizer\experiments\shrink.py'
$runRoot = Join-Path $packageRoot "runs\nightly-$RunName"

foreach ($required in @($seed, $linuxPython, $shrink, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required file or directory is missing: $required"
    }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') {
        throw "Expected a drive-qualified Windows path, got: $absolute"
    }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

$packageWsl = To-WslPath $packageRoot
$seedWsl = To-WslPath $seed
$pythonWsl = To-WslPath $linuxPython
$shrinkWsl = To-WslPath $shrink
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'nightly.log'
$commandFile = Join-Path $runRoot 'command.sh'

@"
milestone seed: $seed
GPU memory cap: 60%
precision: preserve B=127; test lower C
compact: reduce B and C together
"@ | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt') -Encoding utf8

# f32 keeps the 4 GiB GPU within its memory budget. --select impact ranks
# removals by their exact packed-pair error increase before the GPU refit.
$linuxCommand = @"
set -o pipefail
mkdir -p '$runWsl/precision' '$runWsl/compact'
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
echo '=== precision: 127x46 -> 127x45 -> 127x44 ==='
'$pythonWsl' -u '$shrinkWsl' '$seedWsl' '$runWsl/precision' '127x45,127x44' --merged --pre 2000 --fade 300 --fit 3000 --final 8000 --save '127x45,127x44' --device --f32 --select impact
echo '=== compact: 127x46 -> 126x45 -> 125x44 -> 123x43 ==='
'$pythonWsl' -u '$shrinkWsl' '$seedWsl' '$runWsl/compact' '126x45,125x44,123x43' --merged --pre 1500 --fade 300 --fit 2500 --final 8000 --save '126x45,125x44,123x43' --device --f32 --select impact
echo '=== complete ==='
"@

Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
if ($PlanOnly) {
    Write-Host "Plan written; no GPU work started."
    exit 0
}
& wsl.exe -d Ubuntu -- bash $commandWsl 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) {
    throw "Nightly run stopped with exit code $LASTEXITCODE. Check $log; completed checkpoints are retained."
}
