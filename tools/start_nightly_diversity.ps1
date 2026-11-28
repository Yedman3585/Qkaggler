<#
Search factorisation trajectories not covered by the first shrink run.

Run from the repository root:
  .\Qkaggler\tools\start_nightly_diversity.ps1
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
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$shrink = Join-Path $packageRoot 'optimizer\experiments\shrink.py'
$runRoot = Join-Path $packageRoot "runs\diversity-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($seed, $python, $shrink, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
$packageWsl = To-WslPath $packageRoot
$seedWsl = To-WslPath $seed
$pythonWsl = To-WslPath $python
$shrinkWsl = To-WslPath $shrink
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'diversity.log'
$commandFile = Join-Path $runRoot 'command.sh'

$linuxCommand = @"
set -o pipefail
mkdir -p '$runWsl/copy_first' '$runWsl/basis_first'
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
echo '=== copy-first / low penalty ==='
'$pythonWsl' -u '$shrinkWsl' '$seedWsl' '$runWsl/copy_first' '127x45,127x44,127x43' --merged --pre 2000 --fade 300 --fit 3000 --final 8000 --save '127x45,127x44,127x43' --kappa 1e-5 --device --f32 --select impact
echo '=== basis-first / high penalty ==='
'$pythonWsl' -u '$shrinkWsl' '$seedWsl' '$runWsl/basis_first' '126x46,125x45,124x44' --merged --pre 2000 --fade 300 --fit 3000 --final 8000 --save '126x46,125x45,124x44' --kappa 8e-5 --device --f32 --select impact
echo '=== diversity complete ==='
"@

"milestone seed=$seed`ncopy-first kappa=1e-5`nbasis-first kappa=8e-5" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}
& wsl.exe -d Ubuntu -- bash $commandWsl 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Diversity run stopped with exit code $LASTEXITCODE. Check $log." }
