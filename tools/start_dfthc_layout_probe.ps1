<#
Compile a physics-preserving DFTHC row-layout alternative for the public 33.40
chemistry table.  It first proves the signed gauge leaves metrics unchanged,
then compares the original versus dealt within-rank row order with an exact
ANF/rank preflight.  Add -FullCompile only for layouts worth the substantially
more expensive tensor/GF(2) synthesis.  No official verifier is run unless
-Screen is passed.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_dfthc_layout_probe.ps1"

Use -Detached when leaving it overnight.  Its PID and separate stdout/stderr
logs are written into the run directory; it does not touch the imported
baseline or submission/.
#>
[CmdletBinding()]
param(
    [string]$InputFactorization = 'data\external\imports\public-33.40294-fffb91fe\dfthcsos\submission.npz',
    [string]$Layouts = 'original,deal',
    [ValidateRange(1, 32)][int]$Trials = 4,
    [switch]$FullCompile,
    [switch]$Screen,
    [switch]$Detached,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$input = if ([IO.Path]::IsPathRooted($InputFactorization)) { $InputFactorization } else { Join-Path $packageRoot $InputFactorization }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$gauge = Join-Path $packageRoot 'optimizer\gauge_words.py'
$compiler = Join-Path $packageRoot 'optimizer\experiments\layout_compile.py'
$runRoot = Join-Path $packageRoot "runs\dfthc-layout-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($input, $python, $gauge, $compiler, (Join-Path $packageRoot 'kickmix'), (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$inputWsl = To-WslPath $input
$pythonWsl = To-WslPath $python
$gaugeWsl = To-WslPath $gauge
$compilerWsl = To-WslPath $compiler
$runWsl = To-WslPath $runRoot
$commandFile = Join-Path $runRoot 'command.sh'
$stdout = Join-Path $runRoot 'layout.log'
$stderr = Join-Path $runRoot 'layout.stderr.log'
$screenArg = if ($Screen) { ' --screen' } else { '' }
$compileArg = if ($FullCompile) { '' } else { ' --preflight-only' }
if ($Screen -and -not $FullCompile) { throw '-Screen requires -FullCompile.' }

$linuxCommand = @"
set -euo pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/optimizer:$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
echo '=== exact signed-gauge proof ==='
'$pythonWsl' -u '$gaugeWsl' '$inputWsl' '$runWsl/public-signed.npz' --brot 7 --report '$runWsl/gauge.json'
echo '=== physics-preserving row-layout compile ==='
'$pythonWsl' -u '$compilerWsl' '$runWsl/public-signed.npz' '$runWsl/tensor' --layouts '$Layouts' --brot 7 --lowbits 4 --trials $Trials --jobs 1$compileArg$screenArg
echo '=== DFTHC layout probe complete ==='
"@

"input=$input`nlayouts=$Layouts`ntrials=$Trials`nfull_compile=$FullCompile`nscreen=$Screen`npolicy=within-rank joint permutation of U,W,angle_words" |
    Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
Write-Host "Run directory: $runRoot"
Write-Host "Log: $stdout"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}

if ($Detached) {
    # Detached mode is useful for a terminal/overnight run.  Start-Process is
    # deliberately hidden so it does not create a second interactive window.
    $arguments = "-d Ubuntu -- bash $commandWsl"
    $process = Start-Process -FilePath 'wsl.exe' -ArgumentList $arguments -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
    "pid=$($process.Id)" | Set-Content -LiteralPath (Join-Path $runRoot 'pid.txt')
    Write-Host "Started detached WSL process $($process.Id)."
    Write-Host "Watch: Get-Content '$stdout' -Wait"
    exit 0
}

& wsl.exe -d Ubuntu -- bash $commandWsl 2>&1 | Tee-Object -FilePath $stdout
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "DFTHC layout probe stopped with exit code $wslExitCode. Check $stdout and $stderr." }
