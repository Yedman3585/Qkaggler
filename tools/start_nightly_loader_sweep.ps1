<#
Screen several exact-word ANGLE-loader hypotheses overnight.  The physical
factorisation and 7-bit word table never change: the script first proves the
signed-gauge conversion is metric-preserving, then compares only loaders.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_loader_sweep.ps1"

Use -Lane short for a quicker five-candidate smoke screen.  A 64-shot official
verification occurs only if a 1-shot candidate beats the milestone target.
#>
[CmdletBinding()]
param(
    [string]$InputFactorization = 'reference\milestone_32_86114\work\final\dfthcsos\submission.npz',
    [ValidateSet('short', 'full')][string]$Lane = 'full',
    [double]$TargetScore = 253286626.95667428,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$input = if ([IO.Path]::IsPathRooted($InputFactorization)) { $InputFactorization } else { Join-Path $packageRoot $InputFactorization }
$control = Join-Path $packageRoot 'reference\milestone_32_86114\work\final\dfthcsos'
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$gauge = Join-Path $packageRoot 'optimizer\gauge_words.py'
$sweep = Join-Path $packageRoot 'optimizer\experiments\sweep_exact_loaders.py'
$runRoot = Join-Path $packageRoot "runs\loader-sweep-$Lane-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($input, $control, $python, $gauge, $sweep, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$inputWsl = To-WslPath $input
$controlWsl = To-WslPath $control
$pythonWsl = To-WslPath $python
$gaugeWsl = To-WslPath $gauge
$sweepWsl = To-WslPath $sweep
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'loader-sweep.log'
$commandFile = Join-Path $runRoot 'command.sh'

$linuxCommand = @"
set +e
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
echo '=== exact signed-gauge proof ==='
'$pythonWsl' -u '$gaugeWsl' '$inputWsl' '$runWsl/gauged.npz' --brot 7 --report '$runWsl/gauge.json' || exit 1
echo '=== exact-word loader sweep: $Lane ==='
'$pythonWsl' -u '$sweepWsl' '$runWsl/gauged.npz' '$runWsl/candidates' --lane '$Lane' --control-dir '$controlWsl' --target-score '$TargetScore' --promote-shots 64 || exit 1
echo '=== loader sweep complete ==='
"@

"input=$input`nlane=$Lane`ntarget_score=$TargetScore`nword_policy=unchanged-except-exact-signed-gauge`npromoted_shots=64" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}

# Merge expected native/XLA diagnostics before the PowerShell pipe so that
# they are logged rather than treated as a terminating PowerShell error.
$wslCommand = "bash '$commandWsl' 2>&1"
& wsl.exe -d Ubuntu -- bash -c $wslCommand | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "Loader sweep stopped with exit code $wslExitCode. Check $log." }
