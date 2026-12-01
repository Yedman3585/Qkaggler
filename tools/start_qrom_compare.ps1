<#
Compare the tensor and four QROM circuit builders on an already quantised,
refitted factorisation.  Both builders get a 1-shot screen.  A mode is promoted
to a 64-shot screen only when its 1-shot cost beats the supplied target.

The default input is the best current 9-bit survivor on this workstation.
For a teammate, copy the NPZ outside Git and pass its local path via
  -InputFactorization C:\path\to\refit.npz

Use -SignedGauge only for an already-valid table whose words need the exact
global-sign conversion required by tensor/four loaders.
#>
[CmdletBinding()]
param(
    [string]$InputFactorization = 'runs\validate-safe-20261129-164345\9x126x45\refit.npz',
    [ValidateSet('both', 'tensor', 'four')][string]$Mode = 'both',
    [ValidateRange(2, 16)][int]$Brot = 9,
    [switch]$SignedGauge,
    [double]$TargetScore = 253286626.95667428,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$input = if ([IO.Path]::IsPathRooted($InputFactorization)) { $InputFactorization } else { Join-Path $packageRoot $InputFactorization }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$build = Join-Path $packageRoot 'optimizer\build.py'
$gauge = Join-Path $packageRoot 'optimizer\gauge_words.py'
$runRoot = Join-Path $packageRoot "runs\qrom-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

$required = @($input, $python, $build, (Join-Path $packageRoot 'verifiers'))
if ($SignedGauge) { $required += $gauge }
foreach ($requiredPath in $required) {
    if (-not (Test-Path -LiteralPath $requiredPath)) { throw "Missing: $requiredPath" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$inputWsl = To-WslPath $input
$pythonWsl = To-WslPath $python
$buildWsl = To-WslPath $build
$gaugeWsl = To-WslPath $gauge
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'qrom.log'
$commandFile = Join-Path $runRoot 'command.sh'

$modes = if ($Mode -eq 'both') { @('tensor', 'four') } else { @($Mode) }
$effectiveInputWsl = if ($SignedGauge) { "$runWsl/gauged.npz" } else { $inputWsl }
$gaugeStep = if ($SignedGauge) {
@"
echo "=== signed-gauge transform / brot $Brot ==="
'$pythonWsl' -u '$gaugeWsl' '$inputWsl' '$effectiveInputWsl' --brot $Brot --report '$runWsl/gauge.json' || exit 1
"@
} else { '' }
$steps = foreach ($mode in $modes) {
    @"
echo "=== qrom: $mode / 1-shot screen ==="
mkdir -p '$runWsl/$mode'
'$pythonWsl' -u '$buildWsl' '$effectiveInputWsl' '$runWsl/$mode/screen-submission' --brot $Brot --qrom $mode --shots 1 --json '$runWsl/$mode/screen.json' || echo "=== qrom: $mode rejected during screen ==="
if [ -f '$runWsl/$mode/screen.json' ]; then
  '$pythonWsl' -c "import json, sys; result=json.load(open(sys.argv[1])); sys.exit(0 if result['score'] < float(sys.argv[2]) else 1)" '$runWsl/$mode/screen.json' '$TargetScore' && '$pythonWsl' -u '$buildWsl' '$effectiveInputWsl' '$runWsl/$mode/full-submission' --brot $Brot --qrom $mode --shots 64 --json '$runWsl/$mode/full.json' || true
else
  echo "=== qrom: $mode has no accepted screen result; no 64-shot run ==="
fi
"@
}

$linuxCommand = @"
set +e
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
$gaugeStep
$($steps -join "`n")
echo '=== QROM comparison complete ==='
"@

"input=$input`nmode=$Mode`nbrot=$Brot`nsigned_gauge=$SignedGauge`ntarget_score=$TargetScore`nmodes=$($modes -join ',')`nscreen_shots=1`npromoted_shots=64" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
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
if ($wslExitCode -ne 0) { throw "QROM comparison stopped with exit code $wslExitCode. Check $log." }
