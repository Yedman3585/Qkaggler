<#!
Nightly DF-THC direct discrete/STE sweep.

The Python trainer optimizes tree angles through the actual brot-bit rounded
forward pass.  Each seed is then passed through the normal quantize/refine/
refit pipeline and a reference verifier screen; tensor/four QROM is attempted
only for a passing candidate.
#>
[CmdletBinding()]
param(
    [ValidateRange(500, 100000)][int]$Steps = 12000,
    [ValidateRange(7, 12)][int]$Brot = 7,
    [ValidateRange(500, 10000)][int]$QuantFitSteps = 1500,
    [ValidateRange(250, 5000)][int]$QuantStageSteps = 500,
    [ValidateRange(500, 10000)][int]$QuantFinalSteps = 1500,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$optimizer = Join-Path $packageRoot 'optimizer'
$runRoot = Join-Path $packageRoot "runs\ste-$RunName"
$candidates = @(
    @{ Id = 'C45'; File = Join-Path $packageRoot 'data\team_shared\continuous-factorizations\9x127x45.npz' },
    @{ Id = 'C44'; File = Join-Path $packageRoot 'data\team_shared\continuous-factorizations\9x127x44.npz' }
)

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($python, $optimizer, (Join-Path $packageRoot 'verifiers')) + ($candidates | ForEach-Object File)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$pythonWsl = To-WslPath $python
$optimizerWsl = To-WslPath $optimizer
$runWsl = To-WslPath $runRoot
$commandFile = Join-Path $runRoot 'command.sh'
$log = Join-Path $runRoot 'nightly.log'

$commandSteps = foreach ($candidate in $candidates) {
    $id = $candidate.Id
    $rawWsl = To-WslPath $candidate.File
    @"
echo "=== $id / direct STE brot $Brot ==="
(
  set -e
  base='$runWsl/$id'
  mkdir -p "`$base"
  '$pythonWsl' -u '$optimizerWsl/experiments/ste_train.py' '$rawWsl' "`$base/ste.npz" --brot $Brot --steps $Steps --report 500 --chunk 50
  echo "=== $id / quantize-refine-refit ==="
  '$pythonWsl' -u '$optimizerWsl/quantize.py' "`$base/ste.npz" "`$base/quantized.npz" --brot $Brot --fit-steps $QuantFitSteps --stage-steps $QuantStageSteps --final-steps $QuantFinalSteps --smart
  '$pythonWsl' -u '$optimizerWsl/refine.py' "`$base/quantized.npz" "`$base/refined.npz" --brot $Brot --rounds 1 --maxiter 1000
  '$pythonWsl' -u '$optimizerWsl/refit_weights.py' "`$base/refined.npz" "`$base/refit.npz" --target 19.8 --rounds 1 --maxiter 1200
  echo "=== $id / reference verifier screen ==="
  if '$pythonWsl' -u '$optimizerWsl/build.py' "`$base/refit.npz" "`$base/reference/submission" --brot $Brot --qrom reference --shots 1 --json "`$base/reference.json"; then
    for qrom in tensor four; do
      echo "=== $id / `$qrom QROM screen ==="
      mkdir -p "`$base/`$qrom"
      '$pythonWsl' -u '$optimizerWsl/build.py' "`$base/refit.npz" "`$base/`$qrom/submission" --brot $Brot --qrom `$qrom --shots 1 --json "`$base/`$qrom.json" || echo "=== $id / `$qrom rejected ==="
    done
  else
    echo "=== $id rejected by reference verifier; QROM skipped ==="
  fi
) || echo "=== $id failed; continuing ==="
"@
}

$linuxCommand = @"
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/optimizer:$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.35
$($commandSteps -join "`n")
echo '=== direct STE sweep complete ==='
"@

"steps=$Steps`nbrot=$Brot`nquant_fit=$QuantFitSteps`nquant_stage=$QuantStageSteps`nquant_final=$QuantFinalSteps`ncandidates=C45,C44" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) { Write-Host 'Plan written; no computation started.'; exit 0 }

$commandWsl = To-WslPath $commandFile
$wslCommand = "bash '$commandWsl' 2>&1"
& wsl.exe -d Ubuntu -- bash -c $wslCommand | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "Direct STE sweep stopped with exit code $wslExitCode. Check $log." }
