<#!
Nightly quantisation-aware chemistry sweep.

For the shared continuous C=44/45 seeds, train U/W with the existing Adam
rounding-sensitivity penalty (mu), then run brot=7 quantise -> refine ->
weight-refit -> reference verifier.  Tensor/four QROM screens are attempted
only for candidates that pass the reference error gate.

Run from the outer repository root:
  powershell -NoProfile -ExecutionPolicy Bypass -File .\Qkaggler\tools\start_nightly_joint_quant.ps1
#>
[CmdletBinding()]
param(
    [ValidateRange(1000, 200000)][int]$Steps = 30000,
    [ValidateRange(1000, 20000)][int]$SaveEvery = 5000,
    [ValidateRange(500, 10000)][int]$QuantFitSteps = 3000,
    [ValidateRange(250, 5000)][int]$QuantStageSteps = 750,
    [ValidateRange(500, 10000)][int]$QuantFinalSteps = 2500,
    [ValidateRange(1, 5)][int]$RefineRounds = 2,
    [ValidateRange(100, 3000)][int]$RefineMaxiter = 1200,
    [ValidateRange(1, 5)][int]$RefitRounds = 2,
    [ValidateRange(100, 4000)][int]$RefitMaxiter = 1600,
    [ValidateRange(7, 12)][int]$Brot = 7,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$optimizer = Join-Path $packageRoot 'optimizer'
$runRoot = Join-Path $packageRoot "runs\joint-quant-$RunName"
$muValues = @(0.0, 0.03, 0.10, 0.20)
$candidates = @(
    @{ Id = 'C44'; File = Join-Path $packageRoot 'data\team_shared\continuous-factorizations\9x127x44.npz' },
    @{ Id = 'C45'; File = Join-Path $packageRoot 'data\team_shared\continuous-factorizations\9x127x45.npz' }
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
    foreach ($mu in $muValues) {
        $id = "$($candidate.Id)-mu$($mu.ToString('0.00',[Globalization.CultureInfo]::InvariantCulture).Replace('.', 'p'))"
        $rawWsl = To-WslPath $candidate.File
        @"
echo "=== $id / Adam rounding-aware training ==="
(
  set -e
  base='$runWsl/$id'
  mkdir -p "`$base"
  '$pythonWsl' -u '$optimizerWsl/experiments/adam_train.py' '$rawWsl' "`$base/adam" --steps $Steps --lr 1e-3 --lr-final 1e-5 --kappa 5e-5 --mu $mu --report 2000 --save $SaveEvery --chunk 200
  structure="`$base/adam/last.npz"
  if [ ! -f "`$structure" ]; then structure="`$base/adam/best.npz"; fi
  test -f "`$structure"
  echo "=== $id / brot $Brot quantize-refine-refit ==="
  '$pythonWsl' -u '$optimizerWsl/quantize.py' "`$structure" "`$base/quantized.npz" --brot $Brot --fit-steps $QuantFitSteps --stage-steps $QuantStageSteps --final-steps $QuantFinalSteps --smart
  '$pythonWsl' -u '$optimizerWsl/refine.py' "`$base/quantized.npz" "`$base/refined.npz" --brot $Brot --rounds $RefineRounds --maxiter $RefineMaxiter
  '$pythonWsl' -u '$optimizerWsl/refit_weights.py' "`$base/refined.npz" "`$base/refit.npz" --target 19.8 --rounds $RefitRounds --maxiter $RefitMaxiter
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
) || echo "=== $id failed; continuing with next hypothesis ==="
"@
    }
}

$linuxCommand = @"
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/optimizer:$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
$($commandSteps -join "`n")
echo '=== joint quantisation sweep complete ==='
"@

"steps=$Steps`nsave_every=$SaveEvery`nmu_values=$($muValues -join ',')`nbrot=$Brot`nquant_fit=$QuantFitSteps`nquant_stage=$QuantStageSteps`nquant_final=$QuantFinalSteps" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) { Write-Host 'Plan written; no computation started.'; exit 0 }

$commandWsl = To-WslPath $commandFile
$wslCommand = "bash '$commandWsl' 2>&1"
& wsl.exe -d Ubuntu -- bash -c $wslCommand | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "Joint quantisation sweep stopped with exit code $wslExitCode. Check $log." }
