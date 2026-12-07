<#!
Nightly local STE refinement from already-quantized brot=7 seeds.

Pass the best available local quantized/refit candidates.  The trainer keeps
the word table in the forward pass and saves words/w directly, so there is no
second quantize round before refine/refit.
#>
[CmdletBinding()]
param(
    [string]$Start45 = 'runs\validate-safe-20261129-002450\9x127x45\refit.npz',
    [string]$Start44 = 'runs\nightly-20261206-004149\cshrink\cshrink_original_C44_b7.npz',
    [ValidateRange(500, 100000)][int]$Steps = 6000,
    [ValidateRange(7, 12)][int]$Brot = 7,
    [double]$LearningRate = 1e-5,
    [double]$FinalLearningRate = 1e-7,
    [ValidateSet('C45', 'C44', 'both')][string]$Lane = 'C44',
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$optimizer = Join-Path $packageRoot 'optimizer'
$runRoot = Join-Path $packageRoot "runs\ste-local-$RunName"
$rawCandidates = @(
    @{ Id = 'C45'; File = $Start45 },
    @{ Id = 'C44'; File = $Start44 }
)
if ($Lane -ne 'both') {
    $rawCandidates = @($rawCandidates | Where-Object { $_.Id -eq $Lane })
}

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

$candidates = foreach ($item in $rawCandidates) {
    $file = if ([IO.Path]::IsPathRooted($item.File)) { $item.File } else { Join-Path $packageRoot $item.File }
    if (-not (Test-Path -LiteralPath $file)) { throw "Missing $($item.Id) start: $file" }
    @{ Id = $item.Id; File = $file }
}
foreach ($required in @($python, $optimizer, (Join-Path $packageRoot 'verifiers'))) {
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
echo "=== $id / local-word STE brot $Brot ==="
(
  set -e
  base='$runWsl/$id'
  mkdir -p "`$base"
  '$pythonWsl' -u '$optimizerWsl/experiments/ste_train.py' '$rawWsl' "`$base/ste.npz" --brot $Brot --steps $Steps --lr $LearningRate --lr-final $FinalLearningRate --report 500 --chunk 50
  '$pythonWsl' -u '$optimizerWsl/refine.py' "`$base/ste.npz" "`$base/refined.npz" --brot $Brot --rounds 1 --maxiter 1000
  '$pythonWsl' -u '$optimizerWsl/refit_weights.py' "`$base/refined.npz" "`$base/refit.npz" --target 19.8 --rounds 1 --maxiter 1200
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
echo '=== local-word STE sweep complete ==='
"@

$runLines = @("steps=$Steps", "brot=$Brot", "lr=$LearningRate", "lr_final=$FinalLearningRate", "lane=$Lane")
foreach ($candidate in $candidates) { $runLines += "$($candidate.Id)=$($candidate.File)" }
$runLines -join "`n" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) { Write-Host 'Plan written; no computation started.'; exit 0 }

$commandWsl = To-WslPath $commandFile
$wslCommand = "bash '$commandWsl' 2>&1"
& wsl.exe -d Ubuntu -- bash -c $wslCommand | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "Local-word STE sweep stopped with exit code $wslExitCode. Check $log." }
