<#!
Promote the team-shared continuous 9x127x44/45 factorizations through
7-bit quantisation, refinement, weight refit, and tensor/four QROM screens.

Run from the outer repository root, for example:
  powershell -NoProfile -ExecutionPolicy Bypass -File .\Qkaggler\tools\start_shared_qrom.ps1
#>
[CmdletBinding()]
param(
    [ValidateRange(7, 12)][int]$Brot = 7,
    [int]$FitSteps = 6000,
    [int]$StageSteps = 1500,
    [int]$FinalSteps = 5000,
    [int]$RefineRounds = 2,
    [int]$RefineMaxiter = 1500,
    [int]$RefitRounds = 2,
    [int]$RefitMaxiter = 2000,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$optimizer = Join-Path $packageRoot 'optimizer'
$runRoot = Join-Path $packageRoot "runs\shared-qrom-$RunName"
$candidates = @(
    @{ Id = '9x127x44'; File = Join-Path $packageRoot 'data\team_shared\continuous-factorizations\9x127x44.npz' },
    @{ Id = '9x127x45'; File = Join-Path $packageRoot 'data\team_shared\continuous-factorizations\9x127x45.npz' }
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
$log = Join-Path $runRoot 'shared-qrom.log'
$commandFile = Join-Path $runRoot 'command.sh'

$steps = foreach ($candidate in $candidates) {
    $id = $candidate.Id
    $rawWsl = To-WslPath $candidate.File
    @"
echo "=== $id / quantise-refine-refit ==="
mkdir -p '$runWsl/$id'
'$pythonWsl' -u '$optimizerWsl/quantize.py' '$rawWsl' '$runWsl/$id/quantized.npz' --brot $Brot --fit-steps $FitSteps --stage-steps $StageSteps --final-steps $FinalSteps --smart
'$pythonWsl' -u '$optimizerWsl/refine.py' '$runWsl/$id/quantized.npz' '$runWsl/$id/refined.npz' --brot $Brot --rounds $RefineRounds --maxiter $RefineMaxiter
'$pythonWsl' -u '$optimizerWsl/refit_weights.py' '$runWsl/$id/refined.npz' '$runWsl/$id/refit.npz' --target 19.8 --rounds $RefitRounds --maxiter $RefitMaxiter
for qrom in tensor four; do
  base='$runWsl/$id'
  echo "=== $id / qrom: `$qrom / 1-shot official screen ==="
  mkdir -p "`$base/`$qrom"
  '$pythonWsl' -u '$optimizerWsl/build.py' "`$base/refit.npz" "`$base/`$qrom/submission" --brot $Brot --qrom `$qrom --shots 1 --json "`$base/`$qrom/screen.json" || echo "=== $id / `$qrom rejected; continuing ==="
done
"@
}

$linuxCommand = @"
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
$($steps -join "`n")
echo '=== shared QROM comparison complete ==='
"@

"brot=$Brot`nfit_steps=$FitSteps`nstage_steps=$StageSteps`nfinal_steps=$FinalSteps`nrefine_rounds=$RefineRounds`nrefit_rounds=$RefitRounds" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) { Write-Host 'Plan written; no computation started.'; exit 0 }

$commandWsl = To-WslPath $commandFile
$wslCommand = "bash '$commandWsl' 2>&1"
& wsl.exe -d Ubuntu -- bash -c $wslCommand | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "Shared QROM run stopped with exit code $wslExitCode. Check $log." }
