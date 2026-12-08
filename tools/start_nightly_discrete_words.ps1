<#!
Discrete 7-bit word search from a validated C44 seed.
#>
[CmdletBinding()]
param(
    [string]$Source = 'runs\nightly-20261206-004149\cshrink\cshrink_original_C44_b7.npz',
    [ValidateRange(1, 8)][int]$Sweeps = 2,
    [ValidateSet('small', 'wide', 'large')][string]$MoveSet = 'wide',
    [ValidateRange(0, 3)][int]$RefineRounds = 1,
    [ValidateRange(0, 1200)][int]$RefineMaxIter = 1000,
    [ValidateRange(0, 1200)][int]$RefitMaxIter = 1200,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$sourcePath = if ([IO.Path]::IsPathRooted($Source)) { $Source } else { Join-Path $packageRoot $Source }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$optimizer = Join-Path $packageRoot 'optimizer'
$runRoot = Join-Path $packageRoot "runs\discrete-words-$RunName"
foreach ($required in @($sourcePath, $python, $optimizer, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

$packageWsl = To-WslPath $packageRoot
$sourceWsl = To-WslPath $sourcePath
$pythonWsl = To-WslPath $python
$optimizerWsl = To-WslPath $optimizer
$runWsl = To-WslPath $runRoot
$moves = if ($MoveSet -eq 'wide') { '-2 -1 1 2' } elseif ($MoveSet -eq 'large') { '-4 -3 3 4' } else { '-1 1' }
$linuxCommand = @"
set -o pipefail
set -e
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/optimizer:$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.35
'$pythonWsl' -u '$optimizerWsl/polish_words.py' '$sourceWsl' '$runWsl/polished.npz' --brot 7 --sweeps $Sweeps --steps $moves
'$pythonWsl' -u '$optimizerWsl/refine.py' '$runWsl/polished.npz' '$runWsl/refined.npz' --brot 7 --rounds $RefineRounds --maxiter $RefineMaxIter
'$pythonWsl' -u '$optimizerWsl/refit_weights.py' '$runWsl/refined.npz' '$runWsl/refit.npz' --target 19.8 --rounds 0 --maxiter $RefitMaxIter
'$pythonWsl' -u '$optimizerWsl/build.py' '$runWsl/refit.npz' '$runWsl/reference/submission' --brot 7 --qrom reference --shots 1 --json '$runWsl/reference.json' || true
echo '=== discrete word search complete ==='
"@
$runInfo = "source=$sourcePath`nsweeps=$Sweeps`nmove_set=$MoveSet`nrefine_rounds=$RefineRounds`nrefine_maxiter=$RefineMaxIter`nrefit_maxiter=$RefitMaxIter"
Set-Content -LiteralPath (Join-Path $runRoot 'run.txt') -Value $runInfo
[IO.File]::WriteAllText((Join-Path $runRoot 'command.sh'), $linuxCommand, [Text.UTF8Encoding]::new($false))
$log = Join-Path $runRoot 'nightly.log'
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) { Write-Host 'Plan written; no computation started.'; exit 0 }
$commandWsl = To-WslPath (Join-Path $runRoot 'command.sh')
& wsl.exe -d Ubuntu -- bash -lc "bash '$commandWsl' 2>&1" | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Discrete word search stopped with exit code $LASTEXITCODE. Check $log." }
