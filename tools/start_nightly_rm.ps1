<#
Run a reproducible Reed--Muller (RM) quantisation night on the original
9x143x42 factorisation.  It does not overwrite Qkaggler\submission.

From the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_rm.ps1" -Mode safe

Mode safe runs the recommended bit-0 RM code and an uncoded control.  Mode
aggressive runs a bit-0 + bit-1 code; it is intentionally independent so a
teammate can run it on another machine.
#>
[CmdletBinding()]
param(
    [ValidateSet('safe', 'aggressive')][string]$Mode = 'safe',
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$seed = Join-Path $packageRoot 'submission\dfthcsos\submission.npz'
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$quantize = Join-Path $packageRoot 'optimizer\experiments\quantize_rm.py'
$finish = Join-Path $packageRoot 'optimizer\experiments\finish_rm.py'
$runRoot = Join-Path $packageRoot "runs\rm-$Mode-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($seed, $python, $quantize, $finish, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$jobs = if ($Mode -eq 'safe') {
    @(
        @{ Id = 'coded-bit0'; Codes = '0:1:3-14'; Open = $false },
        @{ Id = 'uncoded-control'; Codes = ''; Open = $false }
    )
} else {
    @(
        @{ Id = 'coded-bit0-bit1-open'; Codes = '0:1:3-14,1:2:3-14'; Open = $true }
    )
}

$packageWsl = To-WslPath $packageRoot
$seedWsl = To-WslPath $seed
$pythonWsl = To-WslPath $python
$quantizeWsl = To-WslPath $quantize
$finishWsl = To-WslPath $finish
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'rm.log'
$commandFile = Join-Path $runRoot 'command.sh'

$steps = foreach ($job in $jobs) {
    $id = $job.Id
    $codeArg = if ($job.Codes) { " --codes '$($job.Codes)'" } else { '' }
    $openArg = if ($job.Open) { ' --open' } else { '' }
    @"
echo "=== $id ==="
mkdir -p '$runWsl/$id'
'$pythonWsl' -u '$quantizeWsl' '$seedWsl' '$runWsl/$id/rounded.npz' --brot 8 --lbfgs-until 0.3 --lbfgs-iters 1500 --stage-steps 1500 --final-steps 4000$codeArg$openArg || echo "=== $id quantize failed; retaining its log and continuing ==="
if [ -f '$runWsl/$id/rounded.npz' ]; then
  '$pythonWsl' -u '$finishWsl' '$runWsl/$id/rounded.npz' '$runWsl/$id' --brot 8 --target 19.98 --rounds 6 --outer 200 --inner 3000 --trials 6 --shots 64 --skip-refit-over-mha 21.0 || echo "=== $id finish failed; retaining its log and continuing ==="
else
  echo "=== $id skipped finish: rounded.npz was not written ==="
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
$($steps -join "`n")
echo '=== RM night complete ==='
"@

"mode=$Mode`nseed=$seed`njobs=$($jobs.Id -join ',')`nbrot=8`nshots=64" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
$commandWsl = To-WslPath $commandFile
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}

# XLA's routine diagnostics are stderr. Merge them inside WSL so PowerShell
# records them in the log without treating them as a terminating native error.
$wslCommand = "bash '$commandWsl' 2>&1"
& wsl.exe -d Ubuntu -- bash -c $wslCommand | Tee-Object -FilePath $log
$wslExitCode = $LASTEXITCODE
if ($wslExitCode -ne 0) { throw "RM night stopped with exit code $wslExitCode. Check $log." }
