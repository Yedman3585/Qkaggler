<#
Screen one *new* exact-word loader primitive against the immutable milestone
table.  This is not a Tensor/Four parameter sweep: pass the path to a source
module, for example a reviewed port of a public banked loader, exporting:

  build_family(words, brot, **kwargs) -> list[kickmix.Circuit]

Run from the inner repository root:

  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_loader_primitive.ps1" `
    -BuilderModule ".\optimizer\loader_primitives\banked_v37.py" `
    -BuilderArgsJson '{"j":5}'

The input table is gauge-transformed only after an exact physical-metric proof.
The new primitive is always screened by the official verifier; a 64-shot run
occurs only when its 1-shot cost beats the milestone target.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$BuilderModule,
    [string]$BuilderArgsJson = '{}',
    [string]$InputFactorization = 'reference\milestone_32_86114\work\final\dfthcsos\submission.npz',
    [double]$TargetScore = 253286626.95667428,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$gauge = Join-Path $packageRoot 'optimizer\gauge_words.py'
$screen = Join-Path $packageRoot 'optimizer\experiments\screen_loader_primitive.py'
$control = Join-Path $packageRoot 'reference\milestone_32_86114\work\final\dfthcsos'
$input = if ([IO.Path]::IsPathRooted($InputFactorization)) { $InputFactorization } else { Join-Path $packageRoot $InputFactorization }
$builder = if ([IO.Path]::IsPathRooted($BuilderModule)) { $BuilderModule } else { Join-Path $packageRoot $BuilderModule }
$runRoot = Join-Path $packageRoot "runs\loader-primitive-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

try {
    $parsedArgs = $BuilderArgsJson | ConvertFrom-Json -ErrorAction Stop
    if ($null -eq $parsedArgs -or $parsedArgs -isnot [PSCustomObject]) { throw 'BuilderArgsJson must be a JSON object.' }
} catch {
    throw "Invalid BuilderArgsJson: $($_.Exception.Message)"
}
foreach ($required in @($input, $builder, $control, $python, $gauge, $screen, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
$argsFile = Join-Path $runRoot 'builder_args.json'
[IO.File]::WriteAllText($argsFile, $BuilderArgsJson, [Text.UTF8Encoding]::new($false))

$packageWsl = To-WslPath $packageRoot
$inputWsl = To-WslPath $input
$builderWsl = To-WslPath $builder
$controlWsl = To-WslPath $control
$pythonWsl = To-WslPath $python
$gaugeWsl = To-WslPath $gauge
$screenWsl = To-WslPath $screen
$argsWsl = To-WslPath $argsFile
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'primitive.log'
$commandFile = Join-Path $runRoot 'command.sh'

$linuxCommand = @"
set -e
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
echo '=== exact signed-gauge proof ==='
'$pythonWsl' -u '$gaugeWsl' '$inputWsl' '$runWsl/gauged.npz' --brot 7 --report '$runWsl/gauge.json'
echo '=== external loader primitive / 1-shot screen ==='
'$pythonWsl' -u '$screenWsl' '$runWsl/gauged.npz' '$runWsl/candidate' --builder-module '$builderWsl' --builder-args-file '$argsWsl' --control-dir '$controlWsl' --target-score '$TargetScore' --promote-shots 64
echo '=== primitive launcher complete ==='
"@

"input=$input`nbuilder_module=$builder`nbuilder_args=$BuilderArgsJson`ntarget_score=$TargetScore`nword_policy=exact-signed-gauge`npromoted_shots=64" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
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
if ($wslExitCode -ne 0) { throw "Primitive screen stopped with exit code $wslExitCode. Check $log." }
