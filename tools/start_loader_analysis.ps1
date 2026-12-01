<#
Word-equivalence test and exact AND-redundancy analysis of an ANGLE family.
Read-only, CPU only; takes about a minute.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_loader_analysis.ps1"

Use -Family for a candidate; its words are compared with the milestone table.
#>
[CmdletBinding()]
param(
    [string]$Family = 'reference\milestone_32_86114\work\final\dfthcsos',
    [string]$Reference = 'reference\milestone_32_86114\work\final\dfthcsos\submission.npz',
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$analyzer = Join-Path $packageRoot 'tools\analyze_loader.py'
$familyPath = if ([IO.Path]::IsPathRooted($Family)) { $Family } else { Join-Path $packageRoot $Family }
$referencePath = if ([IO.Path]::IsPathRooted($Reference)) { $Reference } else { Join-Path $packageRoot $Reference }
$runRoot = Join-Path $packageRoot "runs\loader-analysis-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

foreach ($required in @($python, $analyzer, $familyPath, $referencePath, (Join-Path $packageRoot 'verifiers'))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$packageWsl = To-WslPath $packageRoot
$pythonWsl = To-WslPath $python
$analyzerWsl = To-WslPath $analyzer
$familyWsl = To-WslPath $familyPath
$referenceWsl = To-WslPath $referencePath
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'analysis.log'
$commandFile = Join-Path $runRoot 'command.sh'

$linuxCommand = @"
set -o pipefail
export DFTHC_DATA='$packageWsl'
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
'$pythonWsl' -u '$analyzerWsl' '$familyWsl' --reference '$referenceWsl' --json '$runWsl/analysis.json'
"@

"family=$familyPath`nreference=$referencePath" | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')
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
if ($wslExitCode -ne 0) { throw "Loader analysis stopped with exit code $wslExitCode. Check $log." }
