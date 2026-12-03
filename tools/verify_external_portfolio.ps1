<#
Verify an imported, immutable public portfolio with the local official verifiers.

The archive is deliberately not copied into submission/.  Every run writes its
own hashes and verifier receipts under runs/ so an external result can never be
mistaken for a locally generated candidate.

Examples (run from Qkaggler/):
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\verify_external_portfolio.ps1"
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\verify_external_portfolio.ps1" -Tasks dfthcsos,dqi
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\verify_external_portfolio.ps1" -Tasks invsqrt
#>
[CmdletBinding()]
param(
    [string]$PortfolioDir = 'data\external\imports\public-33.40294-fffb91fe',
    [ValidateSet('dfthcsos', 'dqi', 'invsqrt')][string[]]$Tasks = @('dfthcsos'),
    [ValidateRange(1, 4)][int]$DqiWorkers = 1,
    # Keep the competition's batch size.  It participates in deterministic
    # shot generation, so smaller values are not an exact default-salt receipt.
    [ValidateSet(256)][int]$DqiBatchSize = 256,
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$portfolio = if ([IO.Path]::IsPathRooted($PortfolioDir)) { $PortfolioDir } else { Join-Path $packageRoot $PortfolioDir }
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$verifiers = Join-Path $packageRoot 'verifiers'
$runRoot = Join-Path $packageRoot "runs\external-portfolio-$RunName"

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

$required = @(
    $portfolio,
    $python,
    $verifiers,
    (Join-Path $portfolio 'invsqrt.kmb'),
    (Join-Path $portfolio 'dqi.kmb'),
    (Join-Path $portfolio 'dfthcsos\submission.npz')
)
$required += 0..14 | ForEach-Object { Join-Path $portfolio "dfthcsos\angle_k_$_.kmb" }
foreach ($item in $required) {
    if (-not (Test-Path -LiteralPath $item)) { throw "Missing: $item" }
}

New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
$hashes = Get-ChildItem -LiteralPath $portfolio -Recurse -File |
    Get-FileHash -Algorithm SHA256 |
    Sort-Object Path |
    ForEach-Object { [ordered]@{ path = $_.Path.Substring($portfolio.Length).TrimStart('\'); sha256 = $_.Hash.ToLowerInvariant() } }
$receipt = [ordered]@{
    source = 'external public 33.40 portfolio; imported unchanged'
    portfolio_dir = $portfolio
    tasks = $Tasks
    dqi_workers = $DqiWorkers
    dqi_batch_size = $DqiBatchSize
    files = $hashes
}
$receipt | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $runRoot 'provenance.json') -Encoding utf8

$packageWsl = To-WslPath $packageRoot
$portfolioWsl = To-WslPath $portfolio
$pythonWsl = To-WslPath $python
$verifiersWsl = To-WslPath $verifiers
$runWsl = To-WslPath $runRoot
$log = Join-Path $runRoot 'verify.log'
$commandFile = Join-Path $runRoot 'command.sh'

$steps = foreach ($task in $Tasks) {
    switch ($task) {
        'dfthcsos' {
@"
echo '=== dfthcsos / official default salt ==='
'$pythonWsl' -u '$verifiersWsl/dfthcsos/verify.py' '$portfolioWsl/dfthcsos' --shots-per-address 64 | tee '$runWsl/dfthcsos-default-salt.json'
"@
        }
        'dqi' {
@"
echo '=== dqi / official default salt ==='
'$pythonWsl' -u '$verifiersWsl/dqi/verify_submission_dqi.py' '$portfolioWsl/dqi.kmb' --num-shots 102400 --batch-size $DqiBatchSize --max-workers $DqiWorkers | tee '$runWsl/dqi-default-salt.json'
"@
        }
        'invsqrt' {
@"
echo '=== invsqrt / official default salt ==='
'$pythonWsl' -u '$verifiersWsl/invsqrt/verify_submission_invsqrt.py' '$portfolioWsl/invsqrt.kmb' --shots-per-x 64 --batch-size 256 | tee '$runWsl/invsqrt-default-salt.json'
"@
        }
    }
}

$linuxCommand = @"
set -o pipefail
export PYTHONPATH='$packageWsl/kickmix:$packageWsl/verifiers'
export PYTHONDONTWRITEBYTECODE=1
$($steps -join "`n")
echo '=== external portfolio verification complete ==='
"@
[IO.File]::WriteAllText(
    $commandFile,
    ($linuxCommand -replace "`r`n", "`n"),
    [Text.UTF8Encoding]::new($false)
)

Write-Host "Portfolio: $portfolio"
Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}

$commandWsl = To-WslPath $commandFile
& wsl.exe -d Ubuntu -- bash $commandWsl 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Verification stopped with exit code $LASTEXITCODE. Check $log." }
