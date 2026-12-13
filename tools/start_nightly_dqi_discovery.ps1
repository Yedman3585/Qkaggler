<#
Six-hour DQI decoder discovery run.

This traces the recovered frontier decoder at several seeds and runs the
existing extractor/converter probes. It intentionally does not repeat the
closed rank search, width cap, or emitted-KMB patch lanes.

Run from the inner repository root:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\tools\start_nightly_dqi_discovery.ps1"
#>
[CmdletBinding()]
param(
    [string]$ScratchRoot = "$env:USERPROFILE\dqiw",
    [string]$RunName = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [ValidateRange(1,12)][int]$Hours = 6,
    [string]$Seeds = '11,17,23,29',
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $packageRoot
$python = Join-Path $workspaceRoot '.venv-linux\bin\python'
$decodeRoot = Join-Path $packageRoot 'tools\dqi_decode'
$runRoot = Join-Path $packageRoot "runs\dqi-discovery-$RunName"

# If cmd.exe or WSL passed the PowerShell expression literally, normalize it.
if ($ScratchRoot -match '^(?:\$env:|:)USERPROFILE[\\/](.*)$') {
    $ScratchRoot = Join-Path $env:USERPROFILE $matches[1]
}

function To-WslPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if ($absolute -notmatch '^([A-Za-z]):\\(.*)$') { throw "Not a Windows path: $absolute" }
    return ('/mnt/' + $matches[1].ToLowerInvariant() + '/' + ($matches[2] -replace '\\', '/'))
}

$required = @(
    $python,
    (Join-Path $decodeRoot 'dqitrace.cpp'),
    (Join-Path $decodeRoot 'cftime.py'),
    (Join-Path $decodeRoot 'meantof.py'),
    (Join-Path $decodeRoot 'bituse.py'),
    (Join-Path $decodeRoot 'convprobe3.py'),
    (Join-Path $decodeRoot 'convcf.py'),
    (Join-Path $decodeRoot 'cfprobe2.py'),
    (Join-Path $decodeRoot 'cfgreedy.py'),
    (Join-Path $decodeRoot 'findF.py'),
    (Join-Path $ScratchRoot '4b57.ops'),
    (Join-Path $decodeRoot 'data\tables.bin'),
    (Join-Path $decodeRoot 'data\4b57.kmx.ranges.json')
)
foreach ($path in $required) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Missing $path. Use the teammate decoder branch and stage the frontier scratch data under $ScratchRoot."
    }
}

$seedList = ($Seeds -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '^\d+$' }) -join ' '
if (-not $seedList) { throw 'Seeds must contain at least one integer.' }
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$pythonWsl = To-WslPath $python
$decodeWsl = To-WslPath $decodeRoot
$scratchWsl = To-WslPath $ScratchRoot
$runWsl = To-WslPath $runRoot
$tablesWsl = To-WslPath (Join-Path $decodeRoot 'data\tables.bin')
$log = Join-Path $runRoot 'nightly.log'

$linuxCommand = @'
set -euo pipefail
export PYTHONPATH='__PACKAGE_WSL__/kickmix:__PACKAGE_WSL__/verifiers'
export PYTHONDONTWRITEBYTECODE=1
mkdir -p '__RUN_WSL__/traces' '__RUN_WSL__/reports'
echo '=== DQI discovery start ==='
echo 'scratch=__SCRATCH_WSL__'
echo 'seeds=__SEEDS__'
echo 'hours=__HOURS__'

tmp='__RUN_WSL__/dqitrace128.cpp'
sed 's/constexpr int W = 16/constexpr int W = 128/' '__DECODE_WSL__/dqitrace.cpp' > "$tmp"
g++ -O3 -march=native -std=c++17 -pthread "$tmp" -o '__RUN_WSL__/dqitrace128'

cat > '__RUN_WSL__/snapshots.txt' <<'EOF'
19984000
20060000
21680000
22230000
23320000
29850000
30720000
37470000
42450000
51000000
52830000
69780000
EOF

deadline=$(($(date +%s) + __HOURS__ * 3600))
for seed in __SEEDS__; do
  if [ $(date +%s) -ge "$deadline" ]; then break; fi
  prefix='__RUN_WSL__/traces/seed_'$seed
  echo "=== trace seed $seed ==="
  '__RUN_WSL__/dqitrace128' run '__SCRATCH_WSL__/4b57.ops' '__TABLES_WSL__' "$seed" 0 '__RUN_WSL__/snapshots.txt' "$prefix"
  '__PYTHON_WSL__' -u '__DECODE_WSL__/cftime.py' "$prefix" > "$prefix.cftime.txt"
  '__PYTHON_WSL__' -u '__DECODE_WSL__/meantof.py' "$prefix" > "$prefix.meantof.txt"
  '__PYTHON_WSL__' -u '__DECODE_WSL__/bituse.py' '__SCRATCH_WSL__/4b57.ops' 19984000 29850000 > "$prefix.bituse.txt"
  '__PYTHON_WSL__' -u '__DECODE_WSL__/convprobe3.py' "$prefix" 30720000,37470000,42450000 > "$prefix.convprobe.txt"
  '__PYTHON_WSL__' -u '__DECODE_WSL__/cfprobe2.py' "$prefix" 29850000 inv > "$prefix.cfprobe.txt" || true
  '__PYTHON_WSL__' -u '__DECODE_WSL__/cfgreedy.py' "$prefix" 29850000 0,0,1,1 > "$prefix.cfgreedy.txt" || true
  for every in 1 2 4; do
    '__PYTHON_WSL__' -u '__DECODE_WSL__/convcf.py' "$prefix" 30720000,37470000 3169,3169,3257,3257 - "$every" > "$prefix.convcf-$every.txt" || true
  done
  for kind in Pr Pdr; do
    '__PYTHON_WSL__' -u '__DECODE_WSL__/findF.py' "$prefix" 37470000 "$kind" 16 4096 > "$prefix.findF-$kind.txt" || true
  done
done

find '__RUN_WSL__/traces' -maxdepth 1 -type f -printf '%f %s bytes\n' | sort > '__RUN_WSL__/reports/files.txt'
echo '=== DQI discovery complete ==='
'@
$linuxCommand = $linuxCommand.Replace('__PACKAGE_WSL__', (To-WslPath $packageRoot))
$linuxCommand = $linuxCommand.Replace('__PYTHON_WSL__', $pythonWsl)
$linuxCommand = $linuxCommand.Replace('__DECODE_WSL__', $decodeWsl)
$linuxCommand = $linuxCommand.Replace('__SCRATCH_WSL__', $scratchWsl)
$linuxCommand = $linuxCommand.Replace('__TABLES_WSL__', $tablesWsl)
$linuxCommand = $linuxCommand.Replace('__RUN_WSL__', $runWsl)
$linuxCommand = $linuxCommand.Replace('__SEEDS__', $seedList)
$linuxCommand = $linuxCommand.Replace('__HOURS__', [string]$Hours)

$commandFile = Join-Path $runRoot 'command.sh'
$linuxCommand = $linuxCommand.Replace([char]13, '')
[IO.File]::WriteAllText($commandFile, $linuxCommand, [Text.UTF8Encoding]::new($false))
@("scratch=$ScratchRoot", "seeds=$seedList", "hours=$Hours") -join [Environment]::NewLine | Set-Content -LiteralPath (Join-Path $runRoot 'run.txt')

Write-Host "Run directory: $runRoot"
Write-Host "Log: $log"
Write-Host "Command: $commandFile"
if ($PlanOnly) {
    Write-Host 'Plan written; no computation started.'
    exit 0
}

$commandWsl = To-WslPath $commandFile
& wsl.exe -d Ubuntu -- bash $commandWsl 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "DQI discovery stopped with exit code $LASTEXITCODE. Check $log." }
