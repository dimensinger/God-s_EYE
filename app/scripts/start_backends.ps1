param([switch]$IncludeVideoRecognition)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$recognitionDir = Join-Path $root 'recognition_backend'
$runtimeDir = Join-Path $root '.backend-runtime'

$solverDir = Get-ChildItem -LiteralPath $root -Directory |
    Where-Object { $_.Name -like '00*' } |
    ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Directory } |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'api.py') } |
    Select-Object -First 1 -ExpandProperty FullName

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}

if (-not $solverDir) {
    throw 'Solver backend directory containing api.py was not found under the 00* project folder.'
}

New-Item -ItemType Directory -Path $runtimeDir -Force | Out-Null

function Get-ListenerProcessId {
    param([int]$Port)

    return Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty OwningProcess
}

function Start-Backend {
    param(
        [string]$Name,
        [int]$Port,
        [string]$WorkingDirectory,
        [string[]]$Arguments
    )

    $existingPid = Get-ListenerProcessId -Port $Port
    if ($existingPid) {
        Write-Host "$Name is already running on port $Port (PID $existingPid)." -ForegroundColor Yellow
        return $existingPid
    }

    $stdout = Join-Path $runtimeDir "$Name.stdout.log"
    $stderr = Join-Path $runtimeDir "$Name.stderr.log"
    $process = Start-Process `
        -FilePath $python `
        -ArgumentList $Arguments `
        -WorkingDirectory $WorkingDirectory `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -PassThru

    Write-Host "Starting $Name (PID $($process.Id))..." -ForegroundColor Cyan
    return $process.Id
}

function Wait-ForHealth {
    param(
        [string]$Name,
        [string]$Url
    )

    for ($attempt = 1; $attempt -le 30; $attempt++) {
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2
            if ($response.StatusCode -eq 200) {
                Write-Host "$Name health check passed." -ForegroundColor Green
                return $true
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }

    Write-Host "$Name did not become healthy. Check .backend-runtime logs." -ForegroundColor Red
    return $false
}

$solverPid = Start-Backend `
    -Name 'solver' `
    -Port 5058 `
    -WorkingDirectory $solverDir `
    -Arguments @('api.py')

$recognitionPid = Start-Backend `
    -Name 'recognition' `
    -Port 8765 `
    -WorkingDirectory $recognitionDir `
    -Arguments @('web_app.py', '--host', '0.0.0.0', '--port', '8765')

if (-not (Wait-ForHealth -Name 'Solver backend' -Url 'http://127.0.0.1:5058/health')) {
    throw 'Solver health check failed.'
}
if (-not (Wait-ForHealth -Name 'Recognition backend' -Url 'http://127.0.0.1:8765/health')) {
    throw 'Recognition health check failed.'
}

if ($IncludeVideoRecognition -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $root) 'run.py'))) {
    & (Join-Path $PSScriptRoot 'start_video_recognition.ps1')
}

$wlanIp = Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias 'WLAN' -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike '169.254.*' } |
    Select-Object -First 1 -ExpandProperty IPAddress

@{
    solver = $solverPid
    recognition = $recognitionPid
    startedAt = (Get-Date).ToString('s')
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtimeDir 'pids.json') -Encoding UTF8

Write-Host ''
if ($wlanIp) {
    Write-Host "Pad backend address:" -ForegroundColor White
    Write-Host "  Solver:     http://${wlanIp}:5058" -ForegroundColor Green
    Write-Host "  Recognition:http://${wlanIp}:8765" -ForegroundColor Green
} else {
    Write-Host 'WLAN IPv4 address was not found.' -ForegroundColor Yellow
}
Write-Host ''
Write-Host 'You can close this window. The backends will keep running.' -ForegroundColor White
