param([switch]$Lan)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimePath = Join-Path $projectRoot '.backend-runtime'
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$apiPath = Join-Path $projectRoot 'video_recognition_backend\web_app.py'
$configPath = Join-Path $runtimePath 'video-recognition-config.json'
New-Item -ItemType Directory -Path $runtimePath -Force | Out-Null
if (-not (Test-Path -LiteralPath $configPath)) {
    Copy-Item -LiteralPath (Join-Path $projectRoot 'video_recognition_backend\config.example.json') -Destination $configPath
}
$videoListener = Get-NetTCPConnection -State Listen -LocalPort 8766 -ErrorAction SilentlyContinue
if (-not $videoListener) {
    $bindHost = if ($Lan) { '0.0.0.0' } else { '127.0.0.1' }
    $videoProcess = Start-Process -FilePath $pythonPath `
        -ArgumentList @('-u', ('"' + $apiPath + '"'), '--host', $bindHost, '--port', '8766') `
        -WorkingDirectory $projectRoot -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $runtimePath 'video-recognition.stdout.log') `
        -RedirectStandardError (Join-Path $runtimePath 'video-recognition.stderr.log') -PassThru
    $videoProcess.Id | Set-Content -LiteralPath (Join-Path $runtimePath 'video-recognition.pid')
}
for ($videoHealthAttempt = 0; $videoHealthAttempt -lt 20; $videoHealthAttempt++) {
    try {
        $videoHealth = Invoke-RestMethod -Uri 'http://127.0.0.1:8766/health' -TimeoutSec 2
        if ($videoHealth.service -ne 'godseye-video-recognition') { throw 'Port 8766 belongs to another service.' }
        Write-Host 'Video upload API: http://127.0.0.1:8766/api/video-recognition'
        Write-Host "Models ready: $($videoHealth.ready)"
        if (-not $videoHealth.ready) { $videoHealth.missing_resources | ForEach-Object { Write-Host "Missing: $_" } }
        return
    } catch { Start-Sleep -Milliseconds 300 }
}
throw 'Video recognition service did not start; inspect .backend-runtime/video-recognition.stderr.log'
