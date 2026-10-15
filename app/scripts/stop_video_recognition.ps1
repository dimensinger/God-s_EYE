$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pidPath = Join-Path $projectRoot '.backend-runtime\video-recognition.pid'
if (Test-Path -LiteralPath $pidPath) {
    $videoProcessId = [int](Get-Content -LiteralPath $pidPath)
    $videoProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $videoProcessId" -ErrorAction SilentlyContinue
    if ($videoProcess.CommandLine -like '*video_recognition_backend*web_app.py*') { Stop-Process -Id $videoProcessId }
}
