$ErrorActionPreference = 'Stop'

function Stop-BackendOnPort {
    param(
        [string]$Name,
        [int]$Port,
        [string]$ExpectedCommand
    )

    $connections = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
    if (-not $connections) {
        Write-Host "$Name is not running on port $Port." -ForegroundColor Yellow
        return
    }

    foreach ($connection in $connections) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($connection.OwningProcess)" -ErrorAction SilentlyContinue
        if (-not $process -or $process.CommandLine -notmatch $ExpectedCommand) {
            Write-Host "Port $Port belongs to another process. It was not stopped." -ForegroundColor Red
            continue
        }

        Stop-Process -Id $connection.OwningProcess -Force
        Write-Host "Stopped $Name (PID $($connection.OwningProcess))." -ForegroundColor Green
    }
}

Stop-BackendOnPort -Name 'Solver backend' -Port 5058 -ExpectedCommand 'api\.py'
Stop-BackendOnPort -Name 'Recognition backend' -Port 8765 -ExpectedCommand 'web_app\.py'
Stop-BackendOnPort -Name 'Video recognition backend' -Port 8766 -ExpectedCommand 'video_recognition_backend.*web_app\.py'
