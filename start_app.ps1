param(
    [int]$Port = 8765,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $Python) {
    $Candidates = @(
        "C:\Users\28973\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe",
        "D:\魔方打乱识别\.venv\Scripts\python.exe",
        "python"
    )

    foreach ($Candidate in $Candidates) {
        try {
            $Version = & $Candidate --version 2>$null
            if ($LASTEXITCODE -eq 0 -and $Version) {
                $Python = $Candidate
                break
            }
        } catch {
            continue
        }
    }
}

if (-not $Python) {
    throw "No Python interpreter found."
}

Write-Host "Using Python: $Python"
Write-Host "Starting God's EYE at http://127.0.0.1:$Port"
& $Python "$Root\web_app.py" --host 127.0.0.1 --port $Port
