param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$appRoot = Split-Path -Parent $PSScriptRoot
$repoRoot = Split-Path -Parent $appRoot
$mainPython = Join-Path $appRoot '.venv\Scripts\python.exe'
$posePython = Join-Path $repoRoot '.venv-video\Scripts\python.exe'
function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Executable ($LASTEXITCODE)" }
}
Invoke-Checked -Executable $Python -Arguments @('-c', 'import sys; print(sys.version); assert sys.version_info[:2] == (3,12)')
Push-Location $repoRoot
try {
    Invoke-Checked -Executable 'git' -Arguments @('lfs', 'install', '--local')
    Invoke-Checked -Executable 'git' -Arguments @('lfs', 'pull')
    if (-not (Test-Path -LiteralPath $mainPython)) {
        Invoke-Checked -Executable $Python -Arguments @('-m', 'venv', (Join-Path $appRoot '.venv'))
    }
    if (-not (Test-Path -LiteralPath $posePython)) {
        Invoke-Checked -Executable $Python -Arguments @('-m', 'venv', (Join-Path $repoRoot '.venv-video'))
    }
    Invoke-Checked -Executable $mainPython -Arguments @('-m', 'pip', 'install', 'torch==2.12.1', 'torchvision==0.27.1', '--index-url', 'https://download.pytorch.org/whl/cpu')
    Invoke-Checked -Executable $mainPython -Arguments @('-m', 'pip', 'install', '-r', (Join-Path $appRoot 'requirements-lock.txt'))
    Invoke-Checked -Executable $posePython -Arguments @('-m', 'pip', 'install', 'torch==2.11.0', '--index-url', 'https://download.pytorch.org/whl/cpu')
    Invoke-Checked -Executable $posePython -Arguments @('-m', 'pip', 'install', '-r', (Join-Path $appRoot 'requirements-pose-lock.txt'))
    Set-Location (Join-Path $appRoot '前端ui')
    Invoke-Checked -Executable 'npm.cmd' -Arguments @('ci')
    Invoke-Checked -Executable 'npm.cmd' -Arguments @('run', 'build')
    Set-Location $appRoot
    Invoke-Checked -Executable $mainPython -Arguments @('scripts/verify_resources.py')
} finally { Pop-Location }
Write-Host 'Setup complete. Run app\start_all_backends.bat, then npm run dev in app\前端ui.' -ForegroundColor Green
