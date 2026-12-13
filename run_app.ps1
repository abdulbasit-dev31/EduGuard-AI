# EduGuard AI: start the web demo (Lab Terminal, release v3.0-terminal).
#   powershell -ExecutionPolicy Bypass -File .\run_app.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_app.ps1 --port 8080 --no-browser
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host '[EduGuard] First run: creating .venv and installing requirements-full.txt (needs internet once).'
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
        Write-Host '[EduGuard] Python 3.11-3.13 was not found on PATH. Install it from python.org, then run this again.'
        exit 1
    }
    python -m venv .venv
    & $py -m pip install --upgrade pip
    & $py -m pip install -r requirements-full.txt
    if ($LASTEXITCODE -ne 0) { Write-Host '[EduGuard] Installing the requirements failed; see above.'; exit 1 }
}
& $py (Join-Path $PSScriptRoot 'app\run.py') @args
