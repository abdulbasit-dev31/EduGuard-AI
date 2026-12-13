@echo off
rem EduGuard AI: start the web demo (Lab Terminal, release v3.0-terminal).
rem Double-click this file, or run it from a terminal. Extra arguments go to app\run.py,
rem for example:  run_app.bat --port 8080
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
echo [EduGuard] First run: creating .venv and installing requirements-full.txt (needs internet once).
python -m venv .venv
if errorlevel 1 goto nopython
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements-full.txt
if errorlevel 1 goto failed
:run
"%PY%" app\run.py %*
goto end
:nopython
echo [EduGuard] Python 3.11-3.13 was not found on PATH. Install it from python.org, then run this file again.
pause
exit /b 1
:failed
echo [EduGuard] Installing the requirements failed; the messages above say why.
pause
exit /b 1
:end
endlocal
