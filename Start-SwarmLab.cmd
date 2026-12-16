@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto :failed
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\Lib\site-packages\torch\__init__.py" (
    echo Installing PyTorch with CUDA support. This downloads about 3 GB.
    "%PY%" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :failed
)
if not exist ".venv\swarm-ready-v3" (
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto :failed
    echo ready>".venv\swarm-ready-v3"
)
if not exist "dist\index.html" (
    call npm ci
    if errorlevel 1 goto :failed
    call npm run build
    if errorlevel 1 goto :failed
)
echo Starting SwarmLab at http://127.0.0.1:8787
echo Keep this window open while training. Press Ctrl+C to exit.
"%PY%" app.py --open
if errorlevel 1 goto :failed
exit /b 0

:failed
echo SwarmLab could not start. Check the error above and the setup notes in README.md.
pause
exit /b 1
