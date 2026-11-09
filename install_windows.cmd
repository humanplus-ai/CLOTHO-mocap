@echo off
setlocal
cd /d "%~dp0"
where conda >nul 2>nul
if errorlevel 1 (
  echo Open Anaconda Prompt or Miniconda Prompt, then run this script.
  exit /b 1
)
if not exist ".venv\python.exe" (
  call conda create -y -p "%CD%\.venv" python=3.9 pip
  if errorlevel 1 exit /b 1
)
if not exist ".venv-physics\python.exe" (
  call conda create -y -p "%CD%\.venv-physics" python=3.8 pip
  if errorlevel 1 exit /b 1
)
".venv\python.exe" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1
".venv\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv-physics\python.exe" -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1
".venv-physics\python.exe" -m pip install -r requirements-physics.txt
if errorlevel 1 exit /b 1
echo Environments installed. Next: run check_windows.cmd
