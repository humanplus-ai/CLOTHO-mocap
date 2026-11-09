@echo off
setlocal
cd /d "%~dp0"
if not defined STAGE_TRAN_GP_PHYSICS_PYTHON set "STAGE_TRAN_GP_PHYSICS_PYTHON=%CD%\.venv-physics\python.exe"
".venv\python.exe" "online_fgp+LIP_realtime_onnx.py" %*
exit /b %errorlevel%
