@echo off
setlocal
cd /d "%~dp0"
if not defined STAGE_TRAN_GP_PHYSICS_PYTHON set "STAGE_TRAN_GP_PHYSICS_PYTHON=%CD%\.venv-physics\python.exe"
".venv\python.exe" check_deployment.py --smoke --viewers
exit /b %errorlevel%
