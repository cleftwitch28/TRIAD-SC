@echo off
rem Status of the TRIAD-SC v12 Kaggle notebooks. Double-click it (add --quick after the script name for no downloads).
rem First run: makes a small separate Python environment in %USERPROFILE%\kaggle_status_env with only the Kaggle CLI
rem (your main Python and its packages are not changed). Needs %USERPROFILE%\.kaggle\kaggle.json.
cd /d "%~dp0"
set PYEXE=D:\python.exe
if exist D:\triadpy.exe set PYEXE=D:\triadpy.exe
set ENV=%USERPROFILE%\kaggle_status_env
if not exist "%USERPROFILE%\.kaggle\kaggle.json" (
  echo Put kaggle.json in %USERPROFILE%\.kaggle\  first: kaggle.com - Settings - API - Create New Token.
  pause & exit /b 1
)
if not exist "%ENV%\Scripts\kaggle.exe" (
  echo First run: creating %ENV% with the Kaggle CLI ...
  "%PYEXE%" -m venv "%ENV%" || (echo could not create the environment & pause & exit /b 1)
  "%ENV%\Scripts\python.exe" -m pip install --quiet kaggle || (echo pip install kaggle failed & pause & exit /b 1)
)
set KAGGLE_CLI=%ENV%\Scripts\kaggle.exe
"%ENV%\Scripts\python.exe" kaggle_status.py %*
pause
