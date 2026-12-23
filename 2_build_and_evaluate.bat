@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo Please run 1_install.bat first.
  pause
  exit /b 1
)
uv run --locked evaluate.py
if errorlevel 1 (
  echo.
  echo FAILED. Please take a screenshot of this window.
) else (
  start "" "%~dp0results"
)
pause
