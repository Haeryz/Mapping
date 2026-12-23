@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if not errorlevel 1 goto sync
echo Installing uv...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
where uv >nul 2>nul
if errorlevel 1 goto fail
:sync
echo Creating environment...
uv sync --locked
if errorlevel 1 goto fail
uv run --locked test_core.py
if errorlevel 1 goto fail
echo.
echo INSTALL OK. Next: 2_build_and_evaluate.bat
pause
exit /b 0
:fail
echo.
echo INSTALL FAILED. Please take a screenshot of this window.
pause
exit /b 1
