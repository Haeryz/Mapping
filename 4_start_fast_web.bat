@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set NEXT_TELEMETRY_DISABLED=1
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.bun\bin;%PATH%"
where bun >nul 2>nul
if errorlevel 1 (
  echo Please install Bun first: https://bun.sh
  pause
  exit /b 1
)
start "Indoor Nav API" cmd /k uv run --locked api.py
cd web
call bun install --frozen-lockfile
if errorlevel 1 goto fail
call bun run build
if errorlevel 1 goto fail
start "" http://localhost:3000
call bun run start
:fail
pause
