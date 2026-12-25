#!/bin/sh
# 啟動 API 與網頁：./start.sh，按 Ctrl+C 一起關閉
set -e
cd "$(dirname "$0")"
export NEXT_TELEMETRY_DISABLED=1
uv sync --locked
(cd web && bun install --frozen-lockfile && bun run build)
trap 'kill $API $WEB 2>/dev/null' EXIT
trap 'exit 0' INT TERM
.venv/bin/python api.py & API=$!
(cd web && exec bun --bun next start -H 127.0.0.1 -p 3000) & WEB=$!
echo "網頁 http://localhost:3000　API 文件 http://127.0.0.1:8000/docs"
wait
