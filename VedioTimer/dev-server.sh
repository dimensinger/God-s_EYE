#!/bin/sh
# 练习台开发服务：同时支持 PORT 环境变量和 --port 命令行参数（后者优先）。
PORT="${PORT:-5174}"
exec "${PYTHON:-python3}" "$(dirname "$0")/server.py" --phone-host 0.0.0.0 --port "$PORT" "$@"
