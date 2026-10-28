"""统一生产入口：Linux 新版完整姿态管线；资源不足即停止。"""
from extensions.latest.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
