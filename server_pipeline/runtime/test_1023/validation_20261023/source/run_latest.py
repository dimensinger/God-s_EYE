"""统一生产入口的兼容名称；与 run.py 使用同一实现。"""
from extensions.latest.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
