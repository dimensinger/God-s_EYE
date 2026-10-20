"""最新完整流水线入口；旧 run.py 保留原行为。"""
from extensions.latest.cli import main
if __name__ == '__main__':
    raise SystemExit(main())
