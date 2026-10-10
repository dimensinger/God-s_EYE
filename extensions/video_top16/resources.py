"""生产资源只从 models/video_top16 或显式配置目录读取。"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get('GODSEYE_TOP16_ASSETS', REPO / 'models/video_top16'))


def worker_environment():
    env = os.environ.copy()
    env['GODSEYE_TOP16_ASSETS'] = str(ASSETS.resolve())
    env.setdefault('GODSEYE_TOP16_LIBRARY', str(ASSETS / 'library'))
    env.setdefault('GODSEYE_TOP16_ADJUSTER', str(ASSETS / 'adjuster/best.pt'))
    env.setdefault('GODSEYE_CUBE_POLISH_LIBRARY', str(ASSETS / 'native' /
                   ('cube_polish.dll' if os.name == 'nt' else 'cube_polish.so')))
    return env


def pose_python():
    """优先显式环境，随后主管线本地隔离环境，最后当前解释器。"""
    import sys
    configured = os.environ.get('GODSEYE_POSE_PYTHON')
    local = REPO / '.venv-video' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    return configured or (str(local) if local.exists() else sys.executable)
