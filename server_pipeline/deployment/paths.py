"""Configure a portable path overlay without changing frozen numerical files."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def activate():
    os.environ['GODSEYE_PORTABLE_ROOT']=str(ROOT)
    overlay=str(ROOT/'deployment_overlay')
    existing=os.environ.get('PYTHONPATH','')
    os.environ['PYTHONPATH']=overlay+(os.pathsep+existing if existing else '')
