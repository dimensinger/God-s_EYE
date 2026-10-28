"""Relocatable settings shared by the remote workers; original assets stay frozen."""
import json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OLD='/mnt/d/Projects/other/GodsEye'
def relocate(value):
 if isinstance(value,str):return value.replace(OLD,str(ROOT))
 if isinstance(value,list):return [relocate(x) for x in value]
 if isinstance(value,dict):return {k:relocate(v) for k,v in value.items()}
 return value
def load_config():
 cfg=relocate(json.loads((ROOT/'test_1023/v3_20261024_13p24/run_config.json').read_text()))
 cfg['pose_python']=sys.executable
 cfg['color_model']=relocate(json.loads((ROOT/'color_generalization_20261025/SELECTED_FROZEN.json').read_text())['checkpoint'])
 return cfg
DEVICE=os.environ.get('GODSEYE_DEVICE','cuda')
if DEVICE not in ('cpu','cuda'):raise ValueError('GODSEYE_DEVICE must be cpu or cuda')
