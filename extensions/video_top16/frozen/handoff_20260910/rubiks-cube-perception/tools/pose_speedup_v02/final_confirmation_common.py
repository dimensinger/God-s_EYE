"""Shared paths and checks for the once-only v0.2 closing confirmation."""
import hashlib
import json
from pathlib import Path
from tools.pose_speedup_v01.common import ROOT, HISTORY, load, dump

OUT = ROOT / 'artifacts/pose_speedup_v02/20260924_run001/finalization_20260925'
DATA = OUT / 'independent512'
RESULTS = OUT / 'paired_confirmation'
FREEZE = OUT / 'frozen_c9.json'
COUNT = 512
GEOMETRY_SEED = 202609250001
ERROR_SEED = 202709250017
PREFIX = 'pose_speedup_v02_final512'

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def verify(mapping):
    changed = [p for p, expected in mapping.items() if digest(p) != expected]
    if changed:
        raise RuntimeError('Registered files changed: ' + repr(changed))

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
