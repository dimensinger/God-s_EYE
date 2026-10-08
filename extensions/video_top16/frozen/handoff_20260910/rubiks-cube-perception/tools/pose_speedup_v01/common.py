"""Paths and result I/O for the isolated GodsEye speed study."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / 'artifacts/pose_mixed_joint_v1/20260923_run001'
RUN = ROOT / 'artifacts/pose_speedup_v01/20260924_run001'

def load(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                              allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)

def status(stage, state, **details):
    value = dict(plan='MJP-SPEED-0.1', stage=stage, state=state,
                 updated_utc=datetime.now(timezone.utc).isoformat(), **details)
    dump(RUN / stage.lower() / 'status.json', value)
    dump(RUN / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)
    return value
