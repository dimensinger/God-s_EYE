"""Paths and atomic result I/O for the isolated MJP-R1 run."""
from pathlib import Path
import json, os, csv
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'artifacts/pose_joint_error_v2/20260923_real3059_joint500'
BASE = DATA / 'pose_baseline_bc_full500'
RUN = ROOT / 'artifacts/pose_mixed_joint_v1/20260923_run001'
def load(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(s) for s in f if s.strip()]
def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                              allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)
def csv_rows(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
def status(stage, state, **details):
    from datetime import datetime, timezone
    row = dict(stage=stage, state=state,
               updated_utc=datetime.now(timezone.utc).isoformat(), **details)
    dump(RUN / stage / 'status.json', row)
    dump(RUN / 'status.json', row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
