"""Offline replay of saved C1 roots; no network forward, training or deployment.
Run from the repository with: python -B -m tools.pose_speedup_v032.archived_roots
Only tune256 rows 0:64 are examined. Existing results and weights stay read-only.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import cv2
from tools.pose_speedup_v031.phase04_data import load_rows
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.pose_speedup_v03 import l0_solver
from tools.pose_mixed_joint.candidate_helpers import serialize
from tools.pose_mixed_joint.judge_cache import MemoJudge
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE
from tools.pose_speedup_v02 import layer_geometry, visibility_prepared
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'artifacts/pose_speedup_v031/20260926_run001'
OUT = ROOT / 'artifacts/pose_speedup_v032/20260926_run001/phase01'
SAVED = OLD / 'phase04/C1/quality_selection/epoch_80'

def load_saved():
    rows = load_rows(OLD / 'phase03/tune256')[:64]
    saved = [json.loads((SAVED/'predictions'/f'{i:04d}.json').read_text()) for i in range(64)]
    assert all(p['frame_key'] == r[0]['frame_key'] for p,r in zip(saved,rows))
    return rows, saved
