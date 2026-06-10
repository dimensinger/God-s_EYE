"""检查 f150 为什么被判为 unreliable."""

import sys
from pathlib import Path
import cv2, numpy as np

_PERCEPTION_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = _PERCEPTION_ROOT / "Vedio_beam_search"
sys.path.insert(0, str(_PERCEPTION_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT))

from core.types import FrameObservation
from core.modules.detector_yolo import YOLODetector
from beam_core.beam_search import is_frame_reliable

VIDEO_PATH = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
KP_MODEL = _PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
cap = cv2.VideoCapture(VIDEO_PATH)

for fid in [117, 120, 150]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
    ret, img_bgr = cap.read()
    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=fid, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    detector.process(obs)

    centers = obs.centers_2d
    corners = obs.corners_2d
    n_c = len(centers) if centers is not None else 0
    n_v = len(corners) if corners is not None else 0

    print(f"f{fid}: centers={n_c} corners={n_v}")
    print(f"  centers_2d: {centers}")
    print(f"  corners_2d: {corners}")
    print(f"  is_frame_reliable: {is_frame_reliable(obs)}")
    print(f"  min_centers=2: {'PASS' if n_c >= 2 else 'FAIL'}")
    print(f"  min_corners=5: {'PASS' if n_v >= 5 else 'FAIL'}")
    print()

cap.release()
