"""提取单帧数据: 对 finaltest.MOV 的指定帧运行 A→B→C→D, 保存观测数据.

用法:
    python Vedio_beam_search/script/save_frame_data.py 196
    → 保存 Vedio_beam_search/output/test2/f196_data.pkl
"""

import sys
import pickle
from pathlib import Path
import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from core.types import FrameObservation
from core.utils import CENTERS_3D, refine_cube_mask, camera_matrix
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.bitboard_synthesizer import BitboardSynthesizer

VIDEO = str(_ROOT.parent / "finaltest.MOV")
KP_MODEL = _ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _ROOT / "test" / "color_analysis" / "mahal_params.json"
OUT_DIR = _ROOT / "Vedio_beam_search" / "output" / "test2"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)


def save_frame_data(frame_id: int):
    """提取指定帧, 运行 Pipeline A→B→C→D, 保存到 pickle."""
    out_path = OUT_DIR / f"f{frame_id}_data.pkl"

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(K)

    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, img_bgr = cap.read()
    cap.release()

    if not ret or img_bgr is None:
        print(f"ERROR: 无法读取帧 {frame_id}")
        return

    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    # Module A: Detector
    detector.process(obs)
    if obs.cube_bbox is None:
        print(f"ERROR: 帧 {frame_id} 未检测到魔方")
        return
    xb, yb, wb, hb = obs.cube_bbox

    # Module B: Segmenter
    segmenter.process(obs)
    if obs.cube_mask is None:
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask
    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
                                      corners_2d=obs.corners_2d)

    # Hough lines
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, 40, 140)
    inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    min_len = max(20, int(min(wb, hb) * 1.0 / 8))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                            minLineLength=min_len, maxLineGap=12)
    hsegs = lines.reshape(-1, 4).astype(np.float64) if lines is not None else np.empty((0, 4))
    hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32) if len(hsegs) > 0 else np.array([], dtype=np.int32)

    # Module C: Pose
    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        hsegs if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox, obs.image_bgr, K,
        mahal_params_path=str(COLOR_STATS),
        w_center=1.0, w_corner=1.0, max_nfev=80,
        rvec0=None, tvec0=None,
    )
    if sol['rvec'] is None:
        print(f"ERROR: 帧 {frame_id} 位姿解算失败")
        return

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    # Module D: Color extraction
    synthesizer.process(obs)

    if obs.colors_array is None:
        print(f"ERROR: 帧 {frame_id} 颜色提取失败")
        return

    # 保存
    data = {
        'colors_array': list(obs.colors_array),
        'rvec': obs.rvec.copy() if obs.rvec is not None else None,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(data, f)

    print(f"Saved f{frame_id} data → {out_path}")
    print(f"  colors_array (前18): {data['colors_array'][:18]}")
    print(f"  rvec: {data['rvec'].flatten().round(4).tolist() if data['rvec'] is not None else None}")


if __name__ == "__main__":
    frame = int(sys.argv[1]) if len(sys.argv) > 1 else 196
    save_frame_data(frame)
