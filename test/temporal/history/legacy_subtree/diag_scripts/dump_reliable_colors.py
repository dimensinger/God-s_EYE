"""Dump 3-panel diagnostic for every reliable frame (no beam search).

Usage:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
    python Vedio_beam_search/script/dump_reliable_colors.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

np.random.seed(42)

_PERCEPTION_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = _PERCEPTION_ROOT / "Vedio_beam_search"
sys.path.insert(0, str(_PERCEPTION_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT))

from beam_core.visualizer import draw_unfolded_net
from beam_core.beam_search import align_observed_to_standard, is_frame_reliable
from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.utils.cube_model import model_edges_3d
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.geometry_pnp_color import solve_pose_color_aware

# ── Config ────────────────────────────────────────────────────────────
VIDEO_PATH = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
OUT_DIR = _PROJECT_ROOT / "output" / "read_color"

KP_MODEL = _PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"

BASE_STEP = 3
MAX_FRAMES = 99999


def process_frame(frame_id, img_bgr, detector, segmenter, synthesizer, K,
                  mahal_params_path="", rvec0=None, tvec0=None):
    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr, image_gray=img_gray)

    detector.process(obs)
    if obs.cube_bbox is None:
        return obs, None, None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return obs, None, None

    segmenter.process(obs)
    if obs.cube_mask is None:
        xb, yb, wb, hb = obs.cube_bbox
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask

    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

    xb, yb, wb, hb = obs.cube_bbox
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, 40, 140)
    inner = cv2.erode(obs.cube_mask,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    min_len = max(20, int(min(wb, hb) * 1.0 / 8))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                            minLineLength=min_len, maxLineGap=12)
    if lines is None:
        hsegs = np.empty((0, 4), dtype=np.int32)
        hbuck = np.array([], dtype=np.int32)
    else:
        hsegs = lines.reshape(-1, 4)
        hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs],
                         dtype=np.int32)

    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        hsegs.astype(np.float64) if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox,
        obs.image_bgr, K,
        mahal_params_path=mahal_params_path,
        w_center=1.0, w_corner=1.0,
        max_nfev=80,
        rvec0=rvec0, tvec0=tvec0,
    )
    if sol['rvec'] is None:
        return obs, None, None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    synthesizer.process(obs)
    return obs, sol['rvec'].copy(), sol['tvec'].copy()


def draw_3panel(obs, K):
    """Draw 3-panel image: original / annotated / observed unfolded net."""
    panel_h = 400

    # Panel 1: Original
    p1 = obs.image_bgr.copy() if obs.image_bgr is not None else \
        np.full((480, 640, 3), 50, dtype=np.uint8)

    # Panel 2: Annotated
    p2 = obs.image_bgr.copy() if obs.image_bgr is not None else \
        np.full((480, 640, 3), 50, dtype=np.uint8)
    if obs.cube_mask is not None:
        overlay = np.zeros_like(p2)
        overlay[obs.cube_mask > 0] = (80, 120, 255)
        p2 = cv2.addWeighted(p2, 0.8, overlay, 0.2, 0)
    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(p2, (xb, yb), (xb + wb, yb + hb), (200, 200, 200), 2)
    if obs.centers_2d is not None:
        for pt in obs.centers_2d.astype(int):
            cv2.circle(p2, tuple(pt), 6, (0, 255, 0), 2)
    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            cv2.circle(p2, tuple(pt), 6, (255, 150, 0), 2)
    if obs.rvec is not None and K is not None:
        try:
            edges_3d, normals_3d = model_edges_3d(
                obs.axis or 'z', obs.theta1_deg or 0, obs.theta2_deg or 0)
            R_mat, _ = cv2.Rodrigues(obs.rvec)
            n_cam = normals_3d @ R_mat.T
            vis_idx = np.where(n_cam[:, 2] < -1e-3)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K, None)
                for (p1p, p2p) in pts_2d.reshape(-1, 2, 2).astype(int):
                    cv2.line(p2, tuple(p1p), tuple(p2p), (0, 0, 0), 1, cv2.LINE_AA)
        except Exception:
            pass

    font = cv2.FONT_HERSHEY_SIMPLEX
    n_centers = len(obs.centers_2d) if obs.centers_2d is not None else 0
    n_corners = len(obs.corners_2d) if obs.corners_2d is not None else 0
    info = [
        f"frame={obs.frame_id}",
        f"centers={n_centers} corners={n_corners}",
    ]
    if obs.theta1_deg is not None:
        info.append(f"theta=({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f})")
    info.append("reliable=YES")
    for j, txt in enumerate(info):
        cv2.putText(p2, txt, (15, 30 + j * 24), font, 0.5, (0, 0, 0), 3)
        cv2.putText(p2, txt, (15, 30 + j * 24), font, 0.5, (220, 220, 220), 1)

    # Panel 3: Observed unfolded net
    obs_colors = list(obs.colors_array) if obs.colors_array is not None else [7] * 54
    obs_aligned = align_observed_to_standard(obs_colors)
    obs_aligned[27:30], obs_aligned[33:36] = obs_aligned[33:36], obs_aligned[27:30]
    p3 = draw_unfolded_net(obs_aligned, title=f"Observed f{obs.frame_id} [RELIABLE]")

    def resize_to_h(img, h):
        ih, iw = img.shape[:2]
        return cv2.resize(img, (int(iw * h / ih), h))

    p1 = resize_to_h(p1, panel_h)
    p2 = resize_to_h(p2, panel_h)
    p3 = resize_to_h(p3, panel_h)

    return np.hstack([p1, p2, p3])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {OUT_DIR}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Video not found: {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    TOTAL_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {W}x{H}, {TOTAL_FRAMES} frames")
    cap.release()

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    print("Loading models...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(
        K=K,
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )
    print("Models loaded.")

    # ── Adaptive sampling + dump reliable frames ──
    print(f"\n{'='*60}")
    print(f"Sampling + dumping reliable frames (base_step={BASE_STEP})")
    print(f"{'='*60}")

    _prev_rvec = None
    _prev_tvec = None
    raw_frame_id = 0
    step = BASE_STEP
    max_skip = BASE_STEP * 2
    obs_count = 0
    reliable_count = 0

    cap = cv2.VideoCapture(VIDEO_PATH)
    t_start = time.time()

    while raw_frame_id < TOTAL_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, raw_frame_id)
        ret, img_bgr = cap.read()
        if not ret:
            break

        if raw_frame_id % step != 0:
            raw_frame_id += 1
            continue

        obs, cur_rvec, cur_tvec = process_frame(
            raw_frame_id, img_bgr, detector, segmenter, synthesizer, K,
            mahal_params_path=str(COLOR_STATS),
            rvec0=_prev_rvec, tvec0=_prev_tvec)

        raw_frame_id += 1
        obs_count += 1

        if cur_rvec is not None:
            _prev_rvec = cur_rvec
            _prev_tvec = cur_tvec
        else:
            _prev_rvec = None
            _prev_tvec = None

        if obs.rvec is not None and obs.colors_array is not None:
            reliable = is_frame_reliable(obs)
            if reliable:
                reliable_count += 1
                img = draw_3panel(obs, K)
                out_path = OUT_DIR / f"reliable_{reliable_count:04d}_f{obs.frame_id:04d}.jpg"
                cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                print(f"  f{obs.frame_id:04d} | RELIABLE #{reliable_count} | saved")
                step = BASE_STEP
            else:
                print(f"  f{obs.frame_id:04d} | SKIP | step={step}", end="")
                step += 1
                if step > max_skip:
                    step = BASE_STEP
                    print(" (forced)")
                else:
                    print()
        else:
            print(f"  f{obs.frame_id:04d} | FAIL | step={step}", end="")
            step += 1
            if step > max_skip:
                step = BASE_STEP
                print(" (forced)")
            else:
                print()

    cap.release()
    elapsed = time.time() - t_start
    print(f"\nDone: {reliable_count} reliable frames saved in {elapsed:.1f}s")
    print(f"Output: {OUT_DIR}/reliable_*_f*.jpg")


if __name__ == "__main__":
    main()
