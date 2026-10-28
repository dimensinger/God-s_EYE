"""Adaptive k-step Beam Search — Integration Demo.

Usage:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
    python Vedio_beam_search/script/demo_adaptive_beam.py
"""

import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

np.random.seed(42)

_PERCEPTION_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = _PERCEPTION_ROOT / "Vedio_beam_search"
sys.path.insert(0, str(_PERCEPTION_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT))

from beam_core.visualizer import draw_unfolded_net
from beam_core.beam_search import (
    run_beam_search_adaptive,
    align_observed_to_standard,
    is_frame_reliable,
)
from beam_core.state_sync import parse_scramble
from beam_core.cube_solver import CubeSolver
from engine.cube_state import CubeStateEngine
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
OUT_DIR = _PROJECT_ROOT / "output" / "test2"
SCRAMBLE = "L2 U B2 D' F2 D B2 D2 L' F' L B D2 F2 U' B2 D' F2 D'"

KP_MODEL = _PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"

COLOR_NAMES = {0: "W", 1: "Y", 2: "G", 3: "B", 4: "R", 5: "O", 7: "?"}

# Sampling params
BASE_STEP = 6
MAX_FRAMES = 30


def process_frame(frame_id, img_bgr, detector, segmenter, synthesizer, K,
                  mahal_params_path="", rvec0=None, tvec0=None, verbose=False):
    """Run A->B->C->D perception pipeline for a single frame."""
    t_start = time.perf_counter()

    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr, image_gray=img_gray)

    # Module A: YOLO keypoint detection
    t_a0 = time.perf_counter()
    detector.process(obs)
    t_a = time.perf_counter()
    if obs.cube_bbox is None:
        if verbose: print(f"  f{frame_id:04d} | A=detect={t_a-t_a0:.2f}s | NO CUBE")
        return obs, None, None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        if verbose: print(f"  f{frame_id:04d} | A=detect={t_a-t_a0:.2f}s | TINY BBOX")
        return obs, None, None

    # Module B: YOLO segmentation
    t_b0 = time.perf_counter()
    segmenter.process(obs)
    if obs.cube_mask is None:
        xb, yb, wb, hb = obs.cube_bbox
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask
    t_b1 = time.perf_counter()

    # Mask refinement
    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)
    t_b2 = time.perf_counter()

    # Edge detection + Hough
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
    t_c0 = time.perf_counter()

    # Module C: PnP pose solving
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
    t_c1 = time.perf_counter()
    if sol['rvec'] is None:
        if verbose: print(f"  f{frame_id:04d} | A={t_a-t_a0:.2f}s B={t_b2-t_b0:.2f}s C={t_c1-t_c0:.2f}s | PNP FAIL")
        return obs, None, None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    # Module D: Bitboard color synthesis
    t_d0 = time.perf_counter()
    synthesizer.process(obs)
    t_d1 = time.perf_counter()

    if verbose:
        total = t_d1 - t_start
        print(f"  f{frame_id:04d} | A={t_a-t_a0:.2f}s B={t_b2-t_b0:.2f}s "
              f"(seg={t_b1-t_b0:.2f}s mask={t_b2-t_b1:.2f}s) "
              f"C={t_c1-t_c0:.2f}s D={t_d1-t_d0:.2f}s | total={total:.2f}s")

    return obs, sol['rvec'].copy(), sol['tvec'].copy()


def draw_diagnostic_panel(obs, K, beam_candidates, k, N, reliable):
    """Draw 2x3 diagnostic grid for one frame.

    Top row: Original | Annotated | Observed unfolded
    Bottom row: Best solution | 2nd best | 3rd best
    """
    panel_h = 400
    font = cv2.FONT_HERSHEY_SIMPLEX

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

    # HUD
    n_centers = len(obs.centers_2d) if obs.centers_2d is not None else 0
    n_corners = len(obs.corners_2d) if obs.corners_2d is not None else 0
    info = [
        f"frame={obs.frame_id}",
        f"centers={n_centers} corners={n_corners}",
    ]
    if obs.theta1_deg is not None:
        info.append(f"theta=({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f})")
    info.append(f"reliable={'YES' if reliable else 'NO'}")
    if reliable and k > 0:
        info.append(f"k={k} N={N}")
    for j, txt in enumerate(info):
        cv2.putText(p2, txt, (15, 30 + j * 24), font, 0.5, (0, 0, 0), 3)
        cv2.putText(p2, txt, (15, 30 + j * 24), font, 0.5, (220, 220, 220), 1)

    # Panel 3: Observed unfolded net (3D model order → swap for visualizer)
    obs_colors = list(obs.colors_array) if obs.colors_array is not None else [7] * 54
    obs_aligned = align_observed_to_standard(obs_colors)
    obs_aligned[27:30], obs_aligned[33:36] = obs_aligned[33:36], obs_aligned[27:30]
    rel_str = "RELIABLE" if reliable else "UNRELIABLE"
    p3 = draw_unfolded_net(obs_aligned, title=f"Observed f{obs.frame_id} [{rel_str}]")

    # Panels 4-6: Top 3 beam candidates
    solution_panels = []
    rank_labels = ["1st", "2nd", "3rd"]
    for i in range(3):
        if i < len(beam_candidates):
            cand = beam_candidates[i]
            st = cand['state']
            colors = st.get_all_facelets() if hasattr(st, 'get_all_facelets') else [7] * 54
            colors = align_observed_to_standard(colors)
            src = cand.get('source_rank', 0)
            sc = cand.get('per_frame_score', 0.0)
            chain = cand.get('action_chain', [])
            chain_str = " ".join(chain) if chain else "None"
            title = f"{rank_labels[i]}: src{src} | k={k} N={N} | sc={sc:.1f} | [{chain_str}]"
            sol = draw_unfolded_net(colors, title=title)
        else:
            sol = np.full((480, 640, 3), 50, dtype=np.uint8)
            cv2.putText(sol, "No candidate", (20, 40), font, 0.6, (200, 200, 200), 1)
        solution_panels.append(sol)

    p4, p5, p6 = solution_panels

    def resize_to_h(img, h):
        ih, iw = img.shape[:2]
        return cv2.resize(img, (int(iw * h / ih), h))

    p1 = resize_to_h(p1, panel_h)
    p2 = resize_to_h(p2, panel_h)
    p3 = resize_to_h(p3, panel_h)
    p4 = resize_to_h(p4, panel_h)
    p5 = resize_to_h(p5, panel_h)
    p6 = resize_to_h(p6, panel_h)

    top_row = np.hstack([p1, p2, p3])
    bottom_row = np.hstack([p4, p5, p6])

    # Pad rows to same width
    max_w = max(top_row.shape[1], bottom_row.shape[1])
    if top_row.shape[1] < max_w:
        pad = np.full((top_row.shape[0], max_w - top_row.shape[1], 3), 50, dtype=np.uint8)
        top_row = np.hstack([top_row, pad])
    if bottom_row.shape[1] < max_w:
        pad = np.full((bottom_row.shape[0], max_w - bottom_row.shape[1], 3), 50, dtype=np.uint8)
        bottom_row = np.hstack([bottom_row, pad])

    return np.vstack([top_row, bottom_row])


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s", stream=sys.stdout)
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
    solver = CubeSolver()
    print(f"Models loaded | CubeSolver: {'OK' if solver.available else 'N/A'}")

    # Apply scramble to initial state
    initial_state = CubeStateEngine.solved()
    for move in parse_scramble(SCRAMBLE):
        initial_state.apply_move(move)
    print(f"Scramble: {SCRAMBLE}")

    # ── Adaptive sampling ──
    print(f"\n{'='*60}")
    print(f"Stage 1: Adaptive keyframe sampling (base_step={BASE_STEP})")
    print(f"{'='*60}")

    _prev_rvec = None
    _prev_tvec = None
    observations = []
    raw_frame_id = 100
    prev_solved_id = -999  # previous frame_id that had a valid pose
    step = BASE_STEP
    max_skip = BASE_STEP * 2

    cap = cv2.VideoCapture(VIDEO_PATH)
    t_start = time.time()

    while len(observations) < MAX_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, raw_frame_id)
        ret, img_bgr = cap.read()
        if not ret:
            break

        if raw_frame_id % step != 0:
            raw_frame_id += 1
            continue

        # Only pass prior if gap to last solved frame is <= 1
        gap = raw_frame_id - prev_solved_id
        _r0 = _prev_rvec if gap <= 1 else None
        _t0 = _prev_tvec if gap <= 1 else None

        obs, cur_rvec, cur_tvec = process_frame(
            raw_frame_id, img_bgr, detector, segmenter, synthesizer, K,
            mahal_params_path=str(COLOR_STATS),
            rvec0=_r0, tvec0=_t0, verbose=True)

        raw_frame_id += 1

        if cur_rvec is not None:
            _prev_rvec = cur_rvec
            _prev_tvec = cur_tvec
            prev_solved_id = raw_frame_id - 1
        else:
            _prev_rvec = None
            _prev_tvec = None

        if obs.rvec is not None and obs.colors_array is not None:
            reliable = is_frame_reliable(obs)
            status = "OK" if reliable else "SKIP"
            if reliable or len(observations) == 0:
                observations.append(obs)
                step = BASE_STEP
            else:
                step += 1
                if step > max_skip:
                    observations.append(obs)
                    step = BASE_STEP
            print(f"  f{raw_frame_id-1:04d} | {status} | "
                  f"centers={len(obs.centers_2d) if obs.centers_2d is not None else 0} "
                  f"corners={len(obs.corners_2d) if obs.corners_2d is not None else 0} | "
                  f"step={step}")
        else:
            obs.frame_id = raw_frame_id - 1
            observations.append(obs)
            step += 1
            print(f"  f{raw_frame_id-1:04d} | FAIL | step={step}")

    cap.release()
    elapsed_sample = time.time() - t_start
    print(f"\nSampling done: {len(observations)} frames in {elapsed_sample:.1f}s")

    # ── Save f150 / f187 data for move_search benchmark ──
    import pickle as _pickle
    _f150_obs = None
    _f187_obs = None
    for _obs in observations:
        if getattr(_obs, 'frame_id', None) == 150:
            _f150_obs = _obs
        if getattr(_obs, 'frame_id', None) == 187:
            _f187_obs = _obs

    if _f150_obs is not None:
        _f150_data = {
            'state_1': initial_state.state_1,
            'state_2': initial_state.state_2,
            'state_3': initial_state.state_3,
            'thetas': list(initial_state.thetas),
            'colors_array': list(_f150_obs.colors_array) if _f150_obs.colors_array is not None else [7]*54,
            'rvec': _f150_obs.rvec.copy() if _f150_obs.rvec is not None else None,
        }
        _path = OUT_DIR / 'f150_data.pkl'
        with open(_path, 'wb') as _f:
            _pickle.dump(_f150_data, _f)
        print(f"Saved f150 data → {_path}")

    if _f187_obs is not None:
        _f187_data = {
            'colors_array': list(_f187_obs.colors_array) if _f187_obs.colors_array is not None else [7]*54,
            'rvec': _f187_obs.rvec.copy() if _f187_obs.rvec is not None else None,
        }
        _path = OUT_DIR / 'f187_data.pkl'
        with open(_path, 'wb') as _f:
            _pickle.dump(_f187_data, _f)
        print(f"Saved f187 data → {_path}")

    # ── Adaptive beam search ──
    print(f"\n{'='*60}")
    print(f"Stage 2: Adaptive k-step beam search")
    print(f"{'='*60}")

    t_start = time.time()
    result = run_beam_search_adaptive(
        observations,
        initial_state,
        K=K,
        beam_width=3,
        base_step=BASE_STEP,
        verbose=True,
        solver=solver,
        red_orange_tolerance=True,
    )
    elapsed_search = time.time() - t_start

    # ── Results ──
    print(f"\n{'='*60}")
    print(f"Results")
    print(f"{'='*60}")
    print(f"Search time: {elapsed_search:.1f}s")
    print(f"Total expansions: {result.total_expansions}")
    print(f"Peak branching: {result.peak_branching}")
    print(f"Reliable frames: {result.reliable_frame_count}")
    print(f"Fallback triggered: {result.fallback_triggered}")
    if result.execution_error:
        print(f"Error: {result.execution_error}")
    print(f"\nAction queue ({len(result.action_queue)} steps):")
    print(f"  {' '.join(result.action_queue) if result.action_queue else '(empty)'}")

    # ── Generate diagnostic images ──
    print(f"\nGenerating diagnostic images...")
    move_history: List[str] = []

    # Build frame_id → beam entry mapping from reliable_beam_history
    reliable_beam_map: Dict[int, dict] = {}
    for entry in result.reliable_beam_history:
        reliable_beam_map[entry['frame_id']] = entry

    last_beam_entry: Optional[dict] = None
    last_k, last_N = 0, 0

    for i, obs in enumerate(observations):
        fid = getattr(obs, 'frame_id', None)
        reliable = is_frame_reliable(obs)

        if fid is not None and fid in reliable_beam_map:
            beam_entry = reliable_beam_map[fid]
            last_beam_entry = beam_entry
            k = beam_entry['k']
            N = beam_entry['N']
            last_k, last_N = k, N
            # Track best candidate's action for move history
            candidates = beam_entry['candidates']
            if candidates:
                best = candidates[0]
                act = best.get('action')
                if act and act != "None":
                    if not move_history or act != move_history[-1]:
                        move_history.append(act)
        elif last_beam_entry is not None:
            beam_entry = last_beam_entry
            k, N = 0, 0  # 不可靠帧无新展开
        else:
            beam_entry = None
            k, N = 0, 0

        candidates = beam_entry['candidates'] if beam_entry else []
        diag = draw_diagnostic_panel(obs, K, candidates, k, N, reliable)
        out_path = OUT_DIR / f"diag_{i:04d}_f{obs.frame_id}.jpg"
        cv2.imwrite(str(out_path), diag, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    print(f"Diagnostics: {OUT_DIR}/diag_*.jpg ({len(observations)} images)")
    print(f"Aligned move history: {' '.join(move_history) if move_history else '(empty)'}")

    # ── Summary ──
    total_elapsed = elapsed_sample + elapsed_search
    print(f"\n{'='*60}")
    print(f"Done | sampling {elapsed_sample:.1f}s + search {elapsed_search:.1f}s"
          f" = {total_elapsed:.1f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
