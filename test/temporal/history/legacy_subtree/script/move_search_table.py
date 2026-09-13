"""C6-table beam search: each candidate carries its own 54-color array.

The C6 table stores 5.9M permutations (not colors). Each candidate's colors are
used as the indexing base: candidate_colors[states] projects all reachable states.
Candidates propagate forward independently, so frames far from S0 can be tracked.

  - Per frame: project 5.9M states from each candidate's colors → best matches
  - Forward: new_colors = projected_colors[best_idx] → next frame's candidate
  - Path: reconstruct_path(cur_idx, parents) → action sequence from root

Usage:
    python Vedio_beam_search/script/move_search_table.py

Prerequisite: run bfs_search.py first to generate the C6 table.
"""

import sys
import time
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / 'Vedio_beam_search'))

import cv2

from engine.cube_state import CubeStateEngine
from beam_core.beam_search import (
    align_observed_to_standard,
    compute_visible_facelets,
    swap_d_rows,
    UNKNOWN,
    GEO_FACE_OF_CENTER,
    FACE_START as GEO_FACE_START,
    VIRT_COLOR_TO_FACE,
)
from beam_core.visualizer import draw_unfolded_net, COLOR_BGR as VIS_COLOR_BGR
from table_query import (
    load_table,
    reconstruct_path,
)
from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.utils.cube_model import model_edges_3d, BASE_POSITIONS, FACE_NORMALS, FACELET_TO_FACE
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from interactive_review import launch_interactive_review

# ---------------------------------------------------------------------------
# Logger utility
# ---------------------------------------------------------------------------

class Logger:
    """Write to both stdout and log file."""
    def __init__(self, path: Path):
        self.f = open(path, 'w', encoding='utf-8')
    def write(self, msg):
        print(msg, end='', flush=True)
        self.f.write(msg)
    def close(self):
        self.f.close()

LOG: Logger = None  # initialized in main()

# ---------------------------------------------------------------------------
# Vectorized scoring
# ---------------------------------------------------------------------------

def score_all_states(states: np.ndarray, S0_colors: np.ndarray,
                     target: np.ndarray, visible: List[int]) -> np.ndarray:
    """Score all C6 states, returns (N,) int32 matched facelet count."""
    colors = S0_colors[states]
    vis_colors = colors[:, visible]
    vis_target = target[visible]
    matches = (vis_target != 7) & (vis_colors == vis_target)
    return matches.sum(axis=1).astype(np.int32)


def get_best_candidates(scores: np.ndarray) -> Tuple[int, np.ndarray]:
    """Returns (best_score, candidate_indices)."""
    best = int(scores.max())
    return best, np.where(scores == best)[0]


# ---------------------------------------------------------------------------
# Observation loading
# ---------------------------------------------------------------------------

def load_observation(pkl_dir: Path, frame_id: int):
    """Load and preprocess frame observation. Returns (target, visible, rvec).

    Key: target and visible must be in the same coordinate system (WCA Standard).
    align_observed_to_standard transforms body-frame → WCA std via Kabsch rotation,
    so visible must also pass through the same Kabsch/NN mapping.

    Prefers user-corrected pkl (f{id}_data_user.pkl).
    """
    # Prefer user-corrected version
    user_pkl = pkl_dir / f'f{frame_id}_data_user.pkl'
    pkl_path = user_pkl if user_pkl.exists() else pkl_dir / f'f{frame_id}_data.pkl'
    with open(pkl_path, 'rb') as f:
        obs = pickle.load(f)

    colors = obs['colors_array']

    # ── Compute geo_to_std for Kabsch transform ──
    # (same logic as in align_observed_to_standard)
    geo_to_std: Dict[str, str] = {}
    for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
        oc = colors[center_idx]
        if oc == UNKNOWN:
            continue
        std_face = VIRT_COLOR_TO_FACE.get(oc)
        if std_face is not None:
            geo_to_std[geo_face] = std_face

    rvec = obs.get('rvec')
    if rvec is not None:
        rvec = rvec.copy()
        rvec_ = rvec.reshape(3, 1).astype(np.float64)
        geo_visible = compute_visible_facelets(rvec_)
    else:
        geo_visible = [i for i, c in enumerate(colors) if c != UNKNOWN]

    # ── Color alignment ──
    aligned = swap_d_rows(align_observed_to_standard(colors))
    target = np.array(aligned, dtype=np.uint8)

    # ── Transform visible from geo to std coordinate system ──
    if len(geo_to_std) < 2:
        # Simple per-face remapping (matches <2 fallback in align_observed_to_standard)
        visible = []
        for vi in geo_visible:
            geo_face = FACELET_TO_FACE[vi]
            local_i = vi - GEO_FACE_START[geo_face]
            std_face = geo_to_std.get(geo_face)
            if std_face is not None:
                visible.append(GEO_FACE_START[std_face] + local_i)
        # No mapping: keep as-is (fill with known facelets from target)
        if not visible:
            visible = [i for i, c in enumerate(target) if c != UNKNOWN]
    else:
        # Kabsch rotation + NN matching: map each geo-visible facelet to std position
        geo_n, std_n = [], []
        for geo_f, std_f in geo_to_std.items():
            geo_n.append(FACE_NORMALS[geo_f])
            std_n.append(FACE_NORMALS[std_f])
        A = np.array(geo_n).T
        B = np.array(std_n).T
        M = B @ A.T
        U, _, Vt = np.linalg.svd(M)
        R_kab = U @ Vt
        if np.linalg.det(R_kab) < 0:
            Vt[-1, :] *= -1
            R_kab = U @ Vt

        rotated = (R_kab @ BASE_POSITIONS.T).T
        visible = []
        for vi in geo_visible:
            pos_rotated = rotated[vi]
            dists = np.sum((BASE_POSITIONS - pos_rotated) ** 2, axis=1)
            std_i = int(np.argmin(dists))
            visible.append(std_i)
        visible = sorted(set(visible))

    return target, visible, rvec


# ---------------------------------------------------------------------------
# Diagnostic image generation
# ---------------------------------------------------------------------------

def annotate_frame(cap, detector, segmenter, K, mahal_params_path,
                   frame_id, saved_rvec):
    """Read video frame → A→B→C → return annotated image (numpy BGR)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, img_bgr = cap.read()
    if not ret:
        return None

    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    # Module A
    detector.process(obs)
    if obs.cube_bbox is None:
        return img_bgr  # no detection, return original
    xb, yb, wb, hb = obs.cube_bbox

    # Module B
    segmenter.process(obs)
    if obs.cube_mask is None:
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask
    # nomask: don't refine

    # Module C (use pkl-saved rvec as initial value)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, 40, 140)
    inner = cv2.erode(obs.cube_mask,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    min_len = max(20, int(min(wb, hb) * 1.0 / 8))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                            minLineLength=min_len, maxLineGap=12)
    hsegs = lines.reshape(-1, 4).astype(np.float64) if lines is not None \
        else np.empty((0, 4))
    hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs],
                     dtype=np.int32) if len(hsegs) > 0 \
        else np.array([], dtype=np.int32)

    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        hsegs if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox, obs.image_bgr, K,
        mahal_params_path=mahal_params_path,
        w_center=1.0, w_corner=1.0, max_nfev=80,
        rvec0=saved_rvec, tvec0=None,
    )
    if sol['rvec'] is not None:
        obs.rvec = sol['rvec']
        obs.tvec = sol['tvec']
        obs.axis = sol.get('axis', 'z')
        obs.theta1_deg = sol['theta1_deg']
        obs.theta2_deg = sol['theta2_deg']
    else:
        obs.rvec = saved_rvec

    # ── Draw annotations ──
    ann = img_bgr.copy()

    # mask 叠加
    if obs.cube_mask is not None:
        overlay = np.zeros_like(ann)
        overlay[obs.cube_mask > 0] = (80, 120, 255)
        ann = cv2.addWeighted(ann, 0.8, overlay, 0.2, 0)

    # bbox
    if obs.cube_bbox is not None:
        cv2.rectangle(ann, (xb, yb), (xb + wb, yb + hb), (200, 200, 200), 2)

    # keypoints
    if obs.centers_2d is not None:
        for pt in obs.centers_2d.astype(int):
            cv2.circle(ann, tuple(pt), 6, (0, 255, 0), 2)
    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            cv2.circle(ann, tuple(pt), 6, (255, 150, 0), 2)

    # 模型边线投影
    if obs.rvec is not None and obs.tvec is not None:
        try:
            axis = obs.axis or 'z'
            t1 = obs.theta1_deg or 0
            t2 = obs.theta2_deg or 0
            edges_3d, normals_3d = model_edges_3d(axis, t1, t2)
            R_mat, _ = cv2.Rodrigues(obs.rvec)
            n_cam = normals_3d @ R_mat.T
            vis_idx = np.where(n_cam[:, 2] < -1e-3)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K, None)
                for (p1p, p2p) in pts_2d.reshape(-1, 2, 2).astype(int):
                    cv2.line(ann, tuple(p1p), tuple(p2p), (0, 0, 0), 1, cv2.LINE_AA)
        except Exception:
            pass  # projection failure is non-critical; silhouette just won't render

    # HUD
    font = cv2.FONT_HERSHEY_SIMPLEX
    n_centers = len(obs.centers_2d) if obs.centers_2d is not None else 0
    n_corners = len(obs.corners_2d) if obs.corners_2d is not None else 0
    info = [
        f"f{frame_id}",
        f"centers={n_centers} corners={n_corners}",
    ]
    if obs.theta1_deg is not None:
        info.append(f"theta=({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f})")
    for j, txt in enumerate(info):
        cv2.putText(ann, txt, (15, 30 + j * 24), font, 0.5, (0, 0, 0), 3)
        cv2.putText(ann, txt, (15, 30 + j * 24), font, 0.5, (220, 220, 220), 1)

    return ann


def save_diag_image(diag_dir, frame_id, target, best_score,
                    n_vis, candidates, diag_idx,
                    cap, detector, segmenter, K, mahal_params_path,
                    saved_rvec):
    """Generate diagnostic panel: annotated frame + observed unfold + candidate unfolds."""
    # ── Annotated video frame ──
    ann = annotate_frame(cap, detector, segmenter, K, mahal_params_path,
                         frame_id, saved_rvec)
    if ann is None:
        ann = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.putText(ann, "NO FRAME", (200, 250), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 255), 2)

    # ── Observed unfold ──
    obs_colors = list(target)
    obs_net = draw_unfolded_net(obs_colors, title=f"Observed f{frame_id}  score={best_score}/{n_vis}")

    # ── Top candidate unfolds ──
    candidate_nets = []
    shown = 0
    for c_colors, path, depth in sorted(candidates, key=lambda x: x[2])[:6]:
        cand_aligned = swap_d_rows(align_observed_to_standard(list(c_colors)))
        eff = ' '.join(a for a in path if a != 'None')
        cand_net = draw_unfolded_net(cand_aligned,
                                     title=f"#{shown} d={depth}  [{eff}]")
        candidate_nets.append(cand_net)
        shown += 1

    # ── Scale and stitch ──
    # Unify to same height (video frame scaled proportionally)
    panel_h = 480
    def resize_to_h(img, h):
        ih, iw = img.shape[:2]
        return cv2.resize(img, (int(iw * h / ih), h))

    ann = resize_to_h(ann, panel_h)
    obs_net = resize_to_h(obs_net, panel_h)

    # Candidates in a row
    if candidate_nets:
        cand_nets_resized = [resize_to_h(n, panel_h) for n in candidate_nets]
        cand_row = np.hstack(cand_nets_resized)
    else:
        cand_row = np.full((panel_h, 100, 3), 50, dtype=np.uint8)

    # Three rows: annotated frame | observed unfold | candidate unfolds
    max_w = max(ann.shape[1], obs_net.shape[1], cand_row.shape[1])
    def pad_to_width(img, w):
        if img.shape[1] < w:
            pad = np.full((img.shape[0], w - img.shape[1], 3), 50, dtype=np.uint8)
            return np.hstack([img, pad])
        return img

    panel = np.vstack([
        pad_to_width(ann, max_w),
        pad_to_width(obs_net, max_w),
        pad_to_width(cand_row, max_w),
    ])

    out_path = diag_dir / f"diag_{diag_idx:04d}_f{frame_id}.jpg"
    cv2.imwrite(str(out_path), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return out_path


# ---------------------------------------------------------------------------
# Table lookup helper
# ---------------------------------------------------------------------------

def _table_lookup(
    candidates: List[Tuple[np.ndarray, List[str], int]],
    states: np.ndarray,
    target: np.ndarray,
    visible: List[int],
    parents: np.ndarray,
    n_known: int,
) -> dict:
    """Per-candidate C6 table projection + path reconstruction + merge.

    Returns dict with keys: merged, num_cands, num_hits, t_proj, t_path, best_score.
    merged is a dict[bytes → (colors_array, path, depth)], keyed by colors bytes
    for dedup (shortest path kept).
    """
    num_cands = 0
    num_hits = 0
    t_proj = 0.0
    t_path = 0.0
    best_score_overall = -1
    merged: Dict[bytes, Tuple[np.ndarray, List[str], int]] = {}

    for prev_colors, prev_path, prev_depth in candidates:
        prev_colors = np.asarray(prev_colors, dtype=np.uint8)
        _t0 = time.perf_counter()
        colors = prev_colors[states]           # (N, 54)
        vis_colors = colors[:, visible]
        vis_target = target[visible]
        matches = (vis_target != 7) & (vis_colors == vis_target)
        scores = matches.sum(axis=1).astype(np.int32)
        c_best_score, c_indices = get_best_candidates(scores)
        t_proj += time.perf_counter() - _t0
        num_cands += 1

        if c_best_score > best_score_overall:
            best_score_overall = c_best_score

        if c_best_score < n_known:
            continue

        for cur_idx in c_indices:
            num_hits += 1
            _t1 = time.perf_counter()
            step_path = reconstruct_path(int(cur_idx), parents)
            t_path += time.perf_counter() - _t1
            step_dist = len([a for a in step_path if a != 'None'])
            new_colors = colors[int(cur_idx)].copy()
            full_path = prev_path + step_path
            full_depth = prev_depth + step_dist
            key = bytes(new_colors)
            if key not in merged or full_depth < merged[key][2]:
                merged[key] = (new_colors, full_path, full_depth)

    return {
        'merged': merged,
        'num_cands': num_cands,
        'num_hits': num_hits,
        't_proj': t_proj,
        't_path': t_path,
        'best_score': best_score_overall,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

S0_FRAME_ID = 150

def main():
    global LOG
    data_dir = Path(_ROOT) / 'Vedio_beam_search' / 'output' / 'test2'
    pkl_dir = data_dir / 'pkl'
    diag_dir = data_dir / 'diag'
    diag_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / 'move_search_table.log'
    LOG = Logger(log_path)

    # ── Load C6 table ──
    LOG.write(f"{'='*60}\nLoading C6 table...\n")
    t0 = time.perf_counter()
    states, parents, depths, index = load_table(data_dir)
    LOG.write(f"  {states.shape[0]:,} states, dtype={states.dtype}, "
              f"depth range=[{depths.min()}, {depths.max()}]\n"
              f"  parents: {parents.shape}, index: {len(index):,} entries "
              f"({time.perf_counter() - t0:.1f}s)\n")

    # ── Load S0 colors ──
    with open(pkl_dir / 'f150_data.pkl', 'rb') as f:
        f150 = pickle.load(f)
    st = CubeStateEngine()
    st.state_1 = f150['state_1']
    st.state_2 = f150['state_2']
    st.state_3 = f150['state_3']
    S0_colors = np.array(st.get_all_facelets(), dtype=np.uint8)
    LOG.write(f"S0 (f{S0_FRAME_ID}) colors: {list(S0_colors)}\n")

    # ── Init video + YOLO models (for diagnostic images) ──
    VIDEO = str(_ROOT.parent / "finaltest.MOV")
    KP_MODEL = str(_ROOT / "models" / "keypoint_detection" / "keydetection.pt")
    SEG_MODEL = str(_ROOT / "models" / "segmentation" / "seg_best.pt")
    COLOR_STATS = str(_ROOT / "test" / "color_analysis" / "mahal_params.json")
    K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

    cap = cv2.VideoCapture(VIDEO)
    detector = YOLODetector(KP_MODEL, conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(SEG_MODEL, conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(K)
    LOG.write(f"YOLO models loaded, video: {VIDEO}\n")

    # ── Frame list ──
    frames_path = data_dir / 'batch_frames.txt'
    if frames_path.exists():
        with open(frames_path, 'r') as f:
            frames = [int(x) for x in f.read().strip().split(',')]
        LOG.write(f"Frame list: {frames_path} ({len(frames)} frames)\n")
    else:
        frames = [187, 196, 198, 216]
        LOG.write(f"Frame list: default {frames}\n")

    # ── Beam search ──
    MAX_GAP = 50
    candidates: List[Tuple[np.ndarray, List[str], int]] = [(S0_colors.copy(), [], 0)]
    last_successful = S0_FRAME_ID
    stats: List[dict] = []
    skipped_frames: List[int] = []
    diag_idx = 0  # diagnostic image counter

    LOG.write(f"\n{'='*60}\n"
              f"Per-frame beam search: f{S0_FRAME_ID} → {len(frames)} frames (MAX_GAP={MAX_GAP})\n"
              f"{'='*60}\n")

    t_total = time.perf_counter()

    for fi, frame_id in enumerate(frames):
        gap = frame_id - last_successful
        t_step = time.perf_counter()

        # ── Load observation + score ──
        target, visible, saved_rvec = load_observation(pkl_dir, frame_id)
        t_score = time.perf_counter()
        scores = score_all_states(states, S0_colors, target, visible)
        best_score, cand_indices = get_best_candidates(scores)
        t_score_done = time.perf_counter()
        score_time = t_score_done - t_score
        n_cand = len(cand_indices)
        n_vis = len(visible)
        n_known = int((target[visible] != 7).sum())

        # Score distribution (top 5)
        top_scores = np.sort(scores)[-5:][::-1]
        score_dist = ', '.join(f"{s}" for s in top_scores)

        # ── Observation consistency check ──
        if n_known == 0 or best_score < n_known:
            reason = "No known facelets" if n_known == 0 else \
                f"{n_known - best_score} known facelets unmatched"
            LOG.write(
                f"\n{'─'*50}\n"
                f"f{frame_id:>4d}  ⚠  (#{fi}  gap={gap})  "
                f"Observation unreliable: best={best_score}/{n_known} known  "
                f"({reason})  skip\n"
                f"  Time: {time.perf_counter() - t_step:.2f}s\n"
            )
            skipped_frames.append(frame_id)
            if gap >= MAX_GAP:
                LOG.write(f"  ❌ gap={gap} >= {MAX_GAP}, triggering interactive review\n")
                result = launch_interactive_review(
                    frame_id, frames, pkl_dir,
                    cap, detector, segmenter, synthesizer, K, COLOR_STATS,
                    reason="max_gap",
                    last_successful=last_successful,
                    log=LOG,
                )
                if result['action'] == 'save':
                    LOG.write(f"  → User corrected, continuing with f{result['modified_frame_id']}\n")
                    last_successful = result['modified_frame_id'] or frame_id
                    # Reload corrected frame observation
                    target, visible, saved_rvec = load_observation(pkl_dir, last_successful)
                    colors = S0_colors[states]
                    vis_colors = colors[:, visible]
                    vis_target = target[visible]
                    matches = (vis_target != 7) & (vis_colors == vis_target)
                    scores = matches.sum(axis=1).astype(np.int32)
                    best_score, cand_indices = get_best_candidates(scores)
                    n_cand = len(cand_indices)
                    n_vis = len(visible)
                    n_known = int((vis_target != 7).sum())
                    candidates = [(colors[int(ci)].copy(), [], 0) for ci in cand_indices]
                    # Continue loop (gap reset to 0)
                    continue
                else:
                    LOG.write(f"  ❌ User exited, beam search terminated\n")
                    break
            stats.append({
                'frame': frame_id, 'idx': fi, 'gap': gap,
                'score': best_score, 'visible': n_vis,
                'num_cand': n_cand, 'cands': 0,
                'hits': 0, 'kept': 0,
                'time': time.perf_counter() - t_step, 'skipped': True,
            })
            continue

        # ── Case 1: Reliable frame but missing centers ──
        n_known_centers = sum(1 for idx in [4, 13, 22, 31, 40, 49] if target[idx] != 7)
        if n_known_centers <= 1:
            LOG.write(
                f"\n{'─'*50}\n"
                f"f{frame_id:>4d}  ⚠  (#{fi}  gap={gap})  "
                f"Reliable frame with only {n_known_centers} known centers, triggering interactive review\n"
            )
            result = launch_interactive_review(
                frame_id, frames, pkl_dir,
                cap, detector, segmenter, synthesizer, K, COLOR_STATS,
                reason="center_missing",
                last_successful=last_successful,
                log=LOG,
            )
            if result['action'] == 'save':
                LOG.write(f"  → User corrected f{result['modified_frame_id']}, re-scoring\n")
                modified_fid = result['modified_frame_id'] or frame_id
                target, visible, saved_rvec = load_observation(pkl_dir, modified_fid)
                scores = score_all_states(states, S0_colors, target, visible)
                best_score, cand_indices = get_best_candidates(scores)
                n_cand = len(cand_indices)
                n_vis = len(visible)
                n_known = int((target[visible] != 7).sum())
                n_known_centers = sum(1 for idx in [4, 13, 22, 31, 40, 49] if target[idx] != 7)
                LOG.write(f"  → After correction: best={best_score}/{n_known} known, "
                          f"centers={n_known_centers}/6\n")
                # Continue to table lookup
            elif result['action'] == 'skip':
                skipped_frames.append(frame_id)
                continue
            else:
                LOG.write(f"  ❌ User exited, beam search terminated\n")
                break

        # ── Table lookup: each candidate projects independently ──
        result = _table_lookup(candidates, states, target, visible, parents, n_known)
        merged = result['merged']
        num_cands = result['num_cands']
        num_hits = result['num_hits']
        t_proj = result['t_proj']
        t_path = result['t_path']
        best_score = max(best_score, result['best_score']) if result['best_score'] >= 0 else best_score

        t_step_done = time.perf_counter()
        step_time = t_step_done - t_step

        # ── Log ──
        if merged:
            candidates = [(colors, path, depth)
                          for colors, path, depth in merged.values()]
            last_successful = frame_id

            best = min(candidates, key=lambda x: x[2])
            eff = ' '.join(a for a in best[1] if a != 'None')
            depth_range = sorted(set(d for _, _, d in candidates))

            LOG.write(
                f"\n{'─'*50}\n"
                f"f{frame_id:>4d}  ✓  (#{fi}  gap={gap})  "
                f"score={best_score}/{n_vis}  cands={num_cands}  "
                f"hits={num_hits}  kept={len(candidates)}\n"
                f"  Score distribution: [{score_dist}]\n"
                f"  Timing — S0 screening: {score_time:.2f}s  "
                f"proj: {t_proj:.2f}s  path: {t_path:.3f}s  "
                f"|  total: {step_time:.2f}s\n"
                f"  Depth range: {depth_range}\n"
                f"  Shortest path[{best[2]} steps]: {eff}\n"
                f"  Full path: {' '.join(best[1])}\n"
            )

            stats.append({
                'frame': frame_id, 'idx': fi, 'gap': gap,
                'score': best_score, 'visible': n_vis,
                'num_cand': n_cand, 'cands': num_cands,
                'hits': num_hits, 'kept': len(candidates),
                'time': step_time, 'skipped': False,
                'depth_range': str(depth_range[:5]),
                'top_scores': top_scores.tolist()[:5],
            })

            # Generate diagnostic image
            diag_path = save_diag_image(
                diag_dir, frame_id, target,
                best_score, n_vis, candidates, diag_idx,
                cap, detector, segmenter, K, COLOR_STATS,
                saved_rvec)
            LOG.write(f"  Diag: {diag_path.name}\n")
            diag_idx += 1
        else:
            # ── Case 3: Zero table hits between frames ──
            LOG.write(
                f"\n{'─'*50}\n"
                f"f{frame_id:>4d}  ✗  (#{fi}  gap={gap})  "
                f"score={best_score}/{n_vis}  cand_frames={n_cand}  "
                f"cands={num_cands}  hits=0 → triggering interactive review\n"
                f"  Score distribution: [{score_dist}]\n"
            )
            result = launch_interactive_review(
                frame_id, frames, pkl_dir,
                cap, detector, segmenter, synthesizer, K, COLOR_STATS,
                reason="no_table_hit",
                last_successful=last_successful,
                log=LOG,
            )
            if result['action'] == 'save':
                LOG.write(f"  → User corrected f{result['modified_frame_id']}, reloading and re-scoring\n")
                modified_fid = result['modified_frame_id'] or frame_id
                target, visible, saved_rvec = load_observation(pkl_dir, modified_fid)
                scores = score_all_states(states, S0_colors, target, visible)
                best_score, cand_indices = get_best_candidates(scores)
                n_cand = len(cand_indices)
                n_vis = len(visible)
                n_known = int((target[visible] != 7).sum())
                # Re-run table lookup
                retry = _table_lookup(candidates, states, target, visible, parents, n_known)
                merged = retry['merged']
                if merged:
                    candidates = [(colors, path, depth) for colors, path, depth in merged.values()]
                    last_successful = modified_fid
                    LOG.write(f"  → After correction: {retry['num_cands']} cands, {retry['num_hits']} hits, "
                              f"{len(candidates)} kept  "
                              f"proj: {retry['t_proj']:.2f}s  path: {retry['t_path']:.3f}s\n")
                    # Continue with logging and diagnostic image
                    step_time = time.perf_counter() - t_step
                    best = min(candidates, key=lambda x: x[2])
                    eff = ' '.join(a for a in best[1] if a != 'None')
                    depth_range = sorted(set(d for _, _, d in candidates))
                    LOG.write(
                        f"  Depth range: {depth_range}\n"
                        f"  Shortest path[{best[2]} steps]: {eff}\n"
                        f"  Full path: {' '.join(best[1])}\n"
                    )
                    stats.append({
                        'frame': frame_id, 'idx': fi, 'gap': gap,
                        'score': retry['best_score'], 'visible': n_vis,
                        'num_cand': n_cand, 'cands': retry['num_cands'],
                        'hits': retry['num_hits'], 'kept': len(candidates),
                        'time': step_time, 'skipped': False,
                        'depth_range': str(depth_range[:5]),
                        'top_scores': top_scores.tolist()[:5],
                    })
                    diag_path = save_diag_image(
                        diag_dir, frame_id, target,
                        retry['best_score'], n_vis, candidates, diag_idx,
                        cap, detector, segmenter, K, COLOR_STATS,
                        saved_rvec)
                    LOG.write(f"  Diag: {diag_path.name}\n")
                    diag_idx += 1
                    continue  # retry succeeded, move to next frame
                else:
                    skipped_frames.append(frame_id)
                    LOG.write(f"  → Still no hits after correction, skipping\n")
            elif result['action'] == 'skip':
                skipped_frames.append(frame_id)
                LOG.write(f"  Time: {time.perf_counter() - t_step:.2f}s\n")
            else:
                LOG.write(f"  ❌ User exited, beam search terminated\n")
                break

            if gap >= MAX_GAP:
                LOG.write(f"  ❌ gap={gap} >= {MAX_GAP}, beam search failed\n")
                stats.append({
                    'frame': frame_id, 'idx': fi, 'gap': gap,
                    'score': best_score, 'visible': n_vis,
                    'num_cand': n_cand, 'cands': num_cands,
                    'hits': 0, 'kept': 0,
                    'time': step_time, 'skipped': True,
                })
                break
            stats.append({
                'frame': frame_id, 'idx': fi, 'gap': gap,
                'score': best_score, 'visible': n_vis,
                'num_cand': n_cand, 'cands': num_cands,
                'hits': 0, 'kept': 0,
                'time': step_time, 'skipped': True,
            })

        # Print progress to stderr every 10 frames
        if (fi + 1) % 10 == 0:
            n_ok = sum(1 for s in stats if not s.get('skipped'))
            print(f"  [{fi+1}/{len(frames)}] ok={n_ok} skip={len(skipped_frames)} "
                  f"last=f{last_successful}", file=sys.stderr, flush=True)

    # ══════════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════════
    total_time = time.perf_counter() - t0
    LOG.write(f"\n{'='*60}\n"
              f"Beam Search Summary ({total_time:.1f}s)\n"
              f"{'='*60}\n")

    header = (f"{'frm':>5s} {'#':>4s} {'gap':>4s} {'score':>5s} "
              f"{'cand':>5s} {'hits':>6s} {'kept':>5s} "
              f"{'time':>6s}")
    LOG.write(header + "\n" + "-" * len(header) + "\n")
    for s in stats:
        tag = " ⤉" if s.get('skipped') else ""
        LOG.write(
            f"f{s['frame']:>4d} {s['idx']:>4d} {s['gap']:>4d} "
            f"{s['score']:>3d}/{s['visible']:<3d}"
            f" {s['cands']:>5d} {s['hits']:>6d}"
            f" {s['kept']:>5d} {s['time']:>5.2f}s{tag}\n"
        )

    n_ok = sum(1 for s in stats if not s.get('skipped'))
    LOG.write(f"\nSuccessful frames: {n_ok}  Skipped frames: {len(skipped_frames)}  "
              f"Last successful: f{last_successful}\n")

    if skipped_frames:
        LOG.write(f"Skipped frame list: {skipped_frames}\n")

    # ── Final candidates ──
    if candidates and last_successful > S0_FRAME_ID:
        LOG.write(f"\nFinal (f{last_successful}) surviving candidates ({len(candidates)}):\n")
        shown = 0
        for colors, path, depth in sorted(candidates, key=lambda x: x[2]):
            eff = ' '.join([a for a in path if a != 'None'])
            full = ' '.join(path)
            LOG.write(f"  [{depth:>3d} steps]  {eff}\n")
            if len(path) > len([a for a in path if a != 'None']):
                LOG.write(f"         full: {full}\n")
            shown += 1
            if shown >= 30:
                LOG.write(f"  ... {len(candidates)} total\n")
                break

    LOG.write(f"\nLog: {log_path}\n")
    LOG.close()
    print(f"\nDone. Log: {log_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
