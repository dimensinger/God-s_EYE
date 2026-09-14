"""单帧诊断: 为 f440 生成 PKL + 诊断图 (使用简化后的 align_observed_to_standard)."""

import sys, pickle
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.utils.cube_model import (model_edges_3d, FACE_NORMALS, FACELET_TO_FACE,
                                    facelet_positions_with_morphology,
                                    facelet_uv_axes_with_morphology,
                                    project_facelet_polygon, visible_faces)
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.beam_core.visualizer import draw_unfolded_net, COLOR_BGR
from core.beam_core.beam_search import align_observed_to_standard, swap_d_rows

VIDEO = _ROOT.parent / "finaltest.MOV"
KP_MODEL = _ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _ROOT / "test" / "color_analysis" / "mahal_params.json"
OUT_DIR = _ROOT / "output" / "test3"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)
FRAME_ID = 440


def extract_frame():
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_ID)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {FRAME_ID} from {VIDEO}")
    return frame


def main():
    print(f"Loading frame {FRAME_ID} from {VIDEO}...")
    img_bgr = extract_frame()
    H, W = img_bgr.shape[:2]
    print(f"  size: {W}x{H}")

    # Modules A+B (YOLO)
    print("Loading YOLO models...")
    detector = YOLODetector(str(KP_MODEL))
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL))

    obs = FrameObservation(frame_id=FRAME_ID, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    print("Running A: detector...")
    detector.process(obs)
    print(f"  bbox={obs.cube_bbox is not None}, centers={len(obs.centers_2d) if obs.centers_2d is not None else 0}, "
          f"corners={len(obs.corners_2d) if obs.corners_2d is not None else 0}")

    print("Running B: segmenter...")
    segmenter.process(obs)
    print(f"  mask={obs.cube_mask is not None}")

    if obs.cube_bbox is None or obs.cube_mask is None:
        print("SKIP: no cube detected")
        return

    # Module C
    xb, yb, wb, hb = obs.cube_bbox
    centers_2d = obs.centers_2d
    corners_2d = obs.corners_2d
    cube_mask = obs.cube_mask

    # refine mask
    cube_mask_refined = refine_cube_mask(img_bgr, cube_mask, obs.cube_bbox, corners_2d)
    obs.cube_mask = cube_mask_refined

    # Hough lines
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(cube_mask_refined > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, 40, 140)
    inner = cv2.erode(cube_mask_refined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    min_len = max(20, int(min(wb, hb) * 1.0 / 8))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                            minLineLength=min_len, maxLineGap=12)
    if lines is None:
        hsegs = np.empty((0, 4), dtype=np.float64)
        hbuck = np.array([], dtype=np.int32)
    else:
        hsegs = lines.reshape(-1, 4).astype(np.float64)
        hbuck = np.array([line_angle_bucket(s) for s in hsegs], dtype=np.int32)

    print(f"Running C: solve_pose_color_aware (hough={len(hsegs)} lines)...")
    sol = solve_pose_color_aware(
        centers_2d, corners_2d,
        hsegs if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox, img_bgr, K,
        mahal_params_path=str(COLOR_STATS),
        w_center=1.0, w_corner=1.0, max_nfev=400,
        parallel_axes=False,
    )
    if sol['rvec'] is None:
        print("SKIP: pose solver failed")
        return

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']
    print(f"  axis={obs.axis}, theta1={obs.theta1_deg:.1f}, theta2={obs.theta2_deg:.1f}")
    cd = sol.get("centers_dict")
    if cd:
        print(f"  centers_dict: {{{', '.join(f'{k}:({v[0]:.0f},{v[1]:.0f})' for k,v in cd.items())}}}")

    # Module D
    print("Running D: BitboardSynthesizer...")
    synthesizer = BitboardSynthesizer(K)
    synthesizer.process(obs)
    if obs.colors_array is None:
        print("SKIP: color extraction failed")
        return

    n_known = sum(1 for c in obs.colors_array if c != 7)
    print(f"  known facelets: {n_known}/54")

    # Save PKL
    data = {
        'frame_id': obs.frame_id,
        'colors_array': list(obs.colors_array),
        'rvec': obs.rvec.copy(),
        'tvec': obs.tvec.copy(),
        'centers_2d': obs.centers_2d.copy(),
        'corners_2d': obs.corners_2d.copy(),
        'axis': obs.axis,
        'theta1_deg': obs.theta1_deg,
        'theta2_deg': obs.theta2_deg,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pkl_path = OUT_DIR / f"f{FRAME_ID}_data.pkl"
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"  PKL saved: {pkl_path}")

    # ── Diagnostic ──
    print("Drawing diagnostic...")
    _draw_diagnostic(obs, img_bgr, K)


def _draw_diagnostic(obs, img_bgr, K_mat):
    H, W = img_bgr.shape[:2]
    ann = img_bgr.copy()

    if obs.centers_2d is not None:
        for pt in obs.centers_2d:
            px, py = int(pt[0]), int(pt[1])
            cv2.circle(ann, (px, py), 10, (0, 0, 0), 2)
            cv2.circle(ann, (px, py), 8, (0, 255, 0), -1)

    if obs.corners_2d is not None:
        for pt in obs.corners_2d:
            px, py = int(pt[0]), int(pt[1])
            cv2.drawMarker(ann, (px, py), (0, 255, 255),
                           cv2.MARKER_DIAMOND, 10, 2)

    rv, tv = obs.rvec, obs.tvec
    ax = obs.axis or 'z'
    t1 = obs.theta1_deg or 0.0
    t2 = obs.theta2_deg or 0.0

    if rv is not None and tv is not None:
        try:
            edges_3d, normals_3d = model_edges_3d(ax, t1, t2)
            R_mat, _ = cv2.Rodrigues(rv)
            n_cam = normals_3d @ R_mat.T
            vis_idx = np.where(n_cam[:, 2] < -1e-3)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, rv, tv, K_mat, None)
                for (p1, p2) in pts_2d.reshape(-1, 2, 2).astype(int):
                    cv2.line(ann, tuple(p1), tuple(p2), (0, 0, 0), 2, cv2.LINE_AA)
        except Exception:
            pass

    if rv is not None and tv is not None and obs.colors_array is not None:
        try:
            positions = facelet_positions_with_morphology(ax, t1, t2)
            uv = facelet_uv_axes_with_morphology(ax, t1, t2)
            vis_faces_set = visible_faces(rv)
            R_mat2, _ = cv2.Rodrigues(rv)
            for i in range(54):
                face = FACELET_TO_FACE[i]
                if face not in vis_faces_set:
                    continue
                if (R_mat2 @ FACE_NORMALS[face])[2] >= -1e-3:
                    continue
                poly = project_facelet_polygon(
                    positions[i], uv[i, 0], uv[i, 1], rv, tv, K_mat)
                if poly is None:
                    continue
                cx = int(np.mean(poly[:, 0]))
                cy = int(np.mean(poly[:, 1]))
                cid = int(obs.colors_array[i])
                bgr = COLOR_BGR.get(cid, (100, 100, 100))
                cv2.circle(ann, (cx, cy), 28, (0, 0, 0), 2)
                cv2.circle(ann, (cx, cy), 26, bgr, -1)
                label = str(i)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
                cv2.putText(ann, label, (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
                cv2.putText(ann, label, (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        except Exception:
            pass

    n_known = sum(1 for c in obs.colors_array if c != 7)
    cv2.putText(ann, f"f{obs.frame_id}  known={n_known}/54  axis={ax}  t1={t1:.1f}  t2={t2:.1f}",
                (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ── Right panels: RAW + ALIGNED ──
    colors_list = list(obs.colors_array)
    raw_net = draw_unfolded_net(colors_list, title=f"f{obs.frame_id} RAW (body-frame)")
    aligned = swap_d_rows(align_observed_to_standard(colors_list))
    aligned_net = draw_unfolded_net(aligned, title="ALIGNED (standard)")

    target_w = 520
    right_panels = []
    for net in [raw_net, aligned_net]:
        nh, nw = net.shape[:2]
        scale = target_w / nw
        scaled = cv2.resize(net, (target_w, int(nh * scale)), interpolation=cv2.INTER_LANCZOS4)
        right_panels.append(scaled)

    gap = np.full((8, target_w, 3), 40, dtype=np.uint8)
    right = np.vstack([right_panels[0], gap, right_panels[1]])

    # Scale left panel to match right height
    rh = right.shape[0]
    lh = int(H * rh / W)
    left_scaled = cv2.resize(ann, (rh, lh)) if W > H else cv2.resize(ann, (int(W * rh / H), rh))

    if left_scaled.shape[0] < rh:
        left_scaled = cv2.copyMakeBorder(left_scaled, 0, rh - left_scaled.shape[0],
                                         0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    comparison = np.hstack([left_scaled, np.full((rh, 8, 3), 40, dtype=np.uint8), right])

    out_path = OUT_DIR / f"f{obs.frame_id}_diagnostic.jpg"
    cv2.imwrite(str(out_path), comparison)
    print(f"  saved: {out_path}")

    # Also print facelet grid for verification
    print("\nFacelet grid (ALIGNED):")
    faces = {'U': (0, 9), 'R': (9, 18), 'F': (18, 27),
             'D': (27, 36), 'L': (36, 45), 'B': (45, 54)}
    color_names = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '.'}
    for fname, (s, e) in faces.items():
        sl = [color_names[c] for c in aligned[s:e]]
        known = sum(1 for c in aligned[s:e] if c != 7)
        print(f"  {fname}: {' '.join(sl)}  ({known}/9)")


if __name__ == "__main__":
    main()
