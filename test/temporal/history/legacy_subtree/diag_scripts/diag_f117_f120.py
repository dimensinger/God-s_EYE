"""对比 f117 和 f120 的检测/姿态/颜色差异."""

import sys, time
from pathlib import Path
import cv2, numpy as np

_PERCEPTION_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PERCEPTION_ROOT))
sys.path.insert(0, str(_PERCEPTION_ROOT / "Vedio_beam_search"))

from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.utils.cube_model import model_edges_3d, CENTERS_3D, BASE_POSITIONS
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.modules.geometry_pnp import line_angle_bucket
from beam_core.beam_search import align_observed_to_standard, score_state
from beam_core.visualizer import draw_unfolded_net
from engine.cube_state import CubeStateEngine
from beam_core.state_sync import parse_scramble

VIDEO_PATH = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
OUT_DIR = Path("/tmp/diag_f117_f120")
OUT_DIR.mkdir(parents=True, exist_ok=True)

KP_MODEL = _PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"
SCRAMBLE = "L2 U B2 D' F2 D B2 D2 L' F' L B D2 F2 U' B2 D' F2 D'"

K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)
initial_state = CubeStateEngine.solved()
for move in parse_scramble(SCRAMBLE):
    initial_state.apply_move(move)

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
synthesizer = BitboardSynthesizer(K=K, color_stats_path=str(COLOR_STATS))

cap = cv2.VideoCapture(VIDEO_PATH)

for raw_fid in [117, 120]:
    print(f"\n{'='*70}")
    print(f"FRAME {raw_fid}")
    print(f"{'='*70}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, raw_fid)
    ret, img_bgr = cap.read()
    if not ret:
        print(f"  Cannot read frame {raw_fid}")
        continue

    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=raw_fid, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    # Module A
    t0 = time.perf_counter()
    detector.process(obs)
    tA = time.perf_counter() - t0
    print(f"\n[A] YOLO detect: {tA:.2f}s")
    print(f"    cube_bbox: {obs.cube_bbox}")
    print(f"    centers_2d ({len(obs.centers_2d) if obs.centers_2d is not None else 0}):")
    if obs.centers_2d is not None:
        for i, pt in enumerate(obs.centers_2d):
            print(f"      c{i}: ({pt[0]:.1f}, {pt[1]:.1f})")
    print(f"    corners_2d ({len(obs.corners_2d) if obs.corners_2d is not None else 0}):")
    if obs.corners_2d is not None:
        for i, pt in enumerate(obs.corners_2d):
            print(f"      v{i}: ({pt[0]:.1f}, {pt[1]:.1f})")

    # Module B
    t0 = time.perf_counter()
    segmenter.process(obs)
    if obs.cube_mask is None:
        xb, yb, wb, hb = obs.cube_bbox
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask
    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
                                      corners_2d=obs.corners_2d)

    # Edge + Hough
    xb, yb, wb, hb = obs.cube_bbox
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, 40, 140)
    inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    min_len = max(20, int(min(wb, hb) * 1.0 / 8))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=25,
                            minLineLength=min_len, maxLineGap=12)
    if lines is None:
        hsegs = np.empty((0, 4), dtype=np.int32)
        hbuck = np.array([], dtype=np.int32)
    else:
        hsegs = lines.reshape(-1, 4)
        hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32)
    tB = time.perf_counter() - t0
    print(f"\n[B] Seg+Mask+Hough: {tB:.2f}s")
    print(f"    Hough lines: {len(hsegs)}")
    print(f"    cube_mask non-zero: {np.count_nonzero(obs.cube_mask)}")

    # Module C
    t0 = time.perf_counter()
    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        hsegs.astype(np.float64) if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox,
        obs.image_bgr, K,
        mahal_params_path=str(COLOR_STATS),
        w_center=1.0, w_corner=1.0, max_nfev=80,
        rvec0=None, tvec0=None,
    )
    tC = time.perf_counter() - t0
    print(f"\n[C] PnP: {tC:.2f}s")
    print(f"    rvec: {sol['rvec'].ravel() if sol['rvec'] is not None else 'None'}")
    print(f"    tvec: {sol['tvec'].ravel() if sol['tvec'] is not None else 'None'}")
    print(f"    theta1: {sol.get('theta1_deg')}, theta2: {sol.get('theta2_deg')}")
    print(f"    axis: {sol.get('axis')}")
    print(f"    nfev: {sol.get('nfev')}")
    print(f"    cost: {sol.get('cost')}")

    if sol['rvec'] is not None:
        obs.rvec = sol['rvec']
        obs.tvec = sol['tvec']
        obs.axis = sol.get('axis', 'z')
        obs.theta1_deg = sol['theta1_deg']
        obs.theta2_deg = sol['theta2_deg']

    # Module D
    t0 = time.perf_counter()
    synthesizer.process(obs)
    tD = time.perf_counter() - t0
    print(f"\n[D] Color synth: {tD:.2f}s")
    print(f"    colors_array non-UNKNOWN: {sum(1 for c in obs.colors_array if c != 7)}")

    # Check which facelets got colors
    unknown_indices = [i for i, c in enumerate(obs.colors_array) if c == 7]
    print(f"    UNKNOWN facelet indices ({len(unknown_indices)}): {unknown_indices}")

    # Score against scrambled initial state
    obs_aligned = align_observed_to_standard(list(obs.colors_array))
    obs_aligned[27:30], obs_aligned[33:36] = obs_aligned[33:36], obs_aligned[27:30]
    logical = initial_state.get_all_facelets()

    visible = [i for i in range(54) if obs_aligned[i] != 7]
    print(f"    visible facelets: {len(visible)}")

    matches = sum(1 for i in visible if obs_aligned[i] == logical[i])
    mismatches = [(i, obs_aligned[i], logical[i]) for i in visible if obs_aligned[i] != logical[i]]
    print(f"    matches vs initial: {matches}/{len(visible)} ({100*matches/max(1,len(visible)):.0f}%)")
    if mismatches:
        print(f"    mismatches (idx/obs/true): {mismatches[:20]}")

    # Draw annotated overlay
    anno = img_bgr.copy()
    if obs.cube_mask is not None:
        overlay = np.zeros_like(anno)
        overlay[obs.cube_mask > 0] = (80, 120, 255)
        anno = cv2.addWeighted(anno, 0.75, overlay, 0.25, 0)
    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(anno, (xb, yb), (xb+wb, yb+hb), (200, 200, 200), 3)
    if obs.centers_2d is not None:
        for pt in obs.centers_2d.astype(int):
            cv2.circle(anno, tuple(pt), 10, (0, 255, 0), 3)
            cv2.circle(anno, tuple(pt), 12, (0, 0, 0), 1)
    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            cv2.circle(anno, tuple(pt), 10, (255, 150, 0), 3)
            cv2.circle(anno, tuple(pt), 12, (0, 0, 0), 1)

    # Reproject edges
    if sol['rvec'] is not None:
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
                    cv2.line(anno, tuple(p1p), tuple(p2p), (255, 255, 255), 2, cv2.LINE_AA)

            # Reproject center facelets (3D points)
            centers_3d = np.array([CENTERS_3D[k] for k in sorted(CENTERS_3D.keys())], dtype=np.float32)
            cproj, _ = cv2.projectPoints(centers_3d, obs.rvec, obs.tvec, K, None)
            for pt in cproj.reshape(-1, 2).astype(int):
                cv2.drawMarker(anno, tuple(pt), (255, 0, 255), cv2.MARKER_CROSS, 15, 2)
        except Exception as e:
            print(f"    reproject error: {e}")

    # HUD
    info = [
        f"f{raw_fid} centers={len(obs.centers_2d) if obs.centers_2d is not None else 0}",
        f"corners={len(obs.corners_2d) if obs.corners_2d is not None else 0}",
        f"theta=({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f})" if obs.theta1_deg is not None else "theta=N/A",
        f"rvec={np.round(sol['rvec'].ravel(), 2)}" if sol['rvec'] is not None else "rvec=N/A",
    ]
    for j, txt in enumerate(info):
        cv2.putText(anno, txt, (20, 50 + j*40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 4)
        cv2.putText(anno, txt, (20, 50 + j*40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220,220,220), 2)

    anno_small = cv2.resize(anno, (anno.shape[1]//2, anno.shape[0]//2))
    cv2.imwrite(str(OUT_DIR / f"f{raw_fid}_annotated.jpg"), anno_small, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # Unfolded net
    colors = list(obs.colors_array)
    obs_aligned = align_observed_to_standard(colors)
    obs_aligned[27:30], obs_aligned[33:36] = obs_aligned[33:36], obs_aligned[27:30]
    net = draw_unfolded_net(obs_aligned, title=f"Observed f{raw_fid} [{len(visible)} visible]")
    cv2.imwrite(str(OUT_DIR / f"f{raw_fid}_unfolded.jpg"), net, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    print(f"\n  -> Saved: {OUT_DIR / f'f{raw_fid}_annotated.jpg'}")
    print(f"  -> Saved: {OUT_DIR / f'f{raw_fid}_unfolded.jpg'}")

cap.release()
print(f"\nDone. Output: {OUT_DIR}")
