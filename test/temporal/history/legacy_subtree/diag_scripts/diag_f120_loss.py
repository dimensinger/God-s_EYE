"""诊断 f120: 逐轴对比 center/corner 重投影误差.

检查 y 轴方案是否真的低 loss, 还是 loss 计算有问题.
"""

import sys, time, math, json
from pathlib import Path
import cv2, numpy as np

_PERCEPTION_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PERCEPTION_ROOT))
sys.path.insert(0, str(_PERCEPTION_ROOT / "Vedio_beam_search"))

from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.utils.cube_model import (
    CENTERS_3D, CORNERS_3D_BASE, FACE_NORMALS,
    facelet_positions_with_morphology, calculate_keypoints,
    model_edges_3d,
)
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import (
    solve_pose_color_aware,
    identify_centers_by_color,
    coarse_pose_from_colored_centers,
    refine_pose_with_corners,
    refine_pose_per_axis,
)
from core.modules.geometry_pnp import line_angle_bucket

VIDEO_PATH = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
OUT_DIR = Path("/tmp/diag_f117_f120")
OUT_DIR.mkdir(parents=True, exist_ok=True)

KP_MODEL = _PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"

K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")

cap = cv2.VideoCapture(VIDEO_PATH)

raw_fid = 120
cap.set(cv2.CAP_PROP_POS_FRAMES, raw_fid)
ret, img_bgr = cap.read()
H, W = img_bgr.shape[:2]

obs = FrameObservation(frame_id=raw_fid, image_bgr=img_bgr,
                       image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

# Module A
detector.process(obs)

# Module B
segmenter.process(obs)
xb, yb, wb, hb = obs.cube_bbox
if obs.cube_mask is None:
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[yb:yb + hb, xb:xb + wb] = 255
    obs.cube_mask = mask
obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
                                  corners_2d=obs.corners_2d)

# Edge + Hough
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

print(f"f{raw_fid}: centers={len(obs.centers_2d)}, corners={len(obs.corners_2d)}, "
      f"Hough={len(hsegs)}")

# ── Step 1: color-aware coarse ──
centers_dict = identify_centers_by_color(
    img_bgr, obs.centers_2d, str(COLOR_STATS), verbose=True)
print(f"\ncenters_dict: {centers_dict}")

# Prior from f117 (hardcoded from earlier diag run)
rvec_f117 = np.array([[-1.8288], [-1.1131], [0.95317]], dtype=np.float64)
tvec_f117 = np.array([[-0.70266], [2.0088], [8.5054]], dtype=np.float64)

# refine with corners
rvec_init = rvec_f117.copy()
tvec_init = tvec_f117.copy()
if obs.corners_2d is not None and len(obs.corners_2d) >= 3:
    corner_refined = refine_pose_with_corners(
        rvec_init, tvec_init, obs.corners_2d, K, verbose=True)
    if corner_refined is not None:
        rvec_init, tvec_init = corner_refined
        print(f"\nCorner refined: rvec={rvec_init.flatten()}, tvec={tvec_init.flatten()}")

# ── Step 2: run z-axis and y-axis separately, get detailed costs ──
print(f"\n{'='*60}")
print(f"Per-axis LM comparison (verbose)")
print(f"{'='*60}")

for axis in ['z', 'y']:
    print(f"\n--- axis={axis} ---")
    result = refine_pose_per_axis(
        axis, rvec_init, tvec_init, centers_dict,
        obs.corners_2d, hsegs.astype(np.float64) if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox, K,
        w_center=1.0, w_corner=1.0, w_edge=1.0, w_bbox=0.5,
        max_nfev=80, verbose=True,
    )
    if result is None:
        print(f"  -> FAIL")
        continue

    rvec = result['rvec']
    tvec = result['tvec']
    t1 = result['theta1_deg']
    t2 = result['theta2_deg']

    print(f"\n  === Result: axis={axis} ===")
    print(f"  rvec={rvec.flatten()}")
    print(f"  tvec={tvec.flatten()}")
    print(f"  theta1={t1:.2f} deg, theta2={t2:.2f} deg")
    print(f"  total cost={result['cost']:.2f}")
    print(f"  center cost={result['cost_center']:.2f}")
    print(f"  corner cost={result['cost_corner']:.2f}")
    print(f"  edge cost={result['cost_edge']:.2f}")
    print(f"  bbox cost={result['cost_bbox']:.2f}")

    # Manual center reprojection check
    print(f"\n  === Manual center reprojection check ===")
    kps = calculate_keypoints(axis, math.radians(t1), math.radians(t2))
    center_color_keys = ['W', 'Y', 'G', 'B', 'R', 'O']  # White,Yellow,Green,Blue,Red,Orange
    centers_3d = np.array([kps['centers'][ck] for ck in center_color_keys], dtype=np.float64)

    R_mat, _ = cv2.Rodrigues(rvec)
    cam_centers = centers_3d @ R_mat.T + tvec.flatten()
    proj_2d, _ = cv2.projectPoints(centers_3d, rvec, tvec, K, None)
    proj_2d = proj_2d.reshape(-1, 2)

    print(f"  Projected center positions (image coords):")
    face_labels = ['W(白)', 'Y(黄)', 'G(绿)', 'B(蓝)', 'R(红)', 'O(橙)']
    for i, (pt, fl) in enumerate(zip(proj_2d, face_labels)):
        in_frame = (0 <= pt[0] < W and 0 <= pt[1] < H)
        print(f"    center[{i}] {fl}: ({pt[0]:.0f}, {pt[1]:.0f}) {'IN' if in_frame else 'OUT'}")

    # Distance to YOLO center detections
    if obs.centers_2d is not None:
        print(f"\n  Distances from projected centers to YOLO centers:")
        yolo_pts = obs.centers_2d.astype(np.float64)
        for i, pt in enumerate(proj_2d):
            dists = np.linalg.norm(yolo_pts - pt, axis=1)
            min_d = np.min(dists)
            min_idx = np.argmin(dists)
            print(f"    proj[{i}] ({pt[0]:.0f},{pt[1]:.0f}) -> "
                  f"nearest YOLO[{min_idx}] ({yolo_pts[min_idx][0]:.0f},{yolo_pts[min_idx][1]:.0f}) "
                  f"dist={min_d:.1f}px")

    # Also check: which face centers are visible (facing camera)
    face_norm_keys = ['U', 'D', 'F', 'B', 'R', 'L']
    n_cam = np.array([FACE_NORMALS[k] for k in face_norm_keys], dtype=np.float64)
    n_rot = n_cam @ R_mat.T
    visible_faces = [i for i in range(6) if n_rot[i, 2] < -1e-3]
    print(f"\n  Visible faces (nz<0): {[face_norm_keys[i] for i in visible_faces]}")

    # YOLO center positions
    print(f"\n  YOLO center positions:")
    for i, pt in enumerate(obs.centers_2d.astype(np.float64)):
        print(f"    YOLO[{i}]: ({pt[0]:.0f}, {pt[1]:.0f})")

    # Draw annotated image for this axis
    anno = img_bgr.copy()
    anno_small = cv2.resize(anno, (W//3, H//3))

    # Draw YOLO centers (green)
    for pt in obs.centers_2d.astype(int):
        cv2.circle(anno_small, (pt[0]//3, pt[1]//3), 5, (0, 255, 0), 2)

    # Draw projected centers (magenta cross)
    for pt in proj_2d.astype(int):
        pt_s = (pt[0]//3, pt[1]//3)
        cv2.drawMarker(anno_small, pt_s, (255, 0, 255), cv2.MARKER_CROSS, 10, 2)

    # Draw lines connecting them
    yolo_pts = obs.centers_2d.astype(np.float64)
    for pt in proj_2d:
        dists = np.linalg.norm(yolo_pts - pt, axis=1)
        min_idx = np.argmin(dists)
        ypt = yolo_pts[min_idx]
        cv2.line(anno_small, (int(pt[0]//3), int(pt[1]//3)),
                 (int(ypt[0]//3), int(ypt[1]//3)), (0, 255, 255), 2)

    # HUD
    info = [
        f"f{raw_fid} axis={axis}",
        f"theta=({t1:+.1f}, {t2:+.1f})",
        f"cost={result['cost']:.0f} (c={result['cost_center']:.0f} "
        f"k={result['cost_corner']:.0f} e={result['cost_edge']:.0f})",
    ]
    for j, txt in enumerate(info):
        cv2.putText(anno_small, txt, (10, 25+j*25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0,0,0), 3)
        cv2.putText(anno_small, txt, (10, 25+j*25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (220,220,220), 1)

    cv2.imwrite(str(OUT_DIR / f"f120_axis_{axis}.jpg"), anno_small,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"\n  Saved: {OUT_DIR}/f120_axis_{axis}.jpg")

cap.release()
print(f"\nDone.")
