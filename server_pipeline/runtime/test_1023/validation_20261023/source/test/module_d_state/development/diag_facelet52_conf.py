"""诊断 facelet 52 的颜色可信度：采样像素数、Lab值、到各颜色椭球中心的马氏距离"""
import sys
from pathlib import Path
import cv2, numpy as np
import json

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
except ImportError:
    pass

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.module_d_state.bitboard_synthesizer import (
    COLOR_NAMES, get_lab_image, sample_facelet_masked,
    global_color_assignment, FACELET_TO_FACE, FACE_NORMALS,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, VISIBILITY_NZ_THRESHOLD, _load_mahal_params,
)
from core.shared import camera_matrix, refine_cube_mask

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VIDEO_PATH = PROJECT_ROOT / "test/label_color.MOV"
COLOR_STATS = PROJECT_ROOT / "test/module_d_state/development/color_analysis/mahal_params.json"

cap = cv2.VideoCapture(str(VIDEO_PATH))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")

frame_idx = 2400
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ret, img_bgr = cap.read()
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
obs = FrameObservation(frame_id=frame_idx, image_bgr=img_bgr, image_gray=img_gray)

detector.process(obs)
segmenter.process(obs)
obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

# Hough
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
edges = cv2.Canny(masked_gray, 40, 140)
inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
edges[inner == 0] = 0
x, y, wb, hb = obs.cube_bbox
min_len = max(20, int(min(wb, hb) * 1.0 / 8))
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=25,
                        minLineLength=min_len, maxLineGap=12)
if lines is None:
    hough_segs = np.empty((0, 4), dtype=np.int32)
    hough_buckets = np.array([], dtype=np.int32)
else:
    hough_segs = lines.reshape(-1, 4)
    hough_buckets = np.array([line_angle_bucket(s.astype(np.float64)) for s in hough_segs], dtype=np.int32)

sol = solve_pose_v1(
    obs.centers_2d, obs.corners_2d,
    hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
    hough_buckets if len(hough_buckets) > 0 else None,
    obs.cube_bbox, K,
    n_candidates=200, top_k=12, max_nfev=100,
    w_center=0.5, w_corner=1.0, w_bbox=0.5,
)

rvec, tvec = sol['rvec'], sol['tvec']
theta1, theta2 = sol['theta1_deg'], sol['theta2_deg']
print(f"theta=({theta1:.2f}, {theta2:.2f})")

R_mat, _ = cv2.Rodrigues(rvec)
positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)

img_lab = get_lab_image(img_bgr)
cube_mask = obs.cube_mask
mahal_stats = _load_mahal_params(str(COLOR_STATS)) if COLOR_STATS.exists() else None

# -------- 计算每个面元的采样像素数、Lab值、马氏距离 --------
print(f"\n{'ID':>4s} {'face':>5s} {'eff_nz':>8s} {'n_px':>6s} {'Lab':>18s} {'assigned':>10s} {'mahal_d':>9s} {'locked?':>8s}")
print("-" * 90)

facelet_data = []

for i in range(54):
    face = FACELET_TO_FACE[i]
    n_cam = R_mat @ FACE_NORMALS[face]
    p_cam = R_mat @ positions[i] + tvec.reshape(3)
    v_dir = -p_cam / np.linalg.norm(p_cam)
    eff_nz = float(np.dot(n_cam, v_dir))

    if eff_nz <= VISIBILITY_NZ_THRESHOLD:
        facelet_data.append((i, face, eff_nz, 0, None, None, None, None, False))
        continue

    poly = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)
    if poly is None:
        facelet_data.append((i, face, eff_nz, 0, None, None, None, None, False))
        continue

    # 计算采样像素数
    pm = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(pm, [np.int32(poly)], 255)
    poly_area = cv2.countNonZero(pm)
    if cube_mask is not None:
        inter = cv2.bitwise_and(pm, cube_mask)
        mask_px = cv2.countNonZero(inter)
        if mask_px < 0.15 * poly_area:
            facelet_data.append((i, face, eff_nz, 0, None, None, None, None, False))
            continue
    else:
        mask_px = poly_area

    color_lab, conf, spx, _raw = sample_facelet_masked(img_bgr, img_lab, poly, cube_mask, mahal_stats=mahal_stats)
    n_px = spx.shape[0] if spx is not None else 0
    if n_px == 0 or np.all(color_lab == 0):
        facelet_data.append((i, face, eff_nz, n_px, None, None, None, None, False))
        continue

    # 马氏距离到各颜色
    mahal_dists = {}
    if mahal_stats is not None:
        for cid, st in mahal_stats.items():
            d = np.sqrt(max(0, (color_lab - st["center"]).T @ st["inv_cov"] @ (color_lab - st["center"])))
            mahal_dists[cid] = d

    facelet_data.append((i, face, eff_nz, n_px, color_lab, conf, mahal_dists, None, False))

# 跑 global_color_assignment 获取最终分配
positions_all = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes_all = facelet_uv_axes_with_morphology('z', theta1, theta2)

vis_mask = np.zeros(54, dtype=bool)
for i in range(54):
    face = FACELET_TO_FACE[i]
    n_cam = R_mat @ FACE_NORMALS[face]
    p_cam = R_mat @ positions_all[i] + tvec.reshape(3)
    v_dir = -p_cam / np.linalg.norm(p_cam)
    eff_nz = float(np.dot(n_cam, v_dir))
    if eff_nz > VISIBILITY_NZ_THRESHOLD:
        vis_mask[i] = True

polys = [None] * 54
for i in range(54):
    if vis_mask[i]:
        polys[i] = project_facelet_polygon(positions_all[i], uv_axes_all[i,0], uv_axes_all[i,1], rvec, tvec, K)

flab = np.zeros((54, 3), dtype=np.float32)
confs = np.zeros(54, dtype=np.float32)
vmask = np.zeros(54, dtype=bool)

for i in range(54):
    if not vis_mask[i] or polys[i] is None:
        continue
    poly = polys[i]
    if cube_mask is not None:
        poly_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
        poly_area = cv2.countNonZero(poly_mask)
        if poly_area == 0:
            continue
        inter = cv2.bitwise_and(poly_mask, cube_mask)
        if cv2.countNonZero(inter) < 0.15 * poly_area:
            continue
        cx_p = int(np.mean(poly[:, 0]))
        cy_p = int(np.mean(poly[:, 1]))
        if not (0 <= cx_p < W and 0 <= cy_p < H and cube_mask[cy_p, cx_p] > 0):
            continue
    color_lab, conf, spx, _raw = sample_facelet_masked(img_bgr, img_lab, poly, cube_mask, mahal_stats=mahal_stats)
    flab[i] = color_lab
    confs[i] = conf
    vmask[i] = True

final_vis = vis_mask & vmask
assigned, _, _, _ = global_color_assignment(flab, final_vis, confs, mahal_stats=mahal_stats)

# 更新分配结果
facelet_data_updated = []
for item in facelet_data:
    i, face, eff_nz, n_px, color_lab, conf, mahal_dists, _, _ = item
    assigned_color = assigned[i]
    facelet_data_updated.append((i, face, eff_nz, n_px, color_lab, conf, mahal_dists, assigned_color))

# -------- 打印表格 --------
print(f"\n{'ID':>4s} {'face':>5s} {'eff_nz':>8s} {'n_px':>6s} {'Lab':>18s} {'assigned':>10s} {'m_d(assgn)':>11s} {'m_d(min)':>9s} {'r90?':>6s}")
print("-" * 100)

for item in facelet_data_updated:
    i, face, eff_nz, n_px, color_lab, conf, mahal_dists, assigned_color = item
    if n_px == 0:
        print(f"{i:4d} {face:>5s} {eff_nz:+8.4f} {n_px:6d} {'-':>18s} {'UNKNOWN':>10s} {'-':>11s} {'-':>9s} {'-':>6s}")
        continue

    lab_str = f"({color_lab[0]:.0f},{color_lab[1]:.0f},{color_lab[2]:.0f})"
    assigned_name = COLOR_NAMES.get(assigned_color, '?')

    if mahal_dists is not None:
        m_d_assigned = mahal_dists.get(assigned_color, float('inf'))
        m_d_min = min(mahal_dists.values())
        min_cid = min(mahal_dists, key=mahal_dists.get)
        in_r90 = ""
        if mahal_stats is not None:
            for cid, st in mahal_stats.items():
                d = mahal_dists[cid]
                if d <= st["radius_90"]:
                    in_r90 += COLOR_NAMES[cid][:1]
        print(f"{i:4d} {face:>5s} {eff_nz:+8.4f} {n_px:6d} {lab_str:>18s} {assigned_name:>10s} {m_d_assigned:11.3f} {m_d_min:9.3f} {in_r90:>6s}")
    else:
        print(f"{i:4d} {face:>5s} {eff_nz:+8.4f} {n_px:6d} {lab_str:>18s} {assigned_name:>10s}")

# -------- 对比 52 号面元 --------
print(f"\n{'='*60}")
print("facelet 52 专项分析")
print(f"{'='*60}")
i = 52
item = facelet_data_updated[52]
_, face, eff_nz, n_px, color_lab, conf, mahal_dists, assigned_color = item
print(f"  采样像素数: {n_px}")
print(f"  Lab: ({color_lab[0]:.1f}, {color_lab[1]:.1f}, {color_lab[2]:.1f})")
print(f"  分配颜色: {COLOR_NAMES.get(assigned_color, '?')} (ID={assigned_color})")
if mahal_dists is not None:
    print(f"  到各颜色椭球中心的马氏距离:")
    for cid in sorted(mahal_dists.keys()):
        st = mahal_stats[cid]
        d = mahal_dists[cid]
        flag = " ← 分配" if cid == assigned_color else ""
        in_r90 = " [in r90]" if d <= st["radius_90"] else ""
        print(f"    {COLOR_NAMES[cid]:>6s}({cid}): d={d:.3f}  r90={st['radius_90']:.2f}{in_r90}{flag}")

# -------- 排序：所有可见面元按马氏距离到分配颜色 --------
print(f"\n{'='*60}")
print("所有可见面元按 m_d(assigned) 升序排列")
print(f"{'='*60}")
visible_items = [(it[0], it[5], it[6], it[7]) for it in facelet_data_updated
                 if it[3] > 0 and it[6] is not None]
# (id, n_px, mahal_dists, assigned_color)
sorted_items = []
for fidx, n_px, mahal_dists, assigned_color in visible_items:
    d = mahal_dists.get(assigned_color, float('inf'))
    sorted_items.append((fidx, n_px, d))
sorted_items.sort(key=lambda x: x[2])

for fidx, n_px, d in sorted_items:
    marker = " ← 52" if fidx == 52 else ""
    print(f"  [{fidx:2d}] n_px={n_px:5d}  m_d={d:.3f}{marker}")

cap.release()
