"""深入诊断 51/52/53: 从像素→Blue 的完整追踪"""
import sys, json
from pathlib import Path
import cv2, numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_solver import PnPGeometrySolver
from core.module_d_state.bitboard_synthesizer import (
    COLOR_NAMES, STD_LAB_PALETTE, LAB_WEIGHTS,
    get_lab_image, sample_facelet_masked, cluster_facelet_colors,
    global_color_assignment, FACELET_TO_FACE, FACE_NORMALS,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, _load_mahal_params, _mahal_distance,
)
from core.shared import camera_matrix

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
geometry = PnPGeometrySolver(K, canny_low=40, canny_high=140, hough_thresh=25,
    hough_max_gap=12, min_line_frac=1.0/8, n_candidates=200, top_k=12,
    max_nfev=100, w_center=0.5, w_corner=1.0, w_bbox=0.5)

frame_idx = 2400
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ret, img_bgr = cap.read()
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
obs = FrameObservation(frame_id=frame_idx, image_bgr=img_bgr, image_gray=img_gray)

detector.process(obs)
segmenter.process(obs)
geometry.process(obs)

rvec, tvec = obs.rvec, obs.tvec
theta1, theta2 = obs.theta1_deg, obs.theta2_deg
cube_mask = obs.cube_mask

positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)
R_mat, _ = cv2.Rodrigues(rvec)
img_lab = get_lab_image(img_bgr)

mahal_stats = _load_mahal_params(str(COLOR_STATS)) if COLOR_STATS.exists() else None

vis_mask = np.zeros(54, dtype=bool)
for i in range(54):
    n_cam = R_mat @ FACE_NORMALS[FACELET_TO_FACE[i]]
    if n_cam[2] < 0:
        vis_mask[i] = True

polys = [None] * 54
for i in range(54):
    if vis_mask[i]:
        polys[i] = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)

h, w = img_bgr.shape[:2]
flab = np.zeros((54, 3), dtype=np.float32)
confs = np.zeros(54, dtype=np.float32)
vmask = np.zeros(54, dtype=bool)

for i in range(54):
    if not vis_mask[i] or polys[i] is None:
        continue
    poly = polys[i]
    if cube_mask is not None:
        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
        poly_area = cv2.countNonZero(poly_mask)
        if poly_area == 0:
            continue
        inter = cv2.bitwise_and(poly_mask, cube_mask)
        if cv2.countNonZero(inter) < 0.15 * poly_area:
            continue
        cx_p = int(np.mean(poly[:, 0]))
        cy_p = int(np.mean(poly[:, 1]))
        if not (0 <= cx_p < w and 0 <= cy_p < h and cube_mask[cy_p, cx_p] > 0):
            continue
    color_lab, conf, spx, _raw = sample_facelet_masked(
        img_bgr, img_lab, poly, cube_mask, mahal_stats=mahal_stats)
    flab[i] = color_lab
    confs[i] = conf
    vmask[i] = True

final_vis = vis_mask & vmask

# ====================================================================
# 1. 过曝诊断
# ====================================================================
print("=" * 70)
print("51/52/53 像素级诊断：过曝 = 色彩信息丢失")
print("=" * 70)

for i in [51, 52, 53]:
    print(f"\n--- Facelet {i} (face={FACELET_TO_FACE[i]}) ---")

    poly = polys[i]
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
    inter = cv2.bitwise_and(poly_mask, cube_mask)
    rows, cols = np.where(inter == 255)
    pixels_bgr = img_bgr[rows, cols]
    total = len(rows)

    saturated = int(np.sum(np.all(pixels_bgr >= 250, axis=1)))
    print(f"  像素数: {total}")
    print(f"  BGR三通道均>=250 (过曝): {saturated}/{total} ({100*saturated/total:.0f}%)")
    print(f"  BGR mean: ({pixels_bgr[:,0].mean():.0f}, {pixels_bgr[:,1].mean():.0f}, {pixels_bgr[:,2].mean():.0f})")
    print(f"  BGR min/max per channel: R({pixels_bgr[:,2].min()}/{pixels_bgr[:,2].max()}) G({pixels_bgr[:,1].min()}/{pixels_bgr[:,1].max()}) B({pixels_bgr[:,0].min()}/{pixels_bgr[:,0].max()})")

    px_lab = img_lab[rows, cols]
    print(f"  Lab mean: L={px_lab[:,0].mean():.1f}, a={px_lab[:,1].mean():.1f}, b={px_lab[:,2].mean():.1f}")
    print(f"  Lab std:  L={px_lab[:,0].std():.1f}, a={px_lab[:,1].std():.1f}, b={px_lab[:,2].std():.1f}")
    # k-means k=2 后的结果
    color_lab, conf, spx, _raw = sample_facelet_masked(
        img_bgr, img_lab, poly, cube_mask, mahal_stats=mahal_stats)
    print(f"  k-means k=2 主色 Lab: L={color_lab[0]:.1f}, a={color_lab[1]:.1f}, b={color_lab[2]:.1f}")
    print(f"  Stage1 confidence: {conf:.3f}")

    if mahal_stats is not None:
        print(f"  Mahalanobis 距离（到各标注分布）:")
        for cid in range(6):
            st = mahal_stats[cid]
            dist = _mahal_distance(color_lab, st["center"], st["inv_cov"])
            in_90 = "★" if dist <= st["radius_90"] else ""
            in_95 = "☆" if dist <= st["radius_95"] else ""
            print(f"    {COLOR_NAMES[cid]:6s} ({cid}): d={dist:.1f} r90={st['radius_90']:.1f}{in_90} r95={st['radius_95']:.1f}{in_95}")

# ====================================================================
# 2. 聚类中心做了什么
# ====================================================================
print("\n" + "=" * 70)
print("Stage 2 聚类中心：WCA 初始值 vs 迭代后")
print("=" * 70)

print(f"\n{'颜色':6s} {'WCA L':>7s} {'WCA a':>7s} {'WCA b':>7s}  ->  {'学得 L':>7s} {'学得 a':>7s} {'学得 b':>7s}")
learned_centers, cluster_to_color_id = cluster_facelet_colors(flab, final_vis)
for ci in range(6):
    cid = cluster_to_color_id[ci]
    std = STD_LAB_PALETTE[cid]
    lc = learned_centers[ci]
    print(f"{COLOR_NAMES[cid]:6s} {std[0]:7.1f} {std[1]:7.1f} {std[2]:7.1f}  -> {lc[0]:7.1f} {lc[1]:7.1f} {lc[2]:7.1f}")

# ====================================================================
# 3. 核心问题：9-per-color 约束
# ====================================================================
print("\n" + "=" * 70)
print("6×9 Hungarian：每个颜色固定 9 槽 → 过曝 White 被挤出")
print("=" * 70)

white_like = []
for i in range(54):
    if not final_vis[i]:
        continue
    diff_w = (flab[i] - STD_LAB_PALETTE[0]) * LAB_WEIGHTS
    d_w = float(np.sqrt(np.sum(diff_w**2)))
    white_like.append((i, d_w, flab[i], confs[i]))

white_like.sort(key=lambda x: x[1])

print(f"\n可见 facelet 共 {final_vis.sum()} 个，距 WCA White 最近的有 {len(white_like)} 个")
print(f"White 只有 9 个槽位 —— 排名 10+ 的全部被挤出\n")
print(f"{'排名':>4s} {'ID':>4s} {'L':>6s} {'a':>7s} {'b':>7s} {'d_to_W':>7s} {'conf':>6s} {'命运'}")
print("-" * 65)

assigned, lc, c2id, sigma = global_color_assignment(flab, final_vis, confs)

for rank, (i, d, lab, conf) in enumerate(white_like):
    fate = COLOR_NAMES.get(assigned[i], '?')
    marker = " ← 被挤出！" if rank >= 9 else ""
    print(f"{rank+1:4d} [{i:2d}] {lab[0]:6.1f} {lab[1]:7.1f} {lab[2]:7.1f} {d:7.1f} {conf:6.3f}  -> {fate:6s}{marker}")

# ====================================================================
# 4. 为什么流向 Blue 而非其他颜色
# ====================================================================
print("\n" + "=" * 70)
print("被挤出 White 后，为什么流向 Blue？")
print("=" * 70)
print("(纯白像素 a≈0, b≈0, L 通道决定去哪个非 White 簇)")
print(f"\n各聚类中心 L 值（非 White 簇按 L 降序）:")
non_white = [(learned_centers[ci][0], ci, int(cluster_to_color_id[ci]))
             for ci in range(6) if int(cluster_to_color_id[ci]) != 0]
non_white.sort(reverse=True)
for l_val, ci, cid in non_white:
    print(f"  {COLOR_NAMES[cid]:6s}: L={l_val:.1f} (cluster {ci})")
print(f"\n结论：对于 a=b=0 的过曝像素，距离仅由 L 差值决定。")
print(f"非 White 簇中 L 最高者 = 最近者 → Blue (L={non_white[0][0]:.1f}) 就是「最不坏的错误选择」。")

# ====================================================================
# 5. 反事实
# ====================================================================
print("\n" + "=" * 70)
print("反事实：若不做 6×9 Hungarian，直接用最近邻分配")
print("=" * 70)
nn_count = {cid: 0 for cid in range(6)}
nn_assign = {}
for i in range(54):
    if not final_vis[i]:
        continue
    diffs = (flab[i] - learned_centers) * LAB_WEIGHTS
    ci = int(np.argmin(np.sum(diffs**2, axis=1)))
    cid = int(cluster_to_color_id[ci])
    nn_count[cid] += 1
    nn_assign[i] = cid
print(f"  各色数量: {nn_count}")
print(f"  51/52/53 最近邻结果:")
for i in [51, 52, 53]:
    if final_vis[i]:
        print(f"    [{i}] -> {COLOR_NAMES.get(nn_assign[i], '?')}")
    else:
        print(f"    [{i}] -> 不可见")

print(f"\n反事实下的颜色网格:")
face_names = ['U', 'R', 'F', 'D', 'L', 'B']
face_ranges = [range(0,9), range(9,18), range(18,27), range(27,36), range(36,45), range(45,54)]
for fname, frange in zip(face_names, face_ranges):
    row = []
    for i in frange:
        if final_vis[i]:
            row.append(COLOR_NAMES.get(nn_assign[i], '?')[:1])
        else:
            row.append('?')
    print(f"  {fname}: {' '.join(row[0:3])} | {' '.join(row[3:6])} | {' '.join(row[6:9])}")

cap.release()
