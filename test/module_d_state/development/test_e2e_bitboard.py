"""端到端颜色提取测试: label_color.MOV 3 帧 → A→B→C→D → 输出颜色网格与诊断图.

运行:
    conda activate cube_visualization
    python test/test_e2e_bitboard.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

# 固定随机种子保证可复现
np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer, COLOR_NAMES
from core.shared import (
    camera_matrix,
    model_edges_3d,
    refine_cube_mask,
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    project_facelet_polygon,
    visible_faces,
    FACELET_TO_FACE,
    FACE_NORMALS,
)

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VIDEO_PATH = PROJECT_ROOT / "test/label_color.MOV"
OUT_DIR = PROJECT_ROOT / "test"
FRAME_INDICES = [600, 1500, 2400]

CANNY_LOW, CANNY_HIGH = 40, 140
HOUGH_THRESH, HOUGH_MAX_GAP = 25, 12
MIN_LINE_FRAC = 1.0 / 8

COLOR_ID_TO_BGR = {
    0: (255, 255, 255),
    1: (50, 240, 240),
    2: (60, 200, 60),
    3: (200, 90, 60),
    4: (80, 80, 255),
    5: (50, 165, 240),
    7: (100, 100, 100),
}

FACE_NAMES = ['U', 'R', 'F', 'D', 'L', 'B']
FACE_RANGES = [range(0, 9), range(9, 18), range(18, 27),
               range(27, 36), range(36, 45), range(45, 54)]


def extract_hough(img_bgr, cube_mask, cube_bbox, corners_2d=None):
    refined = refine_cube_mask(img_bgr, cube_mask, cube_bbox, corners_2d=corners_2d)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(refined > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, CANNY_LOW, CANNY_HIGH)
    inner = cv2.erode(refined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    x, y, w, h = cube_bbox
    min_len = max(20, int(min(w, h) * MIN_LINE_FRAC))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=HOUGH_THRESH,
                            minLineLength=min_len, maxLineGap=HOUGH_MAX_GAP)
    if lines is None:
        return np.empty((0, 4), dtype=np.int32), np.array([], dtype=np.int32)
    segs = lines.reshape(-1, 4)
    buckets = np.array([line_angle_bucket(s.astype(np.float64)) for s in segs], dtype=np.int32)
    return segs, buckets


def draw_facelet_colors(img, rvec, tvec, theta1_deg, theta2_deg, colors, K,
                        facelet_sample_pixels=None):
    vis = img.copy()
    H, W = vis.shape[:2]
    positions = facelet_positions_with_morphology('z', theta1_deg, theta2_deg)
    uv = facelet_uv_axes_with_morphology('z', theta1_deg, theta2_deg)
    R_mat, _ = cv2.Rodrigues(rvec)
    vis_faces_set = visible_faces(rvec)

    for i in range(54):
        face = FACELET_TO_FACE[i]
        if face not in vis_faces_set:
            continue
        n_cam = R_mat @ FACE_NORMALS[face]
        if n_cam[2] >= -1e-3:
            continue
        poly = project_facelet_polygon(positions[i], uv[i, 0], uv[i, 1], rvec, tvec, K)
        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        bgr = COLOR_ID_TO_BGR.get(colors[i], (100, 100, 100))
        cv2.polylines(vis, [np.int32(poly)], True, (255, 255, 255), 1, cv2.LINE_AA)
        if facelet_sample_pixels is not None and facelet_sample_pixels[i] is not None:
            px = facelet_sample_pixels[i]
            rows, cols = px[:, 0], px[:, 1]
            valid = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
            vis[rows[valid], cols[valid]] = bgr
        cv2.circle(vis, (cx, cy), 10, bgr, -1)
        cv2.circle(vis, (cx, cy), 12, (0, 0, 0), 2)
        # facelet ID 标注
        label = str(i)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(vis, label, (cx - tw // 2, cy - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (cx - tw // 2, cy - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def draw_mask_overlay(img, cube_mask):
    overlay = img.copy()
    if cube_mask is not None:
        overlay[cube_mask > 0] = (80, 80, 255)
    return cv2.addWeighted(overlay, 0.25, img, 0.75, 0)


def print_color_grid(colors):
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        row = [COLOR_NAMES.get(colors[i], '?')[:1] for i in frange]
        print(f"  {fname}: {' '.join(row[0:3])} | {' '.join(row[3:6])} | {' '.join(row[6:9])}")


def print_face_normals(rvec, tvec, theta1_deg, theta2_deg, cube_mask, K):
    """打印各面法线 + 投影面元面积分析"""
    from core.module_d_state.bitboard_synthesizer import AREA_FRAC_OF_BBOX
    R_mat, _ = cv2.Rodrigues(rvec)
    positions = facelet_positions_with_morphology('z', theta1_deg, theta2_deg)
    uv_axes = facelet_uv_axes_with_morphology('z', theta1_deg, theta2_deg)

    print(f"\n  面法线分析 (面积阈值 f={AREA_FRAC_OF_BBOX}):")
    face_ranges_map = {'U': range(0,9), 'R': range(9,18), 'F': range(18,27),
                       'D': range(27,36), 'L': range(36,45), 'B': range(45,54)}
    for fi_str in ['U', 'R', 'F', 'D', 'L', 'B']:
        fn = FACE_NORMALS[fi_str]
        n_cam = R_mat @ fn
        nz = float(n_cam[2])
        off_normal = np.degrees(np.arccos(np.clip(abs(nz), 0, 1)))
        if nz < 0:
            status = "front-facing"
        else:
            status = "back-facing"

        areas = []
        mpx = []
        h, w = cube_mask.shape[:2] if cube_mask is not None else (1080, 1920)
        for i in face_ranges_map[fi_str]:
            poly = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)
            if poly is not None:
                areas.append(cv2.contourArea(np.float32(poly)))
                if cube_mask is not None:
                    pm = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(pm, [np.int32(poly)], 255)
                    mpx.append(cv2.countNonZero(cv2.bitwise_and(pm, cube_mask)))

        avg_area = np.mean(areas) if areas else 0
        avg_px = np.mean(mpx) if mpx else 0
        cos_factor = abs(nz) * 100
        print(f"    {fi_str}: nz={nz:+.3f}  off-normal={off_normal:.0f}deg  "
              f"cos={cos_factor:.0f}%  平均投影={avg_area:.0f}px²  mask∩={avg_px:.0f}px  [{status}]")


def process_frame(cap, frame_idx, detector, segmenter, synthesizer, K):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, img_bgr = cap.read()
    if not ret or img_bgr is None:
        return None
    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_idx, image_bgr=img_bgr, image_gray=img_gray)

    detector.process(obs)
    if obs.cube_bbox is None:
        return None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return None

    segmenter.process(obs)
    if obs.cube_mask is None:
        return None
    raw_seg_mask = obs.cube_mask.copy()

    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d
    )

    hough_segs, hough_buckets = extract_hough(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d
    )

    sol = solve_pose_v1(
        obs.centers_2d, obs.corners_2d,
        hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
        hough_buckets if len(hough_buckets) > 0 else None,
        obs.cube_bbox, K,
        n_candidates=200, top_k=12, max_nfev=100,
        w_center=0.5, w_corner=1.0, w_bbox=0.5,
    )
    if sol['rvec'] is None:
        return None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = 'z'
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    synthesizer.process(obs)
    return img_bgr, obs, sol, hough_segs, raw_seg_mask


def visualize(img_bgr, obs, K, raw_seg_mask=None):
    p1 = draw_mask_overlay(img_bgr, obs.cube_mask)
    p2 = draw_facelet_colors(img_bgr, obs.rvec, obs.tvec,
                              obs.theta1_deg, obs.theta2_deg,
                              obs.colors_array, K,
                              facelet_sample_pixels=obs.facelet_sample_pixels)
    p3 = img_bgr.copy()
    edges_3d, normals_3d = model_edges_3d('z', obs.theta1_deg, obs.theta2_deg)
    R_mat, _ = cv2.Rodrigues(obs.rvec)
    n_cam = normals_3d @ R_mat.T
    vis_mask = n_cam[:, 2] < -1e-3
    vis_idx = np.where(vis_mask)[0]
    if len(vis_idx) > 0:
        pts_3d = edges_3d[vis_idx].reshape(-1, 3)
        pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K, None)
        edges_2d = pts_2d.reshape(-1, 2, 2)
        for (p1e, p2e) in edges_2d.astype(int):
            cv2.line(p3, tuple(p1e), tuple(p2e), (0, 0, 0), 1, cv2.LINE_AA)

    # E / raw YOLO-seg mask
    p5 = draw_mask_overlay(img_bgr, raw_seg_mask)

    n_visible = sum(1 for c in obs.colors_array if c != 7)
    p4 = np.zeros_like(img_bgr)
    lines = [
        f"frame={obs.frame_id}",
        f"visible={n_visible}/54",
        f"theta=({obs.theta1_deg:+.1f},{obs.theta2_deg:+.1f})",
        "",
        "Color grid:",
    ]
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        row = [COLOR_NAMES.get(obs.colors_array[i], '?')[:1] for i in frange]
        lines.append(f"  {fname}: {' '.join(row[0:3])} | {' '.join(row[3:6])} | {' '.join(row[6:9])}")
    y0 = 30
    for j, txt in enumerate(lines):
        y = y0 + j * 24
        cv2.putText(p4, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 3)
        cv2.putText(p4, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    def _label(img, text):
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        return img

    p1 = _label(p1, "A / refined mask")
    p2 = _label(p2, "B / facelet colors")
    p3 = _label(p3, "C / solved edges")
    p4 = _label(p4, "D / HUD")
    p5 = _label(p5, "E / raw seg mask")

    H = max(p.shape[0] for p in (p1, p2, p3, p4, p5))
    W = max(p.shape[1] for p in (p1, p2, p3, p4, p5))
    grid = np.zeros((2 * H, 3 * W, 3), dtype=np.uint8)
    grid[:H, :W] = p1
    grid[:H, W:2*W] = p2
    grid[:H, 2*W:] = p5
    grid[H:, :W] = p3
    grid[H:, W:2*W] = p4
    # bottom-right slot intentionally black
    cv2.line(grid, (W, 0), (W, 2 * H), (255, 255, 255), 2)
    cv2.line(grid, (2*W, 0), (2*W, 2 * H), (255, 255, 255), 2)
    cv2.line(grid, (0, H), (3 * W, H), (255, 255, 255), 2)
    return grid


def print_facelet_confidence(obs):
    """打印每个面元的颜色可信度：采样像素数、Lab值、到分配颜色的马氏距离、视线夹角."""
    from core.module_d_state.bitboard_synthesizer import (
        COLOR_NAMES as CN, FACELET_TO_FACE as F2F, FACE_NORMALS,
        facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    )

    print(f"\n  面元可信度 (按 n_px 降序):")
    print(f"  {'ID':>4s} {'face':>5s} {'eff_nz':>7s} {'off_deg':>7s} {'n_px':>6s} {'Lab':>18s} {'assigned':>10s} {'m_d':>8s} {'lock':>5s} {'r90':>8s}")
    print(f"  {'-'*100}")

    mahal_dists = obs.facelet_mahal_dist
    r90_mask = obs.facelet_r90_mask
    locked = obs.facelet_locked

    # 计算每面元 eff_nz
    R_mat, _ = cv2.Rodrigues(obs.rvec)
    positions = facelet_positions_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)

    rows = []
    for i in range(54):
        assigned = obs.colors_array[i]
        lab = obs.facelet_lab[i] if obs.facelet_lab is not None else np.zeros(3)
        vis = obs.facelet_vis_mask[i] if obs.facelet_vis_mask is not None else False
        spx = obs.facelet_sample_pixels[i] if obs.facelet_sample_pixels is not None else None
        n_px = spx.shape[0] if spx is not None else 0

        face = F2F.get(i, '?')
        n_cam = R_mat @ FACE_NORMALS[face]
        p_cam = R_mat @ positions[i] + obs.tvec.reshape(3)
        enz = float(np.dot(n_cam, -p_cam / np.linalg.norm(p_cam)))
        off_deg = np.degrees(np.arccos(np.clip(abs(enz), 0, 1)))

        if n_px == 0 or not vis:
            if vis:  # visible but no pixels (e.g. refined mask didn't cover)
                rows.append((i, face, enz, off_deg, 0, "-", "UNKNOWN", "-", "", "-"))
            continue

        assigned_name = COLOR_NAMES.get(assigned, '?')
        lab_str = f"({lab[0]:.0f},{lab[1]:.0f},{lab[2]:.0f})"

        md = mahal_dists[i] if mahal_dists is not None else np.inf
        m_d_str = f"{md:.3f}" if np.isfinite(md) else "inf"
        lock_str = "YES" if (locked is not None and locked[i]) else ""
        r90_str = ""
        if r90_mask is not None and r90_mask[i]:
            for cid in range(6):
                if r90_mask[i] & (1 << cid):
                    r90_str += CN[cid][:1]
        if not r90_str:
            r90_str = "-"

        rows.append((i, face, enz, off_deg, n_px, lab_str, assigned_name, m_d_str, lock_str, r90_str))

    rows.sort(key=lambda x: x[4], reverse=True)
    for i, face, enz, off_deg, n_px, lab_str, assigned_name, m_d_str, lock_str, r90_str in rows:
        print(f"  {i:4d} {face:>5s} {enz:+7.4f} {off_deg:6.0f}° {n_px:6d} {lab_str:>18s} {assigned_name:>10s} {m_d_str:>8s} {lock_str:>5s} {r90_str:>8s}")


def trace_facelet_sampling(obs, facelet_ids, K):
    """重放 _run_sampling 的逐阶段检查, 打印每个面元在哪一步被丢弃."""
    from core.module_d_state.bitboard_synthesizer import (
        FACELET_TO_FACE, FACE_NORMALS, AREA_FRAC_OF_BBOX,
        facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
        project_facelet_polygon, get_lab_image, sample_facelet_masked,
        _load_mahal_params,
    )

    COLOR_STATS = PROJECT_ROOT / "test/module_d_state/development/color_analysis/mahal_params.json"
    mahal_stats = _load_mahal_params(str(COLOR_STATS)) if COLOR_STATS.exists() else None

    R_mat, _ = cv2.Rodrigues(obs.rvec)
    positions = facelet_positions_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    uv_axes = facelet_uv_axes_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    img_lab = get_lab_image(obs.image_bgr)
    cube_mask = obs.cube_mask
    h, w = obs.image_bgr.shape[:2]

    print(f"\n  --- 面元采样追踪 (frame {obs.frame_id}, AREA_FRAC={AREA_FRAC_OF_BBOX}) ---")
    xb2, yb2, wb2, hb2 = obs.cube_bbox
    bb_area = wb2 * hb2
    area_thresh = AREA_FRAC_OF_BBOX * bb_area
    header = f"  {'ID':>4s} {'face':>5s} {'eff_nz':>8s} {'vis?':>5s} {'poly':>8s} {'mask∩':>10s} {'>15%?':>6s} {'>f×bbox?':>9s} {'sampled?':>9s} {'Lab':>16s}"
    print(header)
    print(f"  {'-'*len(header)}")

    for i in facelet_ids:
        face = FACELET_TO_FACE[i]
        n_cam = R_mat @ FACE_NORMALS[face]
        p_cam = R_mat @ positions[i] + obs.tvec.reshape(3)
        v_dir = -p_cam / np.linalg.norm(p_cam)
        eff_nz = float(np.dot(n_cam, v_dir))

        # Stage 1: front-facing
        if eff_nz <= 0:
            print(f"  {i:4d} {face:>5s} {eff_nz:+8.4f} {'NO':>5s} {'-':>8s} {'-':>10s} {'-':>6s} {'-':>9s} {'-':>9s} {'-':>16s}  ← back-facing")
            continue

        # Stage 2: project polygon
        poly = project_facelet_polygon(positions[i], uv_axes[i, 0], uv_axes[i, 1],
                                       obs.rvec, obs.tvec, K)
        if poly is None:
            print(f"  {i:4d} {face:>5s} {eff_nz:+8.4f} {'YES':>5s} {'None':>8s} {'-':>10s} {'-':>6s} {'-':>7s} {'-':>9s} {'-':>16s}  ← poly projection failed")
            continue

        # Stage 3: mask intersection
        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
        poly_area = cv2.countNonZero(poly_mask)

        if poly_area == 0:
            print(f"  {i:4d} {face:>5s} {eff_nz:+8.4f} {'YES':>5s} {poly_area:8d} {'-':>10s} {'-':>6s} {'-':>7s} {'-':>9s} {'-':>16s}  ← poly_area=0")
            continue

        inter = cv2.bitwise_and(poly_mask, cube_mask) if cube_mask is not None else poly_mask
        inter_area = cv2.countNonZero(inter)
        ratio_ok = inter_area >= 0.15 * poly_area
        area_ok = inter_area >= area_thresh

        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        ctr_ok = (0 <= cx < w and 0 <= cy < h and
                  (cube_mask is None or cube_mask[cy, cx] > 0))

        if not ratio_ok or not area_ok or not ctr_ok:
            fail_reason = ""
            if not ratio_ok:
                fail_reason += f"mask∩<15%×poly ({inter_area}<{0.15*poly_area:.0f})"
            if not area_ok:
                if fail_reason: fail_reason += " & "
                fail_reason += f"mask∩<f×bbox ({inter_area}<{area_thresh:.0f})"
            if not ctr_ok:
                if fail_reason: fail_reason += " & "
                fail_reason += f"ctr({cx},{cy}) mask={cube_mask[cy,cx] if (0<=cx<w and 0<=cy<h) else 'OOB'}"
            print(f"  {i:4d} {face:>5s} {eff_nz:+8.4f} {'YES':>5s} {poly_area:8d} {inter_area:10d} {'YES' if ratio_ok else 'NO':>6s} {'YES' if area_ok else 'NO':>9s} {'-':>9s} {'-':>16s}  ← {fail_reason}")
            continue

        # Stage 4: sample
        color, conf, spx, _raw = sample_facelet_masked(
            obs.image_bgr, img_lab, poly, cube_mask,
            mahal_stats=mahal_stats,
        )
        n_px = spx.shape[0] if spx is not None else 0
        if n_px > 0 and not np.all(color == 0):
            lab_str = f"({color[0]:.0f},{color[1]:.0f},{color[2]:.0f})"
            print(f"  {i:4d} {face:>5s} {eff_nz:+8.4f} {'YES':>5s} {poly_area:8d} {inter_area:10d} {'YES':>6s} {'YES':>9s} {'YES':>9s} {lab_str:>16s}  n_px={n_px} conf={conf:.2f}")
        else:
            print(f"  {i:4d} {face:>5s} {eff_nz:+8.4f} {'YES':>5s} {poly_area:8d} {inter_area:10d} {'YES':>6s} {'YES':>9s} {'NO':>9s} {'-':>16s}  ← sample failed (n_px={n_px})")


def main():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"Cannot open: {VIDEO_PATH}")
        sys.exit(1)

    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")
    COLOR_STATS = PROJECT_ROOT / "test/module_d_state/development/color_analysis/mahal_params.json"
    synthesizer = BitboardSynthesizer(
        K, axis='z',
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )

    for frame_idx in FRAME_INDICES:
        result = process_frame(cap, frame_idx, detector, segmenter, synthesizer, K)
        if result is None:
            print(f"[{frame_idx}] pipeline failed")
            continue
        img_bgr, obs, sol, hough_segs, raw_seg_mask = result
        grid = visualize(img_bgr, obs, K, raw_seg_mask=raw_seg_mask)
        out_path = OUT_DIR / f"e2e_bitboard_frame{frame_idx}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"\n=== Frame {frame_idx} ===")
        print(f"  theta=({obs.theta1_deg:.2f}, {obs.theta2_deg:.2f})  cost={sol['cost']:.1f}")
        n_visible = sum(1 for c in obs.colors_array if c != 7)
        print(f"  visible facelets={n_visible}/54")
        print_color_grid(obs.colors_array)
        print_facelet_confidence(obs)
        print_face_normals(obs.rvec, obs.tvec, obs.theta1_deg, obs.theta2_deg,
                           obs.cube_mask, K)
        print(f"  bitboard: state_1={obs.cube_state['state_1']:#x}")
        print(f"            state_2={obs.cube_state['state_2']:#x}")
        print(f"            state_3={obs.cube_state['state_3']:#x}")
        print(f"  Saved: {out_path}")

        if frame_idx == 1500:
            trace_facelet_sampling(obs, [0, 1, 3, 4, 6, 7], K)
            # 打印 U/R 面所有面元 mask 面积, 用于确定 f 阈值
            from core.module_d_state.bitboard_synthesizer import (
                facelet_positions_with_morphology as fpm,
                facelet_uv_axes_with_morphology as fuam,
                project_facelet_polygon as pfp,
            )
            R_m, _ = cv2.Rodrigues(obs.rvec)
            pos = fpm(obs.axis, obs.theta1_deg, obs.theta2_deg)
            uv = fuam(obs.axis, obs.theta1_deg, obs.theta2_deg)
            xb2, yb2, wb2, hb2 = obs.cube_bbox
            bb_area = wb2 * hb2
            print(f"\n  U/R 面元 mask 面积 (eff_nz>0, bbox={wb2}x{hb2}={bb_area}px²):")
            print(f"  {'ID':>4s} {'face':>5s} {'eff_nz':>8s} {'mask∩':>8s} {'f=∩/bbox':>12s}")
            print(f"  {'-'*45}")
            mask_areas = []
            for i in range(18):
                face_i = FACELET_TO_FACE[i]
                n_c = R_m @ FACE_NORMALS[face_i]
                p_c = R_m @ pos[i] + obs.tvec.reshape(3)
                enz = float(np.dot(n_c, -p_c / np.linalg.norm(p_c)))
                poly_i = pfp(pos[i], uv[i,0], uv[i,1], obs.rvec, obs.tvec, K)
                mpx = 0
                if poly_i is not None:
                    pm_i = np.zeros((H, W), dtype=np.uint8)
                    cv2.fillPoly(pm_i, [np.int32(poly_i)], 255)
                    if obs.cube_mask is not None:
                        mpx = cv2.countNonZero(cv2.bitwise_and(pm_i, obs.cube_mask))
                f_val = mpx / bb_area if bb_area > 0 else 0
                status = "front" if enz > 0 else "back"
                marker = " ←" if mpx > 0 and enz > 0 else ""
                mask_areas.append((i, face_i, enz, mpx, f_val, status))
                print(f"  {i:4d} {face_i:>5s} {enz:+8.4f} {mpx:8d} {f_val:12.6f}  {status}{marker}")

    cap.release()


if __name__ == "__main__":
    main()
