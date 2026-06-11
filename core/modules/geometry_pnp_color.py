"""Module C 变体 — 先采色破对称性, 再有色中心 PnP + 三轴轮询 LM.

与 solve_pose_v1 的关键区别:
    1. 先用 Mahalanobis 椭球判定中心点颜色 → 面身份 → 破 90° 对称性
    2. 有色中心 PnP 替代 SO(3) 粗搜
    3. 三轴轮询 (x/y/z) 替代固定 z 轴, 每轴优化 2 个 theta
    4. 非活动轴 theta 严格为 0

主入口: solve_pose_color_aware(...) → 返回格式与 solve_pose_v1 完全兼容.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from core.utils.cube_model import (
    AXIS_MAP,
    CENTERS_3D,
    CORNER_NAMES,
    FACE_NORMALS,
    FACELET_TO_FACE,
    LAYER_FACELETS,
    get_dynamic_corners,
    model_edges_3d,
    visible_faces,
)
from .geometry_pnp import (
    EDGE_SAMPLE_TS,
    EDGE_UNMATCHED_PENALTY_PX,
    N_DIR_BINS,
    N_HOUGH_MAX,
    THETA_BOUND_RAD,
    TVEC_BBOX_CUBE_SIZE,
    _batched_point_to_segment_dists,
    estimate_tvec_from_bbox,
    line_angle_bucket,
)

# ---------------------------------------------------------------------------
# WCA 颜色常量 (与 engine.cube_state 一致)
# ---------------------------------------------------------------------------
W, Y_COLOR, G, B, R, O = 0, 1, 2, 3, 4, 5
UNKNOWN = 7

# physical_id → face 字母 (与 cube_model CENTERS_3D 顺序一致: W,Y,G,B,O,R)
_PHYS_ID_TO_FACE = {0: 'U', 1: 'D', 2: 'F', 3: 'B', 4: 'L', 5: 'R'}

# face → CENTERS_3D 索引
_FACE_TO_CENTER_IDX = {'U': 0, 'D': 1, 'F': 2, 'B': 3, 'L': 4, 'R': 5}

# 8 角邻接面, 用于 corner visibility
_COLOR_TO_FACE = {'G': 'F', 'B': 'B', 'R': 'R', 'O': 'L', 'W': 'U', 'Y': 'D'}
CORNER_ADJACENT_FACES: Dict[str, Tuple[str, str, str]] = {
    name: tuple(_COLOR_TO_FACE[c] for c in name.split('_'))
    for name in CORNER_NAMES
}


# ---------------------------------------------------------------------------
# Mahalanobis 颜色椭球加载
# ---------------------------------------------------------------------------

def _load_mahal_params(path: str) -> Dict[int, dict]:
    """加载标注生成的 Mahalanobis 参数, 转换到标准 CIELAB.

    color_annotator.py 输出 OpenCV uint8 LAB (L∈[0,255], a/b∈[0,255])。
    本模块使用标准 CIELAB (L∈[0,100], a/b∈[-128,127])。
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Mahalanobis params not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    stats: Dict[int, dict] = {}
    scale = 255.0 / 100.0
    for cid_str, st in data.items():
        cid = int(cid_str)
        L, a, b = st["center_lab"]
        center = np.array([L * 100.0 / 255.0, a - 128.0, b - 128.0], dtype=np.float32)
        inv_cov = np.array(st["inv_cov"], dtype=np.float64)
        inv_cov[0, :] *= scale
        inv_cov[:, 0] *= scale
        stats[cid] = {
            "center": center,
            "inv_cov": inv_cov.astype(np.float32),
            "radius_90": float(st["radius_90"]),
            "radius_95": float(st["radius_95"]),
        }
    return stats


def _mahal_distance(x: np.ndarray, center: np.ndarray, inv_cov: np.ndarray) -> float:
    diff = x.astype(np.float64) - center.astype(np.float64)
    return float(np.sqrt(diff @ inv_cov @ diff))


# ---------------------------------------------------------------------------
# BGR → CIELAB 工具
# ---------------------------------------------------------------------------

def _get_lab_image(image_bgr: np.ndarray) -> np.ndarray:
    img_float = image_bgr.astype(np.float32) / 255.0
    return cv2.cvtColor(img_float, cv2.COLOR_BGR2Lab)


# ---------------------------------------------------------------------------
# 函数 1: 中心点采色识别
# ---------------------------------------------------------------------------

def identify_centers_by_color(
    image_bgr: np.ndarray,
    centers_2d: np.ndarray,
    mahal_params_path: str,  # Kept for signature compatibility but ignored
) -> Dict[int, np.ndarray]:
    """用 CIELAB L2 距离判定每个 YOLO 中心点的面身份.

    Args:
        image_bgr: 原始 BGR 图像 (H, W, 3).
        centers_2d: (N, 2) YOLO 中心点像素坐标.
        mahal_params_path: Ignored.

    Returns:
        {physical_id: np.array([x, y])}, physical_id ∈ {0..5}.
    """
    if len(centers_2d) == 0:
        return {}

    # 动态导入以避免循环依赖
    from core.modules.color_accumulator import STD_LAB_PALETTE
    
    image_lab = _get_lab_image(image_bgr)
    H, W = image_bgr.shape[:2]

    results: Dict[int, np.ndarray] = {}
    used_ids: set = set()

    # Create array of standard palette for easy distance calculation
    cids = list(STD_LAB_PALETTE.keys())
    palette = np.array([STD_LAB_PALETTE[cid] for cid in cids], dtype=np.float32)

    for pt in centers_2d:
        u, v = int(round(pt[0])), int(round(pt[1]))
        r0, r1 = max(0, v - 2), min(H, v + 3)
        c0, c1 = max(0, u - 2), min(W, u + 3)
        patch = image_lab[r0:r1, c0:c1]
        if patch.size == 0:
            continue
        median_lab = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)

        # L2 distances in CIELAB
        dists = np.linalg.norm(palette - median_lab, axis=1)
        
        # Sort candidates by distance
        sorted_indices = np.argsort(dists)
        
        # Helper to check if two colors are opposite
        # 0(W)-1(Y), 2(G)-3(B), 4(R)-5(O)
        def is_opposite(c1, c2):
            return (c1 // 2) == (c2 // 2)
        
        # Find the best valid color
        best_id = None
        for idx in sorted_indices:
            cid = cids[idx]
            
            # Check if used or if its opposite is used
            if cid in used_ids:
                continue
                
            is_valid = True
            for used_id in used_ids:
                if is_opposite(cid, used_id):
                    is_valid = False
                    break
                    
            if is_valid:
                best_id = cid
                break
                
        if best_id is None:
            # If all valid colors are exhausted, just skip this center
            continue

        used_ids.add(best_id)
        
        # Map Color ID to Physical ID (CENTERS_3D index)
        # STD_LAB_PALETTE: 0=W, 1=Y, 2=G, 3=B, 4=R, 5=O
        # CENTERS_3D:      0=W, 1=Y, 2=G, 3=B, 4=O, 5=R
        physical_id = best_id
        if best_id == 4:
            physical_id = 5
        elif best_id == 5:
            physical_id = 4
            
        results[physical_id] = pt.copy()

    return results


# ---------------------------------------------------------------------------
# 函数 2: 有色中心 PnP
# ---------------------------------------------------------------------------

def coarse_pose_from_colored_centers(
    centers_dict: Dict[int, np.ndarray],
    K: np.ndarray,
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """用已识别的有色中心点计算初始位姿.

    Args:
        centers_dict: {physical_id: [x, y]}.
        K: 相机内参 (3, 3).
        cube_bbox: (x, y, w, h) 可选, 2 中心时用于合成第三点.

    Returns:
        (rvec_3x1, tvec_3x1) 或 None.
    """
    n = len(centers_dict)
    if n < 2:
        return None

    obj_pts = np.array([CENTERS_3D[cid] for cid in centers_dict.keys()], dtype=np.float64)
    img_pts = np.array(list(centers_dict.values()), dtype=np.float64)

    if n >= 4:
        # Try EPnP first as it handles 4+ points robustly without DLT constraints
        try:
            success, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_EPNP
            )
            if success:
                return rvec, tvec
        except Exception:
            pass

        # Try Iterative solver as fallback
        try:
            success, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if success:
                return rvec, tvec
        except Exception:
            pass
        return None

    if n == 2:
        # 用 bbox 中心作为 cube center (0,0,0) 的近似投影点, 扩为 3 点
        if cube_bbox is None:
            return None
        bx, by, bw, bh = cube_bbox
        bbox_center = np.array([[bx + bw / 2.0, by + bh / 2.0]], dtype=np.float64)
        obj_pts = np.vstack([obj_pts, [[0.0, 0.0, 0.0]]])
        img_pts = np.vstack([img_pts, bbox_center])

    # n == 3 (或扩至 3): P3P + 法线可见性仲裁
    success, rvecs, tvecs = cv2.solveP3P(obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_P3P)
    if not success or not rvecs:
        return None

    # 仲裁: 选第一个所有中心面均朝向相机的解
    best_rvec, best_tvec = None, None
    for rv, tv in zip(rvecs, tvecs):
        R_mat, _ = cv2.Rodrigues(rv)
        valid = True
        for cid in centers_dict.keys():
            face = _PHYS_ID_TO_FACE[cid]
            local_normal = CENTERS_3D[cid] / 1.5  # 归一化到单位法向
            camera_normal = R_mat @ local_normal
            if camera_normal[2] >= -1e-4:
                valid = False
                break
        if valid:
            best_rvec = rv
            best_tvec = tv
            break

    if best_rvec is None:
        best_rvec, best_tvec = rvecs[0], tvecs[0]

    return best_rvec, best_tvec


# ---------------------------------------------------------------------------
# 可见性判定
# ---------------------------------------------------------------------------

def _visible_corner_indices(rvec: np.ndarray) -> np.ndarray:
    vis_face_set = visible_faces(rvec)
    out = []
    for i, name in enumerate(CORNER_NAMES):
        adj = CORNER_ADJACENT_FACES[name]
        if any(face in vis_face_set for face in adj):
            out.append(i)
    return np.array(out, dtype=int)


# ---------------------------------------------------------------------------
# 残差: centers (1-to-1, 已知 ID)
# ---------------------------------------------------------------------------

def r_center_known_residual(
    rvec: np.ndarray,
    tvec: np.ndarray,
    centers_dict: Dict[int, np.ndarray],
    K: np.ndarray,
    weight: float = 2.0,
    fallback_penalty_px: float = 100.0,
) -> np.ndarray:
    """已知中心 ID 的 1-to-1 残差, 不再做 chamfer/Hungarian."""
    n_c = len(centers_dict)
    out = np.zeros(2 * n_c, dtype=np.float64)
    if n_c == 0:
        return out

    proj_all, _ = cv2.projectPoints(CENTERS_3D, rvec, tvec, K, None)
    proj_all = proj_all.reshape(-1, 2)

    R_mat, _ = cv2.Rodrigues(rvec)
    for i, (cid, pt_obs) in enumerate(centers_dict.items()):
        # 检查该 face 是否朝向相机
        face = _PHYS_ID_TO_FACE[cid]
        n_cam = R_mat @ FACE_NORMALS[face]
        if n_cam[2] < -1e-3:
            pt_proj = proj_all[cid]
            out[2 * i:2 * i + 2] = (pt_proj - pt_obs) * weight
        else:
            out[2 * i:2 * i + 2] = fallback_penalty_px * weight
    return out


# ---------------------------------------------------------------------------
# 残差: corners (yolo→model chamfer, axis-aware)
# ---------------------------------------------------------------------------

def r_corner_color_residual(
    rvec: np.ndarray,
    tvec: np.ndarray,
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
    yolo_corners_2d: Optional[np.ndarray],
    K: np.ndarray,
    weight: float = 1.0,
    n_yolo_max: int = 8,
    fallback_penalty_px: float = 100.0,
) -> np.ndarray:
    out = np.zeros(2 * n_yolo_max, dtype=np.float64)
    if yolo_corners_2d is None or len(yolo_corners_2d) == 0:
        return out
    yolo_pts = np.asarray(yolo_corners_2d, dtype=np.float64)[:n_yolo_max]
    n_yolo = yolo_pts.shape[0]

    vis_idx = _visible_corner_indices(rvec)
    if vis_idx.size == 0:
        out[:2 * n_yolo] = fallback_penalty_px * weight
        return out

    corners_3d = get_dynamic_corners(axis, theta1_deg, theta2_deg)
    visible_corners_3d = corners_3d[vis_idx]
    proj_2d, _ = cv2.projectPoints(visible_corners_3d, rvec, tvec, K, None)
    proj_2d = proj_2d.reshape(-1, 2)

    diff = yolo_pts[:, None, :] - proj_2d[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    nearest = dist.argmin(axis=1)
    matched = proj_2d[nearest]
    res = (yolo_pts - matched) * weight
    out[:2 * n_yolo] = res.flatten()
    return out


# ---------------------------------------------------------------------------
# 残差: edge (axis-aware)
# ---------------------------------------------------------------------------

def r_edge_color_residual(
    rvec: np.ndarray,
    tvec: np.ndarray,
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
    hough_segs: Optional[np.ndarray],
    hough_buckets: Optional[np.ndarray],
    K: np.ndarray,
    weight: float = 1.0,
    n_hough_max: int = N_HOUGH_MAX,
    unmatched_penalty: float = EDGE_UNMATCHED_PENALTY_PX,
) -> np.ndarray:
    n_samples = len(EDGE_SAMPLE_TS)
    out = np.zeros(n_hough_max * n_samples, dtype=np.float64)

    if hough_segs is None or len(hough_segs) == 0:
        return out
    hough_segs = np.asarray(hough_segs, dtype=np.float64)
    hough_buckets = np.asarray(hough_buckets, dtype=np.int32)
    n_hough = int(min(hough_segs.shape[0], n_hough_max))
    hough_segs = hough_segs[:n_hough]
    hough_buckets = hough_buckets[:n_hough]

    eff_w = weight / math.sqrt(max(n_hough, 1))

    edges_3d, normals_3d = model_edges_3d(axis, theta1_deg, theta2_deg)
    R_mat, _ = cv2.Rodrigues(rvec)
    n_cam = normals_3d @ R_mat.T
    visible_mask = n_cam[:, 2] < -1e-3
    if not visible_mask.any():
        out[:n_hough * n_samples] = unmatched_penalty * eff_w
        return out

    vis_idx = np.where(visible_mask)[0]
    edges_visible = edges_3d[vis_idx]
    pts_3d = edges_visible.reshape(-1, 3)
    pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
    pts_2d = pts_2d.reshape(-1, 2, 2)
    M = pts_2d.shape[0]

    model_buckets = np.empty(M, dtype=np.int32)
    for j in range(M):
        P1, P2 = pts_2d[j, 0], pts_2d[j, 1]
        model_buckets[j] = line_angle_bucket(np.array([P1[0], P1[1], P2[0], P2[1]]))

    raw_dist = _batched_point_to_segment_dists(
        hough_segs, hough_buckets,
        pts_2d[:, 0, :], pts_2d[:, 1, :],
        model_buckets, EDGE_SAMPLE_TS, unmatched_penalty,
    )
    out[:len(raw_dist)] = raw_dist * eff_w
    return out


# ---------------------------------------------------------------------------
# 残差: bbox (axis-aware)
# ---------------------------------------------------------------------------

def r_bbox_color_residual(
    rvec: np.ndarray,
    tvec: np.ndarray,
    axis: str,
    theta1_deg: float,
    theta2_deg: float,
    cube_bbox: Optional[Tuple[int, int, int, int]],
    K: np.ndarray,
    weight: float = 0.5,
    margin_guess_px: float = 8.0,
) -> np.ndarray:
    out = np.zeros(4, dtype=np.float64)
    if cube_bbox is None:
        return out

    x, y, w, h = cube_bbox
    bbox_x_min = float(x)
    bbox_y_min = float(y)
    bbox_x_max = float(x + w)
    bbox_y_max = float(y + h)

    corners_3d = get_dynamic_corners(axis, theta1_deg, theta2_deg)
    pts_2d, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, None)
    pts_2d = pts_2d.reshape(-1, 2)
    proj_x_min = float(pts_2d[:, 0].min())
    proj_y_min = float(pts_2d[:, 1].min())
    proj_x_max = float(pts_2d[:, 0].max())
    proj_y_max = float(pts_2d[:, 1].max())

    out[0] = (proj_x_min - (bbox_x_min + margin_guess_px)) * weight
    out[1] = (proj_y_min - (bbox_y_min + margin_guess_px)) * weight
    out[2] = (proj_x_max - (bbox_x_max - margin_guess_px)) * weight
    out[3] = (proj_y_max - (bbox_y_max - margin_guess_px)) * weight
    return out


# ---------------------------------------------------------------------------
# 联合残差 (单轴)
# ---------------------------------------------------------------------------

def joint_residual_color(
    params: np.ndarray,
    centers_dict: Dict[int, np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    hough_segs: Optional[np.ndarray],
    hough_buckets: Optional[np.ndarray],
    K: np.ndarray,
    axis: str,
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
    w_center: float = 2.0,
    w_corner: float = 1.0,
    w_edge: float = 1.0,
    w_bbox: float = 0.5,
) -> np.ndarray:
    """params = [rvec₃, tvec₃, θ₁_rad, θ₂_rad], 仅当前 axis 的 2 个 theta."""
    rvec = params[0:3].reshape(3, 1)
    tvec = params[3:6].reshape(3, 1)
    theta1_deg = math.degrees(float(params[6]))
    theta2_deg = math.degrees(float(params[7]))

    rc = r_center_known_residual(rvec, tvec, centers_dict, K, weight=w_center)
    rv = r_corner_color_residual(rvec, tvec, axis, theta1_deg, theta2_deg,
                                  yolo_corners_2d, K, weight=w_corner)
    re = r_edge_color_residual(rvec, tvec, axis, theta1_deg, theta2_deg,
                                hough_segs, hough_buckets, K, weight=w_edge)
    rb = r_bbox_color_residual(rvec, tvec, axis, theta1_deg, theta2_deg,
                                cube_bbox, K, weight=w_bbox)
    return np.concatenate([rc, rv, re, rb])


# ---------------------------------------------------------------------------
# 函数 3: 单轴 LM 优化
# ---------------------------------------------------------------------------

def refine_pose_per_axis(
    axis: str,
    rvec0: np.ndarray,
    tvec0: np.ndarray,
    centers_dict: Dict[int, np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    hough_segs: Optional[np.ndarray],
    hough_buckets: Optional[np.ndarray],
    cube_bbox: Tuple[int, int, int, int],
    K: np.ndarray,
    w_center: float = 2.0,
    w_corner: float = 1.0,
    w_edge: float = 1.0,
    w_bbox: float = 0.5,
    max_nfev: int = 80,
) -> Optional[Dict]:
    """对指定轴做 LM 优化 (8 参数).

    从 3 组 θ 初值启动: (0,0), (15,0), (0,15), 选 cost 最小者.
    """
    lower = np.array([-np.inf]*6 + [-THETA_BOUND_RAD, -THETA_BOUND_RAD])
    upper = np.array([+np.inf]*6 + [+THETA_BOUND_RAD, +THETA_BOUND_RAD])

    warm_starts: List[Tuple[float, float]] = [(0.0, 0.0), (15.0, 0.0), (0.0, 15.0)]
    best: Optional[Dict] = None

    for t1_deg, t2_deg in warm_starts:
        params0 = np.concatenate([
            rvec0.flatten(), tvec0.flatten(),
            [math.radians(t1_deg), math.radians(t2_deg)],
        ])
        try:
            res = least_squares(
                joint_residual_color,
                params0,
                args=(centers_dict, yolo_corners_2d, hough_segs, hough_buckets,
                      K, axis, cube_bbox, w_center, w_corner, w_edge, w_bbox),
                method='trf',
                bounds=(lower, upper),
                loss='soft_l1',
                f_scale=20.0,
                max_nfev=max_nfev,
            )
        except Exception:
            continue
        if not np.isfinite(res.cost):
            continue

        x = res.x
        rvec_e = x[0:3].reshape(3, 1)
        tvec_e = x[3:6].reshape(3, 1)
        t1 = math.degrees(x[6])
        t2 = math.degrees(x[7])

        # 计算 raw cost
        rc_arr = joint_residual_color(
            x, centers_dict, yolo_corners_2d, hough_segs, hough_buckets,
            K, axis, cube_bbox, w_center, w_corner, w_edge, w_bbox,
        )
        n_c = len(centers_dict)
        n_v = len(yolo_corners_2d) if yolo_corners_2d is not None else 0
        n_e = N_HOUGH_MAX * len(EDGE_SAMPLE_TS)
        rc = rc_arr[0:2 * n_c]
        rv = rc_arr[2 * n_c:2 * n_c + 2 * n_v]
        re = rc_arr[2 * n_c + 2 * n_v:2 * n_c + 2 * n_v + n_e]
        rb = rc_arr[2 * n_c + 2 * n_v + n_e:]
        cost = 0.5 * float(np.sum(rc_arr * rc_arr))

        candidate = {
            'axis': axis,
            'rvec': rvec_e,
            'tvec': tvec_e,
            'theta1_deg': t1,
            'theta2_deg': t2,
            'cost': cost,
            'cost_center': 0.5 * float(np.sum(rc * rc)),
            'cost_corner': 0.5 * float(np.sum(rv * rv)),
            'cost_edge': 0.5 * float(np.sum(re * re)),
            'cost_bbox': 0.5 * float(np.sum(rb * rb)),
        }
        if best is None or cost < best['cost']:
            best = candidate

    return best


# ---------------------------------------------------------------------------
# 函数 4: 主入口
# ---------------------------------------------------------------------------

def solve_pose_color_aware(
    yolo_centers_2d: Optional[np.ndarray],
    yolo_corners_2d: Optional[np.ndarray],
    hough_segs: Optional[np.ndarray],
    hough_buckets: Optional[np.ndarray],
    cube_bbox: Tuple[int, int, int, int],
    image_bgr: np.ndarray,
    K: np.ndarray,
    mahal_params_path: str = "",
    w_center: float = 2.0,
    w_corner: float = 1.0,
    w_edge: float = 1.0,
    w_bbox: float = 0.5,
    max_nfev: int = 80,
    rvec0: Optional[np.ndarray] = None,
    tvec0: Optional[np.ndarray] = None,
) -> Dict:
    """先采色破对称性, 再有色中心 PnP + 三轴轮询 LM.

    Returns 格式与 solve_pose_v1 兼容:
        {'rvec', 'tvec', 'axis', 'theta1_deg', 'theta2_deg',
         'cost', 'cost_center', 'cost_corner', 'cost_edge', 'cost_bbox',
         'centers_dict', 'axis_results'}
    cente_dict': {physical_id: [x, y]} 供下游调试.
    axis_results: dict[axis] → per-axis refine result, 供调试.
    """
    fail = {
        'rvec': None, 'tvec': None, 'axis': None,
        'theta1_deg': None, 'theta2_deg': None,
        'cost': float('inf'), 'cost_center': float('inf'),
        'cost_corner': float('inf'), 'cost_edge': float('inf'),
        'cost_bbox': float('inf'),
        'centers_dict': {}, 'axis_results': {},
    }

    # ① 采色识别中心点
    if yolo_centers_2d is None or len(yolo_centers_2d) < 2:
        return fail

    if not mahal_params_path:
        # 默认路径
        from pathlib import Path as _Path
        _here = _Path(__file__).resolve().parents[2]
        mahal_params_path = str(_here / "test" / "color_analysis" / "mahal_params.json")

    centers_dict = identify_centers_by_color(image_bgr, yolo_centers_2d, mahal_params_path)
    print(f"[DEBUG] Identified centers: {centers_dict}")
    if len(centers_dict) < 2:
        return fail

    # ② 有色中心 PnP (有外部 prior 则跳过)
    if rvec0 is not None and tvec0 is not None:
        rvec_init = rvec0.reshape(3, 1).astype(np.float64).copy()
        tvec_init = tvec0.reshape(3, 1).astype(np.float64).copy()
    else:
        pnp_result = coarse_pose_from_colored_centers(centers_dict, K, cube_bbox)
        if pnp_result is None:
            return fail
        rvec_init, tvec_init = pnp_result

    # ③ 三轴轮询
    axis_results: Dict[str, Dict] = {}
    best = None
    for axis in ('x', 'y', 'z'):
        result = refine_pose_per_axis(
            axis, rvec_init, tvec_init, centers_dict,
            yolo_corners_2d, hough_segs, hough_buckets,
            cube_bbox, K,
            w_center=w_center, w_corner=w_corner,
            w_edge=w_edge, w_bbox=w_bbox,
            max_nfev=max_nfev,
        )
        if result is not None:
            axis_results[axis] = result
            if best is None or result['cost'] < best['cost']:
                best = result

    if best is None:
        return fail

    return {
        'rvec': best['rvec'],
        'tvec': best['tvec'],
        'axis': best['axis'],
        'theta1_deg': best['theta1_deg'],
        'theta2_deg': best['theta2_deg'],
        'cost': best['cost'],
        'cost_center': best['cost_center'],
        'cost_corner': best['cost_corner'],
        'cost_edge': best['cost_edge'],
        'cost_bbox': best['cost_bbox'],
        'centers_dict': centers_dict,
        'axis_results': axis_results,
    }
