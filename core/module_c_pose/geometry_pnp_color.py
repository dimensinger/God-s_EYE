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
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from core.shared.cube_model import (
    AXIS_MAP,
    CENTERS_3D,
    CORNER_NAMES,
    FACE_NORMALS,
    FACELET_TO_FACE,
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

_DEFAULT_MAHAL_PARAMS_PATH = str(
    Path(__file__).resolve().parents[2] / "test" / "module_d_state" / "development" / "color_analysis" / "mahal_params.json"
)

# face → CENTERS_3D 索引
_FACE_TO_CENTER_IDX = {'U': 0, 'D': 1, 'F': 2, 'B': 3, 'L': 4, 'R': 5}

# color_id → CENTERS_3D physical index
# color: 0=W,1=Y,2=G,3=B,4=R,5=O
# CENTERS_3D: 0=U(W),1=D(Y),2=F(G),3=B(B),4=L(O),5=R(R)
_COLOR_ID_TO_PHYSICAL = {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 4}  # R→R(5), O→L(4)

# physical_id → colors_array 中心面元索引
# CENTERS_3D[0]=+Z=FL4, [1]=-Z=FL31, [2]=+X=FL22, [3]=-X=FL49, [4]=-Y=FL40, [5]=+Y=FL13
_PHYS_ID_TO_CENTER_IDX = {0: 4, 1: 31, 2: 22, 3: 49, 4: 40, 5: 13}

# physical_id → color_id (inverse of _COLOR_ID_TO_PHYSICAL)
_PHYS_ID_TO_COLOR_ID = {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 4}


def _check_centers_visible(
    rvec: np.ndarray,
    centers_dict: Dict[int, np.ndarray],
) -> bool:
    """检查 pose 是否使所有已识别中心面朝向相机."""
    R_mat, _ = cv2.Rodrigues(rvec)
    for cid in centers_dict.keys():
        face = _PHYS_ID_TO_FACE[cid]
        local_normal = CENTERS_3D[cid] / 1.5
        camera_normal = R_mat @ local_normal
        if camera_normal[2] >= -1e-4:
            return False
    return True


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

def _kmeans2_center(data: np.ndarray, max_iter: int = 10) -> np.ndarray:
    """k-means k=2, 返回 largest cluster 的 labels (Module D 同款).

    初始化: 均值 ± 0.5 标准差.
    """
    if len(data) < 2:
        return np.zeros(len(data), dtype=int), 0
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0) + 1e-6
    c1, c2 = mean - 0.5 * std, mean + 0.5 * std

    for _ in range(max_iter):
        d1 = np.linalg.norm(data - c1, axis=1)
        d2 = np.linalg.norm(data - c2, axis=1)
        labels = (d1 > d2).astype(int)
        mask0 = labels == 0
        mask1 = labels == 1
        if mask0.sum() == 0 or mask1.sum() == 0:
            break
        c1 = np.mean(data[mask0], axis=0)
        c2 = np.mean(data[mask1], axis=0)

    count0 = mask0.sum()
    count1 = mask1.sum()
    dom_label = 0 if count0 >= count1 else 1
    return labels, dom_label


def identify_centers_by_color(
    image_bgr: np.ndarray,
    centers_2d: np.ndarray,
    mahal_params_path: str,
    cube_mask: Optional[np.ndarray] = None,
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
    verbose: bool = False,
) -> Tuple[Dict[int, np.ndarray], Set[int]]:
    """用 Mahalanobis 椭球判定每个 YOLO 中心点的面身份.

    像素采集与 Module D stage 1 一致: 圆形 RoI → cube_mask 过滤 → k-means k=2 → 最大簇中位数.

    Args:
        image_bgr: 原始 BGR 图像 (H, W, 3).
        centers_2d: (N, 2) YOLO 中心点像素坐标.
        mahal_params_path: mahal_params.json 文件路径.
        cube_mask: cube 分割掩码 (H, W) uint8, 与 Module D 相同.
        cube_bbox: (x, y, w, h) bbox, 用于计算采样半径.
        verbose: 打印逐中心诊断信息.

    Returns:
        ({physical_id: np.array([x, y])}, low_conf_phys_ids, center_details),
        center_details: {physical_id: {"best_color": int, "mahal_dist": float,
                         "radius_90": float, "in_r90": bool}}
    """
    if len(centers_2d) == 0:
        return {}, set(), {}

    stats = _load_mahal_params(mahal_params_path)
    image_lab = _get_lab_image(image_bgr)
    H, W = image_bgr.shape[:2]

    # 采样半径: bbox 短边 / 20 (≈ facelet 半宽, 确保不超出中心面元)
    if cube_bbox is not None:
        bbox_w, bbox_h = cube_bbox[2], cube_bbox[3]
        radius = max(5, int(min(bbox_w, bbox_h) / 20))
    else:
        radius = 10

    if verbose:
        print(f"  [identify_centers] {len(centers_2d)} 个 YOLO 中心点, "
              f"Mahalanobis 参数: {len(stats)} 色, 采样半径={radius}px")

    results: Dict[int, np.ndarray] = {}
    used_ids: set = set()
    low_conf_phys: set = set()
    center_details: Dict[int, dict] = {}

    CNAME = {0: "W", 1: "Y", 2: "G", 3: "B", 4: "R", 5: "O"}

    for i_pt, pt in enumerate(centers_2d):
        u, v = int(round(pt[0])), int(round(pt[1]))

        # 1. 圆形 RoI mask (与 Module D polygon→RoI 对应)
        yy, xx = np.ogrid[:H, :W]
        dist2 = (xx - u) ** 2 + (yy - v) ** 2
        roi_mask = np.zeros((H, W), dtype=np.uint8)
        roi_mask[dist2 <= radius ** 2] = 255

        # 2. ∩ cube_mask (与 Module D 完全一致)
        if cube_mask is not None:
            roi_mask = cv2.bitwise_and(roi_mask, cube_mask)

        # 3. 内缩 1px 避开网格线 (与 Module D 一致)
        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(roi_mask, kernel, iterations=1)

        rows, cols = np.where(eroded == 255)
        n_total = len(rows)
        if n_total < 5:
            if verbose:
                print(f"    center[{i_pt}] @ ({u},{v}) n_px={n_total} < 5, skip")
            continue

        pixels_lab = image_lab[rows, cols].astype(np.float32)

        # 4. k-means k=2 (与 Module D 完全一致)
        labels, dom_label = _kmeans2_center(pixels_lab)
        dom_idx = np.where(labels == dom_label)[0]
        other_idx = np.where(labels != dom_label)[0]
        dom_pixels = pixels_lab[dom_idx]
        other_pixels = pixels_lab[other_idx]
        median_lab = np.median(dom_pixels, axis=0).astype(np.float32)
        n_dom = len(dom_idx)

        # 蓝/白 Logo 修正: 蓝色 logo 在中心、白色贴纸在边缘时，取白色簇
        if len(other_idx) >= 5:
            median_other = np.median(other_pixels, axis=0).astype(np.float32)
            # 大簇是否偏蓝: Mahalanobis 最近色 = Blue(3)
            dists_dom = {c: _mahal_distance(median_lab, st["center"], st["inv_cov"]) for c, st in stats.items()}
            dom_is_blue = (min(dists_dom, key=dists_dom.get) == 3)
            # 小簇是否偏白: L*>60 且 饱和度低 (|a*|<12, |b*|<12)
            other_is_white = (median_other[0] > 60 and abs(median_other[1]) < 12 and abs(median_other[2]) < 12)
            if dom_is_blue and other_is_white:
                dists_dom_px = np.sqrt((cols[dom_idx] - u)**2 + (rows[dom_idx] - v)**2)
                dists_other_px = np.sqrt((cols[other_idx] - u)**2 + (rows[other_idx] - v)**2)
                mean_dom_dist = dists_dom_px.mean()
                mean_other_dist = dists_other_px.mean()
                if verbose:
                    print(f"    center[{i_pt}] @ ({u},{v}) B/W logo: "
                          f"蓝距={mean_dom_dist:.1f}px 白距={mean_other_dist:.1f}px")
                if mean_other_dist > mean_dom_dist:
                    # 白色在边缘, 蓝色在中心 (logo) → 取白色簇
                    median_lab = median_other
                    n_dom = len(other_idx)
                    if verbose:
                        print(f"      → logo修正: 取白色簇 Lab=({median_lab[0]:.1f},{median_lab[1]:.1f},{median_lab[2]:.1f})")

        if verbose:
            print(f"    center[{i_pt}] @ ({u},{v}) n_total={n_total} n_dom={n_dom} "
                  f"Lab=({median_lab[0]:.1f},{median_lab[1]:.1f},{median_lab[2]:.1f})")

        # 5. Mahalanobis 分类
        all_dists: Dict[int, float] = {}
        candidates: List[Tuple[int, float]] = []
        for cid, st in stats.items():
            d = _mahal_distance(median_lab, st["center"], st["inv_cov"])
            all_dists[cid] = d
            if d <= st["radius_90"]:
                candidates.append((cid, d))

        if verbose:
            dist_str = " ".join(
                f"{CNAME.get(c, c)}={all_dists[c]:.2f}"
                f"{'*' if c in [x[0] for x in candidates] else ''}"
                for c in sorted(all_dists.keys()))
            print(f"      dist: {dist_str}")

        is_low_conf = False
        if len(candidates) == 1:
            best_id = candidates[0][0]
            reason = "唯一命中 90%椭球"
        elif len(candidates) == 0:
            best_id = min(
                stats.keys(),
                key=lambda c: _mahal_distance(median_lab, stats[c]["center"], stats[c]["inv_cov"]),
            )
            reason = "无命中, 取最近"
            is_low_conf = True
        else:
            best_id = min(candidates, key=lambda x: x[1])[0]
            cand_names = [f"{CNAME.get(c, c)}(d={d:.2f})" for c, d in candidates]
            reason = f"多候选({', '.join(cand_names)}), 取最近"

        # 去重保护
        phys_id = _COLOR_ID_TO_PHYSICAL[best_id]
        if phys_id in used_ids:
            remaining_phys = [p for p in range(6) if p not in used_ids]
            remaining_color_ids = [c for c in stats.keys() if _COLOR_ID_TO_PHYSICAL[c] in remaining_phys]
            if remaining_color_ids:
                old_color = best_id
                best_id = min(
                    remaining_color_ids,
                    key=lambda c: _mahal_distance(median_lab, stats[c]["center"], stats[c]["inv_cov"]),
                )
                phys_id = _COLOR_ID_TO_PHYSICAL[best_id]
                reason += f" | 去重: {CNAME[old_color]}已用 → {CNAME[best_id]}"

        used_ids.add(phys_id)
        results[phys_id] = pt.copy()
        if is_low_conf:
            low_conf_phys.add(phys_id)
        center_details[phys_id] = {
            "best_color": best_id,
            "mahal_dist": float(all_dists[best_id]),
            "radius_90": float(stats[best_id]["radius_90"]),
            "in_r90": not is_low_conf,
        }

        if verbose:
            face = _PHYS_ID_TO_FACE[phys_id]
            print(f"      → {face} ({CNAME[best_id]})  [{reason}]")

    return results, low_conf_phys, center_details


# ---------------------------------------------------------------------------
# 函数 2: 有色中心 PnP
# ---------------------------------------------------------------------------

def coarse_pose_from_colored_centers(
    centers_dict: Dict[int, np.ndarray],
    K: np.ndarray,
    cube_bbox: Optional[Tuple[int, int, int, int]] = None,
    low_conf_phys: Optional[set] = None,
    verbose: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """用已识别的有色中心点计算初始位姿.

    Args:
        centers_dict: {physical_id: [x, y]}.
        K: 相机内参 (3, 3).
        cube_bbox: (x, y, w, h) 可选, 2 中心时用于合成第三点.
        low_conf_phys: 未命中 90% 椭球的 physical_id 集合, P3P 失败时优先剔除.
        verbose: 打印 PnP 诊断信息.

    Returns:
        [(rvec_3x1, tvec_3x1), ...] 至少 1 个候选, 或 None.
        当 n==2 时可能返回多个 P3P 解, 供上游多初始值 LM 轮询.
    """
    n = len(centers_dict)
    if n < 2:
        if verbose:
            print(f"  [coarse_pnp] FAIL: 仅 {n} 个中心点, 需 >=2")
        return None

    obj_pts = np.array([CENTERS_3D[cid] for cid in centers_dict.keys()], dtype=np.float64)
    img_pts = np.array(list(centers_dict.values()), dtype=np.float64)

    if verbose:
        cids_str = ", ".join(f"{_PHYS_ID_TO_FACE[cid]}" for cid in centers_dict.keys())
        print(f"  [coarse_pnp] {n} 个中心: {cids_str}")

    if n >= 6:
        # ITERATIVE (DLT 初值) 稳定, DLT 需 >=6 点
        success, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if success:
            if verbose:
                print(f"    solvePnP ITERATIVE 成功, rvec={rvec.flatten()}, tvec={tvec.flatten()}")
            return [(rvec, tvec)]
        if verbose:
            print(f"    solvePnP ITERATIVE 失败")
        return None

    if n >= 4:
        # EPNP 只需 >=4 点, 4~5 点时替代 ITERATIVE
        success, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_EPNP
        )
        if success:
            if verbose:
                print(f"    solvePnP EPNP 成功, rvec={rvec.flatten()}, tvec={tvec.flatten()}")
            return [(rvec, tvec)]
        if verbose:
            print(f"    solvePnP EPNP 失败")
        return None

    if n == 2:
        # 用 bbox 中心作为 cube center (0,0,0) 的近似投影点, 扩为 3 点
        if cube_bbox is None:
            if verbose:
                print(f"    FAIL: 2 中心但无 bbox, 无法合成第三点")
            return None
        bx, by, bw, bh = cube_bbox
        bbox_center = np.array([[bx + bw / 2.0, by + bh / 2.0]], dtype=np.float64)
        if verbose:
            print(f"    2→3 点: 追加 bbox 中心 ({bbox_center[0,0]:.0f}, {bbox_center[0,1]:.0f}) → cube origin")
        obj_pts = np.vstack([obj_pts, [[0.0, 0.0, 0.0]]])
        img_pts = np.vstack([img_pts, bbox_center])

    # n == 3 (或扩至 3): P3P + 法线可见性仲裁
    success, rvecs, tvecs = cv2.solveP3P(obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_P3P)
    if not success or not rvecs:
        if verbose:
            print(f"    P3P 失败")
        return None

    if verbose:
        print(f"    P3P 返回 {len(rvecs)} 个解")

    # 仲裁: 收集所有中心面均朝向相机的解
    valid_candidates: list = []
    for i_sol, (rv, tv) in enumerate(zip(rvecs, tvecs)):
        R_mat, _ = cv2.Rodrigues(rv)
        valid = True
        for cid in centers_dict.keys():
            face = _PHYS_ID_TO_FACE[cid]
            local_normal = CENTERS_3D[cid] / 1.5  # 归一化到单位法向
            camera_normal = R_mat @ local_normal
            if camera_normal[2] >= -1e-4:
                valid = False
                break
        if verbose:
            status = "✓" if valid else "✗ (面朝后)"
            print(f"      sol[{i_sol}]: rvec={rv.flatten()} {status}")
        if valid:
            valid_candidates.append((rv, tv))

    if valid_candidates:
        if verbose and len(valid_candidates) > 1:
            print(f"    收集 {len(valid_candidates)} 个有效 P3P 解, 供多初始值轮询")
        return valid_candidates

    # 所有 P3P 解均被面朝后检查拒绝
    if cube_bbox is not None and n == 3 and low_conf_phys:
        bad_phys = low_conf_phys & set(centers_dict.keys())
        phys_to_remove = next(iter(bad_phys)) if bad_phys else None

        if phys_to_remove is not None:
            subset = {c: centers_dict[c] for c in centers_dict if c != phys_to_remove}
            bx, by, bw, bh = cube_bbox
            bbox_center_pt = np.array([[bx + bw / 2.0, by + bh / 2.0]], dtype=np.float64)
            obj_pts2 = np.array([CENTERS_3D[c] for c in subset.keys()], dtype=np.float64)
            img_pts2 = np.array(list(subset.values()), dtype=np.float64)
            obj_pts2 = np.vstack([obj_pts2, [[0.0, 0.0, 0.0]]])
            img_pts2 = np.vstack([img_pts2, bbox_center_pt])

            success2, rvecs2, tvecs2 = cv2.solveP3P(obj_pts2, img_pts2, K, None, flags=cv2.SOLVEPNP_P3P)
            if success2 and rvecs2:
                for rv2, tv2 in zip(rvecs2, tvecs2):
                    if _check_centers_visible(rv2, subset):
                        if verbose:
                            print(f"    剔除低置信 {_PHYS_ID_TO_FACE.get(phys_to_remove, phys_to_remove)} "
                                  f"→ 2中心+bbox P3P 成功")
                        return [(rv2, tv2)]

    if verbose:
        print(f"    所有解均有面朝后, 取第一个")
    return [(rvecs[0], tvecs[0])]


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
    verbose: bool = False,
) -> Optional[Dict]:
    """对指定轴做 LM 优化 (8 参数).

    从 3 组 θ 初值启动: (0,0), (15,0), (0,15), 选 cost 最小者.
    """
    lower = np.array([-np.inf]*6 + [-THETA_BOUND_RAD, -THETA_BOUND_RAD])
    upper = np.array([+np.inf]*6 + [+THETA_BOUND_RAD, +THETA_BOUND_RAD])

    theta_grid = [-30.0, -15.0, 0.0, 15.0, 30.0]
    warm_starts: List[Tuple[float, float]] = [(t1, t2) for t1 in theta_grid for t2 in theta_grid]
    best: Optional[Dict] = None

    if verbose:
        print(f"  [LM axis={axis}] {len(warm_starts)} warm-starts, max_nfev={max_nfev}")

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
        except Exception as e:
            if verbose:
                print(f"    θ0=({t1_deg:+d},{t2_deg:+d}): LM 异常 {e}")
            continue
        if not np.isfinite(res.cost):
            if verbose:
                print(f"    θ0=({t1_deg:+d},{t2_deg:+d}): cost 非有限")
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
        cost_c = 0.5 * float(np.sum(rc * rc))
        cost_v = 0.5 * float(np.sum(rv * rv))
        cost_e = 0.5 * float(np.sum(re * re))
        cost_b = 0.5 * float(np.sum(rb * rb))

        candidate = {
            'axis': axis,
            'rvec': rvec_e,
            'tvec': tvec_e,
            'theta1_deg': t1,
            'theta2_deg': t2,
            'cost': cost,
            'cost_center': cost_c,
            'cost_corner': cost_v,
            'cost_edge': cost_e,
            'cost_bbox': cost_b,
        }
        if verbose:
            marker = " *" if (best is None or cost < best['cost']) else ""
            nfev_str = f"nfev={res.nfev}" if hasattr(res, 'nfev') else ""
            print(f"    θ0=({t1_deg:+.0f},{t2_deg:+.0f}) → θ=({t1:+.1f},{t2:+.1f}) "
                  f"cost={cost:.1f} (c={cost_c:.1f} v={cost_v:.1f} e={cost_e:.1f} b={cost_b:.1f}) "
                  f"{nfev_str}{marker}")
        if best is None or cost < best['cost']:
            best = candidate

    return best


def _refine_zero_theta(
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
    verbose: bool = False,
) -> Optional[Dict]:
    """θ=(0,0) 固定, 仅优化 rvec/tvec (6 参数). 用于三轴 cost 接近时的回退."""

    def _residual_zero_theta(params6, cdict, yolo_corners, hsegs, hbuckets, K_, axis_,
                             cube_bbox_, wc, wv, we, wb):
        """6-param residual wrapper: params = [rvec₃, tvec₃], θ₁=θ₂=0."""
        full = np.concatenate([params6, [0.0, 0.0]])
        return joint_residual_color(
            full, cdict, yolo_corners, hsegs, hbuckets,
            K_, axis_, cube_bbox_, wc, wv, we, wb,
        )

    params0 = np.concatenate([rvec0.flatten(), tvec0.flatten()])

    try:
        res = least_squares(
            _residual_zero_theta,
            params0,
            args=(centers_dict, yolo_corners_2d, hough_segs, hough_buckets,
                  K, 'z', cube_bbox, w_center, w_corner, w_edge, w_bbox),
            method='trf', loss='soft_l1', f_scale=20.0,
            max_nfev=max_nfev,
        )
    except Exception as e:
        if verbose:
            print(f"    θ=(0,0): LM 异常 {e}")
        return None

    if not np.isfinite(res.cost):
        if verbose:
            print(f"    θ=(0,0): cost 非有限")
        return None

    x = np.concatenate([res.x, [0.0, 0.0]])  # 恢复为 8 参数
    rc_arr = joint_residual_color(
        x, centers_dict, yolo_corners_2d, hough_segs, hough_buckets,
        K, 'z', cube_bbox, w_center, w_corner, w_edge, w_bbox,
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
        'axis': 'z',
        'rvec': x[0:3].reshape(3, 1),
        'tvec': x[3:6].reshape(3, 1),
        'theta1_deg': 0.0,
        'theta2_deg': 0.0,
        'cost': cost,
        'cost_center': 0.5 * float(np.sum(rc * rc)),
        'cost_corner': 0.5 * float(np.sum(rv * rv)),
        'cost_edge': 0.5 * float(np.sum(re * re)),
        'cost_bbox': 0.5 * float(np.sum(rb * rb)),
    }

    if verbose:
        nfev_str = f"nfev={res.nfev}" if hasattr(res, 'nfev') else ""
        print(f"    θ=(0,0) → cost={cost:.1f} "
              f"(c={candidate['cost_center']:.1f} v={candidate['cost_corner']:.1f} "
              f"e={candidate['cost_edge']:.1f} b={candidate['cost_bbox']:.1f}) "
              f"{nfev_str}")

    return candidate


def refine_pose_with_corners(
    rvec0: np.ndarray,
    tvec0: np.ndarray,
    yolo_corners_2d: Optional[np.ndarray],
    K: np.ndarray,
    dist_threshold_px: float = 150.0,
    verbose: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """用匈牙利匹配 YOLO 角点→模型角点, 再做 PnP 精化 rvec/tvec.

    当前仅 2 个 YOLO 中心时 PnP 初值不准, 但 YOLO 通常检出 4-5 个角点。
    用匈牙利建立硬对应后, cv2.solvePnP 可以做大范围旋转修正。

    θ 固定为 (0,0), 形态学留给后续三轴 LM。
    """
    if yolo_corners_2d is None or len(yolo_corners_2d) < 3:
        return None

    yolo_pts = np.asarray(yolo_corners_2d, dtype=np.float64)

    # 模型角点 (θ=0, 即 CORNERS_3D_BASE)
    corners_3d = get_dynamic_corners('z', 0.0, 0.0)

    # 仅保留可见角
    vis_idx = _visible_corner_indices(rvec0)
    if vis_idx.size < 3:
        if verbose:
            print(f"  [corner_pnp] 可见角仅 {vis_idx.size} 个 (<3), 跳过")
        return None

    visible_3d = corners_3d[vis_idx]
    proj_2d, _ = cv2.projectPoints(visible_3d, rvec0, tvec0, K, None)
    proj_2d = proj_2d.reshape(-1, 2)

    # 匈牙利匹配
    cost = np.linalg.norm(yolo_pts[:, None, :] - proj_2d[None, :, :], axis=2)
    if not np.isfinite(cost).all():
        if verbose:
            print(f"  [corner_pnp] 投影含 NaN/Inf, 跳过")
        return None
    y_idx, m_local = linear_sum_assignment(cost)

    # 距离过滤
    kept_pairs = []
    for yi, mi in zip(y_idx, m_local):
        d = float(cost[yi, mi])
        if d < dist_threshold_px:
            kept_pairs.append((int(yi), int(mi), d))

    if verbose:
        n_total = len(y_idx)
        n_kept = len(kept_pairs)
        print(f"  [corner_pnp] YOLO={len(yolo_pts)} 可见模型角={vis_idx.size} "
              f"匈牙利={n_total} 阈值后={n_kept} "
              f"({'成功' if n_kept >= 3 else '不足3对'})")
        for yi, mi, d in kept_pairs:
            name = CORNER_NAMES[int(vis_idx[mi])]
            yc = yolo_pts[yi]
            mp = proj_2d[mi]
            print(f"    YOLO[{yi}] ({yc[0]:.0f},{yc[1]:.0f}) ↔ {name} "
                  f"({mp[0]:.0f},{mp[1]:.0f}) dist={d:.0f}px")
        # 同时列出被过滤掉的配对
        filtered = [(int(yi), int(mi), float(cost[yi, mi]))
                    for yi, mi in zip(y_idx, m_local)
                    if float(cost[yi, mi]) >= dist_threshold_px]
        for yi, mi, d in filtered:
            name = CORNER_NAMES[int(vis_idx[mi])]
            print(f"    [filtered] YOLO[{yi}] ↔ {name} dist={d:.0f}px")

    if len(kept_pairs) < 3:
        return None

    obj_pts = np.array([visible_3d[mi] for _, mi, _ in kept_pairs], dtype=np.float64)
    img_pts = np.array([yolo_pts[yi] for yi, _, _ in kept_pairs], dtype=np.float64)

    success, rvec_out, tvec_out = cv2.solvePnP(
        obj_pts, img_pts, K, None,
        rvec=rvec0.copy(), tvec=tvec0.copy(),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        if verbose:
            print(f"    cv2.solvePnP 失败")
        return None

    if verbose:
        delta_r_deg = float(np.linalg.norm(rvec_out - rvec0)) * 180.0 / math.pi
        delta_t = float(np.linalg.norm(tvec_out - tvec0))
        print(f"    rvec Δ={delta_r_deg:.1f}°  tvec Δ={delta_t:.1f}")

    return rvec_out, tvec_out


# ---------------------------------------------------------------------------
# 并行辅助: 模块级函数供 ProcessPoolExecutor 序列化
# ---------------------------------------------------------------------------

def _refine_single_axis(args: Tuple) -> Optional[Dict]:
    """ProcessPoolExecutor 用模块级包装, 供 pickle 序列化."""
    (axis, rvec_init, tvec_init, centers_dict, yolo_corners_2d,
     hough_segs, hough_buckets, cube_bbox, K,
     w_center, w_corner, w_edge, w_bbox, max_nfev, verbose) = args
    return refine_pose_per_axis(
        axis, rvec_init, tvec_init, centers_dict,
        yolo_corners_2d, hough_segs, hough_buckets,
        cube_bbox, K,
        w_center=w_center, w_corner=w_corner,
        w_edge=w_edge, w_bbox=w_bbox,
        max_nfev=max_nfev,
        verbose=verbose,
    )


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
    verbose: bool = False,
    parallel_axes: bool = True,
    override_centers_dict: Optional[Dict[int, np.ndarray]] = None,
    cube_mask: Optional[np.ndarray] = None,
    diagnostic_callback: Optional[Callable[[Dict], None]] = None,
) -> Dict:
    """先采色破对称性, 再有色中心 PnP + 三轴轮询 LM.

    Returns 格式与 solve_pose_v1 兼容:
        {'rvec', 'tvec', 'axis', 'theta1_deg', 'theta2_deg',
         'cost', 'cost_center', 'cost_corner', 'cost_edge', 'cost_bbox',
         'centers_dict', 'axis_results'}
    cente_dict': {physical_id: [x, y]} 供下游调试.
    axis_results: dict[axis] → per-axis refine result, 供调试.

    override_centers_dict: 若提供, 跳过 identify_centers_by_color,
        直接使用此映射 {physical_id: [x, y]} (用于 C/D 一致性修正).
    cube_mask: cube 分割掩码 (H, W) uint8, 传给 identify_centers_by_color.
    diagnostic_callback: 可选中间结果回调, 发布中心身份、初始候选与轴优化结果。
    """
    fail = {
        'rvec': None, 'tvec': None, 'axis': None,
        'theta1_deg': None, 'theta2_deg': None,
        'cost': float('inf'), 'cost_center': float('inf'),
        'cost_corner': float('inf'), 'cost_edge': float('inf'),
        'cost_bbox': float('inf'),
        'centers_dict': {}, 'center_details': {}, 'axis_results': {},
    }

    def publish(**details):
        if diagnostic_callback is not None:
            diagnostic_callback(details)

    # ① 采色识别中心点
    if yolo_centers_2d is None or len(yolo_centers_2d) < 2:
        if verbose:
            print(f"  [solve_pose] FAIL: centers_2d 不足 2 个")
        fail['failure_reason'] = 'insufficient_detected_centers'
        publish(**fail)
        return fail

    if not mahal_params_path:
        mahal_params_path = _DEFAULT_MAHAL_PARAMS_PATH

    if verbose:
        n_c = len(yolo_centers_2d)
        n_v = len(yolo_corners_2d) if yolo_corners_2d is not None else 0
        n_h = len(hough_segs) if hough_segs is not None else 0
        print(f"[solve_pose] centers={n_c} corners={n_v} hough={n_h} "
              f"bbox=({cube_bbox[0]},{cube_bbox[1]},{cube_bbox[2]},{cube_bbox[3]}) "
              f"prior={'yes' if rvec0 is not None else 'no'}")

    if override_centers_dict is not None:
        centers_dict = override_centers_dict
        low_conf_phys: Set[int] = set()
        center_details: Dict[int, dict] = {}
        if verbose:
            cids_str = ", ".join(f"{_PHYS_ID_TO_FACE[cid]}" for cid in centers_dict.keys())
            print(f"  [solve_pose] override_centers_dict: {cids_str}")
    else:
        centers_dict, low_conf_phys, center_details = identify_centers_by_color(
            image_bgr, yolo_centers_2d, mahal_params_path,
            cube_mask=cube_mask, cube_bbox=cube_bbox, verbose=verbose,
        )
    fail['centers_dict'] = centers_dict
    fail['center_details'] = center_details
    publish(centers_dict=centers_dict, center_details=center_details)
    if len(centers_dict) < 2:
        if verbose:
            print(f"  [solve_pose] FAIL: 颜色识别后仅 {len(centers_dict)} 个中心")
        fail['failure_reason'] = 'insufficient_identified_centers'
        return fail

    # ② 有色中心 PnP (有外部 prior 则验证朝向, 不可用时回退到 coarse PnP)
    prior_ok = False
    if rvec0 is not None and tvec0 is not None:
        rvec_init = rvec0.reshape(3, 1).astype(np.float64).copy()
        tvec_init = tvec0.reshape(3, 1).astype(np.float64).copy()
        prior_ok = _check_centers_visible(rvec_init, centers_dict)
        if verbose:
            status = "OK" if prior_ok else "REJECTED (面朝后)"
            print(f"  [coarse_pnp] 外部 prior: rvec={rvec_init.flatten()}, tvec={tvec_init.flatten()} [{status}]")

    # ② 收集初始化候选
    init_candidates: List[Tuple[np.ndarray, np.ndarray]] = []
    if prior_ok:
        init_candidates = [(rvec0.reshape(3, 1).astype(np.float64).copy(),
                            tvec0.reshape(3, 1).astype(np.float64).copy())]
    else:
        pnp_results = coarse_pose_from_colored_centers(
            centers_dict, K, cube_bbox, low_conf_phys=low_conf_phys, verbose=verbose)
        if pnp_results is None:
            if verbose:
                print(f"  [solve_pose] FAIL: PnP 失败")
            fail['failure_reason'] = 'initial_pnp_failed'
            return fail
        init_candidates = pnp_results

    publish(initial_candidates=[{'rvec': r, 'tvec': t} for r, t in init_candidates])

    # 候选太少时用随机扰动补充 (2 中心时 P3P 常只返回 1 个有效解)
    if len(init_candidates) == 1:
        rv0, tv0 = init_candidates[0]
        theta0 = np.linalg.norm(rv0)
        if theta0 > 1e-6:
            axis0 = rv0 / theta0
        else:
            axis0 = np.array([[0.0], [0.0], [1.0]])
        for angle_deg in [-30, -15, 15, 30]:
            rot, _ = cv2.Rodrigues(axis0 * math.radians(angle_deg))
            rv_pert, _ = cv2.Rodrigues(rot @ cv2.Rodrigues(rv0)[0])
            init_candidates.append((rv_pert.reshape(3, 1), tv0.copy()))

    if verbose and len(init_candidates) > 1:
        print(f"  [solve_pose] 多初始值轮询: {len(init_candidates)} 个候选")

    # ③+④ 对每个候选: 角点精化 + 三轴轮询, 选全局最优
    axis_results: Dict[str, Dict] = {}
    best = None

    for cand_idx, (rvec_init, tvec_init) in enumerate(init_candidates):
        if verbose and len(init_candidates) > 1:
            print(f"  [candidate {cand_idx}] rvec={rvec_init.flatten()}")

        # ③ 角点驱动 PnP 精化
        if yolo_corners_2d is not None and len(yolo_corners_2d) >= 3:
            corner_refined = refine_pose_with_corners(
                rvec_init, tvec_init, yolo_corners_2d, K, verbose=verbose)
            if corner_refined is not None:
                rvec_init, tvec_init = corner_refined

        # ④ 三轴轮询
        if not parallel_axes:
            for axis in ('x', 'y', 'z'):
                result = refine_pose_per_axis(
                    axis, rvec_init, tvec_init, centers_dict,
                    yolo_corners_2d, hough_segs, hough_buckets,
                    cube_bbox, K,
                    w_center=w_center, w_corner=w_corner,
                    w_edge=w_edge, w_bbox=w_bbox,
                    max_nfev=max_nfev, verbose=verbose,
                )
                if result is not None:
                    axis_results[axis] = result
                    publish(candidate=cand_idx, axis_result=result)
                    if best is None or result['cost'] < best['cost']:
                        best = result
        else:
            _task_args = [
                (a, rvec_init, tvec_init, centers_dict,
                 yolo_corners_2d, hough_segs, hough_buckets, cube_bbox, K,
                 w_center, w_corner, w_edge, w_bbox, max_nfev, verbose)
                for a in ('x', 'y', 'z')
            ]

            try:
                _mp_ctx = mp.get_context('fork')
            except (ValueError, AttributeError):
                _mp_ctx = None

            if _mp_ctx is not None:
                with ProcessPoolExecutor(max_workers=3, mp_context=_mp_ctx) as executor:
                    futures = {executor.submit(_refine_single_axis, ta): ta[0] for ta in _task_args}
                    for fut in as_completed(futures):
                        axis = futures[fut]
                        try:
                            result = fut.result()
                        except Exception as e:
                            if verbose:
                                print(f"  [LM axis={axis}] 进程执行异常: {e}")
                            result = None
                        if result is not None:
                            axis_results[axis] = result
                            if best is None or result['cost'] < best['cost']:
                                best = result
            else:
                for axis in ('x', 'y', 'z'):
                    result = refine_pose_per_axis(
                        axis, rvec_init, tvec_init, centers_dict,
                        yolo_corners_2d, hough_segs, hough_buckets,
                        cube_bbox, K,
                        w_center=w_center, w_corner=w_corner,
                        w_edge=w_edge, w_bbox=w_bbox,
                        max_nfev=max_nfev, verbose=verbose,
                    )
                    if result is not None:
                        axis_results[axis] = result
                        if best is None or result['cost'] < best['cost']:
                            best = result

    if best is None:
        if verbose:
            print(f"  [solve_pose] FAIL: 三轴 LM 均失败")
        fail['failure_reason'] = 'all_axis_refinements_failed'
        fail['axis_results'] = axis_results
        return fail

    # ⑤ θ=0 回退: 三轴 cost 接近时, 形态学旋转可能只是噪声, 尝试 θ=(0,0)
    if len(axis_results) >= 2:
        ax_costs = [r['cost'] for r in axis_results.values()]
        spread_ratio = max(ax_costs) / min(ax_costs) if min(ax_costs) > 0 else float('inf')
        if verbose:
            print(f"  [zero_theta] 三轴 cost max/min={spread_ratio:.3f}")
        if spread_ratio < 1.15:
            zero = _refine_zero_theta(
                rvec_init, tvec_init, centers_dict,
                yolo_corners_2d, hough_segs, hough_buckets,
                cube_bbox, K,
                w_center=w_center, w_corner=w_corner,
                w_edge=w_edge, w_bbox=w_bbox,
                max_nfev=max_nfev,
                verbose=verbose,
            )
            if zero is not None and zero['cost'] < best['cost']:
                if verbose:
                    print(f"    → θ=(0,0) 胜出: cost={zero['cost']:.1f} < {best['cost']:.1f}")
                axis_results['zero'] = zero
                best = zero
            elif zero is not None and verbose:
                print(f"    → 保留三轴最优: cost={best['cost']:.1f} <= {zero['cost']:.1f}")

    if verbose:
        print(f"  [solve_pose] ✓ 选中 axis={best['axis']} "
              f"θ=({best['theta1_deg']:+.1f},{best['theta2_deg']:+.1f}) "
              f"cost={best['cost']:.1f} "
              f"(c={best['cost_center']:.1f} v={best['cost_corner']:.1f} "
              f"e={best['cost_edge']:.1f} b={best['cost_bbox']:.1f})")
        # 打印 axis 对比汇总
        if len(axis_results) > 1:
            summary = " | ".join(
                f"{a}: cost={axis_results[a]['cost']:.0f} θ=({axis_results[a]['theta1_deg']:+.1f},{axis_results[a]['theta2_deg']:+.1f})"
                for a in ('x', 'y', 'z') if a in axis_results)
            print(f"    三轴对比: {summary}")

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
        'center_details': center_details,
        'axis_results': axis_results,
    }
