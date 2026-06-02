"""束搜索核心算法: 状态展开、评分、修剪、回溯."""

from __future__ import annotations

import sys
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

_PERCEPTION_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PERCEPTION_ROOT))

from engine.cube_state import CubeStateEngine
from core.utils.cube_model import FACE_NORMALS, FACELET_TO_FACE
from beam_core.beam_node import BeamNode, BeamSearchResult

logger = logging.getLogger("beam_search")

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 13 种动作: 12 面转动 + 1 无操作
ALL_ACTIONS: List[Optional[str]] = [
    'U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
    'F', "F'", 'B', "B'",
    None,
]

UNKNOWN = 7

# Body-frame 常量 (与 state_sync.py 保持一致)
FACE_NAMES = ['U', 'R', 'F', 'D', 'L', 'B']
FACE_RANGES = [range(0, 9), range(9, 18), range(18, 27),
               range(27, 36), range(36, 45), range(45, 54)]
GEO_FACE_OF_CENTER = {4: 'U', 13: 'R', 22: 'F', 31: 'D', 40: 'L', 49: 'B'}
FACE_START = {'U': 0, 'R': 9, 'F': 18, 'D': 27, 'L': 36, 'B': 45}

# WCA 标准色 → 面字母映射 (center 颜色不变, 所有合法状态通用)
VIRT_COLOR_TO_FACE = {0: 'U', 1: 'D', 2: 'F', 3: 'B', 4: 'R', 5: 'L'}


# ---------------------------------------------------------------------------
# Pose normalization
# ---------------------------------------------------------------------------
def normalize_pose(theta1_deg: float, theta2_deg: float) -> Tuple[float, float]:
    """吸附 theta 到 0° (PnP solver 约束 theta ∈ [-45°, 45°])."""
    return (0.0, 0.0)


# ---------------------------------------------------------------------------
# Visible facelets
# ---------------------------------------------------------------------------
def compute_visible_facelets(rvec: np.ndarray, axis: str = 'z',
                             theta1_deg: float = 0.0,
                             theta2_deg: float = 0.0) -> List[int]:
    """从 rvec 计算哪些 facelet 朝向相机.

    使用 snap 后的 theta=(0,0), 只需基于面法向判断.
    """
    R_mat, _ = cv2.Rodrigues(rvec)
    visible: List[int] = []
    for i in range(54):
        face = FACELET_TO_FACE[i]
        n_cam = R_mat @ FACE_NORMALS[face]
        if float(n_cam[2]) < 0.0:
            visible.append(i)
    return visible


# ---------------------------------------------------------------------------
# State expansion
# ---------------------------------------------------------------------------
def expand_states(state: CubeStateEngine) -> List[Tuple[Optional[str], CubeStateEngine]]:
    """对给定状态应用全部 13 种动作, 返回 (action, new_state) 列表.

    每个 new_state 通过复制三个 bitboard 整数创建 (轻量深拷贝).
    """
    results: List[Tuple[Optional[str], CubeStateEngine]] = []

    for action in ALL_ACTIONS:
        new_state = CubeStateEngine()
        new_state.state_1 = state.state_1
        new_state.state_2 = state.state_2
        new_state.state_3 = state.state_3

        if action is not None:
            new_state.apply_move(action)

        results.append((action, new_state))

    return results


# ---------------------------------------------------------------------------
# Per-frame alignment
# ---------------------------------------------------------------------------
def _align_observed_to_logical(observed_colors: List[int],
                                logical_colors: List[int]) -> List[int]:
    """将观测色从几何坐标系对齐到逻辑坐标系.

    通过 center 颜色匹配建立 face-to-face 映射,
    然后将观测 facelet 按面复制到逻辑坐标.

    Returns:
        aligned[54]: 逻辑坐标系下的观测色, 未映射面元为 UNKNOWN
    """
    # 1. 建立 geo_face → logical_face 映射 (通过 center 颜色)
    geo_to_logical: Dict[str, str] = {}
    for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
        obs_c = observed_colors[center_idx]
        if obs_c == UNKNOWN:
            continue
        logical_face = VIRT_COLOR_TO_FACE.get(obs_c)
        if logical_face is not None:
            geo_to_logical[geo_face] = logical_face

    # 2. 按面复制 facelet
    aligned = [UNKNOWN] * 54
    for geo_face, log_face in geo_to_logical.items():
        geo_start = FACE_START[geo_face]
        log_start = FACE_START[log_face]
        for local_i in range(9):
            aligned[log_start + local_i] = observed_colors[geo_start + local_i]

    return aligned


# ---------------------------------------------------------------------------
# Observed → Standard alignment (face-level Kabsch)
# ---------------------------------------------------------------------------
def align_observed_to_standard(observed_colors: List[int]) -> List[int]:
    """将观测色从 body-frame (PnP几何系) 对齐到 WCA 标准展开图布局.

    通过可见 center 颜色建立 geo_face → std_face 映射, 用 Kabsch 求 SO(3)
    旋转矩阵, 将 54 个 BASE_POSITIONS 旋转后做 NN 匹配.

    标准布局: U(白)上, L(橙)/F(绿)/R(红)/B(蓝)中行, D(黄)下.
    """
    _PERCEPTION_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_PERCEPTION_ROOT))
    from core.utils.cube_model import BASE_POSITIONS, FACE_NORMALS

    if observed_colors is None:
        return [UNKNOWN] * 54

    # Step 1: 建立 geo_face → std_face 映射 (通过 center 颜色)
    geo_to_std: Dict[str, str] = {}
    for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
        oc = observed_colors[center_idx]
        if oc == UNKNOWN:
            continue
        std_face = VIRT_COLOR_TO_FACE.get(oc)
        if std_face is not None:
            geo_to_std[geo_face] = std_face

    if len(geo_to_std) < 2:
        # 回退: 逐面复制, 无面内旋转
        remapped = [UNKNOWN] * 54
        for geo_face, std_face in geo_to_std.items():
            src_start = FACE_START[geo_face]
            dst_start = FACE_START[std_face]
            for local_i in range(9):
                remapped[dst_start + local_i] = observed_colors[src_start + local_i]
        return remapped

    # Step 2: Kabsch 求 SO(3) 旋转 (geometry → standard)
    geo_n, std_n = [], []
    for geo_f, std_f in geo_to_std.items():
        geo_n.append(FACE_NORMALS[geo_f])
        std_n.append(FACE_NORMALS[std_f])
    A = np.array(geo_n).T
    B = np.array(std_n).T
    M = B @ A.T
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt

    # Step 3: 旋转 BASE_POSITIONS, NN 匹配
    rotated = (R @ BASE_POSITIONS.T).T
    remapped = [UNKNOWN] * 54
    for std_i in range(54):
        target = BASE_POSITIONS[std_i]
        dists = np.sum((rotated - target) ** 2, axis=1)
        geo_i = int(np.argmin(dists))
        if observed_colors[geo_i] != UNKNOWN:
            remapped[std_i] = observed_colors[geo_i]

    return remapped


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_state(logical_state: CubeStateEngine,
                obs: Any,  # FrameObservation
                visible_facelets: List[int],
                debug: bool = False,
                red_orange_tolerance: bool = False) -> float:
    """对单个假设逻辑状态评分.

    先将观测色通过 Kabsch 对齐到 WCA 标准布局, 再与逻辑状态逐索引比较.
    逻辑状态 (CubeStateEngine) 本身使用 WCA 标准 body-frame 索引体系.

    若 red_orange_tolerance=True, 红(4)/橙(5) 互换得 0.5 分 (而非 0).
    """
    logical_colors = logical_state.get_all_facelets()
    observed_colors = obs.colors_array if obs.colors_array is not None else [UNKNOWN] * 54

    # Kabsch 对齐: body-frame (PnP几何系) → WCA 标准布局
    aligned_obs = align_observed_to_standard(observed_colors)

    # D face convention fix: 3D model (BASE_POSITIONS) has row0=B-adjacent,
    # engine/move_tables has row0=F-adjacent. Swap rows 0↔2 for D face.
    aligned_obs = list(aligned_obs)
    aligned_obs[27:30], aligned_obs[33:36] = aligned_obs[33:36], aligned_obs[27:30]

    # 比较所有 54 个面元 (aligned_obs 中不可见的面元已标记为 UNKNOWN)
    matches = 0.0
    total_vis = 0
    for idx in range(54):
        ao = aligned_obs[idx]
        if ao == UNKNOWN:
            continue
        lc = logical_colors[idx]
        if lc == UNKNOWN:
            continue
        total_vis += 1
        if ao == lc:
            matches += 1.0
        elif red_orange_tolerance and {ao, lc} == {4, 5}:
            matches += 0.5

    if debug and total_vis > 0:
        for fname, frange in zip(FACE_NAMES, FACE_RANGES):
            f_matches = 0
            f_total = 0
            for idx in frange:
                ao = aligned_obs[idx]
                if ao == UNKNOWN:
                    continue
                lc = logical_colors[idx]
                if lc == UNKNOWN:
                    continue
                f_total += 1
                if ao == lc:
                    f_matches += 1
            if f_total > 0:
                import logging
                logging.getLogger("beam_search").debug(
                    "  Face %s: %d/%d matched", fname, f_matches, f_total,
                )

    return float(matches)


def compute_score_threshold(observed_colors: List[int]) -> float:
    """计算可靠得分阈值.

    阈值 = 非红橙可见片数 + 0.5 * 红橙可见片数 - 2.
    低于此阈值的 score_state 结果视为不可靠.
    """
    aligned = align_observed_to_standard(observed_colors)
    aligned = list(aligned)
    aligned[27:30], aligned[33:36] = aligned[33:36], aligned[27:30]
    non_ro, ro = 0, 0
    for ao in aligned:
        if ao == UNKNOWN:
            continue
        if ao in (4, 5):
            ro += 1
        else:
            non_ro += 1
    return non_ro + 0.5 * ro - 2


# ---------------------------------------------------------------------------
# Main beam search loop
# ---------------------------------------------------------------------------
def run_beam_search(frame_observations: List[Any],
                    initial_state: CubeStateEngine,
                    K: Optional[np.ndarray] = None,
                    beam_width: int = 3,
                    convergence_lag: int = 3,
                    greedy: bool = False,
                    verbose: bool = True) -> BeamSearchResult:
    """束搜索主循环.

    Args:
        frame_observations: FrameObservation 列表 [f0, ..., fK].
        initial_state: 第 0 帧的已校验逻辑状态.
        K: 相机内参 (保留, Phase 3 可能需要).
        beam_width: 每帧保留的 top-N 假设数.
        convergence_lag: 回溯确认的帧间隔.
        greedy: True 时强制 beam_width=1 (贪心模式).

    Returns:
        BeamSearchResult 含确认动作、最终路径、日志.
    """
    if greedy:
        beam_width = 1

    if len(frame_observations) < 2:
        root = BeamNode(state=initial_state, depth=0)
        return BeamSearchResult(
            final_path=[root],
            beam_history=[[root]],
            total_frames=len(frame_observations),
            beam_width=beam_width,
            greedy_mode=greedy,
        )

    # 初始化
    root = BeamNode(state=initial_state, depth=0)
    beam: List[BeamNode] = [root]
    beam_history: List[List[BeamNode]] = [[root]]
    per_frame_logs: List[Dict[str, Any]] = []
    confirmed_actions: List[str] = []

    total_frames = len(frame_observations)

    for t in range(1, total_frames):
        obs = frame_observations[t]
        if verbose:
            logger.info("=" * 60)
            logger.info("Frame %d/%d", t, total_frames - 1)

        # 计算可见面元
        if obs.rvec is not None:
            visible = compute_visible_facelets(obs.rvec)
        else:
            visible = list(range(54))

        # 展开所有 beam 节点
        candidates: List[BeamNode] = []
        for node in beam:
            for action, new_state in expand_states(node.state):
                sc = score_state(new_state, obs, visible)
                child = BeamNode(
                    state=new_state,
                    parent=node,
                    action=action,
                    cumulative_score=node.cumulative_score + sc,
                    depth=t,
                    per_frame_scores=node.per_frame_scores + [sc],
                )
                candidates.append(child)

        # 按累计得分降序, 保留 top-N (平分时优先 None)
        candidates.sort(key=lambda n: (n.cumulative_score, n.action is None), reverse=True)
        beam = candidates[:max(1, beam_width)]

        # 日志
        if verbose:
            best = beam[0]
            action_str = best.action if best.action else "None"
            logger.info(
                "  Best: action=%-4s  score=%.0f  cumulative=%.0f",
                action_str, best.per_frame_scores[-1], best.cumulative_score,
            )
            if len(beam) > 1:
                scores_str = ", ".join(f"{n.per_frame_scores[-1]:.0f}" for n in beam)
                logger.info("  Top %d scores: [%s]", len(beam), scores_str)

        # 收敛检查 (仅 N > 1 时)
        if beam_width > 1 and t >= convergence_lag:
            ancestors: Set[int] = set()
            for node in beam:
                anc = node
                for _ in range(convergence_lag):
                    if anc.parent is not None:
                        anc = anc.parent
                ancestors.add(id(anc))
            if len(ancestors) == 1:
                # 找到共同祖先的 action
                confirmed = beam[0]
                for _ in range(convergence_lag):
                    if confirmed.parent is not None:
                        confirmed = confirmed.parent
                if confirmed.action is not None and confirmed.action not in confirmed_actions:
                    confirmed_actions.append(confirmed.action)
                    if verbose:
                        logger.info(
                            "  >>> CONFIRMED: ancestor action=%s "
                            "(all %d paths converge at depth %d)",
                            confirmed.action, beam_width, t - convergence_lag,
                        )

        # 记录日志
        frame_log = {
            'frame': t,
            'visible_count': len(visible),
            'beam_size': len(beam),
            'top_action': beam[0].action,
            'top_score': beam[0].per_frame_scores[-1],
            'top_cumulative': beam[0].cumulative_score,
        }
        per_frame_logs.append(frame_log)
        beam_history.append(list(beam))

    # 最终: 选择得分最高路径
    best_node = max(beam, key=lambda n: n.cumulative_score)
    final_path = best_node.get_path_nodes()

    if verbose:
        logger.info("=" * 60)
        logger.info("Beam search complete.")
        logger.info("Confirmed actions: %s", confirmed_actions)
        logger.info("Final path actions: %s", best_node.get_path())
        logger.info("Final cumulative score: %.0f", best_node.cumulative_score)

    return BeamSearchResult(
        confirmed_actions=confirmed_actions,
        final_path=final_path,
        beam_history=beam_history,
        per_frame_logs=per_frame_logs,
        total_frames=total_frames,
        beam_width=beam_width,
        greedy_mode=greedy,
        initial_state_colors=initial_state.get_all_facelets(),
    )
