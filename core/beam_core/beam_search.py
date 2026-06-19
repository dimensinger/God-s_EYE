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
from core.utils.cube_model import BASE_POSITIONS, FACE_NORMALS, FACELET_TO_FACE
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

# ── 自适应 k 步束搜索常量 ──
MAX_BEAM_NODES: int = 120000          # 最大展开次数 (超限触发回退)
MAX_EXPANSION_DEPTH: int = 100         # 最大展开深度
MAX_MOVES_CAP: int = 6                 # max_moves 硬上限
DEFAULT_BEAM_WIDTH: int = 3            # 默认束宽
BASE_FRAME_STEP: int = 6               # 基础采样步长 k (适配 ~7 TPS)
CONFIDENCE_THRESHOLD_COEFF: float = 0.6  # τ_confidence = coeff × τ_loss
MAX_BRANCHING: int = 200                # 多步展开每层最大保留数


def swap_d_rows(colors: List[int]) -> List[int]:
    """D 面行序转换: 3D 模型 (row0=B-adjacent) ↔ Engine (row0=F-adjacent)."""
    c = list(colors)
    c[27:30], c[33:36] = c[33:36], c[27:30]
    return c


def _copy_state(eng: CubeStateEngine) -> CubeStateEngine:
    """浅拷贝 CubeStateEngine (仅复制三个位板和 thetas)."""
    new_eng = CubeStateEngine()
    new_eng.state_1 = eng.state_1
    new_eng.state_2 = eng.state_2
    new_eng.state_3 = eng.state_3
    new_eng.thetas = list(eng.thetas)
    return new_eng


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
    aligned_obs = swap_d_rows(aligned_obs)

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


def _score_state_aligned(
    logical_state: CubeStateEngine,
    aligned_obs: List[int],
    visible_facelets: List[int],
    red_orange_tolerance: bool = False,
) -> float:
    """score_state 的热路径版本: 接收预对齐的观测色, 只做逐面元比较."""
    logical_colors = logical_state.get_all_facelets()
    matches = 0.0
    for idx in visible_facelets:
        ao = aligned_obs[idx]
        if ao == UNKNOWN:
            continue
        lc = logical_colors[idx]
        if lc == UNKNOWN:
            continue
        if ao == lc:
            matches += 1.0
        elif red_orange_tolerance and {ao, lc} == {4, 5}:
            matches += 0.5
    return matches


def compute_score_threshold(observed_colors: List[int]) -> float:
    """计算可靠得分阈值.

    阈值 = 非红橙可见片数 + 0.5 * 红橙可见片数 - 2.
    低于此阈值的 score_state 结果视为不可靠.
    """
    aligned = swap_d_rows(align_observed_to_standard(observed_colors))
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
# 可靠帧检测
# ---------------------------------------------------------------------------

def is_frame_reliable(obs: Any,
                      min_centers: int = 2,
                      min_corners: int = 4) -> bool:
    """检查帧是否满足可靠帧条件.

    条件 1: YOLO 检测中心点数 >= min_centers (默认 2)
    条件 2: YOLO 检测角点数 >= min_corners (默认 4)
    条件 3: 观测颜色数组存在且非 UNKNOWN 面元数 >= 合理阈值

    Args:
        obs: FrameObservation.
        min_centers: 最小中心点数.
        min_corners: 最小角点数 (默认 4).

    Returns:
        True 当且仅当三个条件全部满足.
    """
    # 条件 1: 中心点
    centers = getattr(obs, 'centers_2d', None)
    if centers is None or len(centers) < min_centers:
        return False

    # 条件 2: 角点
    corners = getattr(obs, 'corners_2d', None)
    if corners is None or len(corners) < min_corners:
        return False

    # 条件 3: 颜色信息充足 (非 UNKNOWN 面元数 >= 阈值)
    colors = getattr(obs, 'colors_array', None)
    if colors is None:
        return False
    threshold = compute_score_threshold(colors)
    visible_count = sum(1 for c in colors if c != UNKNOWN)
    if visible_count < max(threshold, 3):
        return False

    return True


# ---------------------------------------------------------------------------
# 帧间矛盾检测
# ---------------------------------------------------------------------------

def has_observation_contradiction(
    prev_obs: Any,
    next_obs: Any,
    prev_visible: List[int],
    next_visible: List[int],
) -> bool:
    """检测两个可靠帧的观测是否存在矛盾.

    矛盾定义: 两面都观测到的面元, 颜色不同.
    无矛盾 → 数学上无法约束中间操作 → 可直接返回 None.

    Returns:
        True 如果存在矛盾 (需要展开搜索), False 如果无矛盾.
    """
    prev_colors = getattr(prev_obs, 'colors_array', None)
    next_colors = getattr(next_obs, 'colors_array', None)
    if prev_colors is None or next_colors is None:
        return True  # 无法判断, 保守展开

    # 对齐到标准布局
    prev_aligned = swap_d_rows(align_observed_to_standard(list(prev_colors)))
    next_aligned = swap_d_rows(align_observed_to_standard(list(next_colors)))

    # 交集: 两面都可见的面元
    common = set(prev_visible) & set(next_visible)
    for idx in common:
        pc = prev_aligned[idx]
        nc = next_aligned[idx]
        if pc == UNKNOWN or nc == UNKNOWN:
            continue
        if pc != nc:
            return True  # 存在矛盾

    return False  # 无矛盾


def _static_projection_score(
    state: CubeStateEngine,
    prev_colors_3d: List[int],
    prev_visible: List[int],
) -> float:
    """轻量粗筛: 候选状态 vs 上一可靠帧观测, 不做 Kabsch 对齐.

    prev_colors_3d 是 3D 模型排序 (row0=B), 需要 D 面 swap
    才能与 Engine 排序 (row0=F) 的 state 面元逐位比较.
    """
    logical = state.get_all_facelets()  # Engine 排序
    prev_copy = swap_d_rows(prev_colors_3d)
    matches = 0.0
    total = 0
    for idx in prev_visible:
        pc = prev_copy[idx]
        if pc == UNKNOWN:
            continue
        lc = logical[idx]
        if lc == UNKNOWN:
            continue
        total += 1
        if pc == lc:
            matches += 1.0
        elif {pc, lc} == {4, 5}:  # 红/橙 容忍半匹配
            matches += 0.5
    return matches / max(total, 1)


# ---------------------------------------------------------------------------
# 有界多步展开
# ---------------------------------------------------------------------------

def expand_multi_step(
    node: BeamNode,
    prev_obs: Any,
    prev_visible: List[int],
    next_obs: Any,
    next_visible: List[int],
    max_moves: int,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    red_orange_tolerance: bool = True,
    source_rank: int = 0,
) -> List[BeamNode]:
    """在两个可靠帧之间执行有界多步展开.

    算法 (简化版):
        1. 从 node (上一可靠帧) 出发, 逐层展开全部 19 动作
        2. 不进行中间剪枝 — 所有候选流到最终层
        3. 到达目标帧: 用完整 score_state 评分, 按单帧分排序, 保留 top-M (含平分)

    Args:
        node: 上一可靠帧的 BeamNode.
        prev_obs: 上一可靠帧的 FrameObservation (保留签名, 暂未使用).
        prev_visible: 上一可靠帧的可见面元列表 (保留签名, 暂未使用).
        next_obs: 目标可靠帧的 FrameObservation.
        next_visible: 目标可靠帧的可见面元列表.
        max_moves: 两帧间允许的最大动作数 = floor(k/3) + 1.
        beam_width: 最终保留的候选数下限.
        red_orange_tolerance: 评分时是否容忍 R/O 混淆.
        source_rank: 母节点在上一个 beam 中的排名 (1-based).

    Returns:
        评分最高的候选 BeamNode 列表 (按单帧得分降序, 含平分).

    Raises:
        ExecutionFailedError: 活跃节点超过 MAX_BEAM_NODES.
    """
    from beam_core.action_space import expand_states_19, resolve_slice_moves, SLICE_MOVE_RE
    from beam_core.errors import ExecutionFailedError

    def _apply_single_action(eng: CubeStateEngine, act: str) -> None:
        """原地应用单个动作 (外层转动或切片转动)."""
        if SLICE_MOVE_RE.match(act):
            outer_moves, _ = resolve_slice_moves(act)
            for m in outer_moves:
                eng.apply_move(m)
        else:
            eng.apply_move(act)

    def _is_inverse(a: Optional[str], b: Optional[str]) -> bool:
        """判断 a 是否是 b 的逆操作 (如 R 与 R')."""
        if a is None or b is None:
            return False
        if a == b:
            return False
        return a.rstrip("'") == b.rstrip("'")

    total_expansions = 0

    prev_colors = getattr(prev_obs, 'colors_array', None)
    if prev_colors is None:
        prev_colors = [UNKNOWN] * 54

    # BFS 逐层展开, 每层用静态投影粗筛剪枝到 MAX_BRANCHING
    # (state, action_chain, coarse_score)
    current_layer: List[Tuple[CubeStateEngine, List[Optional[str]], float]] = [
        (node.state, [], 0.0)
    ]

    for _step in range(max_moves):
        next_layer: List[Tuple[CubeStateEngine, List[Optional[str]], float]] = []

        for state, action_chain, _coarse in current_layer:
            last_action = action_chain[-1] if action_chain else None
            for action, _outer_moves, new_state in expand_states_19(state):
                # 跳过逆操作: R R' 等价于 None
                if _is_inverse(action, last_action):
                    continue
                total_expansions += 1
                if total_expansions > MAX_BEAM_NODES:
                    raise ExecutionFailedError(
                        f"多步展开超过 MAX_BEAM_NODES={MAX_BEAM_NODES}",
                        {"step": _step, "total": total_expansions},
                    )

                new_chain = list(action_chain) + [action]
                coarse = _static_projection_score(new_state, prev_colors, prev_visible)
                next_layer.append((new_state, new_chain, coarse))

        # 逐层剪枝: 按粗筛分排序, 保留 top MAX_BRANCHING
        next_layer.sort(key=lambda x: x[2], reverse=True)
        current_layer = next_layer[:MAX_BRANCHING]
        if not current_layer:
            return []

    # 最终评分: 预计算 Kabsch 对齐 (同一帧观测色只算一次)
    next_colors = next_obs.colors_array
    if next_colors is None:
        next_colors = [UNKNOWN] * 54
    aligned_next = swap_d_rows(align_observed_to_standard(next_colors))

    scored: List[Tuple[float, CubeStateEngine, List[Optional[str]], float]] = []
    for state, action_chain, _coarse in current_layer:
        final_score = _score_state_aligned(
            state, aligned_next, next_visible,
            red_orange_tolerance=red_orange_tolerance,
        )
        total_cumulative = node.cumulative_score + final_score
        scored.append((final_score, state, action_chain, total_cumulative))

    # 去重: 相同位板状态只保留评分最高、路径最短的
    seen: Dict[Tuple[int, int, int], Tuple[float, CubeStateEngine, List[Optional[str]], float]] = {}
    for item in scored:
        score_s, st, chain, cum = item
        key = (st.state_1, st.state_2, st.state_3)
        if key in seen:
            prev_score, _, prev_chain, _ = seen[key]
            # 更高的分, 或同分但更短的路径
            if score_s > prev_score or (score_s == prev_score and len(chain) < len(prev_chain)):
                seen[key] = item
        else:
            seen[key] = item
    scored = list(seen.values())

    # 按当前帧单帧评分排序, 平分最高分的全部保留
    scored.sort(key=lambda x: x[0], reverse=True)
    if scored:
        top_score = scored[0][0]
        n_tied = sum(1 for s in scored if s[0] == top_score)
        effective_width = max(beam_width, n_tied)
    else:
        effective_width = beam_width
    top_k = scored[:effective_width]

    # 检查置信度阈值
    if top_k:
        threshold = compute_score_threshold(
            next_obs.colors_array if next_obs.colors_array is not None
            else [UNKNOWN] * 54,
        )
        if top_k[0][0] < CONFIDENCE_THRESHOLD_COEFF * threshold:
            # 不抛异常, 由调用方决定是否触发 fallback
            logger.warning(
                "低置信度: best=%.1f < τ=%.1f (threshold=%.1f)",
                top_k[0][0], CONFIDENCE_THRESHOLD_COEFF * threshold, threshold,
            )

    # 构建 BeamNode 结果
    results: List[BeamNode] = []
    for i, (final_score, state, action_chain, cumulative) in enumerate(top_k):
        # 沿 action_chain 构建中间节点链, 每步正确计算中间状态
        current = node
        current_state = _copy_state(node.state)
        for act in action_chain:
            if act is not None:
                _apply_single_action(current_state, act)
            intermediate = _copy_state(current_state)
            child = BeamNode(
                state=intermediate,
                parent=current,
                action=act,
                cumulative_score=0.0,
                depth=current.depth + 1,
                intermediate_expansion_depth=current.intermediate_expansion_depth + 1,
                candidate_id=i,
            )
            current = child

        # 终端节点: 写入正确分数与来源
        current.cumulative_score = cumulative
        current.per_frame_score = final_score
        current.per_frame_scores = [final_score]
        current.source_rank = source_rank
        current.intermediate_expansion_depth = 0
        current.is_reliable = True
        current.frame_index = getattr(next_obs, 'frame_id', None)
        current.candidate_id = i

        results.append(current)

    return results


# ---------------------------------------------------------------------------
# 回溯输出
# ---------------------------------------------------------------------------

def _get_expansion_chain(node: BeamNode) -> List[str]:
    """从终端节点回溯到上一可靠帧, 获取此段完整的动作链.

    例如 [None, L'] 表示从上一可靠帧出发, 先不动再 L' 到达当前状态.
    """
    chain: List[str] = []
    cur: Optional[BeamNode] = node
    while cur is not None:
        if cur is not node and cur.is_reliable and cur.intermediate_expansion_depth == 0:
            break
        chain.append(cur.action if cur.action else "None")
        cur = cur.parent
    chain.reverse()
    return chain


def build_output_queues(
    terminal_node: BeamNode,
) -> Tuple[List[str], List[BeamNode]]:
    """从终端节点回溯构建 Action_Queue 和 Aligned_Queue.

    Args:
        terminal_node: 最终选中的 BeamNode.

    Returns:
        (action_queue, aligned_queue):
            action_queue: 帧间操作序列 (不含 None).
            aligned_queue: 可靠帧状态快照序列.
    """
    nodes = terminal_node.get_path_nodes()
    action_queue = [n.action for n in nodes if n.action is not None]
    aligned_queue = [n for n in nodes if n.is_reliable or n.parent is None]
    if not aligned_queue:
        aligned_queue = [nodes[0]] if nodes else []
    return action_queue, aligned_queue


# ---------------------------------------------------------------------------
# 兜底处理
# ---------------------------------------------------------------------------

def handle_fallback(
    beam: List[BeamNode],
    solver: Any,
    current_frame_idx: int,
) -> BeamSearchResult:
    """束搜索失败时的回退处理.

    策略:
        1. 回溯到最后一个已知可靠状态
        2. 从可靠状态调用 CubeSolver 求解到复原态
        3. 将求解结果附加到输出

    Args:
        beam: 当前活跃 beam (已截断/失败).
        solver: CubeSolver 实例.
        current_frame_idx: 失败时的帧索引.

    Returns:
        带 fallback_triggered=True 的 BeamSearchResult.
    """
    # 找到最近的可信节点
    last_reliable: Optional[BeamNode] = None
    for n in beam:
        cursor: Optional[BeamNode] = n
        while cursor is not None:
            if cursor.is_reliable:
                if last_reliable is None or cursor.depth > last_reliable.depth:
                    last_reliable = cursor
                break
            cursor = cursor.parent

    if last_reliable is None:
        last_reliable = beam[0] if beam else None
        while last_reliable is not None and last_reliable.parent is not None:
            last_reliable = last_reliable.parent

    # 调用求解器
    solution = solver.solve(last_reliable.state) if last_reliable else None

    final_path = last_reliable.get_path_nodes() if last_reliable else []

    result = BeamSearchResult(
        final_path=final_path,
        beam_history=[],
        fallback_triggered=True,
        fallback_details={
            "fallback_frame_idx": current_frame_idx,
            "solver_applied": solution is not None,
            "solver_solution": solution,
            "last_reliable_frame": (
                last_reliable.frame_index if last_reliable else None
            ),
        },
    )

    if solution is not None:
        result.action_queue = solution
        if last_reliable:
            result.action_queue = (
                build_output_queues(last_reliable)[0] + solution
            )

    return result


# ---------------------------------------------------------------------------
# 自适应 k 步束搜索主循环
# ---------------------------------------------------------------------------

def run_beam_search_adaptive(
    frame_observations: List[Any],
    initial_state: CubeStateEngine,
    K: Optional[np.ndarray] = None,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    base_step: int = BASE_FRAME_STEP,
    verbose: bool = True,
    solver: Optional[Any] = None,
    red_orange_tolerance: bool = True,
) -> BeamSearchResult:
    """自适应 k 步束搜索主循环.

    算法概要:
        1. 初始化 root = BeamNode(S₀, frame=0, reliable=True)
        2. 遍历可靠帧序列:
           a. 计算可见面元
           b. 若当前帧可靠:
              - k = 当前帧与上一可靠帧之间的原始帧数
              - max_moves = floor(k / base_step) + 1
              - 调用 expand_multi_step() 执行多步展开+剪枝
              - 保留 top-beam_width 节点
              - 更新 beam
           c. 若当前帧不可靠:
              - beam 保持不变 (不展开)
        3. 最终选择得分最高的终端节点
        4. 回溯构建 Action_Queue / Aligned_Queue
        5. 失败时 fallback

    Args:
        frame_observations: 可靠帧序列 (经自适应采样后).
        initial_state: 打乱后的初始 CubeStateEngine.
        K: 相机内参矩阵 (保留签名).
        beam_width: 束宽 (默认 3).
        base_step: 基础采样步长 (默认 6).
        verbose: 是否打印日志.
        solver: 可选的 CubeSolver 实例 (用于 fallback).
        red_orange_tolerance: 评分时是否容忍 R/O 混淆.

    Returns:
        BeamSearchResult 含完整 action_queue / aligned_queue / fallback 信息.
    """
    from beam_core.errors import TrackingLostError

    if len(frame_observations) < 1:
        return BeamSearchResult(
            execution_error="无有效帧",
            final_path=[BeamNode(state=initial_state)],
        )

    # 初始化根节点
    root = BeamNode(
        state=initial_state,
        depth=0,
        frame_index=0,
        is_reliable=True,
        cumulative_score=0.0,
        source_rank=1,
    )
    beam: List[BeamNode] = [root]
    beam_history: List[List[BeamNode]] = [[root]]
    reliable_beam_history: List[Dict[str, Any]] = []
    per_frame_logs: List[Dict[str, Any]] = []

    prev_obs = frame_observations[0]
    total_expansions = 0
    peak_branching = 0
    reliable_count = 1

    for t in range(1, len(frame_observations)):
        obs = frame_observations[t]

        # 计算可见面元
        rvec = getattr(obs, 'rvec', None)
        next_visible = (
            compute_visible_facelets(rvec) if rvec is not None
            else list(range(54))
        )
        prev_rvec = getattr(prev_obs, 'rvec', None)
        prev_visible = (
            compute_visible_facelets(prev_rvec) if prev_rvec is not None
            else list(range(54))
        )

        # 检查可靠性
        reliable = is_frame_reliable(obs)

        if reliable:
            # 计算 max_moves
            prev_fid = getattr(prev_obs, 'frame_id', 0) or 0
            cur_fid = getattr(obs, 'frame_id', 0) or 0
            k = max(cur_fid - prev_fid, 1)
            max_moves = min(max(k // base_step + 1, 1), MAX_MOVES_CAP)

            if verbose:
                logger.info(
                    "f%d (可靠) | k=%d max_moves=%d beam=%d",
                    cur_fid, k, max_moves, len(beam),
                )

            # 帧间矛盾检测: 无矛盾则跳过展开, 直接返回 None
            has_contradiction = has_observation_contradiction(
                prev_obs, obs, prev_visible, next_visible)

            if not has_contradiction:
                if verbose:
                    logger.info(
                        "f%d (可靠) | k=%d 无矛盾 → 跳过展开, 返回 None",
                        cur_fid, k,
                    )
                new_beam = []
                for node in beam:
                    new_state = _copy_state(node.state)
                    child = BeamNode(
                        state=new_state,
                        parent=node,
                        action=None,
                        cumulative_score=node.cumulative_score,
                        per_frame_score=0.0,
                        source_rank=node.source_rank,
                        is_reliable=True,
                        frame_index=cur_fid,
                    )
                    new_beam.append(child)
            else:
                # 多步展开
                new_beam = []
                for node in beam:
                    try:
                        candidates = expand_multi_step(
                            node=node,
                            prev_obs=prev_obs,
                            prev_visible=prev_visible,
                            next_obs=obs,
                            next_visible=next_visible,
                            max_moves=max_moves,
                            beam_width=beam_width,
                            red_orange_tolerance=red_orange_tolerance,
                            source_rank=node.source_rank,
                        )
                        new_beam.extend(candidates)
                        total_expansions += len(candidates)
                    except Exception:
                        logger.exception("节点展开异常 (source_rank=%d)", node.source_rank)

            if new_beam:
                # 按当前帧单帧评分排序, 平分最高分的全部保留
                new_beam.sort(key=lambda n: n.per_frame_score, reverse=True)
                top_score = new_beam[0].per_frame_score
                n_tied = sum(1 for n in new_beam if n.per_frame_score == top_score)
                effective_width = max(beam_width, n_tied)
                beam = new_beam[:effective_width]
                peak_branching = max(peak_branching, len(new_beam))
                reliable_count += 1

                # 存入历史 (在重编号 source_rank 之前, 保留诊断用母节点来源)
                reliable_beam_history.append({
                    'frame_id': cur_fid,
                    'k': k,
                    'N': max_moves,
                    'candidates': [
                        {
                            'source_rank': n.source_rank,
                            'per_frame_score': n.per_frame_score,
                            'action': n.action,
                            'action_chain': _get_expansion_chain(n),
                            'state': n.state,
                            'cumulative_score': n.cumulative_score,
                        }
                        for n in beam
                    ],
                })

                # 重编号 source_rank 供下一轮展开使用
                for i, n in enumerate(beam):
                    n.source_rank = i + 1
            else:
                # 展开失败或无候选: 仍记录历史条目, 便于诊断
                reliable_beam_history.append({
                    'frame_id': cur_fid,
                    'k': k,
                    'N': max_moves,
                    'candidates': [
                        {
                            'source_rank': n.source_rank,
                            'per_frame_score': n.per_frame_score,
                            'action': n.action,
                            'action_chain': _get_expansion_chain(n),
                            'state': n.state,
                            'cumulative_score': n.cumulative_score,
                        }
                        for n in beam
                    ],
                })
            # 若展开后无候选, beam 保持不变 (继续用旧 beam)

            prev_obs = obs

        else:
            fid = getattr(obs, 'frame_id', '?')
            if verbose:
                logger.info("f%s (跳过) | beam=%d", str(fid), len(beam))
            # 不可靠帧: 不展开, beam 不变

        # 帧日志
        if beam:
            top = beam[0]
            per_frame_logs.append({
                'frame': getattr(obs, 'frame_id', t),
                'reliable': reliable,
                'beam_size': len(beam),
                'top_action': top.action,
                'top_score': top.per_frame_score,
                'top_cumulative': top.cumulative_score,
            })

        beam_history.append(list(beam))

    return _build_adaptive_result(
        beam, root, beam_history, per_frame_logs, frame_observations,
        beam_width, total_expansions, peak_branching, reliable_count,
        reliable_beam_history, initial_state, solver,
    )


def _build_adaptive_result(
    beam: List[BeamNode],
    root: BeamNode,
    beam_history: List[List[BeamNode]],
    per_frame_logs: List[Dict[str, Any]],
    frame_observations: List[Any],
    beam_width: int,
    total_expansions: int,
    peak_branching: int,
    reliable_count: int,
    reliable_beam_history: List[Dict[str, Any]],
    initial_state: CubeStateEngine,
    solver: Optional[Any],
) -> BeamSearchResult:
    """从束搜索最终状态构建 BeamSearchResult."""
    if not beam:
        if solver is not None and solver.available:
            return handle_fallback([root], solver, len(frame_observations) - 1)
        return BeamSearchResult(
            execution_error="所有 beam 节点丢失",
            final_path=[root],
        )

    best = max(beam, key=lambda n: n.cumulative_score)
    action_queue, aligned_queue = build_output_queues(best)

    return BeamSearchResult(
        confirmed_actions=action_queue,
        final_path=best.get_path_nodes(),
        beam_history=beam_history,
        per_frame_logs=per_frame_logs,
        total_frames=len(frame_observations),
        beam_width=beam_width,
        action_queue=action_queue,
        aligned_queue=aligned_queue,
        total_expansions=total_expansions,
        peak_branching=peak_branching,
        reliable_frame_count=reliable_count,
        reliable_beam_history=reliable_beam_history,
        initial_state_colors=initial_state.get_all_facelets(),
    )


# ---------------------------------------------------------------------------
# 旧版主循环 (保持兼容)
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
