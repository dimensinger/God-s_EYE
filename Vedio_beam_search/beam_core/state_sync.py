"""初始化与状态校验 Agent (State Sync Agent)

在进入束搜索循环前, 确保物理观测 (视频首帧) 与逻辑模型 (状态机) 达成一致性.

用法:
    agent = StateSyncAgent(detector, segmenter, synthesizer, K)
    result = agent.verify("B D B' D' B' F B2 ...", "video.MOV")
    # result.match_rate, result.diff_report, result.virtual_colors, result.observed_colors
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# 感知管线路径 (rubiks-cube-perception 是独立的兄弟项目)
_PERCEPTION_ROOT = Path(__file__).resolve().parents[2] / "rubiks-cube-perception"
sys.path.insert(0, str(_PERCEPTION_ROOT))

from engine.cube_state import CubeStateEngine
from core.types import FrameObservation
from core.modules.bitboard_synthesizer import COLOR_NAMES, UNKNOWN
from core.utils import refine_cube_mask
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.utils.cube_model import BASE_POSITIONS, FACE_NORMALS

# ---------------------------------------------------------------------------
# Color constants
# ---------------------------------------------------------------------------
COLOR_BGR = {
    0: (255, 255, 255),  # White
    1: (50, 240, 240),   # Yellow
    2: (60, 200, 60),    # Green
    3: (200, 90, 60),    # Blue
    4: (80, 80, 255),    # Red
    5: (50, 165, 240),   # Orange
    7: (100, 100, 100),  # UNKNOWN
}

FACE_NAMES = ['U', 'R', 'F', 'D', 'L', 'B']
FACE_RANGES = [range(0, 9), range(9, 18), range(18, 27),
               range(27, 36), range(36, 45), range(45, 54)]

# 中心块索引 → 面名; 以及虚拟状态中每种颜色对应的中心索引 (永不改变)
GEO_FACE_OF_CENTER = {4: 'U', 13: 'R', 22: 'F', 31: 'D', 40: 'L', 49: 'B'}
VIRT_COLOR_TO_FACE = {0: 'U', 1: 'D', 2: 'F', 3: 'B', 4: 'R', 5: 'L'}
GEO_FACE_TO_CENTER = {'U': 4, 'R': 13, 'F': 22, 'D': 31, 'L': 40, 'B': 49}
FACE_START = {'U': 0, 'R': 9, 'F': 18, 'D': 27, 'L': 36, 'B': 45}

WCA_MOVE_PATTERN = re.compile(r"^\s*([UDRLFB])\s*('?|2'?)\s*$")


# ---------------------------------------------------------------------------
# Scramble parsing
# ---------------------------------------------------------------------------
def parse_scramble(scramble_str: str) -> List[str]:
    """解析 WCA 打乱公式, 返回规范化的 move 列表.

    处理常见格式问题: 多余空格 (如 "B ' F")、全角字符等.
    标准 WCA 格式: 字母 + 可选后缀 (' 或 2)
    """
    tokens = scramble_str.strip().split()
    moves: List[str] = []

    i = 0
    while i < len(tokens):
        token = tokens[i]

        # 处理单独的后缀 (如 "B ' F" 被切为 ["B", "'", "F"])
        if token in ("'", "2", "2'"):
            if moves:
                prev = moves[-1]
                if not prev.endswith("'") and not prev.endswith("2"):
                    moves[-1] = prev + token
            i += 1
            continue

        m = WCA_MOVE_PATTERN.match(token)
        if m:
            face = m.group(1)
            suffix = m.group(2) or ""
            moves.append(face + suffix)
        i += 1

    return moves


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------
@dataclass
class VerificationResult:
    """状态校验结果"""
    success: bool
    match_rate: float
    n_visible: int
    n_matched: int
    virtual_colors: List[int]
    observed_colors: List[int]       # 原始几何坐标下的观测
    diff_report: str = ""
    frame_obs: Optional[FrameObservation] = None
    cube_engine: Optional[CubeStateEngine] = None
    aligned_observed: Optional[List[int]] = None  # 对齐到虚拟坐标后的观测
    geo_to_virt: Optional[dict] = None            # {几何面名 → 虚拟面名}


# ---------------------------------------------------------------------------
# StateSyncAgent
# ---------------------------------------------------------------------------
class StateSyncAgent:
    """初始化与状态校验 Agent.

    执行流程:
        1. 从复原态出发, 按打乱公式转动状态机, 生成 S_initial
        2. 截取视频首帧, 运行 Perception 管线 (A→B→C→D), 获取 C_obs
        3. 双向比对, 计算颜色匹配率
        4. 若匹配率 > 95% 则通过, 否则生成 Diff_Report
    """

    def __init__(self, detector, segmenter, synthesizer, K, mahal_params_path: str = ""):
        self.detector = detector
        self.segmenter = segmenter
        self.synthesizer = synthesizer
        self.K = K
        self.mahal_params_path = mahal_params_path

    # ------------------------------------------------------------------
    # Step 1: Virtual scramble
    # ------------------------------------------------------------------
    def virtual_scramble(self, scramble_str: str) -> Tuple[CubeStateEngine, List[str]]:
        """对复原态引擎执行打乱公式, 返回 (engine, moves)."""
        moves = parse_scramble(scramble_str)
        engine = CubeStateEngine.solved()
        engine.apply_sequence(moves)
        return engine, moves

    # ------------------------------------------------------------------
    # Step 2: Physical sampling (first frame)
    # ------------------------------------------------------------------
    def sample_first_frame(self, video_path: str) -> Optional[FrameObservation]:
        """截取视频首帧, 运行完整 Perception 管线, 返回 obs."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return None

        ret, img_bgr = cap.read()
        cap.release()

        if not ret or img_bgr is None:
            return None

        H, W = img_bgr.shape[:2]
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        obs = FrameObservation(frame_id=0, image_bgr=img_bgr, image_gray=img_gray)

        # Module A: Detector
        self.detector.process(obs)
        if obs.cube_bbox is None:
            return obs

        xb, yb, wb, hb = obs.cube_bbox
        if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
            return obs

        # Module B: Segmenter
        self.segmenter.process(obs)
        if obs.cube_mask is None:
            if obs.cube_bbox is not None:
                # Fallback: seg 模型未检测到魔方, 用 bbox 生成粗掩码
                xb, yb, wb, hb = obs.cube_bbox
                mask = np.zeros((H, W), dtype=np.uint8)
                mask[yb:yb + hb, xb:xb + wb] = 255
                obs.cube_mask = mask
            else:
                return obs

        # Refine mask
        obs.cube_mask = refine_cube_mask(
            obs.image_bgr, obs.cube_mask, obs.cube_bbox,
            corners_2d=obs.corners_2d,
        )

        # Hough line extraction
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
        edges = cv2.Canny(masked_gray, 40, 140)
        inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        edges[inner == 0] = 0
        min_len = max(20, int(min(wb, hb) * 1.0 / 8))
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                                minLineLength=min_len, maxLineGap=12)
        if lines is None:
            hsegs = np.empty((0, 4), dtype=np.int32)
            hbuck = np.array([], dtype=np.int32)
        else:
            hsegs = lines.reshape(-1, 4)
            hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs],
                             dtype=np.int32)

        # Module C: Pose (颜色感知 solver)
        sol = solve_pose_color_aware(
            obs.centers_2d, obs.corners_2d,
            hsegs.astype(np.float64) if len(hsegs) > 0 else None,
            hbuck if len(hbuck) > 0 else None,
            obs.cube_bbox,
            obs.image_bgr, self.K,
            mahal_params_path=self.mahal_params_path,
            max_nfev=80,
        )
        if sol['rvec'] is None:
            return obs

        obs.rvec = sol['rvec']
        obs.tvec = sol['tvec']
        obs.axis = sol.get('axis', 'z')
        obs.theta1_deg = sol['theta1_deg']
        obs.theta2_deg = sol['theta2_deg']

        # Module D: Color extraction
        self.synthesizer.process(obs)

        return obs

    # ------------------------------------------------------------------
    # Step 3: Alignment + Comparison
    # ------------------------------------------------------------------
    def _align_centers(self, observed_colors: List[int]) -> dict:
        """通过中心块颜色对齐几何面与虚拟面.

        找到所有可见的观测中心块颜色, 在虚拟状态中匹配对应面.
        例如观测几何U面中心=Yellow → 对应虚拟D面 (Yellow中心).
        至少需要2个中心来确定对齐.

        Returns:
            geo_to_virt: {几何面名 → 虚拟面名}  的映射
        """
        geo_to_virt: dict = {}
        for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
            obs_c = observed_colors[center_idx]
            if obs_c == UNKNOWN:
                continue
            virt_face = VIRT_COLOR_TO_FACE.get(obs_c)
            if virt_face is not None:
                geo_to_virt[geo_face] = virt_face
        return geo_to_virt

    @staticmethod
    def _compute_rotation_from_faces(geo_to_virt: dict) -> np.ndarray:
        """从部分面映射推导完整 SO(3) 旋转矩阵 (Kabsch 算法).

        已知部分几何面 → 虚拟面的映射, 通过面法向点对求最优 3D 旋转.
        需要至少 2 个面映射才能唯一确定旋转.
        """
        geo_n, virt_n = [], []
        for geo_f, virt_f in geo_to_virt.items():
            geo_n.append(FACE_NORMALS[geo_f])
            virt_n.append(FACE_NORMALS[virt_f])

        A = np.array(geo_n).T   # (3, k)
        B = np.array(virt_n).T  # (3, k)

        # Kabsch: R = V @ U^T   where  U @ S @ V^T = SVD(B @ A^T)
        M = B @ A.T
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt

        # 确保是 proper rotation (det = +1)
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = U @ Vt

        return R

    def _remap_observed(self, observed_colors: List[int],
                        geo_to_virt: dict) -> List[int]:
        """将观测数据从几何坐标系完整转换到虚拟坐标系.

        通过 3D 旋转矩阵将 54 个 facelet 的模型位置从几何系旋转到虚拟系,
        再按最近邻匹配到虚拟 facelet 索引.
        这样转换后的 observed 与 virtual state 使用完全相同的索引体系.

        Returns:
            aligned[54]: 虚拟坐标下的观测颜色, 未映射面元为 UNKNOWN
        """
        if len(geo_to_virt) < 2:
            # 面映射不足, 回退到仅做面级对齐 (无面内旋转)
            aligned = [UNKNOWN] * 54
            for geo_face, virt_face in geo_to_virt.items():
                geo_start = FACE_START[geo_face]
                virt_start = FACE_START[virt_face]
                for local_i in range(9):
                    aligned[virt_start + local_i] = observed_colors[geo_start + local_i]
            return aligned

        R = self._compute_rotation_from_faces(geo_to_virt)

        # 旋转所有 54 个几何 facelet 位置到虚拟坐标系
        geo_positions = BASE_POSITIONS  # (54, 3)
        rotated = (R @ geo_positions.T).T  # (54, 3)

        # 对每个虚拟 facelet, 找到旋转后最近的几何 facelet
        aligned = [UNKNOWN] * 54
        for virt_i in range(54):
            target = BASE_POSITIONS[virt_i]
            dists = np.sum((rotated - target) ** 2, axis=1)
            geo_i = int(np.argmin(dists))
            if observed_colors[geo_i] != UNKNOWN:
                aligned[virt_i] = observed_colors[geo_i]

        return aligned

    def compare(self, virtual_colors: List[int],
                observed_colors: List[int]) -> Tuple[float, int, int, str]:
        """对齐后的一致性校验.

        步骤:
            1. 通过中心块颜色对齐几何面 → 虚拟面
            2. 将观测面元重排到虚拟坐标系
            3. 在统一坐标系下检查颜色等价类是否一致
        """
        # ---- 0. 面坐标对齐 ----
        geo_to_virt = self._align_centers(observed_colors)
        aligned_obs = self._remap_observed(observed_colors, geo_to_virt)

        visible_indices = [i for i in range(54) if aligned_obs[i] != UNKNOWN]
        n_visible = len(visible_indices)

        # ---- 1. 构建对齐映射描述 ----
        align_lines = []
        for geo_f, virt_f in sorted(geo_to_virt.items()):
            geo_c = GEO_FACE_TO_CENTER[geo_f]
            virt_c = GEO_FACE_TO_CENTER[virt_f]
            align_lines.append(
                f"  几何{geo_f}面 (观测中心={COLOR_NAMES.get(observed_colors[geo_c],'?')})"
                f"  →  虚拟{virt_f}面 (模型中心={COLOR_NAMES.get(virtual_colors[virt_c],'?')})"
            )

        # ---- 2. 同色一致性 (在虚拟坐标系中) ----
        model_groups: dict = {}
        for i in visible_indices:
            vc = virtual_colors[i]
            model_groups.setdefault(vc, []).append(i)

        same_color_violations: List[str] = []
        diff_color_violations: List[str] = []
        model_to_obs: dict = {}

        for model_c, facelets in model_groups.items():
            obs_colors_in_group = set(aligned_obs[i] for i in facelets)
            if len(obs_colors_in_group) > 1:
                names = {c: COLOR_NAMES.get(c, '?') for c in obs_colors_in_group}
                same_color_violations.append(
                    f"  模型色 {COLOR_NAMES.get(model_c, '?')}({model_c})"
                    f" 的面元被观测为多种颜色: {names}"
                )
            else:
                obs_c = obs_colors_in_group.pop()
                if obs_c in model_to_obs:
                    prev_model = model_to_obs[obs_c]
                    diff_color_violations.append(
                        f"  模型色 {COLOR_NAMES.get(prev_model, '?')}({prev_model})"
                        f" 和 {COLOR_NAMES.get(model_c, '?')}({model_c})"
                        f" 均被观测为 {COLOR_NAMES.get(obs_c, '?')}({obs_c})"
                    )
                model_to_obs[obs_c] = model_c

        # ---- 3. 面内一致性 (在虚拟坐标系中) ----
        face_violations: List[str] = []
        for virt_center_idx, virt_face in GEO_FACE_OF_CENTER.items():
            virt_center_c = virtual_colors[virt_center_idx]
            obs_center_c = aligned_obs[virt_center_idx]
            if obs_center_c == UNKNOWN:
                continue

            for i in visible_indices:
                if i == virt_center_idx:
                    continue
                if i not in FACE_RANGES[FACE_NAMES.index(virt_face)]:
                    continue
                virt_i = virtual_colors[i]
                obs_i = aligned_obs[i]
                if virt_i == virt_center_c and obs_i != obs_center_c:
                    face_violations.append(
                        f"  虚拟{virt_face}面: 面元{i}与中心模型同色"
                        f"({COLOR_NAMES.get(virt_center_c,'?')})"
                        f" 但观测不同 ({COLOR_NAMES.get(obs_i,'?')}"
                        f" vs {COLOR_NAMES.get(obs_center_c,'?')})"
                    )
                elif virt_i != virt_center_c and obs_i == obs_center_c:
                    face_violations.append(
                        f"  虚拟{virt_face}面: 面元{i}与中心模型不同色"
                        f" 但观测同色 ({COLOR_NAMES.get(obs_i,'?')})"
                    )

        # ---- 4. 构建报告 ----
        total_violations = len(same_color_violations) + len(diff_color_violations) + len(face_violations)

        n_matched = n_visible - total_violations
        match_rate = n_matched / n_visible if n_visible > 0 else 0.0

        lines = [
            f"可见面元: {n_visible}/54",
            f"对齐面数: {len(geo_to_virt)}  (通过中心块颜色匹配)",
        ]
        lines.extend(align_lines)
        lines.append(f"模型色分组: {len(model_groups)} 组  (对齐后)")

        if total_violations == 0:
            lines.append("")
            lines.append("✓ 观测与模型无矛盾 — 颜色等价类在统一坐标系下一致")
            if model_to_obs:
                mapping_lines = []
                for obs_c, model_c in sorted(model_to_obs.items()):
                    mapping_lines.append(
                        f"  观测{COLOR_NAMES.get(obs_c,'?')}({obs_c})"
                        f" ← 模型{COLOR_NAMES.get(model_c,'?')}({model_c})"
                    )
                lines.append(f"  观测→模型 映射 ({len(model_to_obs)} 色):")
                lines.extend(mapping_lines)
        else:
            lines.append("")
            lines.append(f"✗ 发现 {total_violations} 处矛盾:")

            if same_color_violations:
                lines.append(f"\n  同色一致性违规 ({len(same_color_violations)}):")
                lines.extend(same_color_violations)

            if diff_color_violations:
                lines.append(f"\n  异色区分违规 ({len(diff_color_violations)}):")
                lines.extend(diff_color_violations)

            if face_violations:
                lines.append(f"\n  面内违规 ({len(face_violations)}):")
                lines.extend(face_violations)

        # 附加: 对齐后的逐面元详情 (仅供参考)
        exact_diffs = []
        for i in visible_indices:
            if aligned_obs[i] != virtual_colors[i]:
                exact_diffs.append(
                    f"  facelet {i:2d}: 模型={COLOR_NAMES.get(virtual_colors[i], '?')}"
                    f"  观测={COLOR_NAMES.get(aligned_obs[i], '?')}"
                )
        if exact_diffs and len(exact_diffs) <= 20:
            lines.append(f"\n--- 对齐后逐面元差异 (仅供参考, {len(exact_diffs)} 处) ---")
            lines.extend(exact_diffs)

        return match_rate, n_visible, n_matched, "\n".join(lines)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def verify(self, scramble_str: str, video_path: str) -> VerificationResult:
        """执行完整的初始化校验流程."""
        engine, _ = self.virtual_scramble(scramble_str)
        virtual_colors = engine.get_all_facelets()

        obs = self.sample_first_frame(video_path)

        if obs is None:
            return VerificationResult(
                success=False,
                match_rate=0.0,
                n_visible=0,
                n_matched=0,
                virtual_colors=virtual_colors,
                observed_colors=[],
                diff_report="错误: 无法打开视频文件",
                cube_engine=engine,
            )

        observed_colors = (obs.colors_array if obs.colors_array is not None
                          else [UNKNOWN] * 54)

        # 面坐标对齐
        geo_to_virt = self._align_centers(observed_colors)
        aligned_observed = self._remap_observed(observed_colors, geo_to_virt)

        match_rate, n_visible, n_matched, diff_report = self.compare(
            virtual_colors, observed_colors)

        # 一致性校验: 模型等价类必须被保留 (观测不违反模型即可)
        success = (match_rate >= 1.0) if n_visible > 0 else False

        return VerificationResult(
            success=success,
            match_rate=match_rate,
            n_visible=n_visible,
            n_matched=n_matched,
            virtual_colors=virtual_colors,
            observed_colors=observed_colors,
            diff_report=diff_report,
            frame_obs=obs,
            cube_engine=engine,
            aligned_observed=aligned_observed,
            geo_to_virt=geo_to_virt,
        )
