"""Interactive review window: keypoint editing + color correction + pose re-solving.

Pops up under three beam-search trigger conditions, allowing the user to:
  - Add/delete/move keypoints, re-run pose estimation + color extraction
  - Edit facelet colors directly on the unfolded map
  - Switch frames for annotation
  - Rebuild pkl after confirming edits and continue beam search

Usage (called by move_search_table.py):
    from interactive_review import launch_interactive_review
    result = launch_interactive_review(frame_id, frames, pkl_dir, ...)
"""

from __future__ import annotations

import sys
import time
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
from matplotlib.gridspec import GridSpec

from beam_core.beam_search import (
    align_observed_to_standard,
    compute_visible_facelets,
    UNKNOWN,
    GEO_FACE_OF_CENTER,
    FACE_START as GEO_FACE_START,
    VIRT_COLOR_TO_FACE,
)
from beam_core.visualizer import COLOR_BGR as VIS_COLOR_BGR
from core.types import FrameObservation
from core.utils.cube_model import (
    model_edges_3d,
    BASE_POSITIONS,
    FACE_NORMALS,
    FACELET_TO_FACE,
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    project_facelet_polygon,
    visible_faces,
)
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.bitboard_synthesizer import BitboardSynthesizer

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

COLOR_BGR: Dict[int, tuple] = VIS_COLOR_BGR
COLOR_NAMES: Dict[int, str] = {0: "W", 1: "Y", 2: "G", 3: "B", 4: "R", 5: "O", 7: "?"}
COLOR_LABELS: Dict[int, str] = {
    0: "White", 1: "Yellow", 2: "Green", 3: "Blue", 4: "Red", 5: "Orange", 7: "UNKNOWN",
}
FACE_NAMES = ["U", "R", "F", "D", "L", "B"]
FACE_RANGES = [range(0, 9), range(9, 18), range(18, 27),
               range(27, 36), range(36, 45), range(45, 54)]
CENTER_INDICES = [4, 13, 22, 31, 40, 49]
CENTER_FACES = {4: "U", 13: "R", 22: "F", 31: "D", 40: "L", 49: "B"}

# 展开图布局 (来自 visualizer.py)
CELL, GAP, LABEL_H = 56, 4, 28
LAYOUT = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
LAYOUT_OFFSET_X, LAYOUT_OFFSET_Y = 20, 60

# 左侧面板显示参数
MAX_DISPLAY_W = 900
FACELET_NUMBER_COLORS = [
    (255, 255, 255),  # 0 White → white text on dark
    (0, 0, 0),        # 1 Yellow
    (255, 255, 255),  # 2 Green
    (255, 255, 255),  # 3 Blue
    (255, 255, 255),  # 4 Red
    (255, 255, 255),  # 5 Orange
    (200, 200, 200),  # 7 UNKNOWN
]

TRIGGER_TITLES = {
    "center_missing": "Center Missing on Reliable Frame",
    "max_gap": "MAX_GAP Exhausted",
    "no_table_hit": "No C6 Table Hit Between Frames",
}


# ---------------------------------------------------------------------------
# 辅助: 构建面元→格子坐标映射
# ---------------------------------------------------------------------------

def _build_cell_rects() -> Dict[int, Tuple[int, int, int, int]]:
    """返回 {facelet_idx: (x, y, w, h)} 在展开图图像坐标系中的格子位置."""
    rects = {}
    for fi, fname in enumerate(FACE_NAMES):
        col, row = LAYOUT[fname]
        fx = LAYOUT_OFFSET_X + col * (3 * CELL + GAP)
        fy = LAYOUT_OFFSET_Y + row * (LABEL_H + 3 * CELL + GAP) + LABEL_H
        for local_i, global_i in enumerate(FACE_RANGES[fi]):
            r, c = local_i // 3, local_i % 3
            x = fx + c * CELL
            y = fy + r * CELL
            rects[global_i] = (x, y, CELL, CELL)
    return rects


# ---------------------------------------------------------------------------
# 辅助: 绘制可编辑展开图
# ---------------------------------------------------------------------------

def draw_editable_net(
    colors: List[int],
    modified_facelets: set,
    selected_facelet: Optional[int],
    paint_color: int = 0,
    title: str = "Color Map",
) -> np.ndarray:
    """Draw unfolded map (BGR). Returns image + cell_rects for hit testing."""
    n_cols, n_rows = 4, 3
    img_w = n_cols * 3 * CELL + (n_cols - 1) * GAP + 40
    img_h = n_rows * (LABEL_H + 3 * CELL) + (n_rows - 1) * GAP + 60 + 40
    img = np.full((img_h, img_w, 3), 50, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(title, font, 0.7, 2)
    cv2.putText(img, title, ((img_w - tw) // 2, 28), font, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, title, ((img_w - tw) // 2, 28), font, 0.7, (220, 220, 220), 2, cv2.LINE_AA)

    cell_rects = _build_cell_rects()
    paint_bgr = COLOR_BGR.get(paint_color, (100, 100, 100))

    for fi, fname in enumerate(FACE_NAMES):
        col, row = LAYOUT[fname]
        fx = LAYOUT_OFFSET_X + col * (3 * CELL + GAP)
        fy = LAYOUT_OFFSET_Y + row * (LABEL_H + 3 * CELL + GAP)

        # Face label
        (tw2, th2), _ = cv2.getTextSize(fname, font, 0.55, 2)
        cv2.putText(img, fname, (fx + (3 * CELL - tw2) // 2, fy + 20),
                    font, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, fname, (fx + (3 * CELL - tw2) // 2, fy + 20),
                    font, 0.55, (220, 220, 220), 2, cv2.LINE_AA)

        for local_i, global_i in enumerate(FACE_RANGES[fi]):
            r, c = local_i // 3, local_i % 3
            x, y, _, _ = cell_rects[global_i]
            color_id = colors[global_i]
            bgr = COLOR_BGR.get(color_id, (100, 100, 100))

            # Fill
            cv2.rectangle(img, (x + 1, y + 1), (x + CELL - 1, y + CELL - 1), bgr, -1)

            # Border: center=yellow, selected=red, modified=orange, normal=gray
            is_center = global_i in CENTER_INDICES
            is_selected = global_i == selected_facelet
            is_modified = global_i in modified_facelets

            if is_selected:
                border_color = (0, 0, 255)  # red — selected
                border_thick = 5
            elif is_center:
                border_color = (0, 230, 230)  # yellow — center
                border_thick = 3
            else:
                border_color = (60, 60, 60)  # gray — normal
                border_thick = 1

            cv2.rectangle(img, (x, y), (x + CELL, y + CELL), border_color, border_thick)

            # Number: modified=red, otherwise white-on-black
            num_color = (80, 80, 255) if is_modified else (255, 255, 255)
            num_str = str(global_i)
            cv2.putText(img, num_str, (x + 3, y + 14), font, 0.32, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(img, num_str, (x + 3, y + 14), font, 0.32, num_color, 1, cv2.LINE_AA)

            # Paint color indicator: small dot in corner of selected cell
            if is_selected:
                cv2.circle(img, (x + CELL - 8, y + 8), 6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.circle(img, (x + CELL - 8, y + 8), 5,
                           (int(paint_bgr[0]), int(paint_bgr[1]), int(paint_bgr[2])), -1)

    return img


# ---------------------------------------------------------------------------
# InteractiveReviewer 类
# ---------------------------------------------------------------------------

class InteractiveReviewer:
    """人工介入交互主窗口."""

    def __init__(
        self,
        frame_id: int,
        frames: List[int],
        pkl_dir: Path,
        cap: cv2.VideoCapture,
        detector: YOLODetector,
        segmenter: YOLOCubeSegmenter,
        synthesizer: BitboardSynthesizer,
        K: np.ndarray,
        mahal_params_path: str,
        reason: str,
        last_successful: int,
        log,
    ):
        self.trigger_frame_id = frame_id
        self.frames = frames
        self.pkl_dir = pkl_dir
        self.cap = cap
        self.detector = detector
        self.segmenter = segmenter
        self.synthesizer = synthesizer
        self.K = K
        self.mahal_params_path = mahal_params_path
        self.reason = reason
        self.last_successful = last_successful
        self.log = log

        # ── 当前帧状态 ──
        self.current_frame_id = frame_id
        self.image_bgr: Optional[np.ndarray] = None     # 原始帧
        self.obs: Optional[FrameObservation] = None      # 当前 FrameObservation

        # 关键点 (可编辑)
        self.centers_2d: List[Tuple[float, float]] = []
        self.corners_2d: List[Tuple[float, float]] = []
        self.orig_centers: List[Tuple[float, float]] = []
        self.orig_corners: List[Tuple[float, float]] = []

        # 颜色 (可编辑)
        self.colors_array: List[int] = []                # body-frame 颜色
        self.original_colors: List[int] = []             # 原始备份
        self.modified_facelets: set = set()              # 被修改的面元索引
        self.colors_confirmed: bool = False              # 颜色是否已确认

        # 姿态
        self.current_rvec: Optional[np.ndarray] = None
        self.current_tvec: Optional[np.ndarray] = None
        self.current_theta1: float = 0.0
        self.current_theta2: float = 0.0
        self.current_axis: str = "z"

        # 交互状态
        self.selected_kp: Optional[Tuple[str, int]] = None  # ('center', idx) or ('corner', idx)
        self.selected_facelet: Optional[int] = None          # selected facelet index in right panel
        self.dragging: bool = False
        self.keypoints_dirty: bool = False
        self.edit_mode: str = "select"   # 'select' | 'add_center' | 'add_corner'
        self.paint_color: int = 0        # 0-5 for colors, 7 for UNKNOWN (right panel paint)
        self.result: dict = {"action": "exit", "modified_frame_id": None, "user_pkl_path": None}

        # 面元格子坐标 (展开图)
        self.cell_rects: Dict[int, Tuple[int, int, int, int]] = _build_cell_rects()

        # ── UI 元素 ──
        self.fig: Optional[plt.Figure] = None
        self.ax_left: Optional[plt.Axes] = None
        self.ax_right: Optional[plt.Axes] = None
        self.title_text: Optional[plt.Text] = None
        self.status_text: Optional[plt.Text] = None
        self.net_img: Optional[np.ndarray] = None  # 当前展开图 (BGR)

        # ── 首次加载 ──
        self._load_frame(frame_id)

    # ══════════════════════════════════════════════════════════════════════
    # 帧加载
    # ══════════════════════════════════════════════════════════════════════

    def _load_frame(self, frame_id: int):
        """加载或生成指定帧的数据."""
        self.current_frame_id = frame_id
        self._reset_edits()

        # 读视频帧
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, img_bgr = self.cap.read()
        if not ret:
            raise RuntimeError(f"Cannot read frame f{frame_id}")

        self.image_bgr = img_bgr
        H, W = img_bgr.shape[:2]

        # 创建 FrameObservation
        obs = FrameObservation(
            frame_id=frame_id,
            image_bgr=img_bgr,
            image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
        )

        # ── 检查 pkl ──
        pkl_path, is_user = self._find_pkl(frame_id)

        if pkl_path is not None:
            # 从 pkl 加载颜色和姿态
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
            self.colors_array = list(data["colors_array"])
            self.original_colors = list(data.get("original_colors", self.colors_array))
            if "modified_facelets" in data:
                self.modified_facelets = set(data["modified_facelets"])

            saved_rvec = data["rvec"].copy()
            self.current_rvec = saved_rvec

            # 运行 A→B 获取关键点 + mask
            self._run_ab(obs)

            # 运行 C 获取完整姿态 (以保存的 rvec 为初值)
            self._run_pose(obs, rvec0=saved_rvec)

            # 如果 pkl 有颜色，以 pkl 颜色为准（不覆盖）
            if self.colors_array and len(self.colors_array) == 54:
                obs.colors_array = self.colors_array
        else:
            # 无 pkl: 运行完整 A→B→C→D 管线
            self._run_ab(obs)
            success = self._run_pose(obs, rvec0=None)
            if success:
                self._run_color(obs)
                self.colors_array = list(obs.colors_array) if obs.colors_array is not None else [7] * 54
                self.original_colors = list(self.colors_array)
                # 保存为新的 pkl
                self._save_pkl(frame_id, self.colors_array, obs.rvec, user_annotated=True)
                if self.log:
                    self.log.write(f"  [Review] f{frame_id}: no existing pkl, ran full pipeline and saved"
                                   f" (fully user-annotated)\n")
            else:
                self.colors_array = [7] * 54
                self.original_colors = [7] * 54

        self.obs = obs

        # 同步关键点到可编辑列表
        if obs.centers_2d is not None:
            self.centers_2d = [(float(p[0]), float(p[1])) for p in obs.centers_2d]
        if obs.corners_2d is not None:
            self.corners_2d = [(float(p[0]), float(p[1])) for p in obs.corners_2d]
        self.orig_centers = list(self.centers_2d)
        self.orig_corners = list(self.corners_2d)

        # 同步姿态
        if obs.rvec is not None:
            self.current_rvec = obs.rvec
        if hasattr(obs, "tvec") and obs.tvec is not None:
            self.current_tvec = obs.tvec
        if hasattr(obs, "theta1_deg") and obs.theta1_deg is not None:
            self.current_theta1 = obs.theta1_deg
        if hasattr(obs, "theta2_deg") and obs.theta2_deg is not None:
            self.current_theta2 = obs.theta2_deg
        if hasattr(obs, "axis") and obs.axis is not None:
            self.current_axis = obs.axis

    def _find_pkl(self, frame_id: int) -> Tuple[Optional[Path], bool]:
        """查找 pkl 文件. 返回 (path, is_user_modified)."""
        user_pkl = self.pkl_dir / f"f{frame_id}_data_user.pkl"
        if user_pkl.exists():
            return user_pkl, True
        normal_pkl = self.pkl_dir / f"f{frame_id}_data.pkl"
        if normal_pkl.exists():
            return normal_pkl, False
        return None, False

    def _reset_edits(self):
        """重置编辑状态."""
        self.selected_kp = None
        self.selected_facelet = None
        self.dragging = False
        self.keypoints_dirty = False
        self.colors_confirmed = False

    # ══════════════════════════════════════════════════════════════════════
    # 管线方法
    # ══════════════════════════════════════════════════════════════════════

    def _run_ab(self, obs: FrameObservation):
        """运行 Module A (检测) + Module B (分割)."""
        self.detector.process(obs)
        self.segmenter.process(obs)
        if obs.cube_mask is None and obs.cube_bbox is not None:
            H, W = obs.image_bgr.shape[:2]
            xb, yb, wb, hb = obs.cube_bbox
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[yb:yb + hb, xb:xb + wb] = 255
            obs.cube_mask = mask

    def _run_pose(self, obs: FrameObservation, rvec0=None) -> bool:
        """运行 Module C (姿态解算). 返回是否成功."""
        H, W = obs.image_bgr.shape[:2]

        # 边缘检测
        gray = cv2.cvtColor(obs.image_bgr, cv2.COLOR_BGR2GRAY)
        masked_gray = np.where(obs.cube_mask is not None and obs.cube_mask > 0, gray, 0).astype(np.uint8)
        edges = cv2.Canny(masked_gray, 40, 140)
        if obs.cube_mask is not None:
            inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            edges[inner == 0] = 0

        if obs.cube_bbox is not None:
            xb, yb, wb, hb = obs.cube_bbox
            min_len = max(20, int(min(wb, hb) * 1.0 / 8))
        else:
            min_len = 20

        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                                minLineLength=min_len, maxLineGap=12)
        hsegs = lines.reshape(-1, 4).astype(np.float64) if lines is not None else np.empty((0, 4))
        hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32) \
            if len(hsegs) > 0 else np.array([], dtype=np.int32)

        # 姿态解算
        centers = np.array(self.centers_2d) if self.centers_2d else obs.centers_2d
        corners = np.array(self.corners_2d) if self.corners_2d else obs.corners_2d

        sol = solve_pose_color_aware(
            centers, corners,
            hsegs if len(hsegs) > 0 else None,
            hbuck if len(hbuck) > 0 else None,
            obs.cube_bbox, obs.image_bgr, self.K,
            mahal_params_path=self.mahal_params_path,
            w_center=1.0, w_corner=1.0, max_nfev=80,
            rvec0=rvec0, tvec0=None,
        )

        if sol["rvec"] is not None:
            obs.rvec = sol["rvec"]
            obs.tvec = sol["tvec"]
            obs.axis = sol.get("axis", "z")
            obs.theta1_deg = sol["theta1_deg"]
            obs.theta2_deg = sol["theta2_deg"]
            self.current_rvec = obs.rvec
            self.current_tvec = obs.tvec
            self.current_theta1 = obs.theta1_deg or 0.0
            self.current_theta2 = obs.theta2_deg or 0.0
            self.current_axis = obs.axis or "z"
            return True
        else:
            if rvec0 is not None:
                obs.rvec = rvec0
            return False

    def _run_color(self, obs: FrameObservation):
        """运行 Module D (颜色提取)."""
        self.synthesizer.process(obs)

    def _rerun_full(self):
        """Re-run pose estimation + color extraction."""
        if self.obs is None:
            return

        # Write user keypoints to obs
        if self.centers_2d:
            self.obs.centers_2d = np.array(self.centers_2d, dtype=np.float64)
        if self.corners_2d:
            self.obs.corners_2d = np.array(self.corners_2d, dtype=np.float64)

        # Pose estimation
        success = self._run_pose(self.obs, rvec0=self.current_rvec)

        if success:
            # Color extraction
            self._run_color(self.obs)
            if self.obs.colors_array is not None:
                self.colors_array = list(self.obs.colors_array)
                self.original_colors = list(self.obs.colors_array)
            self.modified_facelets.clear()
            self.colors_confirmed = False
            self.keypoints_dirty = False
        else:
            if self.status_text:
                self.status_text.set_text(
                    "Pose failed (need >= 6 centers). Add more keypoints or edit colors.")

        self._render_all()

    # ══════════════════════════════════════════════════════════════════════
    # pkl 保存
    # ══════════════════════════════════════════════════════════════════════

    def _confirm_colors(self):
        """Confirm color edits: align + save pkl."""
        if not self.colors_array or len(self.colors_array) != 54:
            return

        user_colors = list(self.colors_array)

        # Align to WCA standard coordinate system
        aligned = list(align_observed_to_standard(user_colors))
        aligned[27:30], aligned[33:36] = aligned[33:36], aligned[27:30]

        # Save pkl
        rvec = self.current_rvec
        pkl_data = {
            "colors_array": aligned,
            "rvec": rvec.copy() if rvec is not None else np.zeros((3, 1), dtype=np.float64),
            "user_modified": True,
            "original_colors": list(self.original_colors),
            "user_colors_raw": user_colors,
            "modified_facelets": sorted(list(self.modified_facelets)),
        }

        user_path = self.pkl_dir / f"f{self.current_frame_id}_data_user.pkl"
        with open(user_path, "wb") as f:
            pickle.dump(pkl_data, f)

        self.colors_array = aligned
        self.colors_confirmed = True
        self.modified_facelets.clear()
        self._render_all()

        if self.log:
            center_info = ", ".join(
                f"{CENTER_FACES[i]}={COLOR_NAMES.get(aligned[i], '?')}"
                for i in CENTER_INDICES if aligned[i] != UNKNOWN
            )
            self.log.write(f"  [Review] f{self.current_frame_id}: colors confirmed and saved"
                           f" (known centers: {center_info})\n")

    def _save_pkl(self, frame_id: int, colors: List[int], rvec, user_annotated: bool = False):
        """保存 pkl 到磁盘."""
        pkl_data = {
            "colors_array": list(colors),
            "rvec": rvec.copy() if rvec is not None else np.zeros((3, 1), dtype=np.float64),
        }
        if user_annotated:
            pkl_data["user_annotated"] = True
            pkl_data["annotation_note"] = f"f{frame_id}: fully user-annotated (no original pkl)"

        if user_annotated:
            path = self.pkl_dir / f"f{frame_id}_data.pkl"
        else:
            path = self.pkl_dir / f"f{frame_id}_data_user.pkl"

        with open(path, "wb") as f:
            pickle.dump(pkl_data, f)

    # ══════════════════════════════════════════════════════════════════════
    # UI 创建
    # ══════════════════════════════════════════════════════════════════════

    def _create_ui(self):
        """Create the matplotlib window."""
        self.fig = plt.figure(figsize=(18, 11))
        self.fig.canvas.manager.set_window_title(
            f"Interactive Review — f{self.current_frame_id} — {TRIGGER_TITLES.get(self.reason, self.reason)}"
        )

        gs = GridSpec(4, 2, figure=self.fig, height_ratios=[0.4, 16, 0.7, 0.7],
                       width_ratios=[3, 2], hspace=0.30, wspace=0.25,
                       top=0.96, bottom=0.12)

        # Row 0: Title
        ax_title = self.fig.add_subplot(gs[0, :])
        ax_title.axis("off")
        self.title_text = ax_title.text(0.5, 0.5, "", transform=ax_title.transAxes,
                                        ha="center", va="center", fontsize=11, fontweight="bold")

        # Row 1: Left / Right panels
        self.ax_left = self.fig.add_subplot(gs[1, 0])
        self.ax_left.axis("off")
        self.ax_right = self.fig.add_subplot(gs[1, 1])
        self.ax_right.axis("off")

        # Row 2: Panel buttons (left + right)
        ax_left_btns = self.fig.add_subplot(gs[2, 0])
        ax_left_btns.axis("off")
        self._create_panel_buttons(ax_left_btns, side="left")

        ax_right_btns = self.fig.add_subplot(gs[2, 1])
        ax_right_btns.axis("off")
        self._create_panel_buttons(ax_right_btns, side="right")

        # Row 3: Navigation + Bottom buttons (shared row, full width)
        ax_bottom = self.fig.add_subplot(gs[3, :])
        ax_bottom.axis("off")
        self._create_nav_buttons(ax_bottom)
        self._create_bottom_buttons(ax_bottom)

        # Status bar — fig.text placed below the GridSpec (bottom=0.12 leaves room)
        self.status_text = self.fig.text(
            0.5, 0.05, "",
            ha="center", va="center", fontsize=8.5, color="gray",
            fontfamily="monospace",
        )

        # Event bindings
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)

        self._update_title()
        self._update_status()
        self._render_all()

    def _create_nav_buttons(self, ax):
        """Create nav buttons: Prev, Next, Jump to."""
        by = 0.085  # base y for nav row
        ax_prev = self.fig.add_axes([0.33, by, 0.04, 0.03])
        self.btn_prev = Button(ax_prev, "◀ Prev")
        self.btn_prev.on_clicked(lambda e: self._navigate(-1))

        ax_next = self.fig.add_axes([0.38, by, 0.04, 0.03])
        self.btn_next = Button(ax_next, "Next ▶")
        self.btn_next.on_clicked(lambda e: self._navigate(1))

        ax_jump = self.fig.add_axes([0.45, by, 0.06, 0.03])
        self.text_jump = TextBox(ax_jump, "Jump:", initial=str(self.current_frame_id))
        self.text_jump.on_submit(self._jump_to_frame)

        ax_go = self.fig.add_axes([0.52, by, 0.03, 0.03])
        self.btn_go = Button(ax_go, "Go")
        self.btn_go.on_clicked(lambda e: self._jump_to_frame(self.text_jump.text))

    def _create_panel_buttons(self, ax, side: str):
        """Create panel buttons: mode toggles (left) / color palette (right)."""
        if side == "left":
            # Mode toggle buttons
            ax_select = self.fig.add_axes([0.15, 0.195, 0.08, 0.035])
            self.btn_mode_select = Button(ax_select, "Select")
            self.btn_mode_select.on_clicked(lambda e: self._set_mode("select"))
            self._mode_buttons = {"select": self.btn_mode_select}

            ax_add_center = self.fig.add_axes([0.24, 0.195, 0.09, 0.035])
            self.btn_mode_center = Button(ax_add_center, "+Center")
            self.btn_mode_center.on_clicked(lambda e: self._set_mode("add_center"))
            self._mode_buttons["add_center"] = self.btn_mode_center

            ax_add_corner = self.fig.add_axes([0.34, 0.195, 0.09, 0.035])
            self.btn_mode_corner = Button(ax_add_corner, "+Corner")
            self.btn_mode_corner.on_clicked(lambda e: self._set_mode("add_corner"))
            self._mode_buttons["add_corner"] = self.btn_mode_corner

            # Action buttons
            ax_pose = self.fig.add_axes([0.46, 0.195, 0.10, 0.035])
            self.btn_rerun_pose = Button(ax_pose, "Re-run Pose")
            self.btn_rerun_pose.on_clicked(lambda e: self._rerun_full())

            ax_restore_kp = self.fig.add_axes([0.57, 0.195, 0.10, 0.035])
            self.btn_restore_kp = Button(ax_restore_kp, "Reset KPs")
            self.btn_restore_kp.on_clicked(lambda e: self._restore_keypoints())

            self._update_mode_button_colors()
        else:
            # Color palette — 6 colors + UNKNOWN
            palette_colors = [0, 1, 2, 3, 4, 5, 7]  # W,Y,G,B,R,O,?
            palette_bgr = {
                0: "#FFFFFF", 1: "#FFFF00", 2: "#00CC00",
                3: "#0066FF", 4: "#FF0000", 5: "#FF8800", 7: "#888888",
            }
            self._palette_buttons = {}
            for j, cid in enumerate(palette_colors):
                bx = 0.66 + j * 0.045
                ax_c = self.fig.add_axes([bx, 0.195, 0.04, 0.035])
                label = COLOR_NAMES[cid]
                btn = Button(ax_c, label, color=palette_bgr[cid],
                            hovercolor=palette_bgr[cid] if cid != 7 else "#AAAAAA")
                btn.on_clicked(lambda e, c=cid: self._set_paint_color(c))
                self._palette_buttons[cid] = btn

            # Confirm / Restore
            ax_confirm = self.fig.add_axes([0.64, 0.155, 0.14, 0.035])
            self.btn_confirm = Button(ax_confirm, "Confirm Colors")
            self.btn_confirm.on_clicked(lambda e: self._confirm_colors())

            ax_restore_color = self.fig.add_axes([0.79, 0.155, 0.14, 0.035])
            self.btn_restore_color = Button(ax_restore_color, "Reset Colors")
            self.btn_restore_color.on_clicked(lambda e: self._restore_colors())

    def _set_mode(self, mode: str):
        """Switch edit mode and update button colors."""
        self.edit_mode = mode
        self.selected_kp = None
        self.dragging = False
        self._update_mode_button_colors()
        self._update_status()
        if self.fig:
            self.fig.canvas.draw_idle()

    def _update_mode_button_colors(self):
        """Highlight the active mode button."""
        for mode_name, btn in self._mode_buttons.items():
            if mode_name == self.edit_mode:
                btn.color = "lightblue"
            else:
                btn.color = "lightgray"
            btn.hovercolor = btn.color

    def _set_paint_color(self, color_id: int):
        """Set the paint color for the right panel."""
        self.paint_color = color_id
        self._update_status()
        if self.fig:
            self.fig.canvas.draw_idle()

    def _create_bottom_buttons(self, ax):
        """Create bottom action buttons."""
        by = 0.13  # base y for action buttons (above nav, below panels)
        ax_save = self.fig.add_axes([0.20, by, 0.13, 0.04])
        self.btn_save = Button(ax_save, "Save & Continue [S]", color="lightgreen")
        self.btn_save.on_clicked(lambda e: self._save_and_exit())

        ax_skip = self.fig.add_axes([0.38, by, 0.10, 0.04])
        self.btn_skip = Button(ax_skip, "Skip Frame [X]", color="lightyellow")
        self.btn_skip.on_clicked(lambda e: self._skip())

        ax_exit = self.fig.add_axes([0.53, by, 0.10, 0.04])
        self.btn_exit = Button(ax_exit, "Exit [Q]", color="lightcoral")
        self.btn_exit.on_clicked(lambda e: self._exit())

    # ══════════════════════════════════════════════════════════════════════
    # 渲染
    # ══════════════════════════════════════════════════════════════════════

    def _render_all(self):
        """渲染左右面板."""
        self._render_left()
        self._render_right()
        self._update_status()
        if self.fig:
            self.fig.canvas.draw_idle()

    def _render_left(self):
        """Render left panel: frame + keypoints + model wireframe + facelet numbers."""
        if self.image_bgr is None or self.ax_left is None:
            return

        ann = self.image_bgr.copy()
        H, W = ann.shape[:2]

        # ── mask overlay ──
        if self.obs is not None and self.obs.cube_mask is not None:
            overlay = np.zeros_like(ann)
            overlay[self.obs.cube_mask > 0] = (80, 120, 255)
            ann = cv2.addWeighted(ann, 0.8, overlay, 0.2, 0)

        # ── bbox ──
        if self.obs is not None and self.obs.cube_bbox is not None:
            xb, yb, wb, hb = self.obs.cube_bbox
            cv2.rectangle(ann, (xb, yb), (xb + wb, yb + hb), (200, 200, 200), 2)

        # ── Scale first, then draw annotations at display resolution ──
        scale = min(MAX_DISPLAY_W / W, 1.0)
        disp_W, disp_H = (int(W * scale), int(H * scale)) if scale < 1.0 else (W, H)
        if scale < 1.0:
            ann = cv2.resize(ann, (disp_W, disp_H))

        def _sx(x):
            return int(x * scale) if scale < 1.0 else int(x)

        def _sp(pt):
            return (_sx(pt[0]), _sx(pt[1]))

        # ── Model wireframe projection ──
        if self.current_rvec is not None and self.current_tvec is not None:
            try:
                edges_3d, normals_3d = model_edges_3d(
                    self.current_axis, self.current_theta1, self.current_theta2)
                R_mat, _ = cv2.Rodrigues(self.current_rvec)
                n_cam = normals_3d @ R_mat.T
                vis_idx = np.where(n_cam[:, 2] < -1e-3)[0]
                if len(vis_idx) > 0:
                    pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                    pts_2d, _ = cv2.projectPoints(pts_3d, self.current_rvec,
                                                   self.current_tvec, self.K, None)
                    for (p1p, p2p) in pts_2d.reshape(-1, 2, 2).astype(int):
                        cv2.line(ann, _sp(p1p), _sp(p2p), (0, 0, 0), 2, cv2.LINE_AA)
            except Exception:
                pass

        # ── Facelet numbers (visible facelets) ──
        if self.current_rvec is not None and self.current_tvec is not None:
            try:
                positions = facelet_positions_with_morphology(
                    self.current_axis, self.current_theta1, self.current_theta2)
                uv = facelet_uv_axes_with_morphology(
                    self.current_axis, self.current_theta1, self.current_theta2)
                R_mat, _ = cv2.Rodrigues(self.current_rvec)
                vis_faces_set = visible_faces(self.current_rvec)
                font_scale = 0.55
                for i in range(54):
                    face = FACELET_TO_FACE[i]
                    if face not in vis_faces_set:
                        continue
                    n_cam = R_mat @ FACE_NORMALS[face]
                    if n_cam[2] >= -1e-3:
                        continue
                    poly = project_facelet_polygon(
                        positions[i], uv[i, 0], uv[i, 1],
                        self.current_rvec, self.current_tvec, self.K)
                    if poly is None:
                        continue
                    cx = _sx(np.mean(poly[:, 0]))
                    cy = _sx(np.mean(poly[:, 1]))
                    num_str = str(i)
                    (tw, th), _ = cv2.getTextSize(num_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
                    cv2.putText(ann, num_str, (cx - tw // 2, cy + th // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 4, cv2.LINE_AA)
                    num_rgb = FACELET_NUMBER_COLORS[
                        self.colors_array[i] if i < len(self.colors_array) else 7]
                    cv2.putText(ann, num_str, (cx - tw // 2, cy + th // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                                (int(num_rgb[2]), int(num_rgb[1]), int(num_rgb[0])), 2,
                                cv2.LINE_AA)
            except Exception:
                pass

        # ── Keypoints (drawn after scaling for visibility) ──
        kp_radius = 8
        kp_radius_sel = 10
        kp_thickness = 3
        for i, pt in enumerate(self.centers_2d):
            is_sel = self.selected_kp == ("center", i)
            color = (0, 0, 255) if is_sel else (0, 255, 0)
            r = kp_radius_sel if is_sel else kp_radius
            cv2.circle(ann, _sp(pt), r, color, -1 if is_sel else kp_thickness)

        for i, pt in enumerate(self.corners_2d):
            is_sel = self.selected_kp == ("corner", i)
            color = (0, 0, 255) if is_sel else (255, 150, 0)
            r = kp_radius_sel if is_sel else kp_radius
            cv2.circle(ann, _sp(pt), r, color, -1 if is_sel else kp_thickness)

        ann_rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
        self.ax_left.clear()
        self.ax_left.axis("off")
        self.ax_left.imshow(ann_rgb)

    def _render_right(self):
        """Render right panel: color unfolded map."""
        if self.ax_right is None:
            return

        known_centers = sum(1 for i in CENTER_INDICES
                           if i < len(self.colors_array) and self.colors_array[i] != UNKNOWN)
        n_known = sum(1 for c in self.colors_array if c != UNKNOWN)
        title = (f"Unfolded Map (centers={known_centers}/6, known={n_known}/54)"
                 f"{' [CONFIRMED]' if self.colors_confirmed else ''}")

        img = draw_editable_net(self.colors_array, self.modified_facelets,
                                self.selected_facelet, self.paint_color, title)
        self.net_img = img
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.ax_right.clear()
        self.ax_right.axis("off")
        self.ax_right.imshow(img_rgb)

    # ══════════════════════════════════════════════════════════════════════
    # 交互处理
    # ══════════════════════════════════════════════════════════════════════

    def _on_click(self, event):
        """全局点击事件."""
        if event.inaxes == self.ax_left:
            self._on_left_click(event)
        elif event.inaxes == self.ax_right:
            self._on_right_click(event)

    def _on_left_click(self, event):
        """Handle left-panel click based on edit_mode."""
        if event.xdata is None or event.ydata is None or event.button != 1:
            return

        H, W = self.image_bgr.shape[:2]
        scale = min(MAX_DISPLAY_W / W, 1.0)
        ex, ey = event.xdata, event.ydata  # display coordinates

        click_thresh = 14.0  # in display pixels

        # Check if clicked on an existing keypoint (always selectable)
        for i, (cx, cy) in enumerate(self.centers_2d):
            if np.hypot(ex - cx * scale, ey - cy * scale) < click_thresh:
                if self.edit_mode == "select":
                    self.selected_kp = ("center", i)
                    self.dragging = True
                self._render_all()
                return

        for i, (cx, cy) in enumerate(self.corners_2d):
            if np.hypot(ex - cx * scale, ey - cy * scale) < click_thresh:
                if self.edit_mode == "select":
                    self.selected_kp = ("corner", i)
                    self.dragging = True
                self._render_all()
                return

        # Click on empty area: add new keypoint if in add mode
        ox = ex / scale
        oy = ey / scale

        if self.edit_mode == "add_center":
            self.centers_2d.append((ox, oy))
            self.keypoints_dirty = True
            self._set_mode("select")
        elif self.edit_mode == "add_corner":
            self.corners_2d.append((ox, oy))
            self.keypoints_dirty = True
            self._set_mode("select")

        self._render_all()

    def _on_motion(self, event):
        """拖拽关键点."""
        if not self.dragging or self.selected_kp is None:
            return
        if event.xdata is None or event.ydata is None:
            return

        H, W = self.image_bgr.shape[:2]
        scale = min(MAX_DISPLAY_W / W, 1.0)
        ox = event.xdata / scale
        oy = event.ydata / scale

        kp_type, idx = self.selected_kp
        if kp_type == "center" and idx < len(self.centers_2d):
            self.centers_2d[idx] = (ox, oy)
            self.keypoints_dirty = True
        elif kp_type == "corner" and idx < len(self.corners_2d):
            self.corners_2d[idx] = (ox, oy)
            self.keypoints_dirty = True

        self._render_all()

    def _on_release(self, event):
        """释放鼠标."""
        self.dragging = False

    def _on_right_click(self, event):
        """Handle right-panel click: paint facelet with current paint_color."""
        if self.colors_confirmed:
            return

        if event.xdata is None or event.ydata is None or event.button != 1:
            return

        # Find which facelet was clicked
        clicked_idx = None
        for fi, (x, y, w, h) in self.cell_rects.items():
            if x <= event.xdata <= x + w and y <= event.ydata <= y + h:
                clicked_idx = fi
                break

        if clicked_idx is None:
            return

        self.selected_facelet = clicked_idx

        old_color = self.colors_array[clicked_idx]
        if old_color != self.paint_color:
            self.colors_array[clicked_idx] = self.paint_color
            self.modified_facelets.add(clicked_idx)
            self.colors_confirmed = False

        self._render_all()

    def _on_key_press(self, event):
        """Keyboard shortcuts."""
        key = event.key.lower() if event.key else ""

        if key == "escape":
            self._exit()
        elif key == "1":
            self._set_mode("select")
            self._render_all()
        elif key == "2":
            self._set_mode("add_center")
            self._render_all()
        elif key == "3":
            self._set_mode("add_corner")
            self._render_all()
        elif key == "p":
            self._rerun_full()
            self._render_all()
        elif key == "c":
            self._confirm_colors()
            self._render_all()
        elif key == "s":
            self._save_and_exit()
        elif key == "x":
            self._skip()
        elif key == "q":
            self._exit()
        elif key == "r":
            self._restore_keypoints()
            self._render_all()
        elif key == "v":
            self._restore_colors()
            self._render_all()
        elif key == "left":
            self._navigate(-1)
        elif key == "right":
            self._navigate(1)
        elif key in ("delete", "backspace"):
            self._delete_selected_kp()
            self._render_all()
        elif key in ("0", "1", "2", "3", "4", "5", "6"):
            cid = int(key) if int(key) <= 5 else 7
            if event.inaxes == self.ax_right or self.selected_facelet is not None:
                self._set_selected_color(cid)
            else:
                self._set_paint_color(cid)
            self._render_all()

    # ══════════════════════════════════════════════════════════════════════
    # 操作: 关键点
    # ══════════════════════════════════════════════════════════════════════

    def _delete_selected_kp(self):
        """删除选中的关键点."""
        if self.selected_kp is None:
            return
        kp_type, idx = self.selected_kp
        if kp_type == "center" and idx < len(self.centers_2d):
            del self.centers_2d[idx]
            self.keypoints_dirty = True
        elif kp_type == "corner" and idx < len(self.corners_2d):
            del self.corners_2d[idx]
            self.keypoints_dirty = True
        self.selected_kp = None

    def _restore_keypoints(self):
        """Restore original keypoints."""
        self.centers_2d = list(self.orig_centers)
        self.corners_2d = list(self.orig_corners)
        self.selected_kp = None
        self.keypoints_dirty = False
        self._render_all()

    # ══════════════════════════════════════════════════════════════════════
    # 操作: 颜色
    # ══════════════════════════════════════════════════════════════════════

    def _set_selected_color(self, color_id: int):
        """为选中面元设置颜色 (数字键)."""
        if self.selected_facelet is None:
            return
        if self.colors_confirmed:
            return
        c = color_id if color_id <= 5 else 7
        old = self.colors_array[self.selected_facelet]
        if old != c:
            self.colors_array[self.selected_facelet] = c
            self.modified_facelets.add(self.selected_facelet)
            self.colors_confirmed = False

    def _restore_colors(self):
        """Restore original colors."""
        if self.original_colors and len(self.original_colors) == 54:
            self.colors_array = list(self.original_colors)
        self.modified_facelets.clear()
        self.colors_confirmed = False
        self.selected_facelet = None
        self._render_all()

    # ══════════════════════════════════════════════════════════════════════
    # 操作: 导航
    # ══════════════════════════════════════════════════════════════════════

    def _navigate(self, delta: int):
        """切换帧 (+1 或 -1)."""
        current_pos = -1
        try:
            current_pos = self.frames.index(self.current_frame_id)
        except ValueError:
            # 帧不在列表中，在当前帧号基础上加减
            pass

        new_pos = current_pos + delta
        if new_pos < 0 or new_pos >= len(self.frames):
            return

        new_frame_id = self.frames[new_pos]
        # 检查范围: 上一可靠帧之后 50 帧
        max_allowed = self.last_successful + 50
        if new_frame_id > max_allowed or new_frame_id < self.last_successful:
            return

        try:
            self._load_frame(new_frame_id)
            self._update_title()
            self._render_all()
        except Exception as e:
            if self.status_text:
                self.status_text.set_text(f"Failed to load f{new_frame_id}: {e}")
            if self.fig:
                self.fig.canvas.draw_idle()

    def _jump_to_frame(self, text: str):
        """跳转到指定帧."""
        try:
            target = int(text.strip())
        except ValueError:
            return

        if target == self.current_frame_id:
            return

        max_allowed = self.last_successful + 50
        if target > max_allowed or target < self.last_successful:
            if self.status_text:
                self.status_text.set_text(
                    f"Frame f{target} out of range (f{self.last_successful} ~ f{max_allowed})")
            if self.fig:
                self.fig.canvas.draw_idle()
            return

        try:
            self._load_frame(target)
            self._update_title()
            self._render_all()
        except Exception as e:
            if self.status_text:
                self.status_text.set_text(f"Jump to f{target} failed: {e}")
            if self.fig:
                self.fig.canvas.draw_idle()

    # ══════════════════════════════════════════════════════════════════════
    # 操作: 保存 / 跳过 / 退出
    # ══════════════════════════════════════════════════════════════════════

    def _save_and_exit(self):
        """保存并继续束搜索."""
        # 确保颜色已确认
        if self.modified_facelets and not self.colors_confirmed:
            self._confirm_colors()

        user_pkl = self.pkl_dir / f"f{self.current_frame_id}_data_user.pkl"
        if not user_pkl.exists() and (self.modified_facelets or self.keypoints_dirty):
            # 保存当前颜色
            self._confirm_colors()

        self.result = {
            "action": "save",
            "modified_frame_id": self.current_frame_id,
            "user_pkl_path": user_pkl if user_pkl.exists() else None,
        }

        if self.log:
            self.log.write(f"  [Review] User chose save & continue, modified frame f{self.current_frame_id}\n")

        plt.close(self.fig)

    def _skip(self):
        """跳过此帧."""
        self.result = {
            "action": "skip",
            "modified_frame_id": None,
            "user_pkl_path": None,
        }

        if self.log:
            self.log.write(f"  [Review] User chose to skip f{self.current_frame_id}\n")

        plt.close(self.fig)

    def _exit(self):
        """退出不保存."""
        self.result = {
            "action": "exit",
            "modified_frame_id": None,
            "user_pkl_path": None,
        }

        if self.log:
            self.log.write(f"  [Review] User exited f{self.current_frame_id} (without saving)\n")

        plt.close(self.fig)

    # ══════════════════════════════════════════════════════════════════════
    # 标题 / 状态栏
    # ══════════════════════════════════════════════════════════════════════

    def _update_title(self):
        """更新窗口标题."""
        if self.fig is None:
            return
        reason_text = TRIGGER_TITLES.get(self.reason, self.reason)
        gap = self.current_frame_id - self.last_successful
        self.fig.canvas.manager.set_window_title(
            f"Interactive Review — f{self.current_frame_id} — {reason_text} — gap={gap}"
        )

        if self.title_text:
            # 计算中心描述
            center_desc_parts = []
            for idx in CENTER_INDICES:
                if idx < len(self.colors_array) and self.colors_array[idx] != UNKNOWN:
                    face = CENTER_FACES.get(idx, "?")
                    cname = COLOR_NAMES.get(self.colors_array[idx], "?")
                    center_desc_parts.append(f"{face}={cname}")

            center_desc = ", ".join(center_desc_parts) if center_desc_parts else "No known centers"
            n_known_centers = len(center_desc_parts)

            self.title_text.set_text(
                f"Frame: f{self.current_frame_id}  |  "
                f"Reason: {reason_text}  |  "
                f"Centers: {center_desc} ({n_known_centers}/6)  |  "
                f"gap={gap}"
            )
            self.fig.canvas.draw_idle()

    def _update_status(self):
        """Update status bar."""
        if self.status_text is None:
            return

        n_centers = len(self.centers_2d)
        n_corners = len(self.corners_2d)
        n_known = sum(1 for c in self.colors_array if c != UNKNOWN)
        n_modified = len(self.modified_facelets)
        kp_tag = " *" if self.keypoints_dirty else ""

        mode_names = {"select": "SELECT", "add_center": "+CENTER", "add_corner": "+CORNER"}
        mode_str = mode_names.get(self.edit_mode, self.edit_mode)
        paint_str = COLOR_NAMES.get(self.paint_color, "?")
        color_tag = " [CONFIRMED]" if self.colors_confirmed else (" editing(%d)" % n_modified if n_modified else "")

        lines = [
            f"Mode: [{mode_str}]  |  Paint: {paint_str}  |  "
            f"KPs: {n_centers}c+{n_corners}v{kp_tag}  |  "
            f"Known: {n_known}/54  |  Color{color_tag}",
            f"Keys: [1]Select [2]+Center [3]+Corner — [Del]Delete [0-6]Color — "
            f"[P]ose [C]onfirm [S]ave [X]Skip [Q]uit",
        ]
        if self.current_theta1 is not None:
            lines.append(
                f"Pose: axis={self.current_axis}, "
                f"θ=({self.current_theta1:+.1f}°, {self.current_theta2:+.1f}°)"
            )
        self.status_text.set_text("\n".join(lines))
        if self.fig:
            self.fig.canvas.draw_idle()

    # ══════════════════════════════════════════════════════════════════════
    # 主入口
    # ══════════════════════════════════════════════════════════════════════

    def run(self) -> dict:
        """启动交互窗口并阻塞，返回结果 dict."""
        self._create_ui()
        plt.show(block=True)
        return self.result


# ---------------------------------------------------------------------------
# 顶层入口函数
# ---------------------------------------------------------------------------

def launch_interactive_review(
    frame_id: int,
    frames: List[int],
    pkl_dir: Path,
    cap: cv2.VideoCapture,
    detector: YOLODetector,
    segmenter: YOLOCubeSegmenter,
    synthesizer: BitboardSynthesizer,
    K: np.ndarray,
    mahal_params_path: str,
    reason: str,
    last_successful: int = 150,
    log=None,
) -> dict:
    """启动人工介入交互窗口 (阻塞调用).

    Args:
        frame_id: 触发时的当前帧号
        frames: 完整的帧列表
        pkl_dir: pkl 文件所在目录
        cap: 已打开的 cv2.VideoCapture
        detector: YOLO 关键点检测器
        segmenter: YOLO 分割器
        synthesizer: BitboardSynthesizer 实例
        K: 相机内参 (3,3)
        mahal_params_path: Mahalanobis 参数文件路径
        reason: 触发原因 ("center_missing" | "max_gap" | "no_table_hit")
        last_successful: 上一个成功帧号
        log: Logger 对象

    Returns:
        {"action": "save"|"skip"|"exit",
         "modified_frame_id": int|None,
         "user_pkl_path": Path|None}
    """
    reviewer = InteractiveReviewer(
        frame_id=frame_id,
        frames=frames,
        pkl_dir=pkl_dir,
        cap=cap,
        detector=detector,
        segmenter=segmenter,
        synthesizer=synthesizer,
        K=K,
        mahal_params_path=mahal_params_path,
        reason=reason,
        last_successful=last_successful,
        log=log,
    )
    return reviewer.run()
