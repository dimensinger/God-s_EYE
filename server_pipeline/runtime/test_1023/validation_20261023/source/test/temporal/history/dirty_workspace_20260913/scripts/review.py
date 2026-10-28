"""OpenCV 交互审查窗口: 关键点编辑 + 颜色修正 + 姿态重解算。

从 solver.run_table_search 的回调中调用, 替换旧的 matplotlib 界面。

用法:
    from script.review import create_review_callback
    cb = create_review_callback(video_path, kp_model, seg_model, mahal_params, K)
    result = cb(frame_id, frame_list, pkl_dir, reason, context)
    # → {'action': 'save'|'skip'|'quit', 'modified_frame_id': int|None}
"""

from __future__ import annotations

import sys
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from core.types import FrameObservation
from core.utils import (
    model_edges_3d, FACE_NORMALS, FACELET_TO_FACE,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, visible_faces,
)
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.beam_core.beam_search import (
    align_observed_to_standard, swap_d_rows, UNKNOWN,
    GEO_FACE_OF_CENTER, FACE_START as GEO_FACE_START,
    VIRT_COLOR_TO_FACE,
)
from core.beam_core.visualizer import COLOR_BGR, FACE_NAMES, FACE_RANGES

# ── 常量 ────────────────────────────────────────────────────
CENTER_INDICES = [4, 13, 22, 31, 40, 49]
CENTER_FACES = {4: "U", 13: "R", 22: "F", 31: "D", 40: "L", 49: "B"}
COLOR_NAMES = {0: "W", 1: "Y", 2: "G", 3: "B", 4: "R", 5: "O", 7: "?"}

# 展开图布局
LAYOUT = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
CELL, GAP, LABEL_H = 40, 3, 22
LAYOUT_OFFSET_X, LAYOUT_OFFSET_Y = 15, 45

MAX_VIDEO_W = 700


# ── 展开图绘制 ──────────────────────────────────────────────

def _cell_rects() -> Dict[int, Tuple[int, int, int, int]]:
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


def draw_editable_net(
    colors: List[int],
    modified_facelets: set,
    selected_facelet: Optional[int],
    paint_color: int = 0,
) -> np.ndarray:
    n_cols, n_rows = 4, 3
    img_w = n_cols * 3 * CELL + (n_cols - 1) * GAP + 30
    img_h = n_rows * (LABEL_H + 3 * CELL) + (n_rows - 1) * GAP + 45 + 30
    img = np.full((img_h, img_w, 3), 50, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    paint_bgr = COLOR_BGR.get(paint_color, (100, 100, 100))

    for fi, fname in enumerate(FACE_NAMES):
        col, row = LAYOUT[fname]
        fx = LAYOUT_OFFSET_X + col * (3 * CELL + GAP)
        fy = LAYOUT_OFFSET_Y + row * (LABEL_H + 3 * CELL + GAP)

        (tw, th), _ = cv2.getTextSize(fname, font, 0.45, 2)
        cv2.putText(img, fname, (fx + (3 * CELL - tw) // 2, fy + 16),
                    font, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, fname, (fx + (3 * CELL - tw) // 2, fy + 16),
                    font, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        for local_i, global_i in enumerate(FACE_RANGES[fi]):
            r, c = local_i // 3, local_i % 3
            x, y, _, _ = _cell_rects()[global_i]
            bgr = COLOR_BGR.get(colors[global_i], (100, 100, 100))
            cv2.rectangle(img, (x + 1, y + 1), (x + CELL - 1, y + CELL - 1), bgr, -1)

            is_center = global_i in CENTER_INDICES
            is_selected = global_i == selected_facelet
            is_modified = global_i in modified_facelets

            if is_selected:
                border_color, border_thick = (0, 0, 255), 3
            elif is_center:
                border_color, border_thick = (0, 200, 200), 2
            else:
                border_color, border_thick = (60, 60, 60), 1

            cv2.rectangle(img, (x, y), (x + CELL, y + CELL), border_color, border_thick)

            if is_modified:
                cv2.circle(img, (x + CELL - 6, y + 6), 4, (80, 80, 255), -1)

            if is_selected:
                cv2.circle(img, (x + CELL - 7, y + 7), 5, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.circle(img, (x + CELL - 7, y + 7), 4, tuple(int(c) for c in paint_bgr), -1)

    return img


# ── 视频帧叠加绘制 ──────────────────────────────────────────

def draw_frame_overlay(
    img_bgr: np.ndarray,
    obs: FrameObservation,
    centers_2d: List[Tuple[float, float]],
    corners_2d: List[Tuple[float, float]],
    colors_array: List[int],
    selected_kp: Optional[Tuple[str, int]],
    K: np.ndarray,
) -> np.ndarray:
    ann = img_bgr.copy()
    H, W = ann.shape[:2]

    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(ann, (xb, yb), (xb + wb, yb + hb), (200, 200, 200), 2)

    scale = min(MAX_VIDEO_W / W, 1.0)
    if scale < 1.0:
        disp_W, disp_H = int(W * scale), int(H * scale)
        ann = cv2.resize(ann, (disp_W, disp_H))
    else:
        disp_W, disp_H = W, H

    def _s(x):
        return int(x * scale) if scale < 1.0 else int(x)

    # 线框
    rvec = getattr(obs, 'rvec', None)
    tvec = getattr(obs, 'tvec', None)
    axis = getattr(obs, 'axis', 'z')
    t1 = getattr(obs, 'theta1_deg', 0.0) or 0.0
    t2 = getattr(obs, 'theta2_deg', 0.0) or 0.0

    if rvec is not None and tvec is not None:
        try:
            edges_3d, normals_3d = model_edges_3d(axis, t1, t2)
            R_mat, _ = cv2.Rodrigues(rvec)
            n_cam = normals_3d @ R_mat.T
            vis_idx = np.where(n_cam[:, 2] < -1e-3)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
                for (p1p, p2p) in pts_2d.reshape(-1, 2, 2).astype(int):
                    cv2.line(ann, (_s(p1p[0]), _s(p1p[1])),
                             (_s(p2p[0]), _s(p2p[1])), (0, 0, 0), 2, cv2.LINE_AA)
        except Exception:
            pass

    # 关键点
    for i, (cx, cy) in enumerate(centers_2d):
        is_sel = selected_kp == ("center", i)
        color = (0, 0, 255) if is_sel else (0, 255, 0)
        cv2.circle(ann, (_s(cx), _s(cy)), 8 if is_sel else 6, color, -1 if is_sel else 2)

    for i, (cx, cy) in enumerate(corners_2d):
        is_sel = selected_kp == ("corner", i)
        color = (0, 100, 255) if is_sel else (0, 200, 255)
        cv2.circle(ann, (_s(cx), _s(cy)), 8 if is_sel else 6, color, -1 if is_sel else 2)

    return ann, scale


# ── OpenCV 交互窗口 ─────────────────────────────────────────

class OpenCVReviewer:
    def __init__(
        self,
        frame_id: int,
        frame_list: List[int],
        pkl_dir: Path,
        cap: cv2.VideoCapture,
        detector: YOLODetector,
        segmenter: YOLOCubeSegmenter,
        synthesizer: BitboardSynthesizer,
        K: np.ndarray,
        mahal_params_path: str,
        reason: str,
        context: dict,
    ):
        self.trigger_frame_id = frame_id
        self.frame_list = frame_list
        self.pkl_dir = pkl_dir
        self.cap = cap
        self.detector = detector
        self.segmenter = segmenter
        self.synthesizer = synthesizer
        self.K = K
        self.mahal_params_path = mahal_params_path
        self.reason = reason
        self.ctx = context
        self.last_successful = context.get('last_successful', frame_id)

        # 状态
        self.current_frame_id = frame_id
        self.image_bgr: Optional[np.ndarray] = None
        self.obs: Optional[FrameObservation] = None
        self.centers_2d: List[Tuple[float, float]] = []
        self.corners_2d: List[Tuple[float, float]] = []
        self.orig_centers: List[Tuple[float, float]] = []
        self.orig_corners: List[Tuple[float, float]] = []
        self.colors_array: List[int] = [7] * 54
        self.original_colors: List[int] = [7] * 54
        self.modified_facelets: set = set()
        self.colors_confirmed = False
        self.rvec: Optional[np.ndarray] = None
        self.tvec: Optional[np.ndarray] = None
        self.theta1 = 0.0
        self.theta2 = 0.0
        self.axis = "z"

        self.selected_kp: Optional[Tuple[str, int]] = None
        self.selected_facelet: Optional[int] = None
        self.dragging = False
        self.keypoints_dirty = False
        self.edit_mode = "select"
        self.paint_color = 0
        self.result = {"action": "quit", "modified_frame_id": None}

        self.win_name = "Cube Review"
        self.cell_rects = _cell_rects()
        self.scale = 1.0

        self._load_frame(frame_id)

    # ── 帧加载 ───────────────────────────────────────────────

    def _find_pkl(self, fid: int) -> Tuple[Optional[Path], bool]:
        user_pkl = self.pkl_dir / f"f{fid}_data_user.pkl"
        if user_pkl.exists():
            return user_pkl, True
        normal = self.pkl_dir / f"f{fid}_data.pkl"
        if normal.exists():
            return normal, False
        return None, False

    def _load_frame(self, fid: int):
        self.current_frame_id = fid
        self._reset_edits()

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, img_bgr = self.cap.read()
        if not ret:
            raise RuntimeError(f"Cannot read frame f{fid}")

        self.image_bgr = img_bgr
        obs = FrameObservation(
            frame_id=fid,
            image_bgr=img_bgr,
            image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
        )

        pkl_path, is_user = self._find_pkl(fid)
        if pkl_path is not None:
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
            self.colors_array = list(data.get("colors_array", [7] * 54))
            if not is_user:
                # 原始 PKL 存的是 body-frame, 对齐到 WCA 标准布局
                self.colors_array = swap_d_rows(
                    align_observed_to_standard(self.colors_array))
            self.original_colors = list(self.colors_array)
            saved_rvec = data.get("rvec")
            if saved_rvec is not None:
                saved_rvec = saved_rvec.copy()

            self._run_ab(obs)
            self._run_pose(obs, rvec0=saved_rvec)
            if self.colors_array and len(self.colors_array) == 54 and all(
                c != 7 for c in self.colors_array[:6]
            ):
                obs.colors_array = self.colors_array
        else:
            self._run_ab(obs)
            ok = self._run_pose(obs, rvec0=None)
            if ok:
                self._run_color(obs)
                if obs.colors_array is not None:
                    self.colors_array = swap_d_rows(
                        align_observed_to_standard(list(obs.colors_array)))
                    self.original_colors = list(self.colors_array)
                    self._save_pkl(fid)
            else:
                self.colors_array = [7] * 54
                self.original_colors = [7] * 54

        self.obs = obs
        if obs.centers_2d is not None:
            self.centers_2d = [(float(p[0]), float(p[1])) for p in obs.centers_2d]
        if obs.corners_2d is not None:
            self.corners_2d = [(float(p[0]), float(p[1])) for p in obs.corners_2d]
        self.orig_centers = list(self.centers_2d)
        self.orig_corners = list(self.corners_2d)
        if obs.rvec is not None:
            self.rvec = obs.rvec
        if hasattr(obs, 'tvec') and obs.tvec is not None:
            self.tvec = obs.tvec
        if hasattr(obs, 'theta1_deg'):
            self.theta1 = obs.theta1_deg or 0.0
        if hasattr(obs, 'theta2_deg'):
            self.theta2 = obs.theta2_deg or 0.0
        if hasattr(obs, 'axis'):
            self.axis = obs.axis or "z"

    def _reset_edits(self):
        self.selected_kp = None
        self.selected_facelet = None
        self.dragging = False
        self.keypoints_dirty = False
        self.colors_confirmed = False

    # ── 管线 ─────────────────────────────────────────────────

    def _run_ab(self, obs: FrameObservation):
        self.detector.process(obs)
        self.segmenter.process(obs)
        if obs.cube_mask is None and obs.cube_bbox is not None:
            H, W = obs.image_bgr.shape[:2]
            xb, yb, wb, hb = obs.cube_bbox
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[yb:yb + hb, xb:xb + wb] = 255
            obs.cube_mask = mask

    def _run_pose(self, obs: FrameObservation, rvec0=None) -> bool:
        H, W = obs.image_bgr.shape[:2]
        gray = cv2.cvtColor(obs.image_bgr, cv2.COLOR_BGR2GRAY)
        masked_gray = np.where(
            obs.cube_mask is not None and obs.cube_mask > 0, gray, 0
        ).astype(np.uint8)
        edges = cv2.Canny(masked_gray, 40, 140)
        if obs.cube_mask is not None:
            inner = cv2.erode(obs.cube_mask,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            edges[inner == 0] = 0

        if obs.cube_bbox is not None:
            xb, yb, wb, hb = obs.cube_bbox
            min_len = max(20, int(min(wb, hb) * 1.0 / 8))
        else:
            min_len = 20

        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                                minLineLength=min_len, maxLineGap=12)
        hsegs = lines.reshape(-1, 4).astype(np.float64) if lines is not None else np.empty((0, 4))
        hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs],
                         dtype=np.int32) if len(hsegs) > 0 else np.array([], dtype=np.int32)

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
            self.rvec = obs.rvec
            self.tvec = obs.tvec
            self.theta1 = obs.theta1_deg or 0.0
            self.theta2 = obs.theta2_deg or 0.0
            self.axis = obs.axis or "z"
            return True
        else:
            if rvec0 is not None:
                obs.rvec = rvec0
            return False

    def _run_color(self, obs: FrameObservation):
        self.synthesizer.process(obs)

    def _rerun_full(self):
        if self.obs is None:
            return
        if self.centers_2d:
            self.obs.centers_2d = np.array(self.centers_2d, dtype=np.float64)
        if self.corners_2d:
            self.obs.corners_2d = np.array(self.corners_2d, dtype=np.float64)
        ok = self._run_pose(self.obs, rvec0=self.rvec)
        if ok:
            self._run_color(self.obs)
            if self.obs.colors_array is not None:
                self.colors_array = swap_d_rows(
                    align_observed_to_standard(list(self.obs.colors_array)))
                self.original_colors = list(self.colors_array)
            self.modified_facelets.clear()
            self.colors_confirmed = False
            self.keypoints_dirty = False

    # ── 颜色确认 + 保存 ──────────────────────────────────────

    def _confirm_colors(self):
        if not self.colors_array or len(self.colors_array) != 54:
            return
        data = {
            "colors_array": list(self.colors_array),
            "rvec": self.rvec.copy() if self.rvec is not None else np.zeros((3, 1)),
            "user_modified": True,
            "original_colors": list(self.original_colors),
            "modified_facelets": sorted(self.modified_facelets),
        }
        path = self.pkl_dir / f"f{self.current_frame_id}_data_user.pkl"
        with open(path, "wb") as f:
            pickle.dump(data, f)
        self.colors_confirmed = True
        self.modified_facelets.clear()

    def _save_pkl(self, fid: int):
        data = {
            "colors_array": list(self.colors_array),
            "rvec": self.rvec.copy() if self.rvec is not None else np.zeros((3, 1)),
            "tvec": self.tvec.copy() if self.tvec is not None else np.zeros((3, 1)),
            "axis": self.axis,
            "theta1_deg": self.theta1,
            "theta2_deg": self.theta2,
        }
        path = self.pkl_dir / f"f{fid}_data.pkl"
        with open(path, "wb") as f:
            pickle.dump(data, f)

    # ── 操作 ─────────────────────────────────────────────────

    def _restore_keypoints(self):
        self.centers_2d = list(self.orig_centers)
        self.corners_2d = list(self.orig_corners)
        self.selected_kp = None
        self.keypoints_dirty = False

    def _restore_colors(self):
        if self.original_colors and len(self.original_colors) == 54:
            self.colors_array = list(self.original_colors)
        self.modified_facelets.clear()
        self.colors_confirmed = False
        self.selected_facelet = None

    def _delete_selected(self):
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

    def _navigate(self, delta: int):
        try:
            pos = self.frame_list.index(self.current_frame_id)
        except ValueError:
            pos = 0
        new_pos = pos + delta
        if new_pos < 0 or new_pos >= len(self.frame_list):
            return
        new_fid = self.frame_list[new_pos]
        max_allowed = self.last_successful + 50
        if new_fid > max_allowed or new_fid < self.last_successful:
            return
        try:
            self._load_frame(new_fid)
        except Exception:
            pass

    def _save_and_exit(self):
        if self.modified_facelets and not self.colors_confirmed:
            self._confirm_colors()
        elif self.keypoints_dirty:
            self._rerun_full()
            self._confirm_colors()
        self.result = {"action": "save", "modified_frame_id": self.current_frame_id}

    def _skip(self):
        self.result = {"action": "skip", "modified_frame_id": None}

    def _quit(self):
        self.result = {"action": "quit", "modified_frame_id": None}

    # ── 渲染 ─────────────────────────────────────────────────

    def _render(self) -> np.ndarray:
        if self.image_bgr is None:
            return np.zeros((600, 900, 3), dtype=np.uint8)

        left, self.scale = draw_frame_overlay(
            self.image_bgr, self.obs, self.centers_2d, self.corners_2d,
            self.colors_array, self.selected_kp, self.K,
        )

        known_centers = sum(
            1 for i in CENTER_INDICES
            if i < len(self.colors_array) and self.colors_array[i] != 7
        )
        n_known = sum(1 for c in self.colors_array if c != 7)
        title = (f"Frame f{self.current_frame_id}  "
                 f"centers={known_centers}/6  known={n_known}/54"
                 f"{' [CONFIRMED]' if self.colors_confirmed else ''}")

        right = draw_editable_net(
            self.colors_array, self.modified_facelets,
            self.selected_facelet, self.paint_color,
        )

        # 统一高度
        lh, lw = left.shape[:2]
        rh, rw = right.shape[:2]
        h = max(lh, rh)
        if lh < h:
            pad = np.zeros((h - lh, lw, 3), dtype=np.uint8)
            left = np.vstack([left, pad])
        if rh < h:
            pad = np.zeros((h - rh, rw, 3), dtype=np.uint8)
            right = np.vstack([right, pad])

        # 状态栏
        bar_h = 60
        bar = np.full((bar_h, lw + rw, 3), 30, dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX

        mode_names = {"select": "SELECT", "add_center": "+CENTER", "add_corner": "+CORNER"}
        mode_str = mode_names.get(self.edit_mode, self.edit_mode)
        paint_str = COLOR_NAMES.get(self.paint_color, "?")
        kp_tag = " *" if self.keypoints_dirty else ""
        n_centers = len(self.centers_2d)
        n_corners = len(self.corners_2d)
        color_tag = " [CONFIRMED]" if self.colors_confirmed else (
            f" editing({len(self.modified_facelets)})" if self.modified_facelets else "")

        lines = [
            f"Mode: [{mode_str}]  Paint: {paint_str}  "
            f"KPs: {n_centers}c+{n_corners}v{kp_tag}  "
            f"Known: {n_known}/54  Color{color_tag}",
            f"Keys: [1]Select [2]+Center [3]+Corner  [0-6]Color  "
            f"[P]ose [C]onfirm  [S]ave [X]Skip [Q]uit  [Del]Del  [R]eset  [←→]Nav",
        ]
        if self.theta1 is not None:
            lines.append(f"Pose: axis={self.axis}  "
                         f"theta=({self.theta1:+.1f}, {self.theta2:+.1f})")

        for j, line in enumerate(lines):
            cv2.putText(bar, line, (8, 18 + j * 16), font, 0.38, (200, 200, 200), 1,
                        cv2.LINE_AA)

        # 组装
        top = np.hstack([left, right])
        canvas = np.vstack([top, bar])
        # 贴标题
        header = np.full((24, canvas.shape[1], 3), 25, dtype=np.uint8)
        cv2.putText(header, title, (8, 18), font, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        return np.vstack([header, canvas])

    # ── 鼠标回调 ─────────────────────────────────────────────

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._handle_click(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self._handle_drag(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False

    def _handle_click(self, x, y):
        if self.image_bgr is None:
            return
        H, W = self.image_bgr.shape[:2]
        scale = min(MAX_VIDEO_W / W, 1.0)

        # 减去标题行
        y -= 24

        left_w = int(W * scale) if scale < 1.0 else W
        lh = int(H * scale) if scale < 1.0 else H

        if 0 <= x < left_w and 0 <= y < lh:
            self._on_left_click(x, y, scale)
        elif x >= left_w and y < lh:
            self._on_right_click(x - left_w, y)

    def _on_left_click(self, dx, dy, scale):
        H, W = self.image_bgr.shape[:2]
        ox, oy = dx / scale, dy / scale
        thresh = 14.0

        for i, (cx, cy) in enumerate(self.centers_2d):
            if np.hypot(dx - cx * scale, dy - cy * scale) < thresh:
                if self.edit_mode == "select":
                    self.selected_kp = ("center", i)
                    self.dragging = True
                return

        for i, (cx, cy) in enumerate(self.corners_2d):
            if np.hypot(dx - cx * scale, dy - cy * scale) < thresh:
                if self.edit_mode == "select":
                    self.selected_kp = ("corner", i)
                    self.dragging = True
                return

        if self.edit_mode == "add_center":
            self.centers_2d.append((ox, oy))
            self.keypoints_dirty = True
            self.edit_mode = "select"
        elif self.edit_mode == "add_corner":
            self.corners_2d.append((ox, oy))
            self.keypoints_dirty = True
            self.edit_mode = "select"

    def _handle_drag(self, mx, my):
        if self.selected_kp is None or self.image_bgr is None:
            return
        H, W = self.image_bgr.shape[:2]
        scale = min(MAX_VIDEO_W / W, 1.0)
        ox = (mx if mx >= 0 else 0) / scale
        oy = (my - 24) / scale

        kp_type, idx = self.selected_kp
        if kp_type == "center" and idx < len(self.centers_2d):
            self.centers_2d[idx] = (ox, oy)
            self.keypoints_dirty = True
        elif kp_type == "corner" and idx < len(self.corners_2d):
            self.corners_2d[idx] = (ox, oy)
            self.keypoints_dirty = True

    def _on_right_click(self, rx, ry):
        if self.colors_confirmed:
            return
        for fi, (cx, cy, cw, ch) in self.cell_rects.items():
            if cx <= rx <= cx + cw and cy <= ry <= cy + ch:
                self.selected_facelet = fi
                old = self.colors_array[fi]
                if old != self.paint_color:
                    self.colors_array[fi] = self.paint_color
                    self.modified_facelets.add(fi)
                    self.colors_confirmed = False
                return

    # ── 键盘 ─────────────────────────────────────────────────

    def _on_key(self, key: int) -> bool:
        """返回 False 表示退出循环."""
        if key == 27 or key == ord('q'):  # ESC / Q
            self._quit()
            return False
        elif key == ord('1'):
            self.edit_mode = "select"
        elif key == ord('2'):
            self.edit_mode = "add_center"
        elif key == ord('3'):
            self.edit_mode = "add_corner"
        elif key == ord('p'):
            self._rerun_full()
        elif key == ord('c'):
            self._confirm_colors()
        elif key == ord('s'):
            self._save_and_exit()
            return False
        elif key == ord('x'):
            self._skip()
            return False
        elif key == ord('r'):
            self._restore_keypoints()
        elif key == ord('v'):
            self._restore_colors()
        elif key == 8 or key == 127:  # Delete / Backspace
            self._delete_selected()
        elif key == 81:  # Left arrow (macOS)
            self._navigate(-1)
        elif key == 83:  # Right arrow (macOS)
            self._navigate(1)
        elif key == 2:  # Left arrow (non-macOS)
            self._navigate(-1)
        elif key == 3:  # Right arrow (non-macOS)
            self._navigate(1)
        elif ord('0') <= key <= ord('6'):
            cid = key - ord('0')
            self.paint_color = cid if cid <= 5 else 7
        return True

    # ── 主循环 ───────────────────────────────────────────────

    def run(self) -> dict:
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win_name, self._on_mouse)

        while True:
            canvas = self._render()
            cv2.imshow(self.win_name, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            if not self._on_key(key):
                break

        cv2.destroyWindow(self.win_name)
        return self.result


# ── 回调工厂 ─────────────────────────────────────────────────

def create_review_callback(
    video_path: str,
    kp_model_path: str,
    seg_model_path: str,
    mahal_params_path: str,
    K: np.ndarray,
    device: str = "mps",
) -> Callable:
    """创建 solver.run_table_search 可用的 review_callback。

    Usage:
        cb = create_review_callback(video_path, kp_model, seg_model, mahal_params, K)
        results = run_table_search(..., review_callback=cb)
    """
    cap = cv2.VideoCapture(video_path)
    detector = YOLODetector(kp_model_path, conf_threshold=0.25, device=device)
    segmenter = YOLOCubeSegmenter(seg_model_path, conf_threshold=0.1, device=device)
    synthesizer = BitboardSynthesizer(K)

    def callback(frame_id, frame_list, pkl_dir, reason, context):
        reviewer = OpenCVReviewer(
            frame_id=frame_id,
            frame_list=frame_list,
            pkl_dir=pkl_dir,
            cap=cap,
            detector=detector,
            segmenter=segmenter,
            synthesizer=synthesizer,
            K=K,
            mahal_params_path=mahal_params_path,
            reason=reason,
            context=context,
        )
        return reviewer.run()

    return callback
