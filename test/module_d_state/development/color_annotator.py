"""颜色标注采集工具.

在视频帧上用鼠标点击采集 6 色样本, 输出 JSON 供后续聚类/颜色分类器标定.

用法:
    conda activate cube_visualization
    python test/color_annotator.py /path/to/video.MOV
    python test/color_annotator.py /path/to/video.MOV -o orange_only.json --start-frame 353 --end-frame 371

交互:
    y/r/b/g/w/o  — 切换标注颜色模式 (Yellow/Red/Blue/Green/White/Orange)
    p / 空格     — 下一张
    z            — 撤销上一个标注 (全局)
    q / ESC      — 退出并保存
    ← / →        — 上一帧 / 下一帧
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# PyAV 视频读取器 (自动 HLG→SDR)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from core.shared.video_reader import VideoReader

# 确保能 import core.utils 中的 cv2 BGR→Lab 辅助
cv2_lab_helper_available = False
try:
    from core.module_d_state.bitboard_synthesizer import get_lab_image
    cv2_lab_helper_available = True
except Exception:
    pass


# ---------------------------------------------------------------------------
# 颜色常量 (与 BitboardSynthesizer 一致)
# ---------------------------------------------------------------------------
W, Y, G, B, R, O = 0, 1, 2, 3, 4, 5
COLOR_NAMES = {
    W: "White", Y: "Yellow", G: "Green",
    B: "Blue",  R: "Red",   O: "Orange",
}
COLOR_ABBR = {W: "W", Y: "Y", G: "G", B: "B", R: "R", O: "O"}
COLOR_ID_BY_KEY = {
    ord("w"): W, ord("W"): W,
    ord("y"): Y, ord("Y"): Y,
    ord("g"): G, ord("G"): G,
    ord("b"): B, ord("B"): B,
    ord("r"): R, ord("R"): R,
    ord("o"): O, ord("O"): O,
}
# 在图上绘制用的 BGR 颜色 (近似)
COLOR_BGR = {
    W: (255, 255, 255),
    Y: (50, 240, 240),
    G: (60, 200, 60),
    B: (200, 90, 60),
    R: (80, 80, 255),
    O: (50, 165, 240),
}

CIRCLE_RADIUS = 6
CIRCLE_THICKNESS = 2


class AnnotatorApp:
    def __init__(self, video_path: str, out_json: str = None, stride: int = 1,
                 start_frame: int = 0, end_frame: int = None) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(video_path)

        self.cap = VideoReader(str(self.video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.start_frame = start_frame
        self.end_frame = end_frame if end_frame is not None else self.total_frames - 1
        self.frame_idx = start_frame
        self.stride = stride
        self._read_frame()

        # 状态
        self.current_color_id = W
        self.annotations: list = []
        self._dragging = False
        self.mouse_x = 0
        self.mouse_y = 0

        # 局部放大参数
        self.zoom_src_size = 50      # 原图 patch 半宽 (实际取 2*size+1)
        self.zoom_scale = 4          # 放大倍数
        self.zoom_margin = 20        # 贴到主图时的边距

        # 输出路径
        if out_json is None:
            self.out_path = self.video_path.with_suffix(".color_annotations.json")
        else:
            self.out_path = Path(out_json)

        # OpenCV 窗口
        self.win_name = "Color Annotator (y/r/b/g/w/o=mode, p=next, z=undo, q=save&quit)"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win_name, self._on_mouse)

    # -----------------------------------------------------------------------
    # 帧读取
    # -----------------------------------------------------------------------
    def _read_frame(self) -> bool:
        ret, self.frame_bgr = self.cap.read(frame_position=self.frame_idx)
        if ret and self.frame_bgr is not None:
            # 预计算 Lab (用于后续保存 lab 值)
            self.frame_lab = cv2.cvtColor(self.frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        return ret

    # -----------------------------------------------------------------------
    # 鼠标回调
    # -----------------------------------------------------------------------
    def _on_mouse(self, event, x, y, flags, param) -> None:
        self.mouse_x = x
        self.mouse_y = y
        if event == cv2.EVENT_LBUTTONDOWN:
            self._add_annotation(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            # 右键也可快速删除最近的一个标注 (在当前帧附近)
            self._undo_near(x, y)

    def _add_annotation(self, x: int, y: int) -> None:
        h, w = self.frame_bgr.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        bgr = self.frame_bgr[y, x].tolist()
        lab = self.frame_lab[y, x].tolist()
        ann = {
            "frame": int(self.frame_idx),
            "color_id": int(self.current_color_id),
            "color_name": COLOR_NAMES[self.current_color_id],
            "x": int(x),
            "y": int(y),
            "bgr": bgr,
            "lab": lab,
        }
        self.annotations.append(ann)
        print(
            f"  + [{len(self.annotations):3d}] frame={self.frame_idx:4d} "
            f"{COLOR_ABBR[self.current_color_id]} ({x},{y}) "
            f"BGR=({bgr[0]},{bgr[1]},{bgr[2]})"
        )

    def _undo_near(self, x: int, y: int, radius: int = 20) -> None:
        """右键删除当前帧、点击位置附近的最近标注."""
        candidates = [
            (i, ann)
            for i, ann in enumerate(self.annotations)
            if ann["frame"] == self.frame_idx
        ]
        if not candidates:
            return
        best_i, best_d = None, float("inf")
        for i, ann in candidates:
            d = (ann["x"] - x) ** 2 + (ann["y"] - y) ** 2
            if d < best_d:
                best_d, best_i = d, i
        if best_i is not None and best_d <= radius ** 2:
            removed = self.annotations.pop(best_i)
            print(
                f"  - (right-click) removed frame={removed['frame']} "
                f"{removed['color_name']} ({removed['x']},{removed['y']})"
            )

    def _undo_last(self) -> None:
        """z 键删除全局最后一个标注."""
        if not self.annotations:
            print("  (nothing to undo)")
            return
        removed = self.annotations.pop()
        print(
            f"  - [undo] frame={removed['frame']} "
            f"{removed['color_name']} ({removed['x']},{removed['y']})"
        )

    # -----------------------------------------------------------------------
    # 局部放大
    # -----------------------------------------------------------------------
    def _draw_zoom(self, vis: np.ndarray) -> np.ndarray:
        """在右下角叠加鼠标位置的局部放大图, 中心高亮目标像素."""
        h, w = vis.shape[:2]
        mx, my = self.mouse_x, self.mouse_y
        half = self.zoom_src_size // 2

        # 提取 ROI (边界保护)
        y0 = max(0, my - half)
        y1 = min(h, my + half + 1)
        x0 = max(0, mx - half)
        x1 = min(w, mx + half + 1)
        roi = self.frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return vis

        # 放大
        zoom_h = roi.shape[0] * self.zoom_scale
        zoom_w = roi.shape[1] * self.zoom_scale
        zoom = cv2.resize(roi, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)

        # 在放大图中心画十字高亮
        cxz, cyz = zoom_w // 2, zoom_h // 2
        # 十字线
        cv2.line(zoom, (cxz, 0), (cxz, zoom_h), (0, 0, 0), 1)
        cv2.line(zoom, (0, cyz), (zoom_w, cyz), (0, 0, 0), 1)
        # 中心圆点 (用当前模式颜色, 加黑边)
        bgr = COLOR_BGR[self.current_color_id]
        cv2.circle(zoom, (cxz, cyz), 4, bgr, -1)
        cv2.circle(zoom, (cxz, cyz), 5, (0, 0, 0), 1)
        cv2.circle(zoom, (cxz, cyz), 7, (255, 255, 255), 1)

        # 边框 (当前模式颜色)
        cv2.rectangle(zoom, (0, 0), (zoom_w - 1, zoom_h - 1), bgr, 2)

        # 贴到主图右下角
        zh, zw = zoom.shape[:2]
        pad = self.zoom_margin
        y_start = h - zh - pad
        x_start = w - zw - pad
        if y_start >= 0 and x_start >= 0:
            # 半透明黑底背景 (让放大区在任何背景上都可见)
            overlay = vis.copy()
            cv2.rectangle(overlay, (x_start - 4, y_start - 24), (x_start + zw + 4, y_start + zh + 4), (0, 0, 0), -1)
            vis = cv2.addWeighted(overlay, 0.75, vis, 0.25, 0)

            # 标签
            label = f"ZOOM {self.zoom_scale}x"
            cv2.putText(vis, label, (x_start, y_start - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            # 粘贴放大图
            vis[y_start:y_start + zh, x_start:x_start + zw] = zoom
        return vis

    # -----------------------------------------------------------------------
    # 绘制
    # -----------------------------------------------------------------------
    def _render(self) -> np.ndarray:
        vis = self.frame_bgr.copy()
        h, w = vis.shape[:2]

        # 1. 画出本帧所有标注点
        for ann in self.annotations:
            if ann["frame"] != self.frame_idx:
                continue
            cx, cy = ann["x"], ann["y"]
            cid = ann["color_id"]
            bgr = COLOR_BGR[cid]
            cv2.circle(vis, (cx, cy), CIRCLE_RADIUS, bgr, -1)
            cv2.circle(vis, (cx, cy), CIRCLE_RADIUS + 2, (0, 0, 0), 1)

        # 2. 顶部信息栏 (半透明黑底)
        info_h = 60
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, info_h), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.6, vis, 0.4, 0)

        # 3. 当前模式 / 帧号 / 统计
        mode_text = f"MODE: {COLOR_NAMES[self.current_color_id]} ({COLOR_ABBR[self.current_color_id]})"
        cv2.putText(vis, mode_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_BGR[self.current_color_id], 2)
        range_text = f"[{self.start_frame}–{self.end_frame}]" if self.start_frame != 0 or self.end_frame != self.total_frames - 1 else ""
        frame_text = f"frame {self.frame_idx}/{self.total_frames}  {range_text}"
        cv2.putText(vis, frame_text, (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # 右侧统计
        stats = {cid: 0 for cid in COLOR_NAMES}
        for ann in self.annotations:
            stats[ann["color_id"]] += 1
        stat_text = "  ".join(f"{COLOR_ABBR[cid]}:{stats[cid]}" for cid in [W, Y, G, B, R, O])
        tw, _ = cv2.getTextSize(stat_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.putText(vis, stat_text, (w - tw - 15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        total_text = f"total: {len(self.annotations)}"
        tw2, _ = cv2.getTextSize(total_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.putText(vis, total_text, (w - tw2 - 15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # 4. 局部放大 (右下角)
        vis = self._draw_zoom(vis)

        # 5. 底部快捷键提示
        hint = f"keys: y/r/b/g/w/o=mode | p/space=+{self.stride} | ←=-{self.stride} | z=undo | q=save&quit | range={self.start_frame}–{self.end_frame}"
        th, _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        cv2.putText(vis, hint, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

        return vis

    # -----------------------------------------------------------------------
    # 主循环
    # -----------------------------------------------------------------------
    def run(self) -> None:
        print("=" * 60)
        print("Color Annotator")
        print(f"  video : {self.video_path}")
        print(f"  reader: {self.cap}")
        print(f"  output: {self.out_path}")
        print("=" * 60)
        print("")

        while True:
            vis = self._render()
            cv2.imshow(self.win_name, vis)
            key = cv2.waitKey(30) & 0xFF

            if key == ord("q") or key == 27:  # q / ESC
                break
            elif key in COLOR_ID_BY_KEY:
                self.current_color_id = COLOR_ID_BY_KEY[key]
            elif key == ord("p") or key == ord(" ") or key == 3:  # p / 空格 / →
                self._next_frame(self.stride)
            elif key == 2:  # ←
                self._prev_frame(self.stride)
            elif key == ord("z"):
                self._undo_last()

        self._save_and_exit()

    def _next_frame(self, step: int = 1) -> None:
        if self.frame_idx < self.end_frame:
            self.frame_idx = min(self.frame_idx + step, self.end_frame)
            self._read_frame()

    def _prev_frame(self, step: int = 1) -> None:
        if self.frame_idx > self.start_frame:
            self.frame_idx = max(self.frame_idx - step, self.start_frame)
            self._read_frame()

    # -----------------------------------------------------------------------
    # 保存
    # -----------------------------------------------------------------------
    def _save_and_exit(self) -> None:
        cv2.destroyAllWindows()
        self.cap.release()

        if not self.annotations:
            print("No annotations collected, nothing saved.")
            return

        # 计算每色的 Lab 统计
        per_color = {cid: [] for cid in COLOR_NAMES}
        for ann in self.annotations:
            per_color[ann["color_id"]].append(ann["lab"])

        color_stats = {}
        for cid, labs in per_color.items():
            if not labs:
                continue
            arr = np.array(labs, dtype=np.float32)
            color_stats[str(cid)] = {
                "color_name": COLOR_NAMES[cid],
                "count": int(len(arr)),
                "mean_lab": arr.mean(axis=0).tolist(),
                "std_lab": arr.std(axis=0).tolist(),
                "median_lab": np.median(arr, axis=0).tolist(),
            }

        payload = {
            "video_path": str(self.video_path.resolve()),
            "total_frames": self.total_frames,
            "annotation_count": len(self.annotations),
            "annotations": self.annotations,
            "color_stats": color_stats,
        }

        with open(self.out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        print("")
        print(f"Saved {len(self.annotations)} annotations to {self.out_path}")
        print("Color summary:")
        for cid_str, st in color_stats.items():
            cid = int(cid_str)
            L, a, b = st["median_lab"]
            print(
                f"  {COLOR_ABBR[cid]} {COLOR_NAMES[cid]:6s}: n={st['count']:3d}  "
                f"median Lab=({L:6.1f}, {a:6.1f}, {b:6.1f})"
            )


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Color annotation collector for Rubik's cube videos")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("-o", "--output", default=None, help="Output JSON path (default: <video>.color_annotations.json)")
    parser.add_argument("-s", "--stride", type=int, default=1, help="p/← 跳帧步长 (default: 1)")
    parser.add_argument("--start-frame", type=int, default=0, help="起始帧 (default: 0)")
    parser.add_argument("--end-frame", type=int, default=None, help="结束帧 (含, default: 最后一帧)")
    args = parser.parse_args()

    app = AnnotatorApp(args.video, out_json=args.output, stride=args.stride,
                       start_frame=args.start_frame, end_frame=args.end_frame)
    app.run()


if __name__ == "__main__":
    main()
