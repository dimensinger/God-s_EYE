"""颜色标注采集工具 (多视频版).

从目录下所有视频中随机抽帧, 扩大样本多样性.

用法:
    conda activate cube_visualization
    python test/color_annotator_multivideo.py [video_dir]

    默认目录: Rubiks_RealDatalabel_Pipeline/01_raw_data/Film

交互:
    y/r/b/g/w/o  — 切换标注颜色模式 (Yellow/Red/Blue/Green/White/Orange)
    f            — 反光模式: 标记当前像素为强反光/不可靠 (按颜色键退出)
    p / 空格     — 随机视频 + 随机帧
    z            — 撤销上一个标注 (全局)
    q / ESC      — 退出并保存
    ←            — 回到上一个抽取的帧
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

# 确保能 import core.shared 中的 cv2 BGR→Lab 辅助
cv2_lab_helper_available = False
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from core.module_d_state.bitboard_synthesizer import get_lab_image
    cv2_lab_helper_available = True
except Exception:
    pass


# ---------------------------------------------------------------------------
# 颜色常量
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
COLOR_BGR = {
    W: (255, 255, 255),
    Y: (50, 240, 240),
    G: (60, 200, 60),
    B: (200, 90, 60),
    R: (80, 80, 255),
    O: (50, 165, 240),
}

CIRCLE_RADIUS = 6
VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".m4v", ".MOV", ".MP4", ".AVI"}

DEFAULT_VIDEO_DIR = "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/01_raw_data/Film"


class MultiVideoAnnotator:
    def __init__(self, video_dir: str, out_json: str = None) -> None:
        self.video_dir = Path(video_dir)
        if not self.video_dir.is_dir():
            raise NotADirectoryError(video_dir)

        # 扫描视频文件
        self.video_paths = sorted(
            p for p in self.video_dir.iterdir()
            if p.suffix in VIDEO_EXTENSIONS
        )
        if not self.video_paths:
            raise FileNotFoundError(f"No video files found in {video_dir}")

        print(f"Found {len(self.video_paths)} videos:")
        for vp in self.video_paths:
            print(f"  - {vp.name}")

        self.cap = None
        self.current_video_path: Path = None
        self.current_video_name: str = ""
        self.total_frames_current: int = 0
        self.frame_idx: int = 0
        self.frame_bgr: np.ndarray = None
        self.frame_lab: np.ndarray = None

        # 历史栈 (← 回退)
        self.history: list[tuple[Path, int]] = []

        # 首次抽帧
        self._random_jump()

        # 状态
        self.current_color_id = W
        self.glare_mode = False  # f 键切换
        self.annotations: list = []
        self.mouse_x = 0
        self.mouse_y = 0

        # 局部放大参数
        self.zoom_size = 50
        self.zoom_scale = 4
        self.zoom_margin = 20

        # 输出路径
        if out_json is None:
            self.out_path = self.video_dir / "color_annotations.json"
        else:
            self.out_path = Path(out_json)

        # OpenCV 窗口
        self.win_name = "MultiVideo Annotator"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win_name, self._on_mouse)

    # -----------------------------------------------------------------------
    # 视频池随机抽帧
    # -----------------------------------------------------------------------
    def _open_video(self, video_path: Path) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        return cap

    def _random_jump(self) -> None:
        for _ in range(50):
            vp = random.choice(self.video_paths)
            cap = self._open_video(vp)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total < 2:
                cap.release()
                continue
            fidx = random.randint(0, total - 1)

            if vp == self.current_video_path and fidx == self.frame_idx:
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                continue

            if self.current_video_path is not None:
                self.history.append((self.current_video_path, self.frame_idx))

            self.current_video_path = vp
            self.current_video_name = vp.name
            self.total_frames_current = total
            self.frame_idx = fidx
            self.frame_bgr = frame
            self.frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            return

        raise RuntimeError("Failed to find a readable frame after 50 retries")

    def _jump_to_history(self) -> None:
        if not self.history:
            print("  (no history to go back)")
            return
        prev_vp, prev_fidx = self.history.pop()

        cap = self._open_video(prev_vp)
        cap.set(cv2.CAP_PROP_POS_FRAMES, prev_fidx)
        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            print("  (failed to read back frame, skipping)")
            return

        self.current_video_path = prev_vp
        self.current_video_name = prev_vp.name
        self.frame_idx = prev_fidx
        self.frame_bgr = frame
        self.frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)

    # -----------------------------------------------------------------------
    # 鼠标回调
    # -----------------------------------------------------------------------
    def _on_mouse(self, event, x, y, flags, param) -> None:
        self.mouse_x = x
        self.mouse_y = y
        if event == cv2.EVENT_LBUTTONDOWN:
            self._add_annotation(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._undo_near(x, y)

    def _add_annotation(self, x: int, y: int) -> None:
        h, w = self.frame_bgr.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        bgr = self.frame_bgr[y, x].tolist()
        lab = self.frame_lab[y, x].tolist()

        if self.glare_mode:
            ann = {
                "video": self.current_video_name,
                "frame": int(self.frame_idx),
                "color_id": -1,
                "color_name": "GLARE",
                "glare": True,
                "x": int(x),
                "y": int(y),
                "bgr": bgr,
                "lab": lab,
            }
            tag = "GLARE"
        else:
            ann = {
                "video": self.current_video_name,
                "frame": int(self.frame_idx),
                "color_id": int(self.current_color_id),
                "color_name": COLOR_NAMES[self.current_color_id],
                "x": int(x),
                "y": int(y),
                "bgr": bgr,
                "lab": lab,
            }
            tag = COLOR_ABBR[self.current_color_id]

        self.annotations.append(ann)
        print(
            f"  + [{len(self.annotations):3d}] {self.current_video_name} "
            f"f={self.frame_idx:4d} {tag} "
            f"({x},{y}) BGR=({bgr[0]},{bgr[1]},{bgr[2]})"
        )

        # 每 10 条自动存盘防丢
        if len(self.annotations) % 10 == 0:
            self._autosave()

    def _undo_near(self, x: int, y: int, radius: int = 20) -> None:
        candidates = [
            (i, ann) for i, ann in enumerate(self.annotations)
            if ann["video"] == self.current_video_name
            and ann["frame"] == self.frame_idx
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
                f"  - (right-click) removed {removed['video']} "
                f"f={removed['frame']} {removed['color_name']}"
            )

    def _undo_last(self) -> None:
        if not self.annotations:
            print("  (nothing to undo)")
            return
        removed = self.annotations.pop()
        print(
            f"  - [undo] {removed['video']} f={removed['frame']} "
            f"{removed['color_name']} ({removed['x']},{removed['y']})"
        )

    # -----------------------------------------------------------------------
    # 局部放大
    # -----------------------------------------------------------------------
    def _draw_zoom(self, vis: np.ndarray) -> np.ndarray:
        h, w = vis.shape[:2]
        mx, my = self.mouse_x, self.mouse_y
        half = self.zoom_size // 2

        y0 = max(0, my - half)
        y1 = min(h, my + half + 1)
        x0 = max(0, mx - half)
        x1 = min(w, mx + half + 1)
        roi = self.frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return vis

        zoom_h = roi.shape[0] * self.zoom_scale
        zoom_w = roi.shape[1] * self.zoom_scale
        zoom = cv2.resize(roi, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)

        cxz, cyz = zoom_w // 2, zoom_h // 2
        cv2.line(zoom, (cxz, 0), (cxz, zoom_h), (0, 0, 0), 1)
        cv2.line(zoom, (0, cyz), (zoom_w, cyz), (0, 0, 0), 1)
        bgr_c = COLOR_BGR[self.current_color_id]
        cv2.circle(zoom, (cxz, cyz), 4, bgr_c, -1)
        cv2.circle(zoom, (cxz, cyz), 5, (0, 0, 0), 1)
        cv2.circle(zoom, (cxz, cyz), 7, (255, 255, 255), 1)
        cv2.rectangle(zoom, (0, 0), (zoom_w - 1, zoom_h - 1), bgr_c, 2)

        zh, zw = zoom.shape[:2]
        pad = self.zoom_margin
        y_start = h - zh - pad
        x_start = w - zw - pad
        if y_start >= 0 and x_start >= 0:
            overlay = vis.copy()
            cv2.rectangle(overlay,
                          (x_start - 4, y_start - 24),
                          (x_start + zw + 4, y_start + zh + 4),
                          (0, 0, 0), -1)
            vis = cv2.addWeighted(overlay, 0.75, vis, 0.25, 0)
            label = f"ZOOM {self.zoom_scale}x"
            cv2.putText(vis, label, (x_start, y_start - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            vis[y_start:y_start + zh, x_start:x_start + zw] = zoom
        return vis

    # -----------------------------------------------------------------------
    # 绘制
    # -----------------------------------------------------------------------
    def _render(self) -> np.ndarray:
        vis = self.frame_bgr.copy()
        h, w = vis.shape[:2]

        # 本帧标注点
        for ann in self.annotations:
            if ann["video"] != self.current_video_name:
                continue
            if ann["frame"] != self.frame_idx:
                continue
            cx, cy = ann["x"], ann["y"]
            if ann.get("glare"):
                # 反光点: 黄色叉号
                cv2.drawMarker(vis, (cx, cy), (0, 255, 255),
                               cv2.MARKER_TILTED_CROSS, 10, 2)
            else:
                bgr_c = COLOR_BGR[ann["color_id"]]
                cv2.circle(vis, (cx, cy), CIRCLE_RADIUS, bgr_c, -1)
                cv2.circle(vis, (cx, cy), CIRCLE_RADIUS + 2, (0, 0, 0), 1)

        # 顶部信息栏
        info_h = 60
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, info_h), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.6, vis, 0.4, 0)

        if self.glare_mode:
            mode_text = "MODE: GLARE (press f to exit)"
            cv2.putText(vis, mode_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)  # 黄色警告
        else:
            mode_text = f"MODE: {COLOR_NAMES[self.current_color_id]} ({COLOR_ABBR[self.current_color_id]})"
            cv2.putText(vis, mode_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, COLOR_BGR[self.current_color_id], 2)

        vid_text = f"video: {self.current_video_name}  f{self.frame_idx}/{self.total_frames_current}"
        cv2.putText(vis, vid_text, (15, 52), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1)

        # 右侧统计
        stats = {cid: 0 for cid in COLOR_NAMES}
        glare_n = 0
        for ann in self.annotations:
            if ann.get("glare"):
                glare_n += 1
            else:
                stats[ann["color_id"]] += 1
        stat_text = "  ".join(
            f"{COLOR_ABBR[cid]}:{stats[cid]}" for cid in [W, Y, G, B, R, O]
        )
        tw, _ = cv2.getTextSize(stat_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.putText(vis, stat_text, (w - tw - 15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        total_text = f"total: {len(self.annotations)}  glare: {glare_n}"
        tw2, _ = cv2.getTextSize(total_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.putText(vis, total_text, (w - tw2 - 15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        vis = self._draw_zoom(vis)

        hint = "y/r/b/g/w/o=mode | space=random | left=back | z=undo | q=quit"
        cv2.putText(vis, hint, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (150, 150, 150), 1)

        return vis

    # -----------------------------------------------------------------------
    # 主循环
    # -----------------------------------------------------------------------
    def run(self) -> None:
        print("=" * 60)
        print("Color Annotator (Multi-Video)")
        print(f"  pool : {len(self.video_paths)} videos")
        print(f"  output: {self.out_path}")
        print("=" * 60)
        print("")

        while True:
            vis = self._render()
            cv2.imshow(self.win_name, vis)
            key = cv2.waitKey(30) & 0xFF

            if key == ord("q") or key == 27:
                break
            elif key == ord("f") or key == ord("F"):
                self.glare_mode = not self.glare_mode
            elif key in COLOR_ID_BY_KEY:
                self.current_color_id = COLOR_ID_BY_KEY[key]
                self.glare_mode = False  # 按颜色键退出反光模式
            elif key == ord("p") or key == ord(" ") or key == 3:
                self._random_jump()
            elif key == 2:
                self._jump_to_history()
            elif key == ord("z"):
                self._undo_last()

        self._save_and_exit()

    # -----------------------------------------------------------------------
    # 保存
    # -----------------------------------------------------------------------
    def _autosave(self) -> None:
        """静默自动存盘，不打印统计."""
        payload = {
            "video_dir": str(self.video_dir.resolve()),
            "video_pool": [str(vp.resolve()) for vp in self.video_paths],
            "annotation_count": len(self.annotations),
            "annotations": self.annotations,
        }
        tmp = self.out_path.with_suffix(".autosave.json")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _save_and_exit(self) -> None:
        cv2.destroyAllWindows()

        if not self.annotations:
            print("No annotations collected, nothing saved.")
            return

        per_color = {cid: [] for cid in COLOR_NAMES}
        for ann in self.annotations:
            if ann.get("glare"):
                continue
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
            "video_dir": str(self.video_dir.resolve()),
            "video_pool": [str(vp.resolve()) for vp in self.video_paths],
            "annotation_count": len(self.annotations),
            "annotations": self.annotations,
            "color_stats": color_stats,
        }

        with open(self.out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        n_glare = sum(1 for a in self.annotations if a.get("glare"))
        n_color = len(self.annotations) - n_glare
        print("")
        print(f"Saved {len(self.annotations)} annotations ({n_color} color + {n_glare} glare) to {self.out_path}")
        print("Color summary:")
        for cid_str, st in color_stats.items():
            cid = int(cid_str)
            L, a, b = st["median_lab"]
            print(
                f"  {COLOR_ABBR[cid]} {COLOR_NAMES[cid]:6s}: "
                f"n={st['count']:3d}  median Lab=({L:6.1f}, {a:6.1f}, {b:6.1f})"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Multi-video color annotation collector"
    )
    parser.add_argument(
        "video_dir", nargs="?", default=DEFAULT_VIDEO_DIR,
        help=f"Video directory (default: {DEFAULT_VIDEO_DIR})",
    )
    parser.add_argument("-o", "--output", default=None,
                        help="Output JSON path")
    args = parser.parse_args()

    app = MultiVideoAnnotator(args.video_dir, out_json=args.output)
    app.run()


if __name__ == "__main__":
    main()
