"""颜色标注工具: 视频 -> 姿态解算 -> 逐 facelet 采样 -> 人工标注 -> 保存训练数据.

输出结构 (目录):
    <output_dir>/
        dataset.json          # 完整样本列表 (含 features, label, patch 路径)
        patches/
            0000_05.png       # 16x16 方形 patch (k-means 后像素, 均值填充)

用法:
    python test/RealVedio/annotate_colors.py <视频路径> [--skip N] [--output <目录>]

按键:
    w = White   y = Yellow   g = Green
    b = Blue    r = Red      o = Orange
    u = 无法识别
    n / 空格 = 跳过当前 facelet
    z = 回退上一个 (可多次回退, 回到该 facelet 重新标注)
    q = 退出并保存
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from core.types import FrameObservation
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.modules.bitboard_synthesizer import (
    sample_facelet_masked,
    get_lab_image,
    FACELET_TO_FACE,
    FACE_NORMALS,
)
from core.utils import (
    camera_matrix,
    refine_cube_mask,
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    project_facelet_polygon,
)

# --- 模型路径 ---
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
K = camera_matrix(1440, 1920, focal_mm=13.0, sensor_h_mm=24.0)

# --- Hough 参数 ---
CANNY_LOW, CANNY_HIGH = 40, 140
HOUGH_THRESH, HOUGH_MAX_GAP = 25, 12
MIN_LINE_FRAC = 1.0 / 8

# --- Patch 尺寸 ---
PATCH_SIZE = 16

# --- 颜色标签 ---
LABEL_NAMES = {
    0: "White",
    1: "Yellow",
    2: "Green",
    3: "Blue",
    4: "Red",
    5: "Orange",
    6: "Unknown",
}
LABEL_COLORS = {
    0: (255, 255, 255),
    1: (0, 255, 255),
    2: (0, 255, 0),
    3: (255, 0, 0),
    4: (0, 0, 255),
    5: (0, 165, 255),
    6: (100, 100, 100),
}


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


def run_pipeline_on_frame(detector, segmenter, img_bgr):
    """对单帧跑 A->B->C，返回 pose + facelet polygons + sample_pixels."""
    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=0, image_bgr=img_bgr, image_gray=img_gray)

    detector.process(obs)
    if obs.cube_bbox is None:
        return None

    segmenter.process(obs)
    if obs.cube_mask is None:
        return None
    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

    hough_segs, hough_buckets = extract_hough(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)
    sol = solve_pose_v1(
        obs.centers_2d, obs.corners_2d,
        hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
        hough_buckets if len(hough_buckets) > 0 else None,
        obs.cube_bbox, K,
        n_candidates=200, top_k=12, max_nfev=100,
        w_center=0.5, w_corner=1.0, w_bbox=0.5,
    )
    if sol["rvec"] is None:
        return None

    rvec, tvec = sol["rvec"], sol["tvec"]
    theta1, theta2 = sol["theta1_deg"], sol["theta2_deg"]

    # backface culling + 投影
    R_mat, _ = cv2.Rodrigues(rvec)
    visible_mask = np.zeros(54, dtype=bool)
    for i in range(54):
        face = FACELET_TO_FACE[i]
        n_cam = R_mat @ FACE_NORMALS[face]
        if n_cam[2] < 0:
            visible_mask[i] = True

    positions = facelet_positions_with_morphology("z", theta1, theta2)
    uv_axes = facelet_uv_axes_with_morphology("z", theta1, theta2)
    facelet_polygons = [None] * 54
    for i in range(54):
        if not visible_mask[i]:
            continue
        facelet_polygons[i] = project_facelet_polygon(
            positions[i], uv_axes[i, 0], uv_axes[i, 1], rvec, tvec, K
        )

    # Stage 1 采样
    image_lab = get_lab_image(img_bgr)
    facelet_sample_pixels = [None] * 54
    sample_valid = np.zeros(54, dtype=bool)
    for i in range(54):
        if not visible_mask[i] or facelet_polygons[i] is None:
            continue
        poly = facelet_polygons[i]
        if obs.cube_mask is not None:
            poly_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
            poly_area = cv2.countNonZero(poly_mask)
            if poly_area == 0:
                continue
            inter = cv2.bitwise_and(poly_mask, obs.cube_mask)
            inter_area = cv2.countNonZero(inter)
            if inter_area < 0.15 * poly_area:
                continue
            cx = int(np.mean(poly[:, 0]))
            cy = int(np.mean(poly[:, 1]))
            if not (0 <= cx < W and 0 <= cy < H and obs.cube_mask[cy, cx] > 0):
                continue

        _, _, sample_px, _raw = sample_facelet_masked(
            img_bgr, image_lab, poly, obs.cube_mask
        )
        if sample_px is not None and len(sample_px) > 0:
            facelet_sample_pixels[i] = sample_px
            sample_valid[i] = True

    return {
        "rvec": rvec,
        "tvec": tvec,
        "theta1": theta1,
        "theta2": theta2,
        "facelet_polygons": facelet_polygons,
        "facelet_sample_pixels": facelet_sample_pixels,
        "visible_mask": visible_mask,
        "sample_valid": sample_valid,
        "cube_mask": obs.cube_mask,
        "centers_2d": obs.centers_2d,
        "corners_2d": obs.corners_2d,
    }


def _seek_and_process(cap, detector, segmenter, frame_idx, skip, total_frames):
    """从 frame_idx 开始寻找第一个 pipeline 成功的帧.

    Returns:
        (frame_idx, img_bgr, result, candidates) 或 None.
    """
    while frame_idx < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, img_bgr = cap.read()
        if not ret:
            return None
        result = run_pipeline_on_frame(detector, segmenter, img_bgr)
        if result is not None:
            candidates = [i for i in range(54) if result["sample_valid"][i]]
            if len(candidates) > 0:
                return frame_idx, img_bgr, result, candidates
        frame_idx += skip
    return None


def build_square_patch(img_bgr, sample_px, size=PATCH_SIZE):
    """从 k-means 后像素构建 size×size 方形 patch，边缘用颜色均值填充."""
    rows, cols = sample_px[:, 0], sample_px[:, 1]
    colors = img_bgr[rows, cols].astype(np.float32)
    mean_color = colors.mean(axis=0)

    cy, cx = rows.mean(), cols.mean()
    max_span = max(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
    scale = size / max_span if max_span > 0 else 1.0

    patch = np.full((size, size, 3), mean_color, dtype=np.uint8)

    pr = ((rows - cy) * scale + size / 2).astype(np.int32)
    pc = ((cols - cx) * scale + size / 2).astype(np.int32)
    valid = (pr >= 0) & (pr < size) & (pc >= 0) & (pc < size)
    patch[pr[valid], pc[valid]] = colors[valid].astype(np.uint8)
    return patch


def compute_features_and_patch(img_bgr, sample_px):
    """计算 facelet 特征向量与 16×16 patch."""
    if sample_px is None or len(sample_px) == 0:
        default = {
            "rgb_mean_bgr": [0.0, 0.0, 0.0],
            "rgb_std_bgr": [0.0, 0.0, 0.0],
            "rg_ratio": 0.0,
            "bg_ratio": 0.0,
            "hue_mean": 0.0,
            "sat_mean": 0.0,
        }
        return default, np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)

    rows, cols = sample_px[:, 0], sample_px[:, 1]
    pixels_bgr = img_bgr[rows, cols].astype(np.float32)

    mean = pixels_bgr.mean(axis=0)
    std = pixels_bgr.std(axis=0)
    b_mean, g_mean, r_mean = mean

    rg_ratio = float(r_mean / g_mean) if g_mean > 1e-6 else 0.0
    bg_ratio = float(b_mean / g_mean) if g_mean > 1e-6 else 0.0

    # HSV: H∈[0,179], S∈[0,255], V∈[0,255]
    pixels_bgr_u8 = pixels_bgr.astype(np.uint8).reshape(-1, 1, 3)
    pixels_hsv = cv2.cvtColor(pixels_bgr_u8, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    hue_mean = float(pixels_hsv[:, 0].mean())
    sat_mean = float(pixels_hsv[:, 1].mean() / 255.0)

    features = {
        "rgb_mean_bgr": mean.tolist(),   # [B, G, R]
        "rgb_std_bgr": std.tolist(),     # [B, G, R]
        "rg_ratio": rg_ratio,
        "bg_ratio": bg_ratio,
        "hue_mean": hue_mean,
        "sat_mean": sat_mean,
    }
    patch = build_square_patch(img_bgr, sample_px, PATCH_SIZE)
    return features, patch


def _save_progress(output_dir: Path, video_path: Path, tasks, samples):
    """原子保存 dataset.json + patches/."""
    patch_dir = output_dir / "patches"
    patch_dir.mkdir(exist_ok=True)

    dataset = {
        "video": str(video_path),
        "patch_size": PATCH_SIZE,
        "samples": [],
    }

    for i, sample in enumerate(samples):
        if sample is None:
            continue
        patch_file = patch_dir / f"{sample['frame_idx']:04d}_{sample['fidx']:02d}.png"
        cv2.imwrite(str(patch_file), sample["patch"])

        dataset["samples"].append({
            "frame_idx": sample["frame_idx"],
            "facelet_id": sample["fidx"],
            "label": sample["label"],
            "features": sample["features"],
            "patch_file": str(patch_file.relative_to(output_dir)),
        })

    tmp_path = output_dir / "dataset.json.tmp"
    with open(tmp_path, "w") as f:
        json.dump(dataset, f, indent=2)
    tmp_path.replace(output_dir / "dataset.json")


def annotate_video(video_path: Path, skip: int, output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # tasks[i] = 第 i 个待标注 facelet 的预计算数据
    # samples[i] = 第 i 个 facelet 的标注结果 (None = 未标/跳过)
    tasks = []
    samples = []
    frame_cache = {}  # frame_idx -> (img_bgr, result)

    executor = ThreadPoolExecutor(max_workers=1)
    next_task_idx = 0

    cv2.namedWindow("Color Annotator", cv2.WINDOW_AUTOSIZE)

    # 显示开关 (键盘快捷键切换)
    show_mask = True
    show_highlight = True
    show_keypoints = True

    try:
        # 获取第一帧
        current = _seek_and_process(cap, detector, segmenter, 0, skip, total_frames)
        future = None

        while current is not None:
            frame_idx, img_bgr, result, candidates = current
            print(f"\n--- Frame {frame_idx} / {total_frames} ({len(candidates)} facelets) ---")

            # 启动下一帧预计算 (主线程即将进入阻塞 waitKey，后台利用这段时间)
            future = executor.submit(
                _seek_and_process,
                cap, detector, segmenter,
                frame_idx + skip, skip, total_frames,
            )

            frame_cache[frame_idx] = (img_bgr, result)

            # 为当前帧的每个 facelet 预计算特征与 patch
            for fidx in candidates:
                sample_px = result["facelet_sample_pixels"][fidx]
                features, patch = compute_features_and_patch(img_bgr, sample_px)
                tasks.append({
                    "frame_idx": frame_idx,
                    "fidx": fidx,
                    "features": features,
                    "patch": patch,
                })
                samples.append(None)

            # 标注当前帧新加入的任务 (支持回退到之前任意任务)
            while next_task_idx < len(tasks):
                task = tasks[next_task_idx]
                t_frame = task["frame_idx"]
                fidx = task["fidx"]
                features = task["features"]
                patch = task["patch"]

                img_bgr_t, result_t = frame_cache[t_frame]
                facelet_polygons = result_t["facelet_polygons"]
                poly = facelet_polygons[fidx]

                # --- 构建左侧大图 ---
                vis = img_bgr_t.copy()
                H, W = vis.shape[:2]

                # Mask overlay
                if show_mask and result_t.get("cube_mask") is not None:
                    overlay = vis.copy()
                    overlay[result_t["cube_mask"] > 0] = (80, 80, 255)
                    vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)

                # 关键点 (centers = 绿色圆点, corners = 红色十字)
                if show_keypoints:
                    centers = result_t.get("centers_2d")
                    corners = result_t.get("corners_2d")
                    if centers is not None:
                        for c in centers:
                            x, y = int(c[0]), int(c[1])
                            cv2.circle(vis, (x, y), 5, (0, 255, 0), -1)
                            cv2.circle(vis, (x, y), 7, (0, 0, 0), 1)
                    if corners is not None:
                        for c in corners:
                            x, y = int(c[0]), int(c[1])
                            cv2.drawMarker(vis, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 10, 2)

                # 所有可见 facelet 灰色细线
                for j in range(54):
                    if facelet_polygons[j] is None:
                        continue
                    cv2.polylines(vis, [np.int32(facelet_polygons[j])], True, (80, 80, 80), 1, cv2.LINE_AA)

                # 当前 facelet 高亮
                if show_highlight:
                    cv2.polylines(vis, [np.int32(poly)], True, (0, 255, 0), 3, cv2.LINE_AA)
                    cx = int(np.mean(poly[:, 0]))
                    cy = int(np.mean(poly[:, 1]))
                    cv2.putText(vis, str(fidx), (cx - 10, cy + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                    cv2.putText(vis, str(fidx), (cx - 10, cy + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

                # --- 构建右侧信息面板 ---
                panel = np.zeros((vis.shape[0], 400, 3), dtype=np.uint8)
                y = 30
                mask_state = "[x]" if show_mask else "[ ]"
                hl_state = "[x]" if show_highlight else "[ ]"
                kp_state = "[x]" if show_keypoints else "[ ]"
                lines = [
                    f"Frame {t_frame}",
                    f"Facelet {fidx} ({next_task_idx + 1}/{len(tasks)})",
                    f"Face {FACELET_TO_FACE[fidx]}",
                    f"m=Mask{mask_state}  h=HL{hl_state}  k=KP{kp_state}",
                    "",
                    f"R={features['rgb_mean_bgr'][2]:.1f} G={features['rgb_mean_bgr'][1]:.1f} B={features['rgb_mean_bgr'][0]:.1f}",
                    f"RG={features['rg_ratio']:.3f} BG={features['bg_ratio']:.3f}",
                    f"Hue={features['hue_mean']:.1f} Sat={features['sat_mean']:.3f}",
                    "",
                    "Keys:",
                    "w=White  y=Yellow  g=Green",
                    "b=Blue   r=Red     o=Orange",
                    "u=Unknown",
                    "n=Skip   z=Back    q=Save&Quit",
                ]
                for txt in lines:
                    cv2.putText(panel, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (200, 200, 200), 1)
                    y += 26

                # 已标注计数
                y += 10
                n_done = sum(1 for s in samples if s is not None)
                cv2.putText(panel, f"Done: {n_done}/{len(tasks)}", (15, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Patch 放大图 (16x16 -> 256x256)
                patch_vis = cv2.resize(patch, (256, 256), interpolation=cv2.INTER_NEAREST)
                ph = panel.shape[0]
                roi_y = (ph - 256) // 2 + 80
                if roi_y + 256 <= ph:
                    panel[roi_y:roi_y + 256, 72:328] = patch_vis

                # 拼接并显示
                display = np.hstack([vis, panel])
                scale = min(1.0, 1400 / display.shape[1])
                if scale < 1.0:
                    display = cv2.resize(display, None, fx=scale, fy=scale)

                cv2.imshow("Color Annotator", display)
                key = cv2.waitKey(0) & 0xFF

                if key == ord("q"):
                    print("  Quit requested")
                    _save_progress(output_dir, video_path, tasks, samples)
                    return

                if key == ord("n") or key == ord(" "):
                    print(f"  Facelet {fidx}: skipped")
                    next_task_idx += 1
                    continue

                if key == ord("z"):
                    if next_task_idx > 0:
                        next_task_idx -= 1
                        if samples[next_task_idx] is not None:
                            prev_frame = tasks[next_task_idx]["frame_idx"]
                            prev_fidx = tasks[next_task_idx]["fidx"]
                            print(f"  Back: returning to F{prev_fidx}@{prev_frame}")
                            samples[next_task_idx] = None
                            _save_progress(output_dir, video_path, tasks, samples)
                    continue

                if key == ord("m"):
                    show_mask = not show_mask
                    print(f"  Mask overlay: {'ON' if show_mask else 'OFF'}")
                    continue

                if key == ord("h"):
                    show_highlight = not show_highlight
                    print(f"  Highlight: {'ON' if show_highlight else 'OFF'}")
                    continue

                if key == ord("k"):
                    show_keypoints = not show_keypoints
                    print(f"  Keypoints: {'ON' if show_keypoints else 'OFF'}")
                    continue

                label = None
                if key == ord("w"):
                    label = 0
                elif key == ord("y"):
                    label = 1
                elif key == ord("g"):
                    label = 2
                elif key == ord("b"):
                    label = 3
                elif key == ord("r"):
                    label = 4
                elif key == ord("o"):
                    label = 5
                elif key == ord("u"):
                    label = 6

                if label is not None:
                    samples[next_task_idx] = {
                        "frame_idx": t_frame,
                        "fidx": fidx,
                        "label": label,
                        "features": features,
                        "patch": patch,
                    }
                    print(f"  Facelet {fidx}: {LABEL_NAMES[label]} ({label})")
                    next_task_idx += 1
                    _save_progress(output_dir, video_path, tasks, samples)
                    continue

            # 当前帧所有 facelet 处理完毕，等待后台预计算结果
            try:
                current = future.result()
            except Exception as e:
                print(f"  Future error: {e}")
                current = None
            future = None

    finally:
        executor.shutdown(wait=False)
        cap.release()
        cv2.destroyAllWindows()
        _save_progress(output_dir, video_path, tasks, samples)
        n_done = sum(1 for s in samples if s is not None)
        print(f"\nDone. Total annotations: {n_done}")
        print(f"Saved to: {output_dir}/dataset.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Color annotation tool for Rubik's cube")
    parser.add_argument("video", type=Path, help="Path to input video")
    parser.add_argument("--skip", type=int, default=10, help="Process every N-th frame (default: 10)")
    parser.add_argument("--output", type=Path, default=None, help="Output directory")
    args = parser.parse_args()

    video = args.video
    if not video.is_file():
        print(f"Video not found: {video}")
        sys.exit(1)

    output = args.output or (video.parent / f"{video.stem}_color_dataset")
    annotate_video(video, args.skip, output)
