"""利用 theta=0 的标准魔方视频反向标定相机内参.

前提: 魔方严格未转动 (theta1=theta2=0).
策略: 对每个候选焦距跑 solve_pose_v1, 选总 reprojection cost 最低者.
       无需 ID 对应, 利用现有 solver 的 chamfer + edge 匹配.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import math
import cv2
import numpy as np

from core.types import FrameObservation
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.utils import camera_matrix, get_dynamic_corners, CORNERS_3D_BASE, CENTERS_3D, refine_cube_mask

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = Path(__file__).parent / "IMG_标准魔方.MOV"

CANNY_LOW, CANNY_HIGH = 40, 140
HOUGH_THRESH, HOUGH_MAX_GAP = 25, 12
MIN_LINE_FRAC = 1.0 / 8


def extract_frames(video_path: Path, n_frames: int = 5):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = [int(total * i / (n_frames - 1)) for i in range(n_frames)] if n_frames > 1 else [0]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append((idx, frame))
    cap.release()
    return frames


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


def evaluate_focal(frames_data, focal_mm, sensor_h_mm=24.0):
    """对给定焦距, 在所有帧上跑 solve_pose_v1, 返回平均 cost."""
    costs = []
    for fd in frames_data:
        H, W = fd['img'].shape[:2]
        K = camera_matrix(W, H, focal_mm=focal_mm, sensor_h_mm=sensor_h_mm)
        segs, buckets = extract_hough(fd['img'], fd['cube_mask'], fd['bbox'], corners_2d=fd['corners'])
        sol = solve_pose_v1(
            fd['centers'], fd['corners'],
            segs.astype(np.float64) if len(segs) > 0 else None,
            buckets if len(buckets) > 0 else None,
            fd['bbox'], K,
            n_candidates=200, top_k=12, max_nfev=100,
            w_center=0.5, w_corner=1.0, w_bbox=0.5,
        )
        if sol['rvec'] is None:
            costs.append(1e6)
        else:
            costs.append(sol['cost'])
    return np.mean(costs)


def visualize_best(frames_data, focal_mm, sensor_h_mm=24.0):
    """用最佳焦距生成诊断图."""
    for fd in frames_data:
        H, W = fd['img'].shape[:2]
        K = camera_matrix(W, H, focal_mm=focal_mm, sensor_h_mm=sensor_h_mm)
        segs, buckets = extract_hough(fd['img'], fd['cube_mask'], fd['bbox'], corners_2d=fd['corners'])
        sol = solve_pose_v1(
            fd['centers'], fd['corners'],
            segs.astype(np.float64) if len(segs) > 0 else None,
            buckets if len(buckets) > 0 else None,
            fd['bbox'], K,
            n_candidates=200, top_k=12, max_nfev=100,
            w_center=0.5, w_corner=1.0, w_bbox=0.5,
        )
        if sol['rvec'] is None:
            print(f"  Frame {fd['frame_id']}: solve failed")
            continue

        img = fd['img'].copy()
        # 投影 corners
        c3d = get_dynamic_corners('z', sol['theta1_deg'], sol['theta2_deg'])
        c2d, _ = cv2.projectPoints(c3d, sol['rvec'], sol['tvec'], K, None)
        c2d = c2d.reshape(-1, 2)
        s2d, _ = cv2.projectPoints(CENTERS_3D, sol['rvec'], sol['tvec'], K, None)
        s2d = s2d.reshape(-1, 2)

        # Panel A: 原帧 + 观测
        pA = img.copy()
        if fd['centers'] is not None:
            for (cx, cy) in fd['centers'].astype(int):
                cv2.circle(pA, (cx, cy), 6, (0, 255, 0), -1)
        if fd['corners'] is not None:
            for (cx, cy) in fd['corners'].astype(int):
                cv2.circle(pA, (cx, cy), 5, (0, 140, 255), -1)
        if fd['bbox'] is not None:
            x, y, w, h = fd['bbox']
            cv2.rectangle(pA, (x, y), (x + w, y + h), (0, 255, 255), 2)

        # Panel B: 投影
        pB = img.copy()
        for (cx, cy) in c2d.astype(int):
            cv2.drawMarker(pB, (cx, cy), (0, 80, 255), cv2.MARKER_CROSS, 12, 2)
        for (cx, cy) in s2d.astype(int):
            cv2.drawMarker(pB, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)

        # Panel C: 叠加 (淡)
        pC = (img * 0.6).astype(np.uint8)
        for (cx, cy) in c2d.astype(int):
            cv2.circle(pC, (cx, cy), 5, (0, 80, 255), -1)
        for (cx, cy) in s2d.astype(int):
            cv2.circle(pC, (cx, cy), 5, (0, 255, 0), -1)
        if fd['centers'] is not None:
            for (cx, cy) in fd['centers'].astype(int):
                cv2.circle(pC, (cx, cy), 5, (0, 255, 0), -1)
        if fd['corners'] is not None:
            for (cx, cy) in fd['corners'].astype(int):
                cv2.circle(pC, (cx, cy), 5, (0, 140, 255), -1)

        # Panel D: HUD
        pD = np.zeros_like(img)
        rvec = sol['rvec'].flatten()
        tvec = sol['tvec'].flatten()
        lines = [
            f"frame {fd['frame_id']}  focal={focal_mm:.1f}mm",
            f"obs: c={len(fd['centers']) if fd['centers'] is not None else 0} v={len(fd['corners']) if fd['corners'] is not None else 0}",
            f"cost={sol['cost']:.1f}",
            "",
            f"fx={K[0,0]:.0f} fy={K[1,1]:.0f}",
            f"cx={K[0,2]:.0f} cy={K[1,2]:.0f}",
            "",
            f"|t|={np.linalg.norm(tvec):.2f}",
            f"theta=({sol['theta1_deg']:.2f}, {sol['theta2_deg']:.2f})",
        ]
        y0 = 30
        for j, txt in enumerate(lines):
            y = y0 + j * 28
            cv2.putText(pD, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 3)
            cv2.putText(pD, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        scale = 0.5
        panels = [cv2.resize(p, None, fx=scale, fy=scale) for p in (pA, pB, pC, pD)]
        Hh, Ww = panels[0].shape[:2]
        grid = np.zeros((2 * Hh, 2 * Ww, 3), dtype=np.uint8)
        grid[:Hh, :Ww] = panels[0]
        grid[:Hh, Ww:] = panels[1]
        grid[Hh:, :Ww] = panels[2]
        grid[Hh:, Ww:] = panels[3]
        cv2.line(grid, (Ww, 0), (Ww, 2 * Hh), (255, 255, 255), 2)
        cv2.line(grid, (0, Hh), (2 * Ww, Hh), (255, 255, 255), 2)

        out_path = OUT_DIR / f"calib_{fd['frame_id']:03d}.jpg"
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"  -> {out_path}")


def main():
    if not VIDEO_PATH.exists():
        print(f"Video not found: {VIDEO_PATH}")
        return

    frames = extract_frames(VIDEO_PATH, n_frames=5)
    print(f"Extracted {len(frames)} frames")

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")

    frames_data = []
    for idx, img in frames:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        obs = FrameObservation(frame_id=idx, image_bgr=img, image_gray=img_gray)
        detector.process(obs)
        segmenter.process(obs)
        if obs.cube_bbox is None or obs.corners_2d is None or len(obs.corners_2d) < 3:
            print(f"  Frame {idx}: skip (bbox={obs.cube_bbox}, corners={len(obs.corners_2d) if obs.corners_2d is not None else 0})")
            continue
        frames_data.append({
            'img': img, 'frame_id': idx,
            'centers': obs.centers_2d, 'corners': obs.corners_2d,
            'bbox': obs.cube_bbox, 'cube_mask': obs.cube_mask,
        })
        print(f"  Frame {idx}: centers={len(obs.centers_2d) if obs.centers_2d is not None else 0}, corners={len(obs.corners_2d)}")

    if len(frames_data) < 2:
        print("Not enough valid frames")
        return

    # 搜索最佳焦距
    focal_candidates = np.linspace(6.0, 20.0, 29)  # 6~20mm, step 0.5mm
    results = []
    print(f"\nScanning {len(focal_candidates)} focal lengths...")
    for f in focal_candidates:
        cost = evaluate_focal(frames_data, f)
        results.append((f, cost))
        print(f"  focal={f:.1f}mm -> avg_cost={cost:.1f}")

    best_focal, best_cost = min(results, key=lambda x: x[1])
    print(f"\n=== Best focal length: {best_focal:.1f}mm (avg_cost={best_cost:.1f}) ===")

    # 可视化
    H, W = frames_data[0]['img'].shape[:2]
    K_best = camera_matrix(W, H, focal_mm=best_focal, sensor_h_mm=24.0)
    print(f"Optimized K:\n{K_best}")

    visualize_best(frames_data, best_focal)

    # 保存
    calib_file = OUT_DIR / "camera_calibration.yaml"
    fs = cv2.FileStorage(str(calib_file), cv2.FileStorage_WRITE)
    fs.write("camera_matrix", K_best)
    fs.write("dist_coeffs", np.zeros(5))
    fs.write("image_width", W)
    fs.write("image_height", H)
    fs.release()
    print(f"Calibration saved to {calib_file}")


if __name__ == "__main__":
    main()
