"""批量提取有效帧: 从 start_frame 开始扫描视频, 保存所有 A→B→C→D 成功的帧.

跳过 refine_cube_mask (nomask 模式).
当两个成功帧之间间隔 > max_gap 时停止.

用法:
    python Vedio_beam_search/script/batch_extract_frames.py
"""

import sys
import pickle
from pathlib import Path
import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from core.types import FrameObservation
from core.utils import camera_matrix
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.bitboard_synthesizer import BitboardSynthesizer

VIDEO = str(_ROOT.parent / "finaltest.MOV")
KP_MODEL = _ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _ROOT / "test" / "color_analysis" / "mahal_params.json"
OUT_DIR = _ROOT / "Vedio_beam_search" / "output" / "test2"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

START_FRAME = 216   # 从 f216 之后开始
MAX_GAP = 50         # 两个有效帧之间的最大间隔


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(K)

    cap = cv2.VideoCapture(VIDEO)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    last_good = 216  # 最后一个已知有效帧
    extracted = []
    skipped = 0
    i = START_FRAME + 1

    print(f"视频: {total_frames} 帧, 从 f{i} 开始扫描 (gap>{MAX_GAP} 停止)")
    print(f"{'='*60}")

    while i < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, img_bgr = cap.read()
        if not ret:
            break

        H, W = img_bgr.shape[:2]
        obs = FrameObservation(frame_id=i, image_bgr=img_bgr,
                               image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

        # Module A
        detector.process(obs)
        if obs.cube_bbox is None:
            i += 1
            continue
        xb, yb, wb, hb = obs.cube_bbox

        # Module B
        segmenter.process(obs)
        if obs.cube_mask is None:
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[yb:yb + hb, xb:xb + wb] = 255
            obs.cube_mask = mask
        # ★ 不 refine, 直接用原始 YOLO mask

        # Module C
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
        edges = cv2.Canny(masked_gray, 40, 140)
        inner = cv2.erode(obs.cube_mask,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        edges[inner == 0] = 0
        min_len = max(20, int(min(wb, hb) * 1.0 / 8))
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                                minLineLength=min_len, maxLineGap=12)
        hsegs = lines.reshape(-1, 4).astype(np.float64) if lines is not None \
            else np.empty((0, 4))
        hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs],
                         dtype=np.int32) if len(hsegs) > 0 \
            else np.array([], dtype=np.int32)

        sol = solve_pose_color_aware(
            obs.centers_2d, obs.corners_2d,
            hsegs if len(hsegs) > 0 else None,
            hbuck if len(hbuck) > 0 else None,
            obs.cube_bbox, obs.image_bgr, K,
            mahal_params_path=str(COLOR_STATS),
            w_center=1.0, w_corner=1.0, max_nfev=80,
        )
        if sol['rvec'] is None:
            i += 1
            continue

        obs.rvec = sol['rvec']
        obs.tvec = sol['tvec']
        obs.axis = sol.get('axis', 'z')
        obs.theta1_deg = sol['theta1_deg']
        obs.theta2_deg = sol['theta2_deg']

        # Module D
        synthesizer.process(obs)
        if obs.colors_array is None:
            i += 1
            continue

        # ── 成功 ──
        gap = i - last_good
        if gap > MAX_GAP:
            print(f"\nf{i}: gap={gap} > {MAX_GAP}, 停止扫描")
            break

        data = {
            'colors_array': list(obs.colors_array),
            'rvec': obs.rvec.copy(),
        }
        out_path = OUT_DIR / f'f{i}_data.pkl'
        with open(out_path, 'wb') as f:
            pickle.dump(data, f)

        tag = f"gap={gap}" if gap > 1 else ""
        print(f"  f{i:>4d} ✓  {tag}", end="")
        extracted.append(i)
        last_good = i

        # 进度: 每10帧打印一次
        if len(extracted) % 5 == 0:
            print()

        i += 1

    cap.release()

    print(f"\n{'='*60}")
    print(f"扫描完成: f{START_FRAME} → f{i-1}")
    print(f"提取有效帧: {len(extracted)}")
    if extracted:
        print(f"帧列表: {extracted}")
        # 写入帧列表供 move_search_table 使用
        frames_path = OUT_DIR / 'batch_frames.txt'
        with open(frames_path, 'w') as f:
            f.write(','.join(str(x) for x in extracted))
        print(f"帧列表 → {frames_path}")


if __name__ == "__main__":
    main()
