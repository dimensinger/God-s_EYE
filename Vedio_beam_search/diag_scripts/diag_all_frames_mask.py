"""对比 f187/f196/f198/f216 有/无 mask 膨胀的颜色差异.

对每帧: 同一组位姿, 分别用 refine_cube_mask 和原始 YOLO-seg mask 跑 Module D,
统计颜色差异面元数.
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
from core.utils import refine_cube_mask, camera_matrix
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

COLOR_NAMES = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '?'}
FACE_NAMES = ['U', 'R', 'F', 'D', 'L', 'B']
FACE_RANGES = [range(0, 9), range(9, 18), range(18, 27),
               range(27, 36), range(36, 45), range(45, 54)]


def process_frame(frame_id):
    """提取一帧, 返回 (colors_nomask, colors_refined, diff_count)."""
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")

    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, img_bgr = cap.read()
    cap.release()
    if not ret:
        return None

    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    detector.process(obs)
    xb, yb, wb, hb = obs.cube_bbox
    segmenter.process(obs)
    if obs.cube_mask is None:
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask

    raw_mask = obs.cube_mask.copy()
    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask,
                                      obs.cube_bbox, corners_2d=obs.corners_2d)

    # Module C (用 refined mask)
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
        return None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    # Module D (refined mask)
    synthesizer = BitboardSynthesizer(K)
    synthesizer.process(obs)
    colors_refined = list(obs.colors_array)

    # Module D (raw mask, 同一位姿)
    obs.cube_mask = raw_mask
    synthesizer.process(obs)
    colors_raw = list(obs.colors_array)

    return {
        'colors_nomask': colors_raw,
        'colors_refined': colors_refined,
        'rvec': obs.rvec.copy(),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = [187, 196, 198, 216]

    for fid in frames:
        print(f"\n{'=' * 60}")
        print(f"f{fid}")
        print(f"{'=' * 60}")

        result = process_frame(fid)
        if result is None:
            print(f"  FAILED")
            continue

        cn = result['colors_nomask']
        cr = result['colors_refined']

        # 保存 nomask 版本
        out_path = OUT_DIR / f'f{fid}_nomask_data.pkl'
        with open(out_path, 'wb') as f:
            pickle.dump({
                'colors_array': cn,
                'rvec': result['rvec'],
            }, f)

        # 统计
        diff_indices = [i for i in range(54) if cn[i] != cr[i]]
        n_diff = len(diff_indices)

        # 分类差异
        unk_to_color = sum(1 for i in diff_indices if cn[i] == 7 and cr[i] != 7)
        color_to_unk = sum(1 for i in diff_indices if cn[i] != 7 and cr[i] == 7)
        color_change = sum(1 for i in diff_indices if cn[i] != 7 and cr[i] != 7
                           and cn[i] != cr[i])

        print(f"  差异面元: {n_diff}/54")
        print(f"    UNKNOWN→颜色 (膨胀补全): {unk_to_color}")
        print(f"    颜色→UNKNOWN (膨胀删色): {color_to_unk}")
        print(f"    颜色→不同颜色 (污染):     {color_change}")

        # 逐面显示差异
        if n_diff > 0:
            for fname, frange in zip(FACE_NAMES, FACE_RANGES):
                fr = list(frange)
                f_diffs = [i for i in fr if cn[i] != cr[i]]
                if f_diffs:
                    c_nm = ''.join(COLOR_NAMES.get(cn[i], '?') for i in fr)
                    c_m = ''.join(COLOR_NAMES.get(cr[i], '?') for i in fr)
                    marks = ''.join('^' if i in f_diffs else ' ' for i in fr)
                    print(f"    {fname} nomask:   {c_nm}")
                    print(f"    {fname} refined: {c_m}")
                    print(f"    {fname}          {marks}")

        # 保存 nomask 版本 (覆盖)
        out_path = OUT_DIR / f'f{fid}_nomask_data.pkl'
        with open(out_path, 'wb') as f:
            pickle.dump({
                'colors_array': cn,
                'rvec': result['rvec'],
            }, f)

    print(f"\n{'=' * 60}")
    print("已保存 nomask 版本:")
    for fid in frames:
        p = OUT_DIR / f'f{fid}_nomask_data.pkl'
        if p.exists():
            print(f"  {p}")


if __name__ == "__main__":
    main()
