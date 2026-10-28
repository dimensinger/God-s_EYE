"""对比 f216 有/无 mask 膨胀的颜色提取结果.

策略: 先用 refine_cube_mask 跑完整 A→B→C 获得位姿,
然后对 Module D 分别用原始 mask 和精修 mask 提颜色,
保证两组颜色使用同一组位姿 + 面元投影.

用法:
    python Vedio_beam_search/script/diag_f216_mask.py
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
from core.utils import CENTERS_3D, refine_cube_mask, camera_matrix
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")

    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 216)
    ret, img_bgr = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("无法读取帧 216")

    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=216, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    # ── Module A ──
    detector.process(obs)
    xb, yb, wb, hb = obs.cube_bbox

    # ── Module B ──
    segmenter.process(obs)
    if obs.cube_mask is None:
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask

    # ── 保存原始 mask (精修前) ──
    raw_mask = obs.cube_mask.copy()

    # ── mask 精修 ──
    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask,
                                      obs.cube_bbox,
                                      corners_2d=obs.corners_2d)
    refined_mask = obs.cube_mask.copy()

    # ── Module C (用精修 mask) ──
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
        rvec0=None, tvec0=None,
    )
    if sol['rvec'] is None:
        raise RuntimeError("f216 位姿解算失败")

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    # ── Module D (精修 mask) ──
    synthesizer = BitboardSynthesizer(K)
    synthesizer.process(obs)
    colors_refined = list(obs.colors_array)

    # ── Module D (原始 mask, 同一位姿) ──
    obs.cube_mask = raw_mask
    synthesizer.process(obs)
    colors_raw = list(obs.colors_array)

    # ── 保存 ──
    with open(OUT_DIR / 'f216_data.pkl', 'rb') as f:
        orig_data = pickle.load(f)
    print(f"原始 f216_data.pkl 颜色 (前18): {orig_data['colors_array'][:18]}")

    with open(OUT_DIR / 'f216_nomask_data.pkl', 'wb') as f:
        pickle.dump({
            'colors_array': colors_raw,
            'rvec': obs.rvec.copy(),
        }, f)
    print(f"nomask 颜色 (前18): {colors_raw[:18]}")
    print(f"refined 颜色 (前18): {colors_refined[:18]}")

    # ── 对比 ──
    FACE_NAMES = ['U', 'R', 'F', 'D', 'L', 'B']
    COLOR_NAMES = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '?'}
    FACE_RANGES = [range(0, 9), range(9, 18), range(18, 27),
                   range(27, 36), range(36, 45), range(45, 54)]

    print(f"\n{'=' * 60}")
    print(f"f216 颜色对比 (同一位姿, 不同 mask)")
    print(f"{'=' * 60}")

    diff_count = 0
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        fr = list(frange)
        c_nm = ''.join(COLOR_NAMES.get(colors_raw[i], '?') for i in fr)
        c_m = ''.join(COLOR_NAMES.get(colors_refined[i], '?') for i in fr)
        diff_mark = ''.join(
            '*' if colors_raw[i] != colors_refined[i] else ' '
            for i in fr
        )
        f_diff = sum(1 for i in fr if colors_raw[i] != colors_refined[i])
        diff_count += f_diff
        if f_diff > 0:
            print(f"  {fname} raw:     {c_nm}")
            print(f"  {fname} refined: {c_m}")
            print(f"  {fname} diff:    {diff_mark}  ({f_diff}/9)")
            print()

    print(f"总差异: {diff_count} / 54 面元")

    # ── 也对比原始文件 ──
    diff_orig = sum(1 for a, b in zip(orig_data['colors_array'], colors_refined)
                    if a != b)
    print(f"\n原始 f216_data.pkl vs 本次 refined: {diff_orig} 差异 "
          f"(位姿可能不同)")

    # ── 保存 mask 对比图 ──
    overlay_raw = img_bgr.copy()
    overlay_raw[raw_mask == 0] = overlay_raw[raw_mask == 0] // 2
    overlay_refined = img_bgr.copy()
    overlay_refined[refined_mask == 0] = overlay_refined[refined_mask == 0] // 2

    panel = np.hstack([overlay_raw, overlay_refined])
    cv2.putText(panel, "raw YOLO-seg", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(panel, "refined (expand)", (W + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imwrite(str(OUT_DIR / 'f216_mask_comparison.jpg'), panel)
    print(f"\nMask 对比图 → {OUT_DIR / 'f216_mask_comparison.jpg'}")


if __name__ == "__main__":
    main()
