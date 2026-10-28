"""诊断 frame 371 center[1] — Module C 判为 Red, 实际是 Orange.

验证 Module D 的 R/O refine 能否纠正.
"""
import os, sys
sys.path.insert(0, "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception")

import cv2
import numpy as np

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from core.shared import VideoReader, camera_matrix
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.shared.cube_model import FACELET_TO_FACE
from core.module_d_state.bitboard_synthesizer import _kmeans2
def _kmeans2_center(data, max_iter=10):
    labels = _kmeans2(data, max_iter)
    n0 = np.sum(labels == 0)
    n1 = np.sum(labels == 1)
    dom_label = 0 if n0 >= n1 else 1
    return labels, dom_label
from core.module_d_state.classifier_red_orange import RedOrangeClassifier

video_path = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/Vedio/test_Vedio/单手.MOV"
KP_MODEL = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/models/keypoint_detection/keydetection.pt"
SEG_MODEL = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/models/segmentation/seg_best.pt"

# 读帧 371
cap = VideoReader(video_path)
W = int(cap.get(3)); H = int(cap.get(4))
cap.set(cv2.CAP_PROP_POS_FRAMES, 371)
ret, img_bgr = cap.read()
cap.release()
print(f"Frame 371: {W}x{H}")

# 跑 A+B 获取 cube_mask
detector = YOLODetector(KP_MODEL, conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(SEG_MODEL, conf_threshold=0.1, device="mps")
from core.pipeline.observation import FrameObservation
obs = FrameObservation(frame_id=371, image_bgr=img_bgr, image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
detector.process_batch([obs])
segmenter.process_batch([obs])
print(f"cube_bbox: {obs.cube_bbox}")
print(f"center[1]: {obs.centers_2d[1] if obs.centers_2d is not None else 'N/A'}")

cube_mask = obs.cube_mask
cube_bbox = obs.cube_bbox

# center[1] 坐标
pt = obs.centers_2d[1]
u, v = int(round(pt[0])), int(round(pt[1]))
print(f"\ncenter[1] @ ({u},{v})")

# 采样半径 (同 Module C)
bbox_w, bbox_h = cube_bbox[2], cube_bbox[3]
radius = max(5, int(min(bbox_w, bbox_h) / 20))
print(f"bbox={cube_bbox}, radius={radius}")

# 圆形 RoI
yy, xx = np.ogrid[:H, :W]
dist2 = (xx - u) ** 2 + (yy - v) ** 2
roi_mask = np.zeros((H, W), dtype=np.uint8)
roi_mask[dist2 <= radius ** 2] = 255

# ∩ cube_mask
roi_mask = cv2.bitwise_and(roi_mask, cube_mask)

# 内缩 1px
eroded = cv2.erode(roi_mask, np.ones((3, 3), np.uint8))

rows, cols = np.where(eroded == 255)
n_total = len(rows)
print(f"采样像素数: {n_total}")

pixels_bgr = img_bgr[rows, cols]
pixels_lab = cv2.cvtColor(pixels_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
pixels_lab[:, 0] = pixels_lab[:, 0] * 100.0 / 255.0
pixels_lab[:, 1] -= 128.0
pixels_lab[:, 2] -= 128.0

# k-means k=2
labels, dom_label = _kmeans2_center(pixels_lab)
dom_idx = np.where(labels == dom_label)[0]
other_idx = np.where(labels != dom_label)[0]
dom_pixels = pixels_lab[dom_idx]
other_pixels = pixels_lab[other_idx]
median_lab = np.median(dom_pixels, axis=0).astype(np.float32)
n_dom = len(dom_idx)
n_other = len(other_idx)

print(f"\nk-means: 大簇={n_dom}px  Lab=({median_lab[0]:.1f},{median_lab[1]:.1f},{median_lab[2]:.1f})")
if n_other > 0:
    median_other = np.median(other_pixels, axis=0).astype(np.float32)
    print(f"         小簇={n_other}px  Lab=({median_other[0]:.1f},{median_other[1]:.1f},{median_other[2]:.1f})")

# ===== 用 Module D 的 R/O refine 逻辑测试每个像素 =====
clf = RedOrangeClassifier()

# 对大簇像素做逐像素分类
dom_bgr = pixels_bgr[dom_idx]
r_votes = 0
o_votes = 0
none_count = 0
ab_diffs = []
L_vals = []

for j in range(len(dom_bgr)):
    res = clf.classify(dom_bgr[j])
    ab_diffs.append(res["ab_diff"])
    L_vals.append(res["L_star"])
    if res["label"] == "R":
        r_votes += 1
    elif res["label"] == "O":
        o_votes += 1
    else:
        none_count += 1

ab_diffs = np.array(ab_diffs)
L_vals = np.array(L_vals)

print(f"\n===== RedOrangeClassifier 对大簇 ({n_dom}px) 逐像素投票 =====")
print(f"  a*-b*: mean={ab_diffs.mean():.2f}  median={np.median(ab_diffs):.2f}  min={ab_diffs.min():.2f}  max={ab_diffs.max():.2f}")
print(f"  L*:    mean={L_vals.mean():.1f}  median={np.median(L_vals):.1f}")
print(f"  R={r_votes}  O={o_votes}  None={none_count}")
total_votes = r_votes + o_votes
if total_votes > 0:
    print(f"  R_ratio={r_votes/total_votes:.1%}  O_ratio={o_votes/total_votes:.1%}")
    if r_votes > o_votes:
        print(f"  → 分类器结论: RED")
    elif o_votes > r_votes:
        print(f"  → 分类器结论: ORANGE")
else:
    print(f"  → 分类器结论: 全部弃权 (fuzzy zone)")

# 也用 Module C 的方法: 整个大簇的 median Lab → Mahalanobis
MAHAL_PATH = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/test/module_d_state/development/color_analysis/mahal_params.json"
import json
with open(MAHAL_PATH) as f:
    m_stats = json.load(f)
# Convert keys to int
m_stats = {int(k): v for k, v in m_stats.items()}

CNAME = {0: "W", 1: "Y", 2: "G", 3: "B", 4: "R", 5: "O"}

def mahal_distance(lab, center, inv_cov):
    d = np.array(lab) - np.array(center)
    return float(np.sqrt(max(0, d.T @ np.array(inv_cov) @ d)))

print(f"\n===== Mahalanobis 距离 (大簇 median Lab) =====")
for cid in range(6):
    st = m_stats[cid]
    d = mahal_distance(median_lab, st["center"], st["inv_cov"])
    print(f"  {CNAME[cid]}({cid}): d={d:.2f}  r90={st['radius_90']:.2f} {in_r90}")
