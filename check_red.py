import cv2, numpy as np, sys
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')
from core.modules.geometry_pnp_color import _get_lab_image
from core.modules.color_accumulator import STD_LAB_PALETTE

cap = cv2.VideoCapture('d:/魔方打乱识别/test video/测试样本.mp4')
for i in range(4):
    ret, frame = cap.read()
cap.release()

image_lab = _get_lab_image(frame)
H, W = frame.shape[:2]

# The center of the RED face in Frame 3 was detected at [227.84, 634.71]
pt = np.array([227.84, 634.71])
u, v = int(round(pt[0])), int(round(pt[1]))
r0, r1 = max(0, v - 2), min(H, v + 3)
c0, c1 = max(0, u - 2), min(W, u + 3)
patch = image_lab[r0:r1, c0:c1]
median_lab = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)

print(f"Center at {pt}: LAB={median_lab}")

cids = list(STD_LAB_PALETTE.keys())
palette = np.array([STD_LAB_PALETTE[cid] for cid in cids], dtype=np.float32)
dists = np.linalg.norm(palette - median_lab, axis=1)
for i, cid in enumerate(cids):
    print(f"  Dist to {cid}: {dists[i]:.2f}")
