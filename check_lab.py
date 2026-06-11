import cv2, json, sys, numpy as np
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')
from core.modules.geometry_pnp_color import _get_lab_image
from core.types import FrameObservation
from core.modules.detector_yolo import YOLODetector

cap = cv2.VideoCapture('d:/魔方打乱识别/test video/测试样本.mp4')
ret, frame = cap.read()
cap.release()

det = YOLODetector('d:/魔方打乱识别/God-s_EYE-color-aware-solver/models/best.pt')
obs = FrameObservation(0, frame, 0.0)
det.process(obs)
centers_2d = obs.centers_2d

image_lab = _get_lab_image(frame)
H, W = frame.shape[:2]

for pt in centers_2d:
    u, v = int(round(pt[0])), int(round(pt[1]))
    r0, r1 = max(0, v - 2), min(H, v + 3)
    c0, c1 = max(0, u - 2), min(W, u + 3)
    patch = image_lab[r0:r1, c0:c1]
    median_lab = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
    print(f"Center at {pt}: LAB={median_lab}")
