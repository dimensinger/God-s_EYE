import cv2, json, sys
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')
from core.modules.geometry_pnp_color import identify_centers_by_color
from core.modules.detector_yolo import YOLODetector
from core.types import FrameObservation

cap = cv2.VideoCapture('d:/魔方打乱识别/test video/测试样本.mp4')
ret, frame = cap.read()
cap.release()

det = YOLODetector('d:/魔方打乱识别/God-s_EYE-color-aware-solver/models/best.pt')
obs = FrameObservation(0, frame, 0.0)
det.process(obs)

mahal_path = 'd:/魔方打乱识别/God-s_EYE-color-aware-solver/test/color_analysis/mahal_params.json'
res = identify_centers_by_color(frame, obs.centers_2d, mahal_path)
print("Detected centers:", obs.centers_2d)
print("Identified colors (physical_id -> point):")
for k, v in res.items():
    print(f"  ID {k} -> {v}")
