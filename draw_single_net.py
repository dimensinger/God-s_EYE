import cv2, numpy as np, sys
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')

from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_solver import PnPGeometrySolver
from core.modules.grid_sampler import StickerGridSampler
from core.types import FrameObservation
from core.utils.cube_model import CENTERS_3D

def bgr_from_lab(lab):
    lab_img = np.zeros((1, 1, 3), dtype=np.float32)
    lab_img[0, 0] = lab
    bgr_img = cv2.cvtColor(lab_img, cv2.COLOR_Lab2BGR)
    bgr = bgr_img[0, 0] * 255.0
    return bgr.astype(np.int32).tolist()

def draw_net(facelet_lab, vis_mask, output_path):
    sz = 60
    img = np.ones((sz*9, sz*12, 3), dtype=np.uint8) * 240
    
    offsets = {
        0: (0, 1), # U
        1: (2, 1), # D
        2: (1, 1), # F
        3: (1, 3), # B
        4: (1, 0), # L
        5: (1, 2)  # R
    }
    
    for face_id in range(6):
        r_off, c_off = offsets[face_id]
        for idx in range(9):
            fidx = face_id * 9 + idx
            r = idx // 3
            c = idx % 3
            
            y = (r_off * 3 + r) * sz
            x = (c_off * 3 + c) * sz
            
            color = (128, 128, 128)
            if vis_mask[fidx]:
                color = bgr_from_lab(facelet_lab[fidx])
            
            cv2.rectangle(img, (x, y), (x+sz, y+sz), color, -1)
            cv2.rectangle(img, (x, y), (x+sz, y+sz), (0, 0, 0), 1)
            
    cv2.imwrite(output_path, img)

cap = cv2.VideoCapture('d:/魔方打乱识别/test video/测试样本.mp4')
ret, frame = cap.read() # Frame 0
cap.release()

K = np.array([[1000.0, 0.0, 360.0],
              [0.0, 1000.0, 640.0],
              [0.0, 0.0, 1.0]], dtype=np.float64)

det = YOLODetector("d:/魔方打乱识别/models/models/keypoint_detection/keydetection.pt")
seg = YOLOCubeSegmenter("d:/魔方打乱识别/models/models/segmentation/seg_best.pt")
solver = PnPGeometrySolver(camera_matrix=K)
sampler = StickerGridSampler(K=K)

obs = FrameObservation(0, frame, 0.0)
det.process(obs)
seg.process(obs)
obs.grade = "A" # Force processing
solver.process(obs)

if obs.rvec is not None:
    sampler.process(obs)
    draw_net(obs.facelet_lab, obs.facelet_vis_mask, "C:/Users/28973/.gemini/antigravity/brain/1e447fab-e7bb-49d4-9b55-d15514a92606/net_frame0.png")
    cv2.imwrite("C:/Users/28973/.gemini/antigravity/brain/1e447fab-e7bb-49d4-9b55-d15514a92606/video_frame0.png", frame)
    print("SUCCESS")
else:
    print("FAILED TO SOLVE POSE")
