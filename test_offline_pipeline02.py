import sys
import cv2
import numpy as np
from pathlib import Path

# Add project root to sys.path so core can be imported
sys.path.append("d:/魔方打乱识别/God-s_EYE-color-aware-solver")

from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.quality_selector import FrameQualitySelector
from core.modules.relation_tracker import MultiFaceRelationTracker
from core.modules.geometry_solver import PnPGeometrySolver
from core.modules.grid_sampler import StickerGridSampler
from core.session_manager import AdaptiveVideoSessionManager
from core.pipeline import PerceptionPipeline
from core.utils.cube_model import camera_matrix

def main():
    video_path = "d:/魔方打乱识别/test video/测试样本02.mp4"
    
    print("Loading models...")
    detector = YOLODetector("d:/魔方打乱识别/models/models/keypoint_detection/keydetection.pt")
    hand_segmenter = YOLOCubeSegmenter("d:/魔方打乱识别/models/models/segmentation/seg_best.pt")
    quality_selector = FrameQualitySelector()
    relation_tracker = MultiFaceRelationTracker()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        return
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Failed to read the first frame.")
        return
        
    h, w = frame.shape[:2]
    K = camera_matrix(w, h)
    print(f"Video resolution: {w}x{h}. Initialized camera matrix.")
    
    geometry_solver = PnPGeometrySolver(camera_matrix=K)
    grid_sampler = StickerGridSampler(K=K)
    
    pipeline = PerceptionPipeline(
        detector=detector,
        hand_segmenter=hand_segmenter,
        quality_selector=quality_selector,
        relation_tracker=relation_tracker,
        geometry_solver=geometry_solver,
        grid_sampler=grid_sampler
    )
    
    session_manager = AdaptiveVideoSessionManager(pipeline, sessions_dir="d:/魔方打乱识别/test_sessions")
    
    print(f"Starting processing of {video_path} at 5 fps. This may take a few minutes...")
    session_id = session_manager.process_video(video_path)
    print(f"Finished! Session saved to: d:/魔方打乱识别/test_sessions/{session_id}")

if __name__ == '__main__':
    main()
