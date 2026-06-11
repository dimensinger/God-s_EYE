import cv2
import numpy as np
from core.types import FrameObservation


class FrameQualitySelector:
    """Milestone 1: Frame Quality Selector

    Calculates a quality score for an extracted frame based on sharpness,
    YOLO bounding box confidence, mask area, and keypoint visibility.
    Categorizes the frame into A-grade (3 faces), B-grade (2 faces),
    C-grade (1 face), or Rejected.
    """

    def __init__(
        self,
        min_sharpness=5.0,
        min_bbox_conf=0.75,
        min_mask_area_ratio=0.02,
        max_blur_score=100.0,
        min_pose_centers=1,
        min_keyframe_novelty=6.0,
        min_adaptive_value=0.30,
    ):
        self.min_sharpness = min_sharpness
        self.min_bbox_conf = min_bbox_conf
        self.min_mask_area_ratio = min_mask_area_ratio
        self.max_blur_score = max_blur_score
        self.min_pose_centers = min_pose_centers
        self.min_keyframe_novelty = min_keyframe_novelty
        self.min_adaptive_value = min_adaptive_value

    def calculate_sharpness(self, image_gray: np.ndarray, bbox=None) -> float:
        """Calculate variance of Laplacian as a measure of sharpness.
        
        If a bbox (x, y, w, h) is provided, only compute within that ROI
        to avoid dilution by large featureless backgrounds in phone videos.
        """
        if bbox is not None:
            x, y, w, h = bbox
            roi = image_gray[y:y+h, x:x+w]
            if roi.size > 0:
                return cv2.Laplacian(roi, cv2.CV_64F).var()
        return cv2.Laplacian(image_gray, cv2.CV_64F).var()

    def evaluate_level_0(self, obs: FrameObservation, prev_image_gray: np.ndarray = None, bbox=None) -> bool:
        obs.sharpness = self.calculate_sharpness(obs.image_gray, bbox)
        if obs.sharpness < self.min_sharpness:
            self._reject(obs, "blurry")
            return False
        if prev_image_gray is not None:
            # Fast motion diff calculation
            # To save time, just resize to small and calculate MSE
            curr_small = cv2.resize(obs.image_gray, (64, 64))
            prev_small = cv2.resize(prev_image_gray, (64, 64))
            obs.motion_score = float(np.mean((curr_small.astype(np.float32) - prev_small.astype(np.float32)) ** 2))
            if obs.motion_score < 20.0:
                self._reject(obs, "duplicate")
                return False
        return True

    def evaluate_level_1(self, obs: FrameObservation, bbox_conf: float, past_keyframes_centers: list) -> bool:
        # Evaluate mask area
        h, w = obs.image_gray.shape
        img_area = h * w
        mask_area = 0
        if obs.cube_mask is not None:
            mask_area = np.count_nonzero(obs.cube_mask)
        
        if mask_area / img_area < self.min_mask_area_ratio:
            self._reject(obs, "cube_too_small")
            return False
            
        centers = len(obs.centers_2d) if obs.centers_2d is not None else 0
        corners = len(obs.corners_2d) if obs.corners_2d is not None else 0
        
        obs.visible_center_count = centers
        obs.visible_corner_count = corners
        
        visible_faces = min(3, centers)
        if visible_faces == 0:
            if corners >= 4:
                visible_faces = 1
            else:
                self._reject(obs, "no_faces_detected")
                return False
        obs.visible_face_count = visible_faces

        if centers < self.min_pose_centers and corners < 4:
            self._reject(obs, "insufficient_pose_evidence")
            return False

        # Novelty score: Distance to previous keyframes
        obs.novelty_score = 100.0
        if obs.centers_2d is not None and len(past_keyframes_centers) > 0:
            min_dist = float('inf')
            for past_centers in past_keyframes_centers:
                # Simple heuristic: compare average center position
                curr_mean = np.mean(obs.centers_2d, axis=0)
                past_mean = np.mean(past_centers, axis=0)
                dist = np.linalg.norm(curr_mean - past_mean)
                if dist < min_dist:
                    min_dist = dist
            obs.novelty_score = float(min_dist)
            if obs.novelty_score < self.min_keyframe_novelty:
                self._reject(obs, "low_novelty")
                return False

        norm_sharpness = min(1.0, obs.sharpness / 1000.0)
        norm_mask_area = min(1.0, (mask_area / img_area) / 0.15)
        keypoint_score = min(1.0, (centers * 0.5 + corners * 0.1))
        norm_novelty = min(1.0, obs.novelty_score / 100.0)
        
        obs.value_score = (
            0.20 * norm_sharpness +
            0.20 * bbox_conf +
            0.20 * norm_mask_area +
            0.20 * keypoint_score +
            0.20 * norm_novelty
        )
        obs.quality_score = obs.value_score  # Backwards compatibility

        if obs.value_score < self.min_adaptive_value:
            self._reject(obs, "low_value_score")
            return False

        if visible_faces == 3:
            obs.grade = "A"
            obs.quality_reason = "Three faces visible"
        elif visible_faces == 2:
            obs.grade = "B"
            obs.quality_reason = "Two faces visible"
        elif visible_faces == 1:
            obs.grade = "C"
            obs.quality_reason = "One face visible"
        else:
            self._reject(obs, "unknown_geometry")
            return False
        return True

    def process(self, obs: FrameObservation, bbox_conf: float = 0.0) -> None:
        """Evaluate the quality of the frame and assign a grade to obs."""
        obs.sharpness = self.calculate_sharpness(obs.image_gray, obs.cube_bbox)

        # Baseline rejection checks
        if obs.sharpness < self.min_sharpness:
            self._reject(obs, "blurry")
            return

        if obs.cube_bbox is None or bbox_conf < self.min_bbox_conf:
            self._reject(obs, "low_bbox_confidence or missing bbox")
            return

        h, w = obs.image_gray.shape
        img_area = h * w
        
        mask_area = 0
        if obs.cube_mask is not None:
            mask_area = np.count_nonzero(obs.cube_mask)
        
        if mask_area / img_area < self.min_mask_area_ratio:
            self._reject(obs, "cube_too_small")
            return
            
        centers = len(obs.centers_2d) if obs.centers_2d is not None else 0
        corners = len(obs.corners_2d) if obs.corners_2d is not None else 0
        
        obs.visible_center_count = centers
        obs.visible_corner_count = corners

        # Determine number of visible faces based on center points
        # Usually, each visible face should have 1 center detected.
        # But occlusion or misdetection might change this.
        # Max faces we can see is 3.
        visible_faces = min(3, centers)
        
        if visible_faces == 0:
            # Fallback to bbox aspect ratio or corners if centers are completely occluded
            if corners >= 4:
                visible_faces = 1
            else:
                self._reject(obs, "no_faces_detected")
                return

        obs.visible_face_count = visible_faces

        # Calculate a composite quality score
        # Normalize sharpness assuming typical range [0, 1000]
        norm_sharpness = min(1.0, obs.sharpness / 1000.0)
        norm_mask_area = min(1.0, (mask_area / img_area) / 0.15) # Assume 15% is optimal
        keypoint_score = min(1.0, (centers * 0.5 + corners * 0.1))
        
        score = (
            0.30 * norm_sharpness +
            0.20 * bbox_conf +
            0.20 * norm_mask_area +
            0.30 * keypoint_score
        )
        obs.quality_score = score

        # Assign Grade
        if visible_faces == 3:
            obs.grade = "A"
            obs.quality_reason = "Three faces visible, clear"
        elif visible_faces == 2:
            obs.grade = "B"
            obs.quality_reason = "Two faces visible, clear"
        elif visible_faces == 1:
            obs.grade = "C"
            obs.quality_reason = "One face visible, clear (supplemental)"
        else:
            self._reject(obs, "unknown_geometry")

    def _reject(self, obs: FrameObservation, reason: str):
        obs.grade = "Rejected"
        obs.quality_score = 0.0
        obs.quality_reason = reason
        obs.visible_face_count = 0
        obs.visible_center_count = 0
        obs.visible_corner_count = 0
