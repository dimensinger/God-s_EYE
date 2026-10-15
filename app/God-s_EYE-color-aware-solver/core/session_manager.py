import os
import cv2
import json
import uuid
import numpy as np
from pathlib import Path
from core.types import FrameObservation
from core.pipeline import PerceptionPipeline
from core.utils.diagnostics import (
    draw_4panel_detection,
    draw_geometry_projection,
    draw_multiface_relation
)
from core.modules.color_accumulator import TemporalColorAccumulator

class VideoSessionManager:
    """Milestone 1: Offline Video Session Manager

    Extracts frames from a video, manages a session directory,
    runs the perception pipeline on the extracted frames,
    and produces diagnostics (e.g. contact sheets).
    """

    def __init__(self, pipeline: PerceptionPipeline, sessions_dir: str = "sessions"):
        self.pipeline = pipeline
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def process_video(self, video_path: str, extract_fps: float = 5.0) -> str:
        """Process a video file and return the session ID."""
        session_id = f"session_{uuid.uuid4().hex[:8]}"
        session_path = self.sessions_dir / session_id
        
        frames_dir = session_path / "frames"
        diag_dir = session_path / "diagnostics"
        
        frames_dir.mkdir(parents=True, exist_ok=True)
        diag_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video {video_path}")
            
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0:
            video_fps = 30.0 # fallback
            
        frame_interval = max(1, int(video_fps / extract_fps))
        
        frame_idx = 0
        extracted_count = 0
        observations = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx % frame_interval == 0:
                frame_bgr = frame
                frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                
                obs = FrameObservation(
                    frame_id=extracted_count,
                    image_bgr=frame_bgr,
                    image_gray=frame_gray
                )
                
                # Run pipeline
                obs = self.pipeline.process_frame(obs)
                observations.append(obs)
                
                # Save extracted frame
                frame_save_path = str(frames_dir / f"frame_{extracted_count:04d}.jpg")
                cv2.imwrite(frame_save_path, frame_bgr)
                
                # Generate diagnostics for this frame
                if obs.grade in ("A", "B", "C", "Rejected"):
                    # We can draw 4-panel for any frame where detector ran
                    draw_4panel_detection(obs, str(diag_dir / f"frame_{extracted_count:04d}_detection.jpg"))
                    
                if obs.grade in ("A", "B") and obs.rvec is not None:
                    draw_geometry_projection(obs, self.pipeline.geometry_solver.K, str(diag_dir / f"frame_{extracted_count:04d}_projection.jpg"))
                    if hasattr(obs, 'relation_hypotheses') and obs.relation_hypotheses:
                        draw_multiface_relation(obs, str(diag_dir / f"frame_{extracted_count:04d}_multiface_relation.jpg"))
                
                extracted_count += 1
                
            frame_idx += 1
            
        cap.release()
        
        # Save observations to JSON
        obs_data = []
        for obs in observations:
            obs_dict = {
                "frame_id": obs.frame_id,
                "grade": obs.grade,
                "quality_score": float(obs.quality_score) if obs.quality_score is not None else 0.0,
                "sharpness": float(obs.sharpness) if obs.sharpness is not None else 0.0,
                "visible_face_count": obs.visible_face_count,
                "quality_reason": obs.quality_reason
            }
            if obs.rvec is not None:
                obs_dict["reprojection_error"] = getattr(obs, "reprojection_error", None)
                # thetas
                obs_dict["theta1"] = getattr(obs, "theta1_deg", None)
                obs_dict["theta2"] = getattr(obs, "theta2_deg", None)
            obs_data.append(obs_dict)
            
        with open(session_path / "observations.json", "w") as f:
            json.dump(obs_data, f, indent=2)
            
        self._generate_contact_sheet(observations, diag_dir)
        
        # Milestone 5: Temporal Color Accumulation
        # Once all frames are processed, accumulate colors and solve for the final state
        accumulator = TemporalColorAccumulator()
        final_state_data = accumulator.process_session(observations)
        
        with open(session_path / "final_cube_state.json", "w") as f:
            json.dump(final_state_data, f, indent=2)
        
        return session_id

    def _generate_contact_sheet(self, observations: list, diag_dir: Path):
        """Generate a contact sheet of keyframes with their grades."""
        # Simple implementation: sort by grade and select a few examples
        # Or just draw a big image grid
        valid_obs = [o for o in observations if o.grade in ("A", "B", "C")]
        
        if not valid_obs:
            return
            
        # For simplicity, let's just save an image with text overlay for each valid frame
        # In a real scenario, this would be a large stitched image
        for obs in valid_obs:
            img = obs.image_bgr.copy()
            text = f"Frame: {obs.frame_id} Grade: {obs.grade} Score: {obs.quality_score:.2f} Faces: {obs.visible_face_count}"
            cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imwrite(str(diag_dir / f"keyframe_{obs.frame_id:04d}.jpg"), img)
class AdaptiveVideoSessionManager:
    """Adaptive Keyframe Scheduling Workflow"""

    def __init__(self, pipeline: PerceptionPipeline, sessions_dir: str = "sessions", frame_stride: int = 5):
        self.pipeline = pipeline
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.frame_stride = max(1, int(frame_stride))

    def process_video(self, video_path: str, frame_stride: int = None, progress_callback=None, cancel_callback=None) -> str:
        session_id = f"session_{uuid.uuid4().hex[:8]}"
        session_path = self.sessions_dir / session_id
        
        frames_dir = session_path / "frames"
        diag_dir = session_path / "diagnostics"
        frames_dir.mkdir(parents=True, exist_ok=True)
        diag_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_idx = 0
        extracted_count = 0
        sampled_count = 0
        observations = []
        
        accumulator = TemporalColorAccumulator()
        prev_image_gray = None
        past_keyframes_centers = []
        effective_frame_stride = self.frame_stride if frame_stride is None else max(1, int(frame_stride))

        def report_progress(stage: str, message: str, **updates):
            if progress_callback is None:
                return
            payload = {
                "stage": stage,
                "message": message,
                "frame_idx": frame_idx,
                "total_frames": total_frames,
                "sampled_frames": sampled_count,
                "keyframes": extracted_count,
                "frame_stride": effective_frame_stride,
            }
            payload.update(updates)
            try:
                progress_callback(payload)
            except Exception as exc:
                print(f"Progress callback failed: {exc}")

        def check_cancelled():
            if cancel_callback is not None and cancel_callback():
                cap.release()
                raise RuntimeError("recognition_cancelled")

        print(f"Starting adaptive processing with frame_stride={effective_frame_stride}...")
        report_progress("sampling", f"开始关键帧分析：采样间隔 {effective_frame_stride}")
        while True:
            check_cancelled()
            ret, frame = cap.read()
            if not ret:
                break

            # --- Level--1 Temporal Sampling ---
            # Keep the expensive L0/L1/L2 stack on a sparse, deterministic frame stream.
            if frame_idx % effective_frame_stride != 0:
                frame_idx += 1
                continue

            sampled_count += 1
            check_cancelled()
            report_progress("frame", f"分析视频帧 {frame_idx + 1}/{total_frames or '?'}")
            frame_bgr = frame
            frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            
            obs = FrameObservation(
                frame_id=frame_idx,
                image_bgr=frame_bgr,
                image_gray=frame_gray
            )
            
            # --- Level-0 Evaluation ---
            passed_l0 = self.pipeline.quality_selector.evaluate_level_0(obs, prev_image_gray)
            if not passed_l0:
                frame_idx += 1
                continue
                
            prev_image_gray = frame_gray.copy()
            
            # --- Level-1 Evaluation ---
            self.pipeline.detector.process(obs)
            self.pipeline.hand_segmenter.process(obs)
            bbox_conf = 1.0 if obs.cube_bbox is not None else 0.0
            passed_l1 = self.pipeline.quality_selector.evaluate_level_1(obs, bbox_conf, past_keyframes_centers)
            
            if not passed_l1 or obs.value_score < 0.3:
                frame_idx += 1
                continue

            if (obs.visible_face_count or 0) < 2:
                print(f"L1 rejected frame {frame_idx}: single_face_no_pose")
                frame_idx += 1
                continue
            
            # --- Level-2 Evaluation ---
            if (obs.visible_face_count or 0) < 2:
                print(f"L2 skipped frame {frame_idx}: single_face")
                frame_idx += 1
                continue

            self.pipeline.geometry_solver.process(obs)
            if obs.rvec is None or obs.tvec is None:
                print(f"L2 rejected frame {frame_idx}: pose_failed")
                frame_idx += 1
                continue

            self.pipeline.relation_tracker.process(obs)
            self.pipeline.grid_sampler.process(obs)
            sampled_facelets = 0
            if obs.facelet_vis_mask is not None:
                sampled_facelets = int(obs.facelet_vis_mask.sum())
            if sampled_facelets == 0:
                print(f"L2 rejected frame {frame_idx}: no_facelet_samples")
                frame_idx += 1
                continue
            
            accumulator.add_observation(obs)
            if obs.centers_2d is not None:
                past_keyframes_centers.append(obs.centers_2d.copy())
                # Keep only last 5
                if len(past_keyframes_centers) > 5:
                    past_keyframes_centers.pop(0)
            observations.append(obs)
            
            # Save extracted frame
            frame_save_path = str(frames_dir / f"frame_{extracted_count:04d}.jpg")
            cv2.imwrite(frame_save_path, frame_bgr)
            
            if obs.grade in ("A", "B", "C"):
                draw_4panel_detection(obs, str(diag_dir / f"frame_{extracted_count:04d}_detection.jpg"))
            if obs.grade in ("A", "B") and obs.rvec is not None:
                draw_geometry_projection(obs, self.pipeline.geometry_solver.K, str(diag_dir / f"frame_{extracted_count:04d}_projection.jpg"))
            
            extracted_count += 1
            print(f"Keyframe {extracted_count} processed from frame {frame_idx}. Score: {obs.value_score:.2f}")
            check_cancelled()
            report_progress(
                "keyframe",
                f"已提取关键帧 {extracted_count}",
                value_score=float(obs.value_score or 0),
                visible_face_count=int(obs.visible_face_count or 0),
            )
            
            # --- Early Stopping ---
            if accumulator.is_complete():
                print(f"Early stopping triggered at frame {frame_idx}!")
                report_progress("complete", "关键帧覆盖已满足，正在生成结果")
                break
            completion_status = getattr(accumulator, "last_completion_status", {})
            if completion_status.get("coverage_ready"):
                print(
                    "Completion gate waiting: "
                    f"centers={completion_status.get('center_alignment_passed')} "
                    f"physics={completion_status.get('physics_valid_after_correction')} "
                    f"min_samples={completion_status.get('min_sample_count')}"
                )
                
            frame_idx += 1
            
        cap.release()
        
        # Save observations
        obs_data = []
        for o in observations:
            obs_dict = {
                "frame_id": o.frame_id,
                "grade": o.grade,
                "quality_score": float(o.quality_score) if o.quality_score else 0.0,
                "value_score": float(o.value_score) if o.value_score else 0.0,
                "novelty_score": float(o.novelty_score) if o.novelty_score else 0.0,
                "sharpness": float(o.sharpness) if o.sharpness else 0.0,
                "visible_face_count": o.visible_face_count
            }
            obs_data.append(obs_dict)
            
        with open(session_path / "observations.json", "w") as f:
            json.dump(obs_data, f, indent=2)
            
        self._generate_contact_sheet(observations, diag_dir)
        
        final_state_data = accumulator.final_state_data
        if final_state_data is None:
            # Fallback if loop ended before complete
            final_state_data = accumulator.process_current_state()
            
        with open(session_path / "final_cube_state.json", "w") as f:
            json.dump(final_state_data, f, indent=2)
            
        return session_id

    def _generate_contact_sheet(self, observations: list, diag_dir: Path):
        valid_obs = [o for o in observations if o.grade in ("A", "B", "C")]
        if not valid_obs: return
        for obs in valid_obs:
            img = obs.image_bgr.copy()
            val = obs.value_score if obs.value_score else 0
            text = f"Frm:{obs.frame_id} Grd:{obs.grade} Val:{val:.2f} Face:{obs.visible_face_count}"
            cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imwrite(str(diag_dir / f"keyframe_{obs.frame_id:04d}.jpg"), img)
