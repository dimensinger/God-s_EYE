class AdaptiveVideoSessionManager:
    """Adaptive Keyframe Scheduling Workflow"""

    def __init__(self, pipeline: PerceptionPipeline, sessions_dir: str = "sessions"):
        self.pipeline = pipeline
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def process_video(self, video_path: str) -> str:
        session_id = f"session_{uuid.uuid4().hex[:8]}"
        session_path = self.sessions_dir / session_id
        
        frames_dir = session_path / "frames"
        diag_dir = session_path / "diagnostics"
        frames_dir.mkdir(parents=True, exist_ok=True)
        diag_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video {video_path}")
            
        frame_idx = 0
        extracted_count = 0
        observations = []
        
        accumulator = TemporalColorAccumulator()
        prev_image_gray = None
        past_keyframes_centers = []
        
        print("Starting adaptive processing...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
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
                
            if obs.centers_2d is not None:
                past_keyframes_centers.append(obs.centers_2d.copy())
                # Keep only last 5
                if len(past_keyframes_centers) > 5:
                    past_keyframes_centers.pop(0)
            
            # --- Level-2 Evaluation ---
            self.pipeline.geometry_solver.process(obs)
            self.pipeline.relation_tracker.process(obs)
            self.pipeline.grid_sampler.process(obs)
            
            accumulator.add_observation(obs)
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
            
            # --- Early Stopping ---
            if accumulator.is_complete():
                print(f"Early stopping triggered at frame {frame_idx}!")
                break
                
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
