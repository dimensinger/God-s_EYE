"""Initial-state inference: A/B/C/CNN, temporal probabilities, cubie validation.

Uses the production visual modules directly; never imports run.py or temporal search.
"""
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent
MODELS = Path(os.environ.get('INITIAL_STATE_MODELS_DIR', ROOT.parent / 'models')).resolve()
ASSETS = MODELS / 'video_top16'
os.environ['GODSEYE_TOP16_ASSETS'] = str(ASSETS)
os.environ['GODSEYE_TOP16_LIBRARY'] = str(ASSETS / 'library')
os.environ['GODSEYE_TOP16_ADJUSTER'] = str(ASSETS / 'adjuster/best.pt')
os.environ['GODSEYE_CUBE_POLISH_LIBRARY'] = str(ASSETS / 'native/cube_polish.dll')
sys.path.insert(0, str(SOURCE))

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from core.pipeline.observation import FrameObservation
from core.shared.cube_model import BASE_POSITIONS, camera_matrix
from core.shared.inference_backend import InferenceBackend
from core.shared.video_reader import VideoReader
from core.module_a_detection import KeypointDetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.top16_solver import Top16GeometrySolver
from core.module_d_state.cnn_runtime import ColorCNNRuntime
from core.module_d_state.cnn_synthesizer import CNNSynthesizer

# The existing cubie validator is self-contained; load it without introducing
# the old core package into the production core namespace.
spec = importlib.util.spec_from_file_location('initial_state_cubie_validator',
    ROOT / 'God-s_EYE-color-aware-solver/core/modules/cube_corrector.py')
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)
CubeCorrector = validator.CubeCorrector

CENTERS = np.array([4, 13, 22, 31, 40, 49])
STANDARD = np.array([0, 4, 2, 1, 5, 3])
HEX = ['#FFFFFF', '#FFD500', '#009E60', '#0051BA', '#C41E3A', '#FF5800']

def rotation_permutations():
    result = []
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            rotation = np.eye(3)[:, axes] * signs
            if np.linalg.det(rotation) < 0:
                continue
            rotated = BASE_POSITIONS @ rotation.T
            distances = ((BASE_POSITIONS[:, None] - rotated[None, :]) ** 2).sum(axis=2)
            mapping = distances.argmin(axis=1)
            if len(set(mapping)) != 54 or distances[np.arange(54), mapping].max() > 1e-8:
                raise ValueError('Invalid cube rotation mapping')
            result.append(mapping)
    return result

PERMUTATIONS = rotation_permutations()

def hexahedron(colors):
    faces = {}
    for offset, face in enumerate('URFDLB'):
        rows = [[HEX[int(c)] for c in colors[offset*9+r*3:offset*9+r*3+3]] for r in range(3)]
        faces[face] = rows[::-1] if face == 'D' else rows
    return faces

class ProbabilityAccumulator:
    def __init__(self):
        self.sums = np.zeros((54, 6))
        self.counts = np.zeros(54, dtype=int)
        self.accepted = 0
        self.last_completion_attempt = -3
        self.last_completion_error = ''

    def add(self, probabilities, visible):
        probabilities = np.asarray(probabilities, float)
        visible = np.asarray(visible, bool)
        if (probabilities.shape != (54, 7) or visible.shape != (54,)
                or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
                or np.any(probabilities > 1)):
            raise ValueError('Invalid CNN observations')
        p = probabilities[:, :6]
        visible = visible & (probabilities.argmax(axis=1) < 6) & (p.max(axis=1) >= .5)
        candidates = []
        reference = self.sums / np.maximum(self.counts[:, None], 1)
        for mapping in PERMUTATIONS:
            aligned, mask = p[mapping], visible[mapping]
            center_mask = mask[CENTERS]
            # Two adjacent, confidently observed centers anchor a body-frame
            # orientation; do not invent an orientation from one face.
            if center_mask.sum() < 2:
                continue
            center_prob = aligned[CENTERS, STANDARD][center_mask]
            if np.any(center_prob < .5):
                continue
            score = float(np.log(np.maximum(center_prob, 1e-9)).mean()) * 2
            overlap = mask & (self.counts > 0)
            if overlap.any():
                score += float(np.log(np.maximum((aligned[overlap] * reference[overlap]).sum(axis=1), 1e-9)).mean())
            candidates.append((score, mapping))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates or (len(candidates) > 1 and candidates[0][0]-candidates[1][0] < .15):
            return False
        mapping = candidates[0][1]
        mask = visible[mapping]
        self.sums[mask] += p[mapping][mask]
        self.counts[mask] += 1
        self.accepted += 1
        return True

    def try_finish(self):
        if (np.count_nonzero(self.counts >= 3) < 51
                or self.accepted - self.last_completion_attempt < 3):
            return None
        self.last_completion_attempt = self.accepted
        try:
            return self.finish()
        except RuntimeError as error:
            self.last_completion_error = str(error)
            return None

    def complete_missing(self, probabilities):
        # Lock strong observations. Infer at most three remaining stickers only
        # when cubie orientation, parity and color counts give one legal answer.
        ordered = np.sort(probabilities, axis=1)
        trusted = ((self.counts >= 3) & (ordered[:, -1] >= .8)
                   & (ordered[:, -1] - ordered[:, -2] >= .25))
        missing = np.flatnonzero(~trusted)
        if len(missing) > 3 or not trusted[CENTERS].all():
            raise RuntimeError('展示覆盖不足，尚有色块需要更多可靠观测')
        colors = probabilities.argmax(axis=1)
        if not np.array_equal(colors[CENTERS], STANDARD):
            raise RuntimeError('中心颜色与标准方向不一致')
        remaining = 9 - np.bincount(colors[trusted], minlength=6)
        candidates = []
        if np.all(remaining >= 0):
            for assignment in itertools.product(range(6), repeat=len(missing)):
                if not np.array_equal(np.bincount(assignment, minlength=6), remaining):
                    continue
                if any(self.counts[i] > 0 and probabilities[i, color] < .1
                       for i, color in zip(missing, assignment)):
                    continue
                candidate = colors.copy()
                candidate[missing] = assignment
                if CubeCorrector.verify_solvable(candidate.tolist()) == 0:
                    candidates.append(candidate.tolist())
                    if len(candidates) > 1:
                        raise RuntimeError('剩余色块的合法补全不唯一，需要继续观察')
        if not candidates:
            raise RuntimeError('剩余色块无法结合观测证据完成合法补全')
        completed = candidates[0]
        raw = colors.copy()
        raw[self.counts == 0] = -1
        return dict(hexahedron_state=hexahedron(completed), final_colors=completed,
            raw_final_colors=raw.tolist(), sample_counts=self.counts.tolist(),
            inferred_indices=missing.tolist(), completion_method='unique_legal_completion',
            correction_report=dict(method='unique_legal_completion', candidate_count=1),
            accepted_frames=self.accepted,
            completion_checks=dict(coverage_ready=False, center_alignment_passed=True,
                physics_valid_after_correction=True, legal_completion_unique=True, is_complete=True))

    def finish(self):
        missing = np.flatnonzero(self.counts < 3).tolist()
        if missing:
            return self.complete_missing(self.sums / np.maximum(self.counts[:, None], 1))
        probabilities = self.sums / self.counts[:, None]
        if not np.array_equal(probabilities[CENTERS].argmax(axis=1), STANDARD):
            raise RuntimeError('中心颜色与标准方向不一致，请重新展示六面')
        costs = -np.log(np.maximum(probabilities, 1e-9))
        colors = np.empty(54, dtype=int)
        colors[CENTERS] = STANDARD
        other = np.array([i for i in range(54) if i not in CENTERS])
        slots = np.repeat(np.arange(6), 8)
        rows, cols = linear_sum_assignment(costs[other][:, slots])
        colors[other[rows]] = slots[cols]
        confidence = probabilities[np.arange(54), colors]
        corrected, report = CubeCorrector.correct(colors.tolist(), confidence,
            verbose=False, color_costs=costs, return_report=True)
        if CubeCorrector.verify_solvable(corrected) != 0:
            raise RuntimeError('识别结果未通过魔方物理合法性检查，请使用更清晰的六面展示视频')
        # Reject corrections unsupported by the model rather than claiming
        # that any physically legal state is the observed cube.
        if np.any(probabilities[np.arange(54), corrected] < .1):
            raise RuntimeError('部分色块证据不足，无法可靠确定初始状态，请重新展示')
        return dict(hexahedron_state=hexahedron(corrected), final_colors=corrected,
            raw_final_colors=colors.tolist(), sample_counts=self.counts.tolist(),
            correction_report=report, accepted_frames=self.accepted,
            completion_checks=dict(coverage_ready=True, center_alignment_passed=True,
                                   physics_valid_after_correction=True, is_complete=True))

class RecordingColorRuntime(ColorCNNRuntime):
    def predict(self, patches):
        self.last_probabilities = super().predict(patches)
        return self.last_probabilities

class StateRecognizer:
    def __init__(self):
        # ponytail: one shared visual worker, jobs serialize; use worker pools
        # only if concurrent state uploads become necessary.
        self.lock = threading.Lock()
        self.backend = None

    def recognize(self, video, session_dir, sampling, update, check_cancel):
        while not self.lock.acquire(timeout=.2):
            check_cancel()
        reader = None
        try:
            check_cancel()
            if self.backend is None:
                self.backend = InferenceBackend()
                self.detector = KeypointDetector(backend=self.backend)
                self.segmenter = YOLOCubeSegmenter(str(MODELS / 'segmentation/seg_best_edition3.pt'), conf_threshold=.1)
                self.color = RecordingColorRuntime(MODELS / 'color/small_color_cnn.onnx')
            reader = VideoReader(str(video))
            width, height = int(reader.get(3)), int(reader.get(4))
            camera_file = os.environ.get('INITIAL_STATE_CAMERA_JSON')
            if camera_file:
                K = np.asarray(json.loads(Path(camera_file).read_text(encoding='utf-8'))['K'], float)
            else:
                # Preserve the initial-state scanner's previous camera estimate.
                # The action-video pipeline's 14mm estimate belongs to its own video.
                K = camera_matrix(width, height, focal_mm=50., sensor_h_mm=24.)
            solver = Top16GeometrySolver(K, backend=self.backend)
            synthesizer = CNNSynthesizer(K, predictor=self.color)
            accumulator = ProbabilityAccumulator()
            session_dir.mkdir(parents=True, exist_ok=True)
            frame_id = 0
            skipped = {}
            passes = []
            processed = set()
            progress = .25
            result = None
            with (session_dir / 'frames.jsonl').open('w', encoding='utf-8') as log:
                stride = sampling['frame_stride']
                while stride >= 1:
                    passes.append(stride)
                    while True:
                        check_cancel()
                        ok, image = reader.read()
                        if not ok:
                            break
                        current = frame_id
                        frame_id += 1
                        if current % stride or current in processed:
                            continue
                        processed.add(current)
                        self.process_frame(current, image, K, solver, synthesizer, accumulator, skipped, log)
                        result = accumulator.try_finish()
                        if result is not None:
                            update(progress=.98, message='六面状态与合法性已确认',
                                processed_frames=frame_id,
                                covered_facelets=int((accumulator.counts >= 3).sum()),
                                skipped_frames=skipped, effective_frame_stride=stride,
                                refinement_passes=len(passes))
                            break
                        progress = max(progress, min(.95, .25+.7*frame_id/max(sampling['total_frames'], frame_id)))
                        update(progress=progress,
                            message=(f'识别六面状态：{int((accumulator.counts >= 3).sum())}/54 格已有多帧观测，已接收 {accumulator.accepted} 帧'
                                + ('，正在核对颜色与合法性' if accumulator.last_completion_error else '')),
                            processed_frames=frame_id, covered_facelets=int((accumulator.counts >= 3).sum()),
                            skipped_frames=skipped, effective_frame_stride=stride, refinement_passes=len(passes))
                    if result is not None:
                        break
                    if np.count_nonzero(accumulator.counts >= 3) >= 51:
                        try:
                            result = accumulator.finish()
                            break
                        except RuntimeError:
                            # More independent evidence may resolve ambiguous
                            # colors; never fall back to the previous model.
                            if stride == 1:
                                raise
                    elif stride == 1:
                        result = accumulator.finish()
                        break
                    # The original roughly-60-frame sample can miss short face
                    # exposures. Refine sampling, counting only new source frames.
                    stride = max(1, stride // 2)
                    reader.release()
                    reader = VideoReader(str(video))
                    frame_id = 0
                    progress = .95
                    update(progress=.95, message='部分色块覆盖不足，正在补采样展示画面...')
            check_cancel()
            result.update(model_version='D50-neck-mild-top16-CNN', beam_search=False,
                          camera_mode='calibrated' if camera_file else 'estimated_50mm',
                          skipped_frames=skipped, sampling_passes=passes, sampled_frames=len(processed))
            (session_dir / 'final_cube_state.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            return result
        except Exception:
            # A broken pipe or failed model initialization must be recoverable
            # on the next upload without reusing a half-initialized worker.
            if self.backend is not None:
                self.backend.close()
                self.backend = None
            raise
        finally:
            if reader is not None:
                reader.release()
            self.lock.release()

    def process_frame(self, current, image, K, solver, synthesizer, accumulator, skipped, log):
        obs = FrameObservation(current, image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        reason = ''
        self.detector.process(obs)
        if obs.cube_bbox is None or len(obs.centers_2d) < 2:
            reason = 'insufficient_detection'
        else:
            self.segmenter.process(obs)
            solver.process(obs)
            if not obs.pose_reliability['reliable']:
                reason = obs.pose_reliability['reason']
            elif max(abs(obs.theta1_deg), abs(obs.theta2_deg)) > 10:
                reason = 'cube_is_turning'
            elif obs.cube_mask is None:
                reason = 'missing_segmentation'
            else:
                self.color.last_probabilities = None
                synthesizer.process(obs)
                probabilities = np.zeros((54, 7))
                indices = [i for i, pixels in enumerate(obs.facelet_sample_pixels) if pixels is not None]
                if indices:
                    probabilities[indices] = self.color.last_probabilities
                if not accumulator.add(probabilities, obs.facelet_vis_mask):
                    reason = 'uncertain_orientation'
        skipped[reason] = skipped.get(reason, 0) + 1
        record = dict(frame=current, accepted=not bool(reason), reason=reason,
            covered=int((accumulator.counts >= 3).sum()),
            sample_counts=accumulator.counts.tolist(),
            angles=[obs.theta1_deg, obs.theta2_deg],
            colors=obs.colors_array,
            centers=[] if obs.centers_2d is None else obs.centers_2d.tolist(),
            pose=getattr(obs, 'pose_reliability', None))
        log.write(json.dumps(record, ensure_ascii=False) + '\n'); log.flush()
