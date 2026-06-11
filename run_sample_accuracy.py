import json
import sys
import time
import argparse
from pathlib import Path

sys.path.append(r"d:/魔方打乱识别/God-s_EYE-color-aware-solver")


EXPECTED_BY_SAMPLE = {
    "01": {
        "U": [
            ["#009E60", "#FFFFFF", "#FFFFFF"],
            ["#009E60", "#FFFFFF", "#FFFFFF"],
            ["#C41E3A", "#FFFFFF", "#FFFFFF"],
        ],
        "L": [
            ["#FF5800", "#FF5800", "#009E60"],
            ["#FF5800", "#FF5800", "#009E60"],
            ["#FF5800", "#FF5800", "#009E60"],
        ],
        "F": [
            ["#FFD500", "#009E60", "#009E60"],
            ["#FFD500", "#009E60", "#009E60"],
            ["#FFD500", "#C41E3A", "#C41E3A"],
        ],
        "R": [
            ["#C41E3A", "#C41E3A", "#C41E3A"],
            ["#C41E3A", "#C41E3A", "#C41E3A"],
            ["#0051BA", "#0051BA", "#0051BA"],
        ],
        "B": [
            ["#0051BA", "#0051BA", "#FFFFFF"],
            ["#0051BA", "#0051BA", "#FFFFFF"],
            ["#FF5800", "#FF5800", "#FFFFFF"],
        ],
        "D": [
            ["#FF5800", "#FFD500", "#FFD500"],
            ["#0051BA", "#FFD500", "#FFD500"],
            ["#0051BA", "#FFD500", "#FFD500"],
        ],
    },
    "02": {
        "U": [
            ["#0051BA", "#0051BA", "#0051BA"],
            ["#FFFFFF", "#FFFFFF", "#FFFFFF"],
            ["#009E60", "#009E60", "#C41E3A"],
        ],
        "L": [
            ["#FFD500", "#0051BA", "#FFFFFF"],
            ["#FF5800", "#FF5800", "#009E60"],
            ["#FF5800", "#FF5800", "#009E60"],
        ],
        "F": [
            ["#FF5800", "#FF5800", "#FFFFFF"],
            ["#FFD500", "#009E60", "#FFFFFF"],
            ["#FFD500", "#C41E3A", "#C41E3A"],
        ],
        "R": [
            ["#009E60", "#009E60", "#FFFFFF"],
            ["#C41E3A", "#C41E3A", "#C41E3A"],
            ["#FFD500", "#0051BA", "#0051BA"],
        ],
        "B": [
            ["#C41E3A", "#C41E3A", "#C41E3A"],
            ["#FFD500", "#0051BA", "#FFFFFF"],
            ["#FF5800", "#FF5800", "#FFFFFF"],
        ],
        "D": [
            ["#FF5800", "#009E60", "#009E60"],
            ["#0051BA", "#FFD500", "#FFD500"],
            ["#0051BA", "#FFD500", "#FFD500"],
        ],
    },
}
VIDEO_BY_SAMPLE = {
    "01": r"d:/魔方打乱识别/test video/测试样本.mp4",
    "02": r"d:/魔方打乱识别/test video/测试样本02.mp4",
}
FACE_ORDER = ["U", "L", "F", "R", "B", "D"]
FRAME_STRIDE = 5


def compare_state(state, expected_hex):
    hexa = state.get("hexahedron_state", {})
    correct = 0
    total = 0
    per_face = {}
    mismatches = []

    for face in FACE_ORDER:
        got_face = hexa.get(face)
        expected_face = expected_hex[face]
        face_correct = 0
        for r in range(3):
            for c in range(3):
                total += 1
                got = got_face[r][c].upper() if got_face else None
                expected = expected_face[r][c].upper()
                if got == expected:
                    correct += 1
                    face_correct += 1
                else:
                    mismatches.append(
                        {"facelet": f"{face}[{r}][{c}]", "got": got, "expected": expected}
                    )
        per_face[face] = {"correct": face_correct, "total": 9}

    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "per_face": per_face,
        "mismatches": mismatches,
    }


def main():
    import cv2

    from core.modules.color_accumulator import TemporalColorAccumulator
    from core.modules.detector_yolo import YOLODetector
    from core.modules.geometry_solver import PnPGeometrySolver
    from core.modules.grid_sampler import StickerGridSampler
    from core.modules.quality_selector import FrameQualitySelector
    from core.modules.relation_tracker import MultiFaceRelationTracker
    from core.modules.segmenter_hand import YOLOCubeSegmenter
    from core.types import FrameObservation
    from core.utils.cube_model import camera_matrix

    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", choices=sorted(EXPECTED_BY_SAMPLE), default="01")
    parser.add_argument("--frame-stride", type=int, default=FRAME_STRIDE)
    args = parser.parse_args()

    video_path = VIDEO_BY_SAMPLE[args.sample]
    expected_hex = EXPECTED_BY_SAMPLE[args.sample]
    output_dir = Path(r"d:/魔方打乱识别/God-s_EYE-color-aware-solver/sessions_codex")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading models...", flush=True)
    detector = YOLODetector(r"d:/魔方打乱识别/models/models/keypoint_detection/keydetection.pt")
    segmenter = YOLOCubeSegmenter(r"d:/魔方打乱识别/models/models/segmentation/seg_best.pt")
    quality = FrameQualitySelector()
    tracker = MultiFaceRelationTracker()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read the first frame.")

    h, w = first_frame.shape[:2]
    K = camera_matrix(w, h)
    geometry = PnPGeometrySolver(camera_matrix=K)
    sampler = StickerGridSampler(K=K)
    accumulator = TemporalColorAccumulator()

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    prev_gray = None
    past_centers = []
    observations = []
    frame_idx = 0
    keyframes = 0
    started = time.time()

    frame_stride = max(1, int(args.frame_stride))
    print(
        f"Processing sample={args.sample} without diagnostics, frame_stride={frame_stride}...",
        flush=True,
    )
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video ended.", flush=True)
            break

        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        obs = FrameObservation(frame_id=frame_idx, image_bgr=frame, image_gray=gray)

        if not quality.evaluate_level_0(obs, prev_gray):
            frame_idx += 1
            continue

        prev_gray = gray.copy()
        detector.process(obs)
        segmenter.process(obs)

        bbox_conf = 1.0 if obs.cube_bbox is not None else 0.0
        if not quality.evaluate_level_1(obs, bbox_conf, past_centers) or obs.value_score < 0.3:
            frame_idx += 1
            continue

        if obs.centers_2d is not None:
            past_centers.append(obs.centers_2d.copy())
            if len(past_centers) > 5:
                past_centers.pop(0)

        geometry.process(obs)
        tracker.process(obs)
        sampler.process(obs)
        accumulator.add_observation(obs)
        observations.append(obs)
        keyframes += 1

        if keyframes <= 5 or keyframes % 10 == 0:
            elapsed = time.time() - started
            print(
                f"keyframes={keyframes} frame={frame_idx} "
                f"grade={obs.grade} elapsed={elapsed:.1f}s "
                f"status={accumulator.last_completion_status}",
                flush=True,
            )

        if accumulator.is_complete():
            print(f"Early stop at frame={frame_idx} keyframes={keyframes}", flush=True)
            break

        if accumulator.last_completion_status.get("coverage_ready"):
            print(f"gate_wait frame={frame_idx} status={accumulator.last_completion_status}", flush=True)

        frame_idx += 1

    cap.release()

    final_state = accumulator.final_state_data or accumulator.process_current_state()
    accuracy = compare_state(final_state, expected_hex)
    payload = {
        "sample": args.sample,
        "video_path": video_path,
        "frame_stride": frame_stride,
        "processed_frames": frame_idx + 1,
        "keyframes": keyframes,
        "completion_status": accumulator.last_completion_status,
        "accuracy": accuracy,
        "final_state": final_state,
    }

    out_path = output_dir / f"sample_accuracy_{int(time.time())}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"RESULT_PATH={out_path}", flush=True)
    print(f"ACCURACY={accuracy['correct']}/{accuracy['total']} {accuracy['accuracy']:.2%}", flush=True)
    print(f"PER_FACE={accuracy['per_face']}", flush=True)
    print(f"COMPLETION={final_state.get('completion_checks')}", flush=True)
    print(f"CENTERS={final_state.get('center_alignment')}", flush=True)


if __name__ == "__main__":
    main()
