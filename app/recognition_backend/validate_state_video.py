"""Run the actual initial-state models and compare an optional known scan."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recognition_backend.web_app import compute_frame_stride
from recognition_backend.state_runtime import StateRecognizer

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    parser.add_argument('--sample', choices=['01', '02'])
    parser.add_argument('--samples', type=int, default=60)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runtime = StateRecognizer()
    def update(**data):
        if data.get('processed_frames', 0) % 5 == 0:
            print(json.dumps(data, ensure_ascii=False), flush=True)
    try:
        result = runtime.recognize(args.video, args.output,
            compute_frame_stride(args.video, target_samples=args.samples), update, lambda: None)
        if args.sample:
            expected_path = ROOT / 'tests/fixtures' / f'state{args.sample}.json'
            expected = json.loads(expected_path.read_text(encoding='utf-8'))['hexahedron_state']
            actual = result['hexahedron_state']
            correct = sum(actual[face][row][col] == expected[face][row][col]
                          for face in 'URFDLB' for row in range(3) for col in range(3))
            accuracy = dict(correct_stickers=correct, total_stickers=54, all_correct=correct == 54)
            result['validation'] = accuracy
            (args.output / 'validation.json').write_text(json.dumps(accuracy, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps(accuracy, ensure_ascii=False), flush=True)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        if runtime.backend is not None:
            runtime.backend.close()
