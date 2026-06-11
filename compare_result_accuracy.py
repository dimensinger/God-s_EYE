import argparse
import json
from pathlib import Path

from run_sample_accuracy import EXPECTED_BY_SAMPLE, FACE_ORDER, compare_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_json", help="Path to an app_sessions/results/*.json file")
    parser.add_argument("--sample", choices=sorted(EXPECTED_BY_SAMPLE), required=True)
    args = parser.parse_args()

    path = Path(args.result_json)
    payload = json.loads(path.read_text(encoding="utf-8"))
    final_state = payload.get("final_state", payload)
    accuracy = compare_state(final_state, EXPECTED_BY_SAMPLE[args.sample])

    print(f"RESULT={path}")
    print(f"SAMPLE={args.sample}")
    print(f"ACCURACY={accuracy['correct']}/{accuracy['total']} {accuracy['accuracy']:.2%}")
    for face in FACE_ORDER:
        score = accuracy["per_face"][face]
        print(f"{face}: {score['correct']}/{score['total']}")
    if accuracy["mismatches"]:
        print("MISMATCHES:")
        for item in accuracy["mismatches"]:
            print(f"  {item['facelet']}: got={item['got']} expected={item['expected']}")

    checks = final_state.get("completion_checks")
    if checks:
        print(f"COMPLETION={json.dumps(checks, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
