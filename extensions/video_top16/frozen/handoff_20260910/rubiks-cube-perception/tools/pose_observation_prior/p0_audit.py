"""Build the P0 fidelity and source-inventory audit records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> dict[str, dict]:
    return {
        row["frame_key"]: row
        for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
        if row
    }


def compare_fidelity(frozen_path: Path, rerun_path: Path) -> dict:
    frozen, rerun = read_jsonl(frozen_path), read_jsonl(rerun_path)
    rows = []
    for key, new in rerun.items():
        old = frozen[key]
        nc, oc = new["candidates"], old["candidates"]
        max_error = 0.0
        for left, right in zip(nc, oc):
            for field in ("rvec", "tvec"):
                max_error = max(max_error, *(abs(a - b) for a, b in zip(left[field], right[field])))
            for field in ("theta1_deg", "theta2_deg", "point_cost"):
                max_error = max(max_error, abs(left[field] - right[field]))
        rows.append({
            "frame_key": key,
            "candidate_count_equal": len(nc) == len(oc),
            "candidate_ids_and_order_equal": [c["candidate_id"] for c in nc]
            == [c["candidate_id"] for c in oc],
            "max_abs_geometry_error": max_error,
            "empty_slots_equal": new["empty_slots"] == old["empty_slots"],
        })
    return {
        "frozen": str(frozen_path),
        "rerun": str(rerun_path),
        "tolerance": {"candidate_id_and_order": "exact", "geometry_abs": 0.0},
        "frames": rows,
        "all_exact": len(rows) == 8 and all(
            r["candidate_count_equal"]
            and r["candidate_ids_and_order_equal"]
            and r["max_abs_geometry_error"] == 0.0
            and r["empty_slots_equal"]
            for r in rows
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--rerun", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_fidelity(args.frozen, args.rerun)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_exact": report["all_exact"], "frames": len(report["frames"])}))
    return 0 if report["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
