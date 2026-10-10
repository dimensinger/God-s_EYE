"""Read-only audit for an already written ranked-candidate run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .statistics import write_json


def _first_rank(row, key):
    ranks = [int(candidate["rank"]) for candidate in row.get("candidates", ())
             if candidate.get("white_score", {}).get(key, False)]
    return min(ranks) if ranks else None


def audit_rows(rows, limits=(1, 5, 16, 32, 64)):
    """Summarize native and conservative decisions without re-solving/scoring."""
    result = {"frames": len(rows), "limits": list(limits), "metrics": {}}
    for name, score_key in (("native", "pass"),
                            ("conservative", "conservative_pass")):
        first = [_first_rank(row, score_key) for row in rows]
        result["metrics"][name] = {
            f"top{k}_pass": sum(rank is not None and rank <= k for rank in first)
            for k in limits
        }
        result["metrics"][name]["first_passing_ranks"] = {
            str(row["scene_id"]): rank for row, rank in zip(rows, first)
            if rank is not None
        }
    result["selection_evidence"] = {
        "preselection_pool_scored": False,
        "reason": "legacy rows retain only emitted candidates; refined_count is a count, not a scored pool",
        "output_candidate_count": {
            str(row["scene_id"]): len(row.get("candidates", ())) for row in rows
        },
        "refined_count": {
            str(row["scene_id"]): row.get("solver", {}).get("refined_count") for row in rows
        },
    }
    result["threshold_sensitive_scene_ids"] = [
        int(row["scene_id"]) for row in rows
        if any(candidate.get("white_score", {}).get("threshold_sensitive", False)
               for candidate in row.get("candidates", ()))
    ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True,
                        help="existing run directory containing rows.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows_path = args.input / "rows.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "audit.json", audit_rows(rows))
    write_json(args.output / "status.json", {"state": "COMPLETE", "source": str(args.input)})


if __name__ == "__main__":
    main()
