"""Freeze the 3059-frame inventory and exposure/video provenance on workstation_2."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/AI_code/GodsEye_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    data = root / "artifacts/a192_accuracy_speed_kptr1/r320_h11_p95_50ms_20260919_run001/data320"
    unified = root / "figures/cube_cpu_20260911/source_v2/data/unified_manifest.jsonl"
    source_rows = read_jsonl(data / "train_metadata.jsonl") + read_jsonl(data / "val_metadata.jsonl")
    real = [row for row in source_rows if "/real_" in row["source_image"]]
    by_source = defaultdict(list)
    for row in real:
        by_source[row["source_image"]].append(row)
    by_sha = {}
    for row in read_jsonl(unified):
        digest = row.get("image", {}).get("sha256")
        if digest:
            by_sha[digest] = row
    frames = []
    for source, rows in sorted(by_source.items()):
        digest = rows[0]["native_preparation"]["source_sha256"]
        lineage = by_sha.get(digest)
        original_splits = sorted({row["split"] for row in rows})
        exposure = "TRAIN_EXACT" if "train" in original_splits else "CHECKPOINT_SELECTION_VAL"
        frames.append({
            "frame_id": digest[:24], "source": source, "source_sha256": digest,
            "legacy_split": original_splits, "train_exposure": exposure,
            "training_roi_count": len(rows),
            "video_id": str(lineage["video_id"]) if lineage and lineage.get("video_id") is not None else None,
            "source_manifest_match": bool(lineage),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in frames), encoding="utf-8")
    print(json.dumps({"frames": len(frames), "with_video_id": sum(r["video_id"] is not None for r in frames),
                      "train_exact": sum(r["train_exposure"] == "TRAIN_EXACT" for r in frames),
                      "checkpoint_selection_val": sum(r["train_exposure"] == "CHECKPOINT_SELECTION_VAL" for r in frames)},
                     ensure_ascii=False))
    return 0 if len(frames) == 3059 else 2


if __name__ == "__main__":
    raise SystemExit(main())
