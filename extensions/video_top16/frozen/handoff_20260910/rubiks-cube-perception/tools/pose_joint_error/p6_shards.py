from __future__ import annotations
import argparse
import json
from pathlib import Path


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in values:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(input_path, output_dir, count):
    values = rows(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for shard in range(count):
        selected = [row for index, row in enumerate(values) if index % count == shard]
        path = output_dir / ("input_shard%d.jsonl" % shard)
        write_rows(path, selected)
        manifest.append({
            "shard": shard, "rows": len(selected), "path": str(path),
            "frame_keys": [r["frame_key"] for r in selected],
        })
    doc = {
        "source": str(Path(input_path)),
        "source_rows": len(values),
        "strategy": "round_robin_by_original_index",
        "shards": manifest,
    }
    (output_dir / "shard_manifest.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source_rows": len(values), "shards": [x["rows"] for x in manifest]}))


def merge(input_path, solve_root, output_path, count):
    original = rows(input_path)
    by_key = {}
    duplicates = []
    for shard in range(count):
        path = Path(solve_root) / ("shard%d" % shard) / "predictions.jsonl"
        for row in rows(path):
            key = row["frame_key"]
            if key in by_key:
                duplicates.append(key)
            by_key[key] = row
    keys = [r["frame_key"] for r in original]
    missing = [k for k in keys if k not in by_key]
    extra = sorted(set(by_key) - set(keys))
    if duplicates or missing or extra:
        raise RuntimeError({
            "duplicates": duplicates[:10], "missing": missing[:10], "extra": extra[:10]})
    merged = [by_key[k] for k in keys]
    write_rows(output_path, merged)
    status = {}
    for row in merged:
        status[row["status"]] = status.get(row["status"], 0) + 1
    summary = {
        "rows": len(merged), "status_counts": status,
        "empty_slots_total": sum(int(r.get("empty_slots", 0)) for r in merged),
        "frame_order_matches_source": True,
        "duplicates": 0, "missing": 0, "extra": 0,
    }
    Path(output_path).with_name("merge_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--input", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--shards", type=int, default=4)
    m = sub.add_parser("merge")
    m.add_argument("--input", required=True)
    m.add_argument("--solve-root", required=True)
    m.add_argument("--output", required=True)
    m.add_argument("--shards", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "prepare":
        prepare(args.input, args.output_dir, args.shards)
    else:
        merge(args.input, args.solve_root, args.output, args.shards)


if __name__ == "__main__":
    main()
