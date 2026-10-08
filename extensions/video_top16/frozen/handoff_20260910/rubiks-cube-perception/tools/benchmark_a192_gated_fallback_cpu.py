#!/usr/bin/env python3
"""Three-pass alternating CPU benchmark for A192 and frozen G0 fallback rules."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.perception.a192_fallback_gate import rule_accept, summarize_a192_features, validate_rule
from tools.benchmark_aligned_roi_pipeline_cpu import compile_graph, decode as decode_yolo, invoke, letterbox, restore_boxes
from tools.evaluate_a192_points_cpu import predict_a192, predict_n384_points, score, aggregate
from tools.evaluate_cube_cascade import ImageReader, percentiles


def predict_boxes(frame, request, confidence: float, nms_iou: float, size: int):
    tensor, transform = letterbox(frame, (size, size))
    raw = invoke(request, tensor)
    boxes, classes, scores = decode_yolo(raw, confidence, nms_iou)
    keep = classes == 0
    boxes = restore_boxes(boxes[keep], transform, frame.shape[:2])
    scores = scores[keep]
    order = np.argsort(-scores, kind="stable")[:16]
    return boxes[order], scores[order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--locator-xml", type=Path, required=True)
    parser.add_argument("--n384-xml", type=Path, required=True)
    parser.add_argument("--a192-xml", type=Path, required=True)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--a-center-threshold", type=float, default=0.50)
    parser.add_argument("--a-vertex-threshold", type=float, default=0.50)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be new")
    records = sorted([
        json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("split") == "development"
    ], key=lambda r: str(r["sample_id"]))
    gate_doc = json.loads(args.gates.read_text(encoding="utf-8"))
    gate_rules = {name: validate_rule(entry["rule"]) for name, entry in gate_doc["gates"].items()}
    specs = [{"name": "n_only", "mode": "n"}, {"name": "a_only", "mode": "a"}]
    specs.extend({"name": name, "mode": "gate", "rule": rule} for name, rule in gate_rules.items())
    import openvino as ov
    cv2.setNumThreads(1)
    core = ov.Core()
    _, locator_req = compile_graph(core, args.locator_xml, args.threads)
    _, n384_req = compile_graph(core, args.n384_xml, args.threads)
    _, a192_req = compile_graph(core, args.a192_xml, args.threads)
    zero256 = np.zeros((1, 3, 256, 256), np.float32)
    zero384 = np.zeros((1, 3, 384, 384), np.float32)
    zero192 = np.zeros((1, 3, 192, 192), np.float32)
    for _ in range(args.warmup):
        invoke(locator_req, zero256)
        n384_req.infer({0: zero384}, share_inputs=True)
        a192_req.infer({0: zero192}, share_inputs=True)
    reader = ImageReader(args.manifest.parent)
    rows = []
    try:
        for pass_id in range(1, args.passes + 1):
            for index, record in enumerate(records):
                frame = reader.read(record)
                order = specs if (pass_id + index) % 2 == 0 else list(reversed(specs))
                for spec in order:
                    t0 = time.perf_counter()
                    boxes, box_scores = predict_boxes(frame, locator_req, 0.45, 0.50, 256)
                    t1 = time.perf_counter()
                    route = spec["mode"]
                    gate_features = None
                    a_ms = 0.0
                    n_ms = 0.0
                    if route == "n":
                        p0 = time.perf_counter(); points = predict_n384_points(frame, boxes, n384_req); n_ms = (time.perf_counter() - p0) * 1000.0
                        selected = "n384"
                    else:
                        p0 = time.perf_counter(); a_points, _ = predict_a192(frame, boxes, a192_req,
                                                                              args.a_center_threshold, args.a_vertex_threshold,
                                                                              None, -1); a_ms = (time.perf_counter() - p0) * 1000.0
                        if route == "a":
                            points, selected = a_points, "a192"
                        else:
                            gate_features = summarize_a192_features(a_points, boxes.tolist())
                            use_a = rule_accept(gate_features, spec["rule"])
                            if use_a:
                                points, selected = a_points, "a192"
                            else:
                                p1 = time.perf_counter(); points = predict_n384_points(frame, boxes, n384_req); n_ms = (time.perf_counter() - p1) * 1000.0
                                selected = "n384"
                    t2 = time.perf_counter()
                    rows.append({
                        "pass": pass_id,
                        "sample_id": record["sample_id"],
                        "candidate": spec["name"],
                        "selected_model": selected,
                        "roi_count": int(len(boxes)),
                        "locator_ms": (t1 - t0) * 1000.0,
                        "a192_ms": a_ms,
                        "n384_ms": n_ms,
                        "pipeline_ms": (t2 - t0) * 1000.0,
                        "gate_features": gate_features,
                        "metrics": score(record, points),
                    })
                if (index + 1) % 100 == 0:
                    print(json.dumps({"pass": pass_id, "processed": index + 1, "total": len(records)}), flush=True)
    finally:
        reader.close()
    report = {"status": "COMPLETED", "frames_per_pass": len(records), "passes": args.passes,
              "threads": args.threads, "scope": "decoded full412 development images; no pose or facelet IoU"}
    for spec in specs:
        part = [row for row in rows if row["candidate"] == spec["name"]]
        report[spec["name"]] = {
            "config": {k: v for k, v in spec.items() if k != "rule"},
            "rule": spec.get("rule"),
            "route_counts": {name: sum(row["selected_model"] == name for row in part) for name in ("a192", "n384")},
            "metrics": aggregate([row["metrics"] for row in part]),
            "timing_ms": {key: percentiles([row[key] for row in part]) for key in ("locator_ms", "a192_ms", "n384_ms", "pipeline_ms")},
        }
    args.output.mkdir(parents=True)
    (args.output / "rows.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
