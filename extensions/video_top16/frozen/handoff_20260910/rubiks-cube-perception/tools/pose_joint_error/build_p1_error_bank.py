"""Build full-frame empirical error bank for pose joint-error experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tools.pose_observation_prior.matching import gated_assignment, pairwise_distances

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
def point_map(instance: dict, field: str) -> dict[int, dict]:
    key = "gt_point_id" if field == "gt_points" else "point_id"
    return {int(row[key]): row for row in instance[field]}


def matched_ids(instance: dict, threshold: str) -> tuple[set[int], set[int]]:
    pairs = instance["matches_by_threshold_px"][threshold]["pairs"]
    return ({int(row["gt_point_id"]) for row in pairs},
            {int(row["pred_point_id"]) for row in pairs})


def suspected_class_swaps(instance: dict) -> list[dict]:
    gt = instance["gt_points"]
    pred = instance["predicted_points"]
    gt5, pred5 = matched_ids(instance, "5")
    left_gt = [p for p in gt if int(p["gt_point_id"]) not in gt5]
    left_pred = [p for p in pred if int(p["point_id"]) not in pred5]
    if not left_gt or not left_pred:
        return []
    dist = pairwise_distances([p["xy_full"] for p in left_gt],
                              [p["xy_full"] for p in left_pred])
    gate = np.zeros_like(dist, dtype=bool)
    for i, g in enumerate(left_gt):
        for j, p in enumerate(left_pred):
            gate[i, j] = g["kind"] != p["kind"] and dist[i, j] <= 5.0
    assigned = gated_assignment(dist, gate) if dist.size else []
    out = []
    for i, j in assigned:
        out.append({
            "event_type": "SUSPECTED_CLASS_SWAP",
            "gt_point_id": int(left_gt[i]["gt_point_id"]),
            "pred_point_id": int(left_pred[j]["point_id"]),
            "gt_kind": left_gt[i]["kind"],
            "pred_kind": left_pred[j]["kind"],
            "distance_px": float(dist[i, j]),
            "gt_xy_full": left_gt[i]["xy_full"],
            "pred_xy_full": left_pred[j]["xy_full"],
            "gt_xy_roi_norm": left_gt[i].get("xy_roi_norm"),
            "pred_xy_roi_norm": left_pred[j].get("xy_roi_norm_recomputed"),
            "confidence": left_pred[j].get("confidence"),
        })
    return out
def box_error(instance: dict) -> dict | None:
    gt = instance.get("gt_box")
    pred = instance.get("predicted_box")
    if not gt or not pred:
        return None
    g = np.asarray(gt["xyxy"], float)
    p = np.asarray(pred["xyxy"], float)
    width = max(g[2] - g[0], 1e-6)
    height = max(g[3] - g[1], 1e-6)
    residual = p - g
    return {
        "iou": instance.get("box_iou"),
        "gt_xyxy": g.tolist(),
        "pred_xyxy": p.tolist(),
        "residual_xyxy_px": residual.tolist(),
        "residual_xyxy_gt_norm": [
            float(residual[0] / width), float(residual[1] / height),
            float(residual[2] / width), float(residual[3] / height),
        ],
        "candidate_counts": instance.get("box_candidate_counts"),
    }


def event_position(event: dict) -> tuple[float | None, float | None]:
    xy = event.get("pred_xy_roi_norm") or event.get("gt_xy_roi_norm")
    if not xy:
        return None, None
    return float(xy[0]), float(xy[1])


def stable_key(row: dict) -> str:
    text = "|".join(str(row.get(key)) for key in
                    ("frame_id", "instance_id", "event_type",
                     "gt_point_id", "pred_point_id"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()
def select_review(rows: list[dict], limit: int) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        u, v = event_position(row)
        xb = "na" if u is None else ("low" if u < 1/3 else "mid" if u < 2/3 else "high")
        yb = "na" if v is None else ("low" if v < 1/3 else "mid" if v < 2/3 else "high")
        groups[(str(row.get("video_id")), xb, yb)].append(row)
    for items in groups.values():
        items.sort(key=stable_key)
    output = []
    keys = sorted(groups)
    cursor = 0
    while len(output) < min(limit, len(rows)) and keys:
        key = keys[cursor % len(keys)]
        if groups[key]:
            output.append(groups[key].pop(0))
        if not groups[key]:
            keys.remove(key)
            cursor = 0
        else:
            cursor += 1
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="20260922_run001")
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / "artifacts/joint_roi_distribution_v1/20260921_run001"
    out = root / "artifacts/pose_joint_error_v1" / args.run_id / "p1"
    out.mkdir(parents=True, exist_ok=True)

    frames = read_jsonl(source / "s1/frames.jsonl")
    instances = read_jsonl(source / "s1/instances.jsonl")
    old_unknown = read_jsonl(source / "s1/unknown_cases.jsonl")
    split_doc = json.loads((source / "s2/video_split.json").read_text(encoding="utf-8"))
    by_frame: dict[str, list[dict]] = defaultdict(list)
    for instance in instances:
        by_frame[instance["frame_id"]].append(instance)
    point_rows = []
    frame_rows = []
    for frame in frames:
        frame_events = []
        instance_rows = []
        for instance in by_frame.get(frame["frame_id"], []):
            gt_by = point_map(instance, "gt_points")
            pred_by = point_map(instance, "predicted_points")
            p2 = {int(r["pred_point_id"]): r for r in
                  instance["matches_by_threshold_px"]["2"]["pairs"]}
            p5 = {int(r["pred_point_id"]): r for r in
                  instance["matches_by_threshold_px"]["5"]["pairs"]}
            p20 = {int(r["pred_point_id"]): r for r in
                   instance["matches_by_threshold_px"]["20"]["pairs"]}
            relation = instance["association_relation"]
            roi = instance.get("roi")
            rw = float(roi["width"]) if roi else None
            rh = float(roi["height"]) if roi else None

            local_events = []
            for pid, pair in p20.items():
                pred = pred_by[pid]
                gt = gt_by[int(pair["gt_point_id"])]
                residual = (np.asarray(pred["xy_full"], float)
                            - np.asarray(gt["xy_full"], float))
                event = {
                    "event_type": "MATCHED_20PX",
                    "kind": pred["kind"],
                    "gt_point_id": int(gt["gt_point_id"]),
                    "pred_point_id": int(pred["point_id"]),
                    "distance_px": float(pair["distance_px"]),
                    "matched_2px": pid in p2,
                    "matched_5px": pid in p5,
                    "residual_full_px": residual.tolist(),
                    "residual_roi_norm": ([float(residual[0] / rw), float(residual[1] / rh)]
                                          if rw and rh else None),
                    "confidence": pred.get("confidence"),
                    "gt_xy_full": gt["xy_full"],
                    "pred_xy_full": pred["xy_full"],
                    "gt_xy_roi_norm": gt.get("xy_roi_norm"),
                    "pred_xy_roi_norm": pred.get("xy_roi_norm_recomputed"),
                }
                local_events.append(event)
            unmatched_gt = instance["matches_by_threshold_px"]["20"]["unmatched_gt_point_ids"]
            for gid in unmatched_gt:
                gt = gt_by[int(gid)]
                local_events.append({
                    "event_type": "MISSING_ANNOTATED_POINT",
                    "kind": gt["kind"],
                    "gt_point_id": int(gid),
                    "pred_point_id": None,
                    "gt_xy_full": gt["xy_full"],
                    "gt_xy_roi_norm": gt.get("xy_roi_norm"),
                })

            unmatched_pred = instance["matches_by_threshold_px"]["20"]["unmatched_pred_point_ids"]
            for pid in unmatched_pred:
                pred = pred_by[int(pid)]
                event_type = ("EXTRA_OBSERVATION" if relation == "ASSOCIATED"
                              else "UNKNOWN_PREDICTION_ASSOCIATION")
                local_events.append({
                    "event_type": event_type,
                    "kind": pred["kind"],
                    "gt_point_id": None,
                    "pred_point_id": int(pid),
                    "pred_xy_full": pred["xy_full"],
                    "pred_xy_roi_norm": pred.get("xy_roi_norm_recomputed"),
                    "confidence": pred.get("confidence"),
                })

            local_events.extend(suspected_class_swaps(instance))
            common = {
                "frame_id": frame["frame_id"],
                "source": frame["source"],
                "video_id": frame.get("video_id"),
                "split": frame.get("observation_prior_split"),
                "train_exposure_current_model": frame.get("train_exposure_current_model"),
                "instance_id": instance["instance_id"],
                "association_relation": relation,
            }
            for event in local_events:
                row = {**common, **event}
                point_rows.append(row)
                frame_events.append(row)
            instance_rows.append({
                "instance_id": instance["instance_id"],
                "association_relation": relation,
                "gt_box": instance.get("gt_box"),
                "predicted_box": instance.get("predicted_box"),
                "box_error": box_error(instance),
                "roi": roi,
                "counts": instance["counts"],
                "roundtrip_max_error_px": instance["roundtrip_max_error_px"],
                "point_events": local_events,
            })

        frame_rows.append({
            "frame_id": frame["frame_id"],
            "source": frame["source"],
            "video_id": frame.get("video_id"),
            "video_source_reliable": frame.get("video_source_reliable"),
            "split": frame.get("observation_prior_split"),
            "split_role": frame.get("split_role"),
            "train_exposure_current_model": frame.get("train_exposure_current_model"),
            "train_exposure_parent_model": frame.get("train_exposure_parent_model"),
            "status": frame["status"],
            "image_hw": frame["image_hw"],
            "gt_boxes": frame["gt_boxes"],
            "predicted_boxes": frame["predicted_boxes"],
            "gt_point_count": frame["gt_point_count"],
            "predicted_point_count": frame["predicted_point_count"],
            "ambiguous_gt_point_ids": frame["ambiguous_gt_point_ids"],
            "instances": instance_rows,
            "events": frame_events,
        })

    write_jsonl(out / "frame_error_bank.jsonl", frame_rows)
    write_jsonl(out / "point_error_bank.jsonl", point_rows)
    write_jsonl(out / "unknown_cases.jsonl", old_unknown)
    split_manifest = {
        "schema": "pose-joint-error-video-split-v1",
        "source": str(source / "s2/video_split.json"),
        "roles": {
            "statistics": "calibration",
            "development_error_source": "development",
            "confirmation_error_source": "confirmation",
            "unknown_appendix": "unresolved",
        },
        "video_groups": split_doc["video_groups"],
    }
    write_json(out / "split_manifest.json", split_manifest)

    calibration = [r for r in point_rows if r["split"] == "calibration"]
    review_specs = [
        ("extra_observation", "EXTRA_OBSERVATION", 60),
        ("missing_annotated_point", "MISSING_ANNOTATED_POINT", 30),
        ("suspected_class_swap", "SUSPECTED_CLASS_SWAP", 20),
    ]
    review_dir = out / "label_review"
    review_dir.mkdir(exist_ok=True)
    review_summary = {}
    for name, event_type, limit in review_specs:
        selected = select_review([r for r in calibration if r["event_type"] == event_type],
                                 limit)
        write_json(review_dir / f"{name}.json", selected)
        review_summary[name] = {
            "available": sum(r["event_type"] == event_type for r in calibration),
            "selected": len(selected),
            "limit": limit,
        }
    write_json(review_dir / "review_summary.json", review_summary)

    counts = Counter(r["event_type"] for r in point_rows)
    split_counts = {}
    for split in ("calibration", "development", "confirmation", "unresolved"):
        rows = [r for r in point_rows if r["split"] == split]
        split_counts[split] = dict(Counter(r["event_type"] for r in rows))
    unknown_reasons = Counter(row.get("reason", "UNKNOWN") for row in old_unknown)
    report = [
        "# P1 整帧误差记录",
        "",
        f"总帧数：{len(frame_rows)}；实例数：{len(instances)}；逐点事件数：{len(point_rows)}。",
        f"零预测框帧：{sum(len(x['predicted_boxes']) == 0 for x in frame_rows)}；"
        f"零预测点帧：{sum(x['predicted_point_count'] == 0 for x in frame_rows)}；"
        f"多预测框帧：{sum(len(x['predicted_boxes']) > 1 for x in frame_rows)}。",
        "",
        "事件总数：" + json.dumps(dict(counts), ensure_ascii=False),
        "",
        "按视频组事件数：" + json.dumps(split_counts, ensure_ascii=False),
        "",
        "未知记录原因：" + json.dumps(dict(unknown_reasons), ensure_ascii=False),
        "",
        "20px 内同类对应保存原图像素残差与实际 ROI 宽高归一化残差；"
        "5–20px 仍属于位置偏差，不当作假点。",
        "人工点未找到预测记为 MISSING_ANNOTATED_POINT；"
        "关联明确但 20px 内没有同类人工点的预测只记为 EXTRA_OBSERVATION，"
        "不宣称它必然是物理误检。",
        "类别互换只在 5px 同类匹配剩余点中做异类一对一诊断，"
        "记为 SUSPECTED_CLASS_SWAP，不改写标签。",
        "所有框/点归属不清和近重复人工点继续保存在 unknown_cases.jsonl。",
        "",
        "label_review 目录保存按视频和 ROI 位置分层的待核查清单。"
        "原始图像路径来自 Linux /alma2 数据源，若本机没有对应图像字节，"
        "本轮不伪造人工核验结论；模拟仍可使用上述操作定义，但报告必须保留限制。",
    ]
    (out / "distribution_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    summary = {
        "schema": "pose-joint-error-p1-summary-v1",
        "frames": len(frame_rows),
        "instances": len(instances),
        "point_events": len(point_rows),
        "event_counts": dict(counts),
        "split_event_counts": split_counts,
        "unknown_rows": len(old_unknown),
        "unknown_reason_counts": dict(unknown_reasons),
        "review": review_summary,
        "checks": {
            "all_3059_frames_preserved": len(frame_rows) == 3059,
            "read_errors": sum(x["status"] != "OK" for x in frame_rows),
            "video_group_names": sorted(split_doc["video_groups"]),
        },
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
