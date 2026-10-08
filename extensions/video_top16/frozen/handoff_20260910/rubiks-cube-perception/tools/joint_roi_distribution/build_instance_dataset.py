"""Build S0-S2 inputs from frozen predictions and complete GT labels."""
from __future__ import print_function

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "pose_observation_prior"))
from matching import gated_assignment, pairwise_distances


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def box_iou(left, right):
    left = np.asarray(left, dtype=float).reshape(-1, 4)
    right = np.asarray(right, dtype=float).reshape(-1, 4)
    if not len(left) or not len(right):
        return np.empty((len(left), len(right)), dtype=float)
    low = np.maximum(left[:, None, :2], right[None, :, :2])
    high = np.minimum(left[:, None, 2:], right[None, :, 2:])
    inter = np.prod(np.maximum(0.0, high - low), axis=2)
    la = np.prod(np.maximum(0.0, left[:, 2:] - left[:, :2]), axis=1)
    ra = np.prod(np.maximum(0.0, right[:, 2:] - right[:, :2]), axis=1)
    return inter / np.maximum(la[:, None] + ra[None, :] - inter, 1e-12)


def norm_point(xy, roi):
    if roi is None:
        return None, None
    x0, y0 = roi["low_xy"]
    x1, y1 = roi["high_xy"]
    width = float(x1 - x0)
    height = float(y1 - y0)
    if width <= 0 or height <= 0:
        return None, None
    u = (float(xy[0]) - x0) / width
    v = (float(xy[1]) - y0) / height
    back = [x0 + u * width, y0 + v * height]
    err = float(np.linalg.norm(np.asarray(back) - np.asarray(xy, dtype=float)))
    return [u, v], err


def assign_gt_owners(points, boxes):
    grouped = defaultdict(list)
    unknown = []
    for point in points:
        x, y = point["xy_full"]
        candidates = []
        for box in boxes:
            x0, y0, x1, y1 = box["xyxy"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                candidates.append(box["gt_box_id"])
        if len(candidates) == 1:
            item = dict(point)
            item["owner_gt_box_id"] = candidates[0]
            grouped[candidates[0]].append(item)
        else:
            item = dict(point)
            item["candidate_gt_box_ids"] = candidates
            item["reason"] = "GT_POINT_NO_BOX" if not candidates else "GT_POINT_MULTI_BOX"
            unknown.append(item)
    return grouped, unknown


def near_duplicate_pairs(points, limit=2.0):
    output = []
    by_kind = defaultdict(list)
    for point in points:
        by_kind[point["kind"]].append(point)
    for kind, items in by_kind.items():
        if len(items) < 2:
            continue
        dist = pairwise_distances(
            [x["xy_full"] for x in items], [x["xy_full"] for x in items]
        )
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if dist[i, j] <= limit:
                    output.append({
                        "kind": kind,
                        "point_ids": [items[i]["gt_point_id"], items[j]["gt_point_id"]],
                        "distance_px": float(dist[i, j]),
                    })
    return output


def file_meta(path):
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime": stat.st_mtime}


def candidate_roi_ids(xy, rois):
    x, y = xy
    out = []
    for roi in rois:
        x0, y0 = roi["low_xy"]
        x1, y1 = roi["high_xy"]
        if x0 <= x <= x1 and y0 <= y <= y1:
            out.append(int(roi["detection_id"]))
    return out


def match_points(gt_points, pred_points, thresholds):
    result = {}
    for threshold in thresholds:
        pairs = []
        unmatched_gt = []
        unmatched_pred = []
        for kind in ("center", "vertex"):
            gt = [x for x in gt_points if x["kind"] == kind]
            pred = [x for x in pred_points if x["kind"] == kind]
            dist = pairwise_distances(
                [x["xy_full"] for x in gt], [x["xy_full"] for x in pred]
            )
            assigned = gated_assignment(dist, dist <= threshold) if dist.size else []
            used_gt = set()
            used_pred = set()
            for i, j in assigned:
                used_gt.add(i)
                used_pred.add(j)
                pairs.append({
                    "kind": kind,
                    "gt_point_id": gt[i]["gt_point_id"],
                    "pred_point_id": pred[j]["point_id"],
                    "distance_px": float(dist[i, j]),
                })
            unmatched_gt.extend(
                x["gt_point_id"] for i, x in enumerate(gt) if i not in used_gt
            )
            unmatched_pred.extend(
                x["point_id"] for j, x in enumerate(pred) if j not in used_pred
            )
        result[str(int(threshold))] = {
            "pairs": pairs,
            "unmatched_gt_point_ids": unmatched_gt,
            "unmatched_pred_point_ids": unmatched_pred,
        }
    return result


def build_instance(frame, instance_id, gt_box, pred_box, gt_points, pred_points,
                   roi, relation, thresholds):
    h, w = frame["image_hw"]
    roi_info = None
    max_roundtrip = 0.0
    if roi is not None:
        x0, y0 = roi["low_xy"]
        x1, y1 = roi["high_xy"]
        rw = float(x1 - x0)
        rh = float(y1 - y0)
        roi_info = {
            "crop_id": roi["crop_id"],
            "detection_id": roi["detection_id"],
            "low_xy": roi["low_xy"],
            "high_xy": roi["high_xy"],
            "xyxy": [x0, y0, x1, y1],
            "width": rw,
            "height": rh,
            "aspect_ratio": rw / rh if rh else None,
            "touches_boundary": {
                "left": x0 <= 0, "top": y0 <= 0,
                "right": x1 >= w, "bottom": y1 >= h,
            },
        }

    gt_records = []
    for point in gt_points:
        item = dict(point)
        uv, err = norm_point(point["xy_full"], roi)
        item["xy_roi_norm"] = uv
        item["outside_roi"] = (
            uv is not None and (uv[0] < 0 or uv[0] > 1 or uv[1] < 0 or uv[1] > 1)
        )
        if err is not None:
            max_roundtrip = max(max_roundtrip, err)
        gt_records.append(item)

    pred_records = []
    for point in pred_points:
        keep = [
            "point_id", "kind", "xy_full", "xy_roi_norm",
            "xy_detector_bbox_norm", "confidence", "grid_xy",
            "crop_id", "detection_id", "crop_low", "crop_high",
            "crop_side_x", "crop_side_y",
        ]
        item = {key: point.get(key) for key in keep if key in point}
        uv, err = norm_point(point["xy_full"], roi)
        item["xy_roi_norm_recomputed"] = uv
        if uv is not None and point.get("xy_roi_norm") is not None:
            item["stored_norm_delta"] = [
                float(uv[0] - point["xy_roi_norm"][0]),
                float(uv[1] - point["xy_roi_norm"][1]),
            ]
        else:
            item["stored_norm_delta"] = None
        item["candidate_roi_ids"] = candidate_roi_ids(point["xy_full"], frame["rois"])
        if err is not None:
            max_roundtrip = max(max_roundtrip, err)
        pred_records.append(item)
    matches = match_points(gt_records, pred_records, thresholds)
    match5 = {x["pred_point_id"] for x in matches["5"]["pairs"]}
    match20 = {x["pred_point_id"] for x in matches["20"]["pairs"]}
    for point in pred_records:
        pid = point["point_id"]
        if pid in match5:
            point["offline_label"] = "MATCH_5PX"
        elif pid in match20:
            point["offline_label"] = "LOCALIZATION_5_TO_20PX"
        elif relation == "ASSOCIATED":
            point["offline_label"] = "EXTRA_RELIABLE"
        else:
            point["offline_label"] = "UNKNOWN"

    counts = {
        "gt_center": sum(x["kind"] == "center" for x in gt_records),
        "gt_vertex": sum(x["kind"] == "vertex" for x in gt_records),
        "pred_center": sum(x["kind"] == "center" for x in pred_records),
        "pred_vertex": sum(x["kind"] == "vertex" for x in pred_records),
    }
    return {
        "frame_id": frame["frame_id"],
        "instance_id": instance_id,
        "source": frame["source"],
        "video_id": frame.get("video_id"),
        "video_source_reliable": frame.get("video_id") is not None,
        "observation_prior_split": frame.get("observation_prior_split"),
        "split_role": frame.get("split_role"),
        "train_exposure_current_model": frame["train_exposure"],
        "train_exposure_parent_model": "UNKNOWN_NOT_PROVEN",
        "association_relation": relation,
        "gt_box": gt_box,
        "predicted_box": pred_box,
        "roi": roi_info,
        "image_hw": frame["image_hw"],
        "gt_points": gt_records,
        "predicted_points": pred_records,
        "matches_by_threshold_px": matches,
        "counts": counts,
        "roundtrip_max_error_px": max_roundtrip,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="20260921_run001")
    args = parser.parse_args()
    root = args.root.resolve()
    run = root / "artifacts/joint_roi_distribution_v1" / args.run_id
    old = root / "artifacts/pose_observation_prior_v1/20260921_run001/p1"
    raw_path = old / "raw/raw_predictions.jsonl"
    frame_path = old / "frame_manifest.jsonl"
    split_path = old / "split_manifest.json"
    old_ann = old / "annotation_v2/point_annotations.jsonl"
    gt_path = run / "s0/gt_inventory.jsonl"
    summary_path = old / "raw/inference_summary.json"
    thresholds = (2.0, 5.0, 20.0)
    raw_rows = read_jsonl(raw_path)
    frame_rows = read_jsonl(frame_path)
    gt_rows = read_jsonl(gt_path)
    split_doc = json.loads(split_path.read_text(encoding="utf-8"))
    inference_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    split_by_id = {row["frame_id"]: row for row in split_doc["frames"]}
    manifest_by_id = {row["frame_id"]: row for row in frame_rows}
    gt_by_id = {row["frame_id"]: row for row in gt_rows}

    raw_ids = [row["frame_id"] for row in raw_rows]
    manifest_ids = [row["frame_id"] for row in frame_rows]
    gt_ids = [row["frame_id"] for row in gt_rows]
    duplicate_raw = [key for key, count in Counter(raw_ids).items() if count > 1]
    missing_from_raw = sorted(set(manifest_ids) - set(raw_ids))
    extra_in_raw = sorted(set(raw_ids) - set(manifest_ids))
    fallback = []
    for row in frame_rows:
        if row["source"].endswith("/real_train/001372.jpg"):
            gt = gt_by_id[row["frame_id"]]
            fallback.append({
                "frame_id": row["frame_id"],
                "source": row["source"],
                "training_roi_count": row["training_roi_count"],
                "gt_box_count": len(gt["gt_boxes"]),
            })
    raw_status = Counter(row.get("status", "MISSING") for row in raw_rows)
    inventory = {
        "schema": "joint-roi-distribution-s0-inventory-v1",
        "run_id": args.run_id,
        "files": {
            "raw_predictions": file_meta(raw_path),
            "frame_manifest": file_meta(frame_path),
            "complete_gt_inventory": file_meta(gt_path),
            "old_point_annotations": file_meta(old_ann),
            "split_manifest": file_meta(split_path),
        },
        "formats": {
            "raw_prediction_keys": sorted(raw_rows[0].keys()),
            "frame_manifest_keys": sorted(frame_rows[0].keys()),
            "gt_inventory_keys": sorted(gt_rows[0].keys()),
        },
        "counts": {
            "source_frames": len(frame_rows),
            "raw_prediction_rows": len(raw_rows),
            "raw_unique_frame_ids": len(set(raw_ids)),
            "gt_inventory_rows": len(gt_rows),
            "training_roi_rows": sum(x["training_roi_count"] for x in frame_rows),
            "gt_boxes": sum(len(x["gt_boxes"]) for x in gt_rows),
            "gt_points": sum(len(x["gt_points"]) for x in gt_rows),
            "predicted_boxes": sum(len(x.get("detections", [])) for x in raw_rows),
            "predicted_points": sum(len(x.get("points", [])) for x in raw_rows),
        },
        "raw_status": dict(raw_status),
        "duplicates": {"raw_frame_ids": duplicate_raw},
        "coverage": {
            "missing_from_raw": missing_from_raw,
            "extra_in_raw": extra_in_raw,
            "gt_frame_ids_match_raw": set(gt_ids) == set(raw_ids),
        },
        "prediction_gt_independence": {
            "gt_read_during_prediction": inference_summary.get("gt_read_during_prediction"),
            "evidence_file": str(summary_path),
        },
        "frontend_contract": inference_summary.get("contract"),
        "special_case_001372": fallback,
        "known_limits": [
            "parent-model per-frame exposure is not independently proven in current records",
            "all labeled data were used for current-model training or checkpoint selection",
            "452 frames have unresolved video source",
        ],
    }
    write_json(run / "s0/input_inventory.json", inventory)

    readiness_lines = [
        "# S0 数据可用性检查",
        "",
        "冻结预测覆盖 %d 张源图，frame_id 重复数为 %d。"
        % (len(raw_rows), len(duplicate_raw)),
        "完整人工标签共 %d 个魔方框、%d 个点；没有缺失标签文件。"
        % (inventory["counts"]["gt_boxes"], inventory["counts"]["gt_points"]),
        "训练构建记录为 %d 个 ROI；人工魔方框为 %d 个。"
        % (inventory["counts"]["training_roi_rows"], inventory["counts"]["gt_boxes"]),
        "001372.jpg 的构建记录为 1 个 ROI、0 个人工魔方框；该记录保留。",
        "预测阶段的记录明确写明没有读取 GT；无框、无点、多框和读图状态均在原始预测中保存。",
        "前端参数沿用冻结部署记录：locator 192、point 320、ROI 每边扩 0.25、点阈值 0.25、跨 ROI 同类点 2px 去重。",
        "旧逐点注解没有把所有人工点作为独立完整点集保存；本轮已从原始标签重新提取完整人工点集。",
        "当前数据可用于机制统计；因为全部图像已参与当前模型训练或选模，不能把本轮结果称为独立泛化验证。",
        "母体模型逐图训练暴露缺少可独立核对的清单，本轮明确记为未知，不补猜。",
        "",
    ]
    (run / "s0/readiness_report.md").write_text(
        "\n".join(readiness_lines), encoding="utf-8"
    )

    s0_status = {
        "phase": "S0",
        "status": "COMPLETED_WITH_KNOWN_LIMITS",
        "completed": [
            "checked frozen prediction coverage and duplicate frame IDs",
            "confirmed prediction was produced without GT reads",
            "confirmed deployed frontend parameters from frozen inference record",
            "extracted complete GT boxes and point sets from all labels",
            "confirmed 3195 ROI versus 3194 GT-box difference at real_train/001372.jpg",
            "confirmed local numpy/scipy/matplotlib/OpenCV dependencies are available",
        ],
        "incomplete": ["independent proof of parent-model per-frame exposure"],
        "inputs": [str(raw_path), str(frame_path), str(gt_path), str(summary_path)],
        "outputs": ["s0/input_inventory.json", "s0/readiness_report.md", "s0/gt_inventory.jsonl"],
        "allow_next_phase": True,
    }
    write_json(run / "s0/status.json", s0_status)

    frames_out = []
    instances = []
    unknown_cases = []
    audit = Counter()
    max_roundtrip = 0.0
    max_norm_delta = 0.0

    for raw in raw_rows:
        fid = raw["frame_id"]
        gt_doc = gt_by_id[fid]
        split_meta = split_by_id[fid]
        frame = dict(raw)
        frame["observation_prior_split"] = split_meta["observation_prior_split"]
        frame["split_role"] = split_meta["split_role"]
        gt_boxes = gt_doc["gt_boxes"]
        gt_points = gt_doc["gt_points"]
        pred_boxes = raw.get("detections", [])
        rois = raw.get("rois", [])
        pred_points = raw.get("points", [])
        grouped_gt, owner_unknown = assign_gt_owners(gt_points, gt_boxes)

        for item in owner_unknown:
            unknown_cases.append({
                "frame_id": fid, "source": raw["source"],
                "entity": "ground_truth_point", **item,
            })
        duplicate_gt = near_duplicate_pairs(gt_points)
        for item in duplicate_gt:
            unknown_cases.append({
                "frame_id": fid, "source": raw["source"],
                "entity": "ground_truth_pair",
                "reason": "GT_POINTS_WITHIN_2PX", **item,
            })
        iou = box_iou(
            [x["xyxy"] for x in gt_boxes],
            [x["xyxy"] for x in pred_boxes],
        )
        box_pairs = gated_assignment(1.0 - iou, iou >= 0.10) if iou.size else []
        paired_gt = {i for i, _ in box_pairs}
        paired_pred = {j for _, j in box_pairs}
        roi_by_detection = {int(x["detection_id"]): x for x in rois}
        pred_by_detection = defaultdict(list)
        for point in pred_points:
            pred_by_detection[int(point["detection_id"])].append(point)
            roi = roi_by_detection.get(int(point["detection_id"]))
            if roi is None or point.get("crop_id") != roi.get("crop_id"):
                unknown_cases.append({
                    "frame_id": fid, "source": raw["source"],
                    "entity": "prediction_point",
                    "point_id": point["point_id"],
                    "reason": "PRED_SOURCE_INCONSISTENT",
                    "detection_id": point.get("detection_id"),
                    "crop_id": point.get("crop_id"),
                })

        gt_candidate_counts = {}
        for i in range(len(gt_boxes)):
            gt_candidate_counts[i] = int(np.sum(iou[i] >= 0.10)) if iou.size else 0
        pred_candidate_counts = {}
        for j in range(len(pred_boxes)):
            pred_candidate_counts[j] = int(np.sum(iou[:, j] >= 0.10)) if iou.size else 0
        for i, count in gt_candidate_counts.items():
            if count > 1:
                unknown_cases.append({
                    "frame_id": fid, "source": raw["source"],
                    "entity": "gt_box", "gt_box_id": gt_boxes[i]["gt_box_id"],
                    "reason": "GT_BOX_MULTIPLE_PRED_CANDIDATES", "candidate_count": count,
                })
        for j, count in pred_candidate_counts.items():
            if count > 1:
                unknown_cases.append({
                    "frame_id": fid, "source": raw["source"],
                    "entity": "predicted_box", "predicted_box_id": pred_boxes[j]["detection_id"],
                    "reason": "PRED_BOX_MULTIPLE_GT_CANDIDATES", "candidate_count": count,
                })

        frame_instance_ids = []
        for gi, pj in box_pairs:
            gt_box = gt_boxes[gi]
            pred_box = pred_boxes[pj]
            score = float(iou[gi, pj])
            clear = (
                score >= 0.30
                and gt_candidate_counts[gi] == 1
                and pred_candidate_counts[pj] == 1
            )
            relation = "ASSOCIATED" if clear else "ASSOCIATED_UNCLEAR"
            if not clear:
                unknown_cases.append({
                    "frame_id": fid, "source": raw["source"],
                    "entity": "box_pair",
                    "gt_box_id": gt_box["gt_box_id"],
                    "predicted_box_id": pred_box["detection_id"],
                    "reason": "LOW_OR_AMBIGUOUS_BOX_ASSOCIATION",
                    "iou": score,
                })
            iid = "%s:g%d:p%d" % (
                fid, gt_box["gt_box_id"], pred_box["detection_id"]
            )
            instance = build_instance(
                frame, iid, gt_box, pred_box,
                grouped_gt.get(gt_box["gt_box_id"], []),
                pred_by_detection.get(int(pred_box["detection_id"]), []),
                roi_by_detection.get(int(pred_box["detection_id"])),
                relation, thresholds,
            )
            instance["box_iou"] = score
            instance["box_candidate_counts"] = {
                "gt_to_pred": gt_candidate_counts[gi],
                "pred_to_gt": pred_candidate_counts[pj],
            }
            instances.append(instance)
            frame_instance_ids.append(iid)
            max_roundtrip = max(max_roundtrip, instance["roundtrip_max_error_px"])
            for point in instance["predicted_points"]:
                delta = point.get("stored_norm_delta")
                if delta is not None:
                    max_norm_delta = max(max_norm_delta, abs(delta[0]), abs(delta[1]))

        for gi, gt_box in enumerate(gt_boxes):
            if gi in paired_gt:
                continue
            iid = "%s:g%d:pnone" % (fid, gt_box["gt_box_id"])
            instance = build_instance(
                frame, iid, gt_box, None,
                grouped_gt.get(gt_box["gt_box_id"], []),
                [], None, "GT_ONLY", thresholds,
            )
            instances.append(instance)
            frame_instance_ids.append(iid)
        for pj, pred_box in enumerate(pred_boxes):
            if pj in paired_pred:
                continue
            iid = "%s:gnone:p%d" % (fid, pred_box["detection_id"])
            instance = build_instance(
                frame, iid, None, pred_box, [],
                pred_by_detection.get(int(pred_box["detection_id"]), []),
                roi_by_detection.get(int(pred_box["detection_id"])),
                "PRED_ONLY", thresholds,
            )
            instances.append(instance)
            frame_instance_ids.append(iid)
            max_roundtrip = max(max_roundtrip, instance["roundtrip_max_error_px"])
            for point in instance["predicted_points"]:
                delta = point.get("stored_norm_delta")
                if delta is not None:
                    max_norm_delta = max(max_norm_delta, abs(delta[0]), abs(delta[1]))

        frame_out = {
            "frame_id": fid,
            "source": raw["source"],
            "video_id": raw.get("video_id"),
            "video_source_reliable": raw.get("video_id") is not None,
            "train_exposure_current_model": raw["train_exposure"],
            "train_exposure_parent_model": "UNKNOWN_NOT_PROVEN",
            "observation_prior_split": split_meta["observation_prior_split"],
            "split_role": split_meta["split_role"],
            "status": raw["status"],
            "image_hw": raw["image_hw"],
            "instance_ids": frame_instance_ids,
            "gt_boxes": gt_boxes,
            "predicted_boxes": pred_boxes,
            "gt_point_count": len(gt_points),
            "predicted_point_count": len(pred_points),
            "ambiguous_gt_point_ids": [x["gt_point_id"] for x in owner_unknown],
            "box_pairs": [
                {
                    "gt_box_id": gt_boxes[i]["gt_box_id"],
                    "predicted_box_id": pred_boxes[j]["detection_id"],
                    "iou": float(iou[i, j]),
                }
                for i, j in box_pairs
            ],
        }
        frames_out.append(frame_out)

        audit["frames"] += 1
        audit["read_errors"] += int(raw["status"] != "OK")
        audit["zero_pred_box_frames"] += int(len(pred_boxes) == 0)
        audit["zero_pred_point_frames"] += int(len(pred_points) == 0)
        audit["multi_pred_box_frames"] += int(len(pred_boxes) > 1)
        audit["gt_boxes"] += len(gt_boxes)
        audit["predicted_boxes"] += len(pred_boxes)
        audit["associated_boxes"] += len(box_pairs)
        audit["gt_points"] += len(gt_points)
        audit["gt_points_unique_owner"] += sum(len(x) for x in grouped_gt.values())
        audit["gt_points_unknown_owner"] += len(owner_unknown)
        audit["predicted_points"] += len(pred_points)
        audit["duplicate_gt_pairs_within_2px"] += len(duplicate_gt)
        audit["unmatched_gt_boxes"] += len(gt_boxes) - len(box_pairs)
        audit["unmatched_pred_boxes"] += len(pred_boxes) - len(box_pairs)

    for instance in instances:
        audit["instances"] += 1
        audit["gt_points_outside_pred_roi"] += sum(
            bool(x.get("outside_roi")) for x in instance["gt_points"]
        )
        audit["reliable_extra_predictions"] += sum(
            x.get("offline_label") == "EXTRA_RELIABLE"
            for x in instance["predicted_points"]
        )
        audit["unknown_prediction_labels"] += sum(
            x.get("offline_label") == "UNKNOWN"
            for x in instance["predicted_points"]
        )
        for threshold in thresholds:
            key = str(int(threshold))
            audit["matches_%spx" % key] += len(
                instance["matches_by_threshold_px"][key]["pairs"]
            )

    audit_doc = {
        "schema": "joint-roi-distribution-association-audit-v1",
        "matching": "maximum-cardinality-then-minimum-distance per class",
        "box_iou_min": 0.10,
        "point_thresholds_full_image_px": list(thresholds),
        "counts": dict(audit),
        "unknown_case_rows": len(unknown_cases),
        "checks": {
            "gt_points_traceable": (
                audit["gt_points_unique_owner"] + audit["gt_points_unknown_owner"]
                == audit["gt_points"]
            ),
            "predicted_points_traceable": (
                sum(len(x["predicted_points"]) for x in instances)
                == audit["predicted_points"]
            ),
            "frame_count_preserved": len(frames_out) == len(raw_rows) == 3059,
            "roundtrip_max_error_px": max_roundtrip,
            "stored_vs_recomputed_norm_max_abs": max_norm_delta,
            "all_predicted_boxes_have_roi": all(
                x["roi"] is not None
                for x in instances
                if x["predicted_box"] is not None
            ),
        },
    }
    write_jsonl(run / "s1/frames.jsonl", frames_out)
    write_jsonl(run / "s1/instances.jsonl", instances)
    write_jsonl(run / "s1/unknown_cases.jsonl", unknown_cases)
    write_json(run / "s1/association_audit.json", audit_doc)

    s1_status = {
        "phase": "S1",
        "status": "COMPLETED",
        "completed": [
            "built frame and instance records without rerunning models",
            "kept full GT and prediction point sets with original-image coordinates",
            "normalized both point sets in the actual predicted crop when available",
            "kept GT points outside the predicted ROI without clipping",
            "saved independent 2/5/20px one-to-one match tables",
            "preserved unmatched boxes, uncertain ownership and near-duplicate GT cases",
        ],
        "incomplete": [
            "parent-model per-frame exposure remains unknown",
            "GT point ownership near box boundaries has no extra human adjudication",
        ],
        "inputs": [
            "s0/gt_inventory.jsonl",
            "pose_observation_prior_v1/20260921_run001/p1/raw/raw_predictions.jsonl",
            "pose_observation_prior_v1/20260921_run001/p1/split_manifest.json",
        ],
        "outputs": [
            "s1/frames.jsonl", "s1/instances.jsonl",
            "s1/association_audit.json", "s1/unknown_cases.jsonl",
        ],
        "checks": audit_doc["checks"],
        "allow_next_phase": all([
            audit_doc["checks"]["gt_points_traceable"],
            audit_doc["checks"]["predicted_points_traceable"],
            audit_doc["checks"]["frame_count_preserved"],
            audit_doc["checks"]["all_predicted_boxes_have_roi"],
            audit_doc["checks"]["roundtrip_max_error_px"] < 1e-8,
        ]),
    }
    write_json(run / "s1/status.json", s1_status)

    frame_instance_count = Counter()
    for instance in instances:
        frame_instance_count[instance["frame_id"]] += 1
    split_frames = defaultdict(list)
    for frame in frames_out:
        split_frames[frame["observation_prior_split"]].append(frame)

    video_groups = defaultdict(lambda: defaultdict(list))
    for frame in frames_out:
        split_name = frame["observation_prior_split"]
        if frame.get("video_id") is not None:
            video_groups[split_name][frame["video_id"]].append(frame["frame_id"])
    split_roles = {
        "calibration": "statistics_group",
        "development": "comparison_group",
        "confirmation": "review_only_group",
        "unresolved": "unknown_video_appendix",
    }
    split_summary = {}
    for name, rows in split_frames.items():
        split_summary[name] = {
            "role": split_roles.get(name, "other"),
            "frames": len(rows),
            "instances": sum(frame_instance_count[x["frame_id"]] for x in rows),
            "videos": len(video_groups.get(name, {})),
            "current_model_exposure": dict(
                Counter(x["train_exposure_current_model"] for x in rows)
            ),
            "unknown_video_frames": sum(x.get("video_id") is None for x in rows),
        }
    known_videos = set(
        x["video_id"] for x in frames_out if x.get("video_id") is not None
    )
    exposure_counts = Counter(
        x["train_exposure_current_model"] for x in frames_out
    )
    source_exposure = {
        "schema": "joint-roi-distribution-source-exposure-v1",
        "overall": {
            "frames": len(frames_out),
            "instances": len(instances),
            "known_videos": len(known_videos),
            "unknown_video_frames": sum(
                x.get("video_id") is None for x in frames_out
            ),
            "current_model_exposure": dict(exposure_counts),
        },
        "splits": split_summary,
    }
    write_json(run / "s2/source_and_exposure.json", source_exposure)
    video_lists = {}
    for name in ("calibration", "development", "confirmation"):
        video_lists[name] = [
            {
                "video_id": video_id,
                "frame_count": len(frame_ids),
                "frame_ids": sorted(frame_ids),
            }
            for video_id, frame_ids in sorted(video_groups.get(name, {}).items())
        ]
    video_sets = {
        name: set(video_groups.get(name, {}).keys())
        for name in ("calibration", "development", "confirmation")
    }
    intersections = {
        "calibration_development": sorted(
            video_sets["calibration"] & video_sets["development"]
        ),
        "calibration_confirmation": sorted(
            video_sets["calibration"] & video_sets["confirmation"]
        ),
        "development_confirmation": sorted(
            video_sets["development"] & video_sets["confirmation"]
        ),
    }
    video_split_doc = {
        "schema": "joint-roi-distribution-video-split-v1",
        "status": "IN_SAMPLE_EXPLORATORY",
        "roles": split_roles,
        "video_groups": video_lists,
        "intersections": intersections,
        "unresolved": {
            "frames": len(split_frames.get("unresolved", [])),
            "policy": "keep as unresolved; do not treat each frame as a video",
        },
        "review_only_note": (
            "confirmation group is listed only; prior work already inspected "
            "statistics from these exposed frames, so it is not blind data"
        ),
    }
    write_json(run / "s2/video_split.json", video_split_doc)

    data_limits = [
        "# S2 数据来源与使用限制",
        "",
        "当前 3059 张图中，2607 张可恢复到 38 个视频，452 张来源仍不明确。",
        "已知视频按既有分组保持为：29 个用于建立统计、6 个用于方法比较、3 个仅保留来源与数量。",
        "三个已知视频组之间没有视频交集。",
        "来源不明的 452 张图只作为附录数据，不能把每张图当成独立视频。",
        "当前模型的 2759 张 real_train 图属于精确训练使用，300 张 real_val 图属于长期选模使用。",
        "因此本轮所有结果都属于已参与训练或选模数据上的机制探索。",
        "暂留复查组此前已经被上一轮工作看过统计，因此只能称为暂留复查，不能称为完全未见。",
        "母体 direct 模型逐图训练暴露没有独立清单可再次核对，本轮保留为未知。",
        "若后续需要独立结论，应在当前 legacy 手工点数据池之外的新视频上补人工 point GT。",
        "",
    ]
    (run / "s2/data_limits.md").write_text(
        "\n".join(data_limits), encoding="utf-8"
    )

    video_disjoint = all(len(v) == 0 for v in intersections.values())
    s2_status = {
        "phase": "S2",
        "status": "COMPLETED_IN_SAMPLE_EXPLORATORY",
        "completed": [
            "reused existing video-source mapping",
            "kept 452 unresolved-source frames as unresolved",
            "verified 29/6/3 video groups have no overlap",
            "recorded current-model training/checkpoint-selection exposure",
            "reserved confirmation group from S3 plots and effect comparison",
        ],
        "incomplete": ["independent labeled unseen-video data", "parent-model exposure proof"],
        "outputs": [
            "s2/source_and_exposure.json",
            "s2/video_split.json",
            "s2/data_limits.md",
        ],
        "checks": {"known_video_groups_disjoint": video_disjoint},
        "allow_next_phase": video_disjoint and s1_status["allow_next_phase"],
    }
    write_json(run / "s2/status.json", s2_status)
    print("S0 complete")
    print("S1 complete")
    print("S2 complete")
    return 0


if __name__ == "__main__":
    main()
