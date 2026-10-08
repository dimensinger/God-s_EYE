"""Generate paired joint-error simulation sets from full-frame empirical errors."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.top64_uniform_error.generator_adapter import (
    generate_scene_unfiltered,
    scene_to_gt,
)

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("center", "vertex")
GROUPS = ("C0", "L", "LF", "LM", "J_empirical_v1")
SPLITS = {
    "debug": {"count": 8, "source_split": "calibration",
              "geometry_seed": 2026092201, "disturbance_seed": 2026092211},
    "development": {"count": 128, "source_split": "development",
                    "geometry_seed": 2026092202, "disturbance_seed": 2026092212},
    "confirmation": {"count": 512, "source_split": "confirmation",
                     "geometry_seed": 2026092203, "disturbance_seed": 2026092213},
}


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
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def visible_points(scene, kind: str) -> np.ndarray:
    if kind == "vertex":
        values = scene.corners_xy
        mask = scene.gt_visible_corner_mask
    else:
        values = scene.centers_xy
        mask = scene.gt_visible_center_mask
    return np.asarray(values, float)[np.asarray(mask, bool)].reshape(-1, 2)


def ideal_box_xyxy(scene) -> np.ndarray:
    x, y, w, h = scene.cube_bbox
    return np.asarray([x, y, x + w, y + h], dtype=float)


def expand_roi(box: np.ndarray, width: int, height: int,
               margin_each_side: float = 0.25) -> np.ndarray:
    box = np.asarray(box, float).reshape(4)
    bw = max(float(box[2] - box[0]), 2.0)
    bh = max(float(box[3] - box[1]), 2.0)
    low = np.floor([box[0] - margin_each_side * bw,
                    box[1] - margin_each_side * bh])
    high = np.ceil([box[2] + margin_each_side * bw,
                    box[3] + margin_each_side * bh])
    low = np.maximum(low, [0.0, 0.0])
    high = np.minimum(high, [float(width), float(height)])
    if high[0] <= low[0] + 1 or high[1] <= low[1] + 1:
        low = np.maximum([box[0], box[1]], [0.0, 0.0])
        high = np.minimum([box[2], box[3]], [float(width), float(height)])
    return np.asarray([low[0], low[1], high[0], high[1]], float)


def roi_size(roi: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(roi[2:4]) - np.asarray(roi[0:2]), 1.0)


def norm_xy(xy, roi: np.ndarray) -> np.ndarray:
    return (np.asarray(xy, float) - roi[:2]) / roi_size(roi)


def denorm_xy(uv, roi: np.ndarray) -> np.ndarray:
    return roi[:2] + np.asarray(uv, float) * roi_size(roi)


def transferred_box(instance: dict, target_box: np.ndarray,
                    width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    error = instance.get("box_error")
    if error and error.get("residual_xyxy_gt_norm"):
        r = np.asarray(error["residual_xyxy_gt_norm"], float)
        tw = max(target_box[2] - target_box[0], 2.0)
        th = max(target_box[3] - target_box[1], 2.0)
        pred = target_box + np.asarray([
            r[0] * tw, r[1] * th, r[2] * tw, r[3] * th])
    else:
        pred = target_box.copy()
    if pred[2] <= pred[0] + 1 or pred[3] <= pred[1] + 1:
        pred = target_box.copy()
    return pred, expand_roi(pred, width, height)


def direct_distractor_roi(instance: dict, source_hw,
                          target_width: int, target_height: int):
    roi = instance.get("roi")
    if not roi:
        return None
    sh, sw = source_hw
    r = np.asarray(roi["xyxy"], float)
    scaled = np.asarray([
        r[0] / sw * target_width,
        r[1] / sh * target_height,
        r[2] / sw * target_width,
        r[3] / sh * target_height,
    ])
    scaled[:2] = np.maximum(scaled[:2], [0, 0])
    scaled[2:] = np.minimum(
        scaled[2:], [target_width, target_height])
    if scaled[2] <= scaled[0] + 1 or scaled[3] <= scaled[1] + 1:
        return None
    return scaled


def gt_state_records(instance: dict) -> dict[str, list[dict]]:
    if instance.get("association_relation") != "ASSOCIATED":
        return {kind: [] for kind in KINDS}
    by_gid = {}
    swaps = {}
    for event in instance.get("point_events", []):
        gid = event.get("gt_point_id")
        if gid is None:
            continue
        gid = int(gid)
        if event["event_type"] == "SUSPECTED_CLASS_SWAP":
            swaps[gid] = event
        elif event["event_type"] in (
                "MATCHED_20PX", "MISSING_ANNOTATED_POINT"):
            by_gid[gid] = event
    out = {kind: [] for kind in KINDS}
    for gid, event in by_gid.items():
        base = swaps.get(gid, event)
        state = ("swap" if gid in swaps else
                 "matched" if event["event_type"] == "MATCHED_20PX"
                 else "missing")
        record = {
            "state": state,
            "kind": event.get("kind") or event.get("gt_kind"),
            "gt_point_id": gid,
            "gt_norm": event.get("gt_xy_roi_norm"),
            "confidence": base.get("confidence"),
            "residual_norm": event.get("residual_roi_norm"),
            "residual_px": event.get("residual_full_px"),
        }
        if state == "swap":
            record["observed_kind"] = base["pred_kind"]
            record["residual_px"] = (
                np.asarray(base["pred_xy_full"], float)
                - np.asarray(base["gt_xy_full"], float)
            ).tolist()
            roi = instance.get("roi")
            if roi:
                size = np.asarray(
                    [roi["width"], roi["height"]], float)
                record["residual_norm"] = (
                    np.asarray(record["residual_px"], float)
                    / np.maximum(size, 1.0)
                ).tolist()
        if record["kind"] in out and record["gt_norm"] is not None:
            out[record["kind"]].append(record)
    return out


def matched_record_pools(frames: list[dict]):
    by_video = defaultdict(list)
    by_split = defaultdict(list)
    for frame in frames:
        video = str(frame.get("video_id"))
        split = str(frame.get("split"))
        for instance in frame.get("instances", []):
            states = gt_state_records(instance)
            for kind in KINDS:
                for record in states[kind]:
                    item = {
                        **record,
                        "video_id": frame.get("video_id"),
                        "split": split,
                    }
                    by_video[(video, kind)].append(item)
                    by_split[(split, kind)].append(item)
    return by_video, by_split


def choose_record(rng, pool_by_video, pool_by_split,
                  source_frame: dict, kind: str,
                  require_matched: bool = False):
    video_key = (str(source_frame.get("video_id")), kind)
    split_key = (str(source_frame.get("split")), kind)
    candidates = list(pool_by_video.get(video_key, []))
    if require_matched:
        candidates = [r for r in candidates if r["state"] == "matched"]
    if candidates:
        return candidates[int(rng.integers(len(candidates)))], "same_video"
    candidates = list(pool_by_split.get(split_key, []))
    if require_matched:
        candidates = [r for r in candidates if r["state"] == "matched"]
    if not candidates:
        raise RuntimeError(f"no empirical point records for {split_key}")
    return candidates[int(rng.integers(len(candidates)))], "same_split"


def choose_nearest_record(pool_by_video, pool_by_split,
                          source_frame: dict, kind: str,
                          target_uv: np.ndarray,
                          require_matched: bool = False):
    choices = []
    for source_name, pool, key in (
        ("same_video", pool_by_video,
         (str(source_frame.get("video_id")), kind)),
        ("same_split", pool_by_split,
         (str(source_frame.get("split")), kind)),
    ):
        candidates = [
            r for r in pool.get(key, [])
            if r.get("gt_norm") is not None
            and (not require_matched or r["state"] == "matched")
        ]
        if not candidates:
            continue
        distances = np.linalg.norm(
            np.asarray([r["gt_norm"] for r in candidates], float)
            - np.asarray(target_uv, float).reshape(1, 2),
            axis=1,
        )
        index = int(np.argmin(distances))
        choices.append((
            float(distances[index]), source_name, candidates[index]))
        if float(distances[index]) <= 0.25:
            break
    if not choices:
        raise RuntimeError(
            f"no empirical point records for {source_frame.get('split')}:{kind}")
    distance, source_name, record = min(
        choices, key=lambda item: (item[0], item[1]))
    return {**record, "migration_distance_norm": distance}, source_name, distance


def associate_states(target_xy: np.ndarray, target_roi: np.ndarray,
                     source_records: list[dict]):
    if not len(target_xy) or not source_records:
        return {}, [
            {"target_index": i, "reason": "NO_SOURCE_POINT"}
            for i in range(len(target_xy))
        ]
    source = [r for r in source_records if r.get("gt_norm") is not None]
    if not source:
        return {}, [
            {"target_index": i, "reason": "NO_SOURCE_NORM"}
            for i in range(len(target_xy))
        ]
    tn = np.asarray([norm_xy(xy, target_roi) for xy in target_xy], float)
    sn = np.asarray([r["gt_norm"] for r in source], float)
    dist = np.linalg.norm(tn[:, None, :] - sn[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(dist)
    assigned = {}
    insufficient = []
    for ti, si in zip(rows.tolist(), cols.tolist()):
        d = float(dist[ti, si])
        if d <= 0.25:
            assigned[ti] = {
                **source[si],
                "migration_distance_norm": d,
            }
        else:
            insufficient.append({
                "target_index": ti,
                "reason": "DIST_GT_0P25",
                "distance_norm": d,
            })
    seen = set(assigned)
    seen.update(x["target_index"] for x in insufficient)
    insufficient.extend(
        {"target_index": i, "reason": "UNASSIGNED"}
        for i in range(len(target_xy))
        if i not in seen
    )
    return assigned, insufficient


def make_point(kind: str, xy: np.ndarray, confidence: float,
               roi: np.ndarray) -> dict:
    uv = norm_xy(xy, roi)
    return {
        "kind": kind,
        "xy_full": [float(xy[0]), float(xy[1])],
        "xy_roi_norm": [float(uv[0]), float(uv[1])],
        "xy_detector_bbox_norm": [float(uv[0]), float(uv[1])],
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
        "crop_side_x": float(roi[2] - roi[0]),
        "crop_side_y": float(roi[3] - roi[1]),
    }


def perturb_point(target_xy: np.ndarray, record: dict,
                  roi: np.ndarray, mode: str) -> np.ndarray:
    if mode == "normalized":
        residual = record.get("residual_norm")
        if residual is None:
            return target_xy.copy()
        return target_xy + np.asarray(residual, float) * roi_size(roi)
    residual = record.get("residual_px")
    if residual is None:
        return target_xy.copy()
    return target_xy + np.asarray(residual, float)


def classify_instance_for_primary(frame: dict, rng):
    clear = [
        i for i in frame.get("instances", [])
        if i.get("association_relation") == "ASSOCIATED"
        and i.get("predicted_box")
        and i.get("roi")
    ]
    if not clear:
        return None
    return clear[int(rng.integers(len(clear)))]


def build_correct_roi(scene, source_frame: dict, primary):
    target_box = ideal_box_xyxy(scene)
    if primary is None:
        return (
            target_box,
            expand_roi(target_box, scene.width, scene.height),
            "ideal_fallback",
        )
    pred_box, roi = transferred_box(
        primary, target_box, scene.width, scene.height)
    return pred_box, roi, "transferred_box_error"


def build_primary_variants(scene, source_frame: dict, primary, rng,
                           pool_by_video, pool_by_split,
                           residual_mode: str = "normalized"):
    target = {kind: visible_points(scene, kind) for kind in KINDS}
    pred_box, roi, roi_mode = build_correct_roi(
        scene, source_frame, primary)
    states = (
        gt_state_records(primary)
        if primary is not None
        else {kind: [] for kind in KINDS}
    )
    output = {
        group: {kind: [] for kind in KINDS}
        for group in GROUPS
    }
    migration = {
        "roi_mode": roi_mode,
        "correspondence": [],
        "direct_correspondence_issues": [],
        "supplements": [],
        "final_insufficient": [],
        "target_point_count": int(sum(len(target[k]) for k in KINDS)),
        "insufficient_count": 0,
    }
    for kind in KINDS:
        assigned, direct_issues = associate_states(
            target[kind], roi, states[kind])
        migration["direct_correspondence_issues"].extend(
            [{"kind": kind, **item} for item in direct_issues]
        )
        for ti, target_xy in enumerate(target[kind]):
            record = assigned.get(ti)
            if record is None:
                target_uv = norm_xy(target_xy, roi)
                record, supplement_reason, supplement_distance = (
                    choose_nearest_record(
                        pool_by_video, pool_by_split,
                        source_frame, kind, target_uv))
                supplement = {
                    "kind": kind,
                    "target_index": ti,
                    "reason": supplement_reason,
                    "state": record["state"],
                    "distance_norm": supplement_distance,
                }
                migration["supplements"].append(supplement)
                if supplement_distance > 0.25:
                    migration["insufficient_count"] += 1
                    failure = {
                        **supplement,
                        "reason": "SUPPLEMENT_DIST_GT_0P25",
                    }
                    migration["final_insufficient"].append(failure)
                    migration["correspondence"].append(failure)

            output["C0"][kind].append(
                make_point(kind, target_xy, 0.95, roi))
            position_record = record
            if (position_record["state"] == "missing"
                    or position_record.get("residual_norm") is None):
                target_uv = norm_xy(target_xy, roi)
                position_record, source, distance = choose_nearest_record(
                    pool_by_video, pool_by_split, source_frame, kind,
                    target_uv, require_matched=True)
                migration["supplements"].append({
                    "kind": kind,
                    "target_index": ti,
                    "reason": "position_only_" + source,
                    "state": position_record["state"],
                    "distance_norm": distance,
                })
            pos_xy = perturb_point(
                target_xy, position_record, roi, residual_mode)
            conf = position_record.get("confidence")
            conf = 0.75 if conf is None else float(conf)
            output["L"][kind].append(
                make_point(kind, pos_xy, conf, roi))
            output["LF"][kind].append(
                make_point(kind, pos_xy, conf, roi))
            if record["state"] != "missing":
                lm_xy = perturb_point(
                    target_xy, record, roi, residual_mode)
                lm_conf = record.get("confidence")
                lm_conf = 0.75 if lm_conf is None else float(lm_conf)
                output["LM"][kind].append(
                    make_point(kind, lm_xy, lm_conf, roi))

            if record["state"] == "matched":
                jxy = perturb_point(
                    target_xy, record, roi, residual_mode)
                jconf = record.get("confidence")
                jconf = 0.75 if jconf is None else float(jconf)
                output["J_empirical_v1"][kind].append(
                    make_point(kind, jxy, jconf, roi))
            elif record["state"] == "swap":
                jxy = perturb_point(
                    target_xy, record, roi, residual_mode)
                observed_kind = record.get("observed_kind", kind)
                jconf = record.get("confidence")
                jconf = 0.75 if jconf is None else float(jconf)
                output["J_empirical_v1"][observed_kind].append(
                    make_point(observed_kind, jxy, jconf, roi))

    if primary is not None:
        for event in primary.get("point_events", []):
            if event["event_type"] != "EXTRA_OBSERVATION":
                continue
            uv = event.get("pred_xy_roi_norm")
            if uv is None:
                continue
            xy = denorm_xy(uv, roi)
            kind = event["kind"]
            conf = float(event.get("confidence") or 0.25)
            point = make_point(kind, xy, conf, roi)
            output["LF"][kind].append(point)
            output["J_empirical_v1"][kind].append(dict(point))

    return output, pred_box, roi, migration


def direct_distractor_points(instance: dict, source_frame: dict,
                             target_roi: np.ndarray):
    points = {kind: [] for kind in KINDS}
    allowed = {
        "MATCHED_20PX",
        "EXTRA_OBSERVATION",
        "UNKNOWN_PREDICTION_ASSOCIATION",
    }
    for event in instance.get("point_events", []):
        if event.get("event_type") not in allowed:
            continue
        uv = event.get("pred_xy_roi_norm")
        if uv is None:
            continue
        kind = event.get("kind")
        if kind not in KINDS:
            continue
        xy = denorm_xy(uv, target_roi)
        points[kind].append(
            make_point(
                kind,
                xy,
                float(event.get("confidence") or 0.25),
                target_roi,
            )
        )
    return points


def observation_from_boxes(frame_key: str, scene, boxes: list[dict],
                           fallback_box: dict | None = None) -> dict:
    all_points = {kind: [] for kind in KINDS}
    for box in boxes:
        for kind in KINDS:
            all_points[kind].extend(box["points"][kind])
    primary = next(
        (b for b in boxes if b.get("role") == "primary"),
        None,
    )
    primary = primary or (boxes[0] if boxes else fallback_box)
    top_roi = primary["roi"] if primary else None
    return {
        "frame_key": frame_key,
        "K": scene.K.tolist(),
        "image_size": [scene.width, scene.height],
        "vertices_xy": [
            p["xy_full"] for p in all_points["vertex"]
        ],
        "centers_xy": [
            p["xy_full"] for p in all_points["center"]
        ],
        "vertex_observations": all_points["vertex"],
        "center_observations": all_points["center"],
        "observed_roi_xyxy": top_roi,
        "observed_rois": boxes,
        "timestamp_s": None,
        "observation_contract": "multi_roi_joint_error_v1",
    }


def build_scene_rows(split_name: str, cfg: dict, frames: list[dict],
                     pool_by_video, pool_by_split):
    source_frames = [
        f for f in frames
        if f.get("split") == cfg["source_split"]
        and f.get("video_id") is not None
    ]
    if not source_frames:
        raise RuntimeError(f"no source frames for {split_name}")
    rng = np.random.default_rng(cfg["disturbance_seed"])
    observations = {group: [] for group in GROUPS}
    observations["J_pixel_sensitivity"] = []
    hidden = {group: [] for group in observations}
    migrations = []

    for index in range(cfg["count"]):
        scene_seed = cfg["geometry_seed"] + index
        scene, scene_meta = generate_scene_unfiltered(
            index, scene_seed)
        source_frame = source_frames[
            int(rng.integers(len(source_frames)))
        ]
        primary = classify_instance_for_primary(source_frame, rng)
        variants, pred_box, correct_roi, migration = build_primary_variants(
            scene, source_frame, primary, rng,
            pool_by_video, pool_by_split,
            residual_mode="normalized",
        )
        pixel_variants, _, _, _ = build_primary_variants(
            scene, source_frame, primary, rng,
            pool_by_video, pool_by_split,
            residual_mode="pixel",
        )
        migration.update({
            "scene_index": index,
            "source_frame_id": source_frame["frame_id"],
            "source_video_id": source_frame.get("video_id"),
            "source_split": source_frame.get("split"),
            "source_predicted_box_count": len(
                source_frame.get("predicted_boxes", [])),
            "source_zero_box": len(
                source_frame.get("predicted_boxes", [])) == 0,
            "source_zero_point": (
                source_frame.get("predicted_point_count", 0) == 0),
            "scene_generation": scene_meta,
            "target_roi_sqrt_area": float(
                math.sqrt(np.prod(roi_size(correct_roi)))),
            "residual_mode": "roi_normalized",
        })
        migrations.append(migration)
        boxes_by_group = {group: [] for group in GROUPS}
        fallback = {
            "role": "diagnostic_fallback",
            "roi": correct_roi.tolist(),
            "box_xyxy": pred_box.tolist(),
            "points": {
                kind: variants["C0"][kind]
                for kind in KINDS
            },
        }

        for group in ("C0", "L", "LF", "LM"):
            boxes_by_group[group].append({
                "roi_id": 0,
                "role": "primary",
                "box_xyxy": pred_box.tolist(),
                "roi": correct_roi.tolist(),
                "points": variants[group],
            })

        if len(source_frame.get("predicted_boxes", [])) > 0:
            if primary is not None:
                boxes_by_group["J_empirical_v1"].append({
                    "roi_id": 0,
                    "role": "primary",
                    "box_xyxy": pred_box.tolist(),
                    "roi": correct_roi.tolist(),
                    "points": variants["J_empirical_v1"],
                })
            for inst in source_frame.get("instances", []):
                if (primary is not None
                        and inst["instance_id"] == primary["instance_id"]):
                    continue
                if not inst.get("predicted_box") or not inst.get("roi"):
                    continue
                if inst.get("association_relation") == "ASSOCIATED":
                    ibox, iroi = transferred_box(
                        inst, ideal_box_xyxy(scene),
                        scene.width, scene.height)
                    ivariants, _, _, _ = build_primary_variants(
                        scene, source_frame, inst, rng,
                        pool_by_video, pool_by_split,
                        residual_mode="normalized",
                    )
                    points = ivariants["J_empirical_v1"]
                    role = "additional_associated_approximation"
                else:
                    iroi = direct_distractor_roi(
                        inst, source_frame["image_hw"],
                        scene.width, scene.height)
                    if iroi is None:
                        continue
                    ibox = iroi.copy()
                    points = direct_distractor_points(
                        inst, source_frame, iroi)
                    role = "distractor_or_unclear"
                boxes_by_group["J_empirical_v1"].append({
                    "roi_id": len(
                        boxes_by_group["J_empirical_v1"]),
                    "role": role,
                    "box_xyxy": np.asarray(
                        ibox, float).tolist(),
                    "roi": np.asarray(iroi, float).tolist(),
                    "points": points,
                })

        for group in GROUPS:
            key = f"{split_name}:{index:04d}:{group}"
            observations[group].append(
                observation_from_boxes(
                    key, scene, boxes_by_group[group], fallback))
            hidden[group].append({
                "frame_key": key,
                "condition": group,
                "scene": scene_to_gt(scene),
            })

        pboxes = []
        if (len(source_frame.get("predicted_boxes", [])) > 0
                and primary is not None):
            pboxes.append({
                "roi_id": 0,
                "role": "primary",
                "box_xyxy": pred_box.tolist(),
                "roi": correct_roi.tolist(),
                "points": pixel_variants["J_empirical_v1"],
            })
        pkey = (
            f"{split_name}:{index:04d}:J_pixel_sensitivity")
        observations["J_pixel_sensitivity"].append(
            observation_from_boxes(
                pkey, scene, pboxes, fallback))
        hidden["J_pixel_sensitivity"].append({
            "frame_key": pkey,
            "condition": "J_pixel_sensitivity",
            "scene": scene_to_gt(scene),
        })

    return observations, hidden, migrations


def update_point_for_roi(point: dict, roi: np.ndarray) -> None:
    uv = norm_xy(point["xy_full"], roi)
    point["xy_roi_norm"] = [float(uv[0]), float(uv[1])]
    point["xy_detector_bbox_norm"] = [float(uv[0]), float(uv[1])]
    point["crop_side_x"] = float(roi[2] - roi[0])
    point["crop_side_y"] = float(roi[3] - roi[1])


def sync_single_roi(row: dict) -> None:
    boxes = row.get("observed_rois", [])
    if len(boxes) != 1:
        return
    boxes[0]["roi"] = list(row["observed_roi_xyxy"])
    boxes[0]["points"] = {
        "center": json.loads(json.dumps(row["center_observations"])),
        "vertex": json.loads(json.dumps(row["vertex_observations"])),
    }


def add_stress_sets(dev_dir: Path, seed: int = 2026092212):
    source_obs = read_jsonl(
        dev_dir / "J_empirical_v1/observations.jsonl")
    source_gt = read_jsonl(
        dev_dir / "J_empirical_v1/hidden_gt.jsonl")
    gt_by_base = {
        r["frame_key"].replace(":J_empirical_v1", ""): r
        for r in source_gt
    }
    rng = np.random.default_rng(seed + 1000)
    occ_rows, edge_rows = [], []
    occ_gt, edge_gt = [], []
    stress_log = []
    for row in source_obs:
        base = row["frame_key"].replace(
            ":J_empirical_v1", "")
        width, height = row["image_size"]

        occ = json.loads(json.dumps(row))
        occ["frame_key"] = base + ":S_occ"
        long_side = float(rng.uniform(0.3, 0.8))
        short_side = float(rng.uniform(0.1, 0.3))
        if rng.random() < 0.5:
            rw, rh = long_side, short_side
        else:
            rw, rh = short_side, long_side
        cx, cy = rng.random(2)
        lo = np.asarray([cx - rw / 2, cy - rh / 2])
        hi = np.asarray([cx + rw / 2, cy + rh / 2])
        removed = 0
        for kind_key, xy_key in (
            ("vertex_observations", "vertices_xy"),
            ("center_observations", "centers_xy"),
        ):
            kept = []
            for p in occ[kind_key]:
                uv = np.asarray(
                    p.get("xy_roi_norm", [np.nan, np.nan]), float)
                inside = bool(
                    np.all(uv >= lo) and np.all(uv <= hi))
                if inside:
                    removed += 1
                else:
                    kept.append(p)
            occ[kind_key] = kept
            occ[xy_key] = [p["xy_full"] for p in kept]
        sync_single_roi(occ)
        occ_rows.append(occ)
        gt = json.loads(json.dumps(gt_by_base[base]))
        gt["frame_key"] = occ["frame_key"]
        gt["condition"] = "S_occ"
        occ_gt.append(gt)

        edge = json.loads(json.dumps(row))
        edge["frame_key"] = base + ":S_edge"
        side = ("left", "right", "top", "bottom")[
            int(rng.integers(0, 4))]
        fraction = (0.10, 0.20)[int(rng.integers(0, 2))]
        original_roi = np.asarray(edge["observed_roi_xyxy"], float)
        x0, y0, x1, y1 = original_roi.tolist()
        roi_width = x1 - x0
        roi_height = y1 - y0
        if side == "left":
            x0 += roi_width * fraction
        elif side == "right":
            x1 -= roi_width * fraction
        elif side == "top":
            y0 += roi_height * fraction
        else:
            y1 -= roi_height * fraction
        new_roi = np.asarray([x0, y0, x1, y1], float)
        edge["observed_roi_xyxy"] = new_roi.tolist()
        removed_edge = 0
        for kind_key, xy_key in (
            ("vertex_observations", "vertices_xy"),
            ("center_observations", "centers_xy"),
        ):
            kept = []
            for point in edge[kind_key]:
                x, y = point["xy_full"]
                if x0 <= x < x1 and y0 <= y < y1:
                    update_point_for_roi(point, new_roi)
                    kept.append(point)
                else:
                    removed_edge += 1
            edge[kind_key] = kept
            edge[xy_key] = [p["xy_full"] for p in kept]
        sync_single_roi(edge)
        edge_rows.append(edge)
        gt2 = json.loads(json.dumps(gt_by_base[base]))
        gt2["frame_key"] = edge["frame_key"]
        gt2["condition"] = "S_edge"
        edge_gt.append(gt2)
        stress_log.append({
            "base": base,
            "occ_removed": removed,
            "edge_removed": removed_edge,
            "edge_side": side,
            "edge_fraction": fraction,
        })

    for name, rows, gts in (
        ("S_occ", occ_rows, occ_gt),
        ("S_edge", edge_rows, edge_gt),
    ):
        group_dir = dev_dir / name
        group_dir.mkdir(exist_ok=True)
        write_jsonl(group_dir / "observations.jsonl", rows)
        write_jsonl(group_dir / "hidden_gt.jsonl", gts)

    write_json(dev_dir / "stress_summary.json", {
        "seed": seed + 1000,
        "rows": stress_log,
        "S_occ": {
            "frames": len(occ_rows),
            "zero_points": sum(
                not (r["vertices_xy"] or r["centers_xy"])
                for r in occ_rows),
        },
        "S_edge": {
            "frames": len(edge_rows),
            "zero_points": sum(
                not (r["vertices_xy"] or r["centers_xy"])
                for r in edge_rows),
        },
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="20260922_run001")
    parser.add_argument(
        "--split",
        choices=tuple(SPLITS) + ("all",),
        default="all",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    run = root / "artifacts/pose_joint_error_v1" / args.run_id
    frames = read_jsonl(run / "p1/frame_error_bank.jsonl")
    pool_by_video, pool_by_split = matched_record_pools(frames)
    p2 = run / "p2"
    p2.mkdir(parents=True, exist_ok=True)
    selected = (
        SPLITS
        if args.split == "all"
        else {args.split: SPLITS[args.split]}
    )
    overall = {}

    for split_name, cfg in selected.items():
        split_dir = p2 / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        observations, hidden, migrations = build_scene_rows(
            split_name, cfg, frames,
            pool_by_video, pool_by_split)
        for group, rows in observations.items():
            group_dir = split_dir / group
            group_dir.mkdir(parents=True, exist_ok=True)
            write_jsonl(
                group_dir / "observations.jsonl", rows)
            write_jsonl(
                group_dir / "hidden_gt.jsonl", hidden[group])
        write_jsonl(
            split_dir / "migration_rows.jsonl", migrations)

        target_points = sum(
            row["target_point_count"] for row in migrations)
        insufficient = sum(
            row["insufficient_count"] for row in migrations)
        supplement_count = sum(
            len(row["supplements"]) for row in migrations)
        source_boxes = Counter(
            row["source_predicted_box_count"]
            for row in migrations)
        scale_values = [
            row["target_roi_sqrt_area"] for row in migrations
        ]
        summary = {
            "split": split_name,
            "config": cfg,
            "scenes": cfg["count"],
            "source_frames_available": sum(
                f.get("split") == cfg["source_split"]
                and f.get("video_id") is not None
                for f in frames),
            "target_points": target_points,
            "insufficient_correspondence": insufficient,
            "insufficient_fraction": (
                insufficient / target_points
                if target_points else None),
            "supplement_count": supplement_count,
            "source_box_count_distribution": dict(source_boxes),
            "zero_box_sources": sum(
                row["source_zero_box"] for row in migrations),
            "zero_point_sources": sum(
                row["source_zero_point"] for row in migrations),
            "target_roi_sqrt_area": {
                "min": float(np.min(scale_values)),
                "max": float(np.max(scale_values)),
                "p50": float(np.percentile(scale_values, 50)),
                "p95": float(np.percentile(scale_values, 95)),
            },
        }
        write_json(
            split_dir / "simulation_summary.json", summary)
        write_json(
            split_dir / "simulation_config.json",
            {
                **cfg,
                "groups": list(observations),
                "main_residual_transfer": "roi_normalized",
                "sensitivity_residual_transfer":
                    "original_full_image_pixels",
                "association_threshold_roi_norm": 0.25,
                "roi_margin_each_side": 0.25,
                "multi_box_policy": (
                    "all source predicted boxes retained; "
                    "additional associated boxes map to the same "
                    "single-cube geometry as an explicit approximation; "
                    "unclear/pred-only boxes transfer by image-normalized ROI"
                ),
                "gt_isolation": (
                    "hidden_gt and migration_rows are generation/evaluation "
                    "only and are not solver inputs"
                ),
            },
        )
        overall[split_name] = summary
        if split_name == "development":
            add_stress_sets(
                split_dir, cfg["disturbance_seed"])

    write_json(p2 / "summary.json", overall)
    print(json.dumps(overall, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
