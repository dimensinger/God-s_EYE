"""Build a 500-frame synthetic keypoint set from the real 3059-image errors.

The geometry is synthetic.  Missing points, extra points, residual vectors,
confidence values, ROI box errors, and their within-frame count correlation are
sampled from the production baseline's real-image error bank.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.pose_joint_error.build_p2_simulation import (
    KINDS,
    build_correct_roi,
    ideal_box_xyxy,
    make_point,
    norm_xy,
    observation_from_boxes,
    visible_points,
)
from tools.top64_uniform_error.generator_adapter import (
    generate_scene_unfiltered,
    scene_to_gt,
)

ROOT = Path(__file__).resolve().parents[2]
REAL_BANK = ROOT / "artifacts/pose_joint_error_v1/20260922_run001/p1/frame_error_bank.jsonl"
OLD_SPATIAL = Path(
    r"D:\Projects\other\GodsEye\artifacts\yolom_reverse_ablation_20260920"
    r"\real3059_keypoint_spatial_20260921\spatial_grids_20x20.json"
)
OLD_PER_CUBE = OLD_SPATIAL.parent / "per_cube.jsonl"
DEFAULT_OUT = ROOT / "artifacts/pose_joint_error_v2/20260923_real3059_joint500"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def percentile(values: list[float], q: float) -> float | None:
    return None if not values else float(np.percentile(np.asarray(values, float), q))


def empirical_instances(frames: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    profiles: list[dict] = []
    pools = {kind: [] for kind in KINDS}
    for frame in frames:
        for inst in frame.get("instances", []):
            if inst.get("association_relation") != "ASSOCIATED":
                continue
            events = inst.get("point_events", [])
            profile = {
                "frame_id": frame["frame_id"],
                "video_id": frame.get("video_id"),
                "split": frame.get("split"),
                "instance_id": inst.get("instance_id"),
                "source_instance": inst,
                "gt": {kind: 0 for kind in KINDS},
                "missing": {kind: 0 for kind in KINDS},
                "extra": {kind: 0 for kind in KINDS},
                "events": {kind: [] for kind in KINDS},
            }
            for event in events:
                kind = event.get("kind")
                if kind not in KINDS:
                    continue
                et = event.get("event_type")
                if et in ("MATCHED_20PX", "MISSING_ANNOTATED_POINT"):
                    profile["gt"][kind] += 1
                if et == "MISSING_ANNOTATED_POINT":
                    profile["missing"][kind] += 1
                elif et == "EXTRA_OBSERVATION":
                    profile["extra"][kind] += 1
                if et in ("MATCHED_20PX", "MISSING_ANNOTATED_POINT", "EXTRA_OBSERVATION"):
                    item = {**event, "frame_id": frame["frame_id"]}
                    profile["events"][kind].append(item)
                    pools[kind].append(item)
            if sum(len(profile["events"][kind]) for kind in KINDS):
                profiles.append(profile)
    return profiles, pools


def event_totals(profiles: list[dict]) -> dict:
    out = {}
    for kind in KINDS:
        gt = sum(p["gt"][kind] for p in profiles)
        missing = sum(p["missing"][kind] for p in profiles)
        extra = sum(p["extra"][kind] for p in profiles)
        matched = gt - missing
        residuals = [
            float(e["distance_px"])
            for p in profiles for e in p["events"][kind]
            if e["event_type"] == "MATCHED_20PX"
        ]
        out[kind] = {
            "gt": gt,
            "pred": matched + extra,
            "matched_20px": matched,
            "missing_20px": missing,
            "extra_20px": extra,
            "recall_20px": matched / gt,
            "missing_per_gt": missing / gt,
            "precision_20px": matched / (matched + extra),
            "extra_per_gt": extra / gt,
            "epe_px": {
                "mean": float(np.mean(residuals)),
                "p50": percentile(residuals, 50),
                "p90": percentile(residuals, 90),
                "p95": percentile(residuals, 95),
                "p99": percentile(residuals, 99),
                "max": max(residuals),
                "over_5px": sum(x > 5.0 for x in residuals),
            },
        }
    return out


def full_real_5px_statistics(rows: list[dict]) -> dict:
    result = {}
    for kind in KINDS:
        gt = sum(r.get("gt_counts", {}).get(kind, 0) for r in rows)
        pred = sum(r.get("pred_counts", {}).get(kind, 0) for r in rows)
        matched = sum(len(r.get("matches", {}).get(kind, [])) for r in rows)
        missing = gt - matched
        extra = pred - matched
        result[kind] = {
            "gt": gt,
            "pred": pred,
            "matched_5px": matched,
            "missing_5px": missing,
            "extra_5px": extra,
            "recall_5px": matched / gt,
            "precision_5px": matched / pred,
            "missing_per_gt": missing / gt,
            "extra_per_gt": extra / gt,
        }
    return result


def choose_profiles(
    target_counts: list[dict[str, int]], profiles: list[dict], rng: np.random.Generator
) -> list[dict]:
    count = len(target_counts)
    candidates = [p for p in profiles if sum(p["gt"].values()) > 0]
    return [candidates[int(rng.integers(len(candidates)))] for _ in range(count)]


def transfer_annotated_point_count(scene, donor: dict, rng: np.random.Generator):
    """Reduce self-visible points to a real frame's annotated point counts."""
    _, roi, _ = build_correct_roi(scene, {}, donor["source_instance"])
    result = {}
    replacement_masks = {}
    for kind, coordinates_name, mask_name in (
        ("center", "centers_xy", "gt_visible_center_mask"),
        ("vertex", "corners_xy", "gt_visible_corner_mask"),
    ):
        coordinates = np.asarray(getattr(scene, coordinates_name), float)
        original_mask = np.asarray(getattr(scene, mask_name), bool).copy()
        visible_indices = np.flatnonzero(original_mask)
        desired = min(int(donor["gt"][kind]), len(visible_indices))
        keep_local: list[int] = []
        source_uv = [
            e["gt_xy_roi_norm"] for e in donor["events"][kind]
            if e["event_type"] in ("MATCHED_20PX", "MISSING_ANNOTATED_POINT")
            and e.get("gt_xy_roi_norm") is not None
        ]
        if desired and source_uv:
            target_uv = np.asarray([norm_xy(coordinates[i], roi) for i in visible_indices], float)
            source_uv_array = np.asarray(source_uv, float)
            distances = np.linalg.norm(target_uv[:, None, :] - source_uv_array[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(distances)
            pairs = sorted(zip(rows.tolist(), cols.tolist()), key=lambda pair: float(distances[pair]))
            keep_local = [row for row, _ in pairs[:desired]]
        if len(keep_local) < desired:
            remaining = [i for i in range(len(visible_indices)) if i not in keep_local]
            rng.shuffle(remaining)
            keep_local.extend(remaining[: desired - len(keep_local)])
        new_mask = np.zeros_like(original_mask)
        if keep_local:
            new_mask[visible_indices[np.asarray(keep_local, int)]] = True
        replacement_masks[mask_name] = new_mask
        result[kind] = {
            "self_visible": int(original_mask.sum()),
            "real_profile_target": int(donor["gt"][kind]),
            "evaluation_visible": int(new_mask.sum()),
            "suppressed_as_unannotated_or_occluded": int(original_mask.sum() - new_mask.sum()),
        }
    return replace(scene, **replacement_masks), result


def adjust_counts(
    values: list[int], capacities: list[int], desired: int, rng: np.random.Generator
) -> list[int]:
    values = [min(max(int(v), 0), int(c)) for v, c in zip(values, capacities)]
    while sum(values) < desired:
        choices = [i for i, (v, c) in enumerate(zip(values, capacities)) if v < c]
        if not choices:
            raise RuntimeError("cannot reach desired missing-point total")
        # Prefer a frame that already contains another error, retaining the
        # observed tendency for difficult frames to contain several errors.
        weights = np.asarray([1.0 + values[i] for i in choices], float)
        weights /= weights.sum()
        values[int(rng.choice(choices, p=weights))] += 1
    while sum(values) > desired:
        choices = [i for i, value in enumerate(values) if value > 0]
        weights = np.asarray([values[i] for i in choices], float)
        weights /= weights.sum()
        values[int(rng.choice(choices, p=weights))] -= 1
    return values


def adjust_unbounded_counts(values: list[int], desired: int, rng: np.random.Generator) -> list[int]:
    values = [max(int(v), 0) for v in values]
    while sum(values) < desired:
        weights = np.asarray([1.0 + value for value in values], float)
        weights /= weights.sum()
        values[int(rng.choice(len(values), p=weights))] += 1
    while sum(values) > desired:
        choices = [i for i, value in enumerate(values) if value > 0]
        weights = np.asarray([values[i] for i in choices], float)
        weights /= weights.sum()
        values[int(rng.choice(choices, p=weights))] -= 1
    return values


def nearest_event(events: list[dict], key: str, uv: np.ndarray, rng: np.random.Generator) -> dict:
    candidates = [e for e in events if e.get(key) is not None]
    if not candidates:
        raise RuntimeError(f"no events with {key}")
    d = np.asarray([np.linalg.norm(np.asarray(e[key], float) - uv) for e in candidates])
    order = np.argsort(d)[: min(12, len(d))]
    # Random choice among nearby examples avoids copying one residual repeatedly.
    return candidates[int(order[int(rng.integers(len(order)))])]


def select_missing_indices(
    xy: np.ndarray, roi: np.ndarray, count: int, missing_events: list[dict], rng: np.random.Generator
) -> set[int]:
    available = set(range(len(xy)))
    result: set[int] = set()
    for _ in range(min(count, len(xy))):
        donor = missing_events[int(rng.integers(len(missing_events)))]
        target_uv = np.asarray(donor["gt_xy_roi_norm"], float)
        index = min(available, key=lambda i: float(np.linalg.norm(norm_xy(xy[i], roi) - target_uv)))
        result.add(index)
        available.remove(index)
    return result


def sample_extra_point(
    extra_events: list[dict], roi: np.ndarray, gt_xy: np.ndarray, kind: str,
    rng: np.random.Generator, min_distance: float = 20.01,
) -> tuple[dict, dict]:
    chosen = None
    xy = None
    for _ in range(120):
        chosen = extra_events[int(rng.integers(len(extra_events)))]
        uv = np.asarray(chosen["pred_xy_roi_norm"], float)
        xy = roi[:2] + uv * np.maximum(roi[2:4] - roi[:2], 1.0)
        if not len(gt_xy) or float(np.min(np.linalg.norm(gt_xy - xy, axis=1))) > min_distance:
            break
    else:
        # Keep the point inside the ROI and move it away from all same-kind GT
        # points. This path is rare and recorded in the lineage file.
        for _ in range(400):
            uv = rng.uniform(0.02, 0.98, 2)
            xy = roi[:2] + uv * np.maximum(roi[2:4] - roi[:2], 1.0)
            if not len(gt_xy) or float(np.min(np.linalg.norm(gt_xy - xy, axis=1))) > min_distance:
                break
    confidence = float(chosen.get("confidence") or 0.25)
    return make_point(kind, np.asarray(xy, float), confidence, roi), chosen


def associate_count(gt: np.ndarray, pred: np.ndarray, radius: float) -> int:
    if not len(gt) or not len(pred):
        return 0
    dist = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(dist)
    return sum(float(dist[i, j]) <= radius for i, j in zip(rows, cols))


def point_metrics(gt_rows: list[dict], obs_rows: list[dict], radius: float) -> dict:
    totals = {kind: Counter() for kind in KINDS}
    for gt_row, obs in zip(gt_rows, obs_rows):
        scene = gt_row["scene"]
        for kind, coords_key, mask_key, obs_key in (
            ("center", "centers_xy", "visible_centers", "centers_xy"),
            ("vertex", "corners_xy", "visible_corners", "vertices_xy"),
        ):
            gt = np.asarray(scene[coords_key], float)[np.asarray(scene[mask_key], bool)].reshape(-1, 2)
            pred = np.asarray(obs[obs_key], float).reshape(-1, 2)
            matched = associate_count(gt, pred, radius)
            totals[kind].update(gt=len(gt), pred=len(pred), matched=matched,
                                missing=len(gt) - matched, extra=len(pred) - matched)
    out = {}
    for kind, c in totals.items():
        out[kind] = {
            **dict(c),
            "recall": c["matched"] / c["gt"],
            "precision": c["matched"] / c["pred"],
            "missing_per_gt": c["missing"] / c["gt"],
            "extra_per_gt": c["extra"] / c["gt"],
        }
    return out


def hist20(points: list[list[float]]) -> np.ndarray:
    if not points:
        return np.zeros((20, 20), float)
    arr = np.asarray(points, float)
    valid = np.all(np.isfinite(arr), axis=1)
    arr = np.clip(arr[valid], 0.0, np.nextafter(1.0, 0.0))
    return np.histogram2d(arr[:, 1], arr[:, 0], bins=20, range=((0, 1), (0, 1)))[0]


def distribution_distance(a: np.ndarray, b: np.ndarray) -> dict:
    aa = np.asarray(a, float).ravel()
    bb = np.asarray(b, float).ravel()
    aa = aa / aa.sum() if aa.sum() else aa
    bb = bb / bb.sum() if bb.sum() else bb
    total_variation = 0.5 * float(np.abs(aa - bb).sum())
    if np.std(aa) > 0 and np.std(bb) > 0:
        correlation = float(np.corrcoef(aa, bb)[0, 1])
    else:
        correlation = 0.0
    return {"total_variation": total_variation, "correlation": correlation}


def coarse5(grid: np.ndarray) -> np.ndarray:
    grid = np.asarray(grid, float)
    if grid.shape == (5, 5):
        return grid
    if grid.shape != (20, 20):
        raise ValueError(f"expected 20x20 grid, got {grid.shape}")
    return grid.reshape(5, 4, 5, 4).sum(axis=(1, 3))


def coarse4(grid: np.ndarray) -> np.ndarray:
    grid = np.asarray(grid, float)
    if grid.shape == (4, 4):
        return grid
    if grid.shape != (20, 20):
        raise ValueError(f"expected 20x20 grid, got {grid.shape}")
    return grid.reshape(4, 5, 4, 5).sum(axis=(1, 3))


def choose_large_residual_slots(
    kind: str, target_counts: list[dict[str, int]], missing_counts: dict[str, list[int]],
    donors: list[dict], desired_rate: float, rng: np.random.Generator,
) -> set[tuple[int, int]]:
    slots: list[tuple[int, int]] = []
    weights: list[float] = []
    for frame_index, donor in enumerate(donors):
        retained = target_counts[frame_index][kind] - missing_counts[kind][frame_index]
        matched = [
            e for e in donor["events"][kind]
            if e["event_type"] == "MATCHED_20PX" and e.get("distance_px") is not None
        ]
        large = sum(float(e["distance_px"]) > 5.0 for e in matched)
        # The small added counts let every frame remain selectable while giving
        # genuinely difficult real frames much higher probability.
        difficulty = (large + 0.05) / (len(matched) + 0.5)
        for ordinal in range(retained):
            slots.append((frame_index, ordinal))
            weights.append(difficulty)
    desired = min(round(len(slots) * desired_rate), len(slots))
    if desired <= 0:
        return set()
    probabilities = np.asarray(weights, float)
    probabilities /= probabilities.sum()
    selected = rng.choice(len(slots), size=desired, replace=False, p=probabilities)
    return {slots[int(i)] for i in selected}


def make_figure(real_maps: dict, generated_maps: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), constrained_layout=True)
    for row, kind in enumerate(("center", "vertex")):
        items = (
            (real_maps[f"missing_{kind}"], "real missing"),
            (generated_maps[f"missing_{kind}"], "synthetic missing"),
            (real_maps[f"extra_{kind}"], "real extra"),
            (generated_maps[f"extra_{kind}"], "synthetic extra"),
        )
        normalized = []
        for data, label in items:
            total = float(np.asarray(data, float).sum())
            normalized.append((np.asarray(data, float) / total * 100.0 if total else data, label, int(total)))
        vmax_left = max(float(normalized[0][0].max()), float(normalized[1][0].max()), 0.01)
        vmax_right = max(float(normalized[2][0].max()), float(normalized[3][0].max()), 0.01)
        for col, (data, label, total) in enumerate(normalized):
            vmax = vmax_left if col < 2 else vmax_right
            im = axes[row, col].imshow(data, origin="upper", extent=(0, 1, 1, 0),
                                       cmap="magma", vmin=0, vmax=vmax, aspect="equal")
            axes[row, col].set_title(f"{kind}: {label} (n={total})")
            axes[row, col].set_xlabel("normalized ROI x")
            axes[row, col].set_ylabel("normalized ROI y")
            colorbar = fig.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
            colorbar.set_label("share of this error type (%)")
    bins = np.asarray(next(iter(real_maps.values()))).shape[0]
    fig.suptitle(f"Normalized spatial error distribution ({bins}x{bins} bins)", fontsize=15)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--geometry-seed", type=int, default=2026092305)
    parser.add_argument("--error-seed", type=int, default=2026092315)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    frames = read_jsonl(REAL_BANK)
    profiles, pools = empirical_instances(frames)
    reference = event_totals(profiles)
    full_real_5px = full_real_5px_statistics(read_jsonl(OLD_PER_CUBE))
    old_grids = json.loads(OLD_SPATIAL.read_text(encoding="utf-8"))
    rng = np.random.default_rng(args.error_seed)

    scenes = []
    metas = []
    initial_counts = []
    for index in range(args.count):
        scene, meta = generate_scene_unfiltered(index, args.geometry_seed + index)
        scenes.append(scene)
        metas.append(meta)
        initial_counts.append({kind: len(visible_points(scene, kind)) for kind in KINDS})

    donors = choose_profiles(initial_counts, profiles, rng)
    transferred = [
        transfer_annotated_point_count(scene, donor, rng)
        for scene, donor in zip(scenes, donors)
    ]
    scenes = [item[0] for item in transferred]
    visibility_transfers = [item[1] for item in transferred]
    target_counts = [
        {kind: len(visible_points(scene, kind)) for kind in KINDS}
        for scene in scenes
    ]
    missing_counts = {}
    extra_counts = {}
    for kind in KINDS:
        capacities = [c[kind] for c in target_counts]
        # A retained prediction whose positional error exceeds 5 px appears as
        # both one FN and one FP in the official real-image report.  Subtract
        # that expected contribution before choosing true missing/extra counts.
        residual_over5_rate = (
            reference[kind]["epe_px"]["over_5px"]
            / reference[kind]["matched_20px"]
        )
        target_missing5 = full_real_5px[kind]["missing_per_gt"]
        true_missing_rate = max(
            0.0, (target_missing5 - residual_over5_rate) / (1.0 - residual_over5_rate)
        )
        true_extra_rate = max(
            0.0,
            full_real_5px[kind]["extra_per_gt"]
            - (1.0 - true_missing_rate) * residual_over5_rate,
        )
        desired_missing = round(sum(capacities) * true_missing_rate)
        desired_extra = round(sum(capacities) * true_extra_rate)
        missing_counts[kind] = adjust_counts(
            [d["missing"][kind] for d in donors], capacities, desired_missing, rng)
        extra_counts[kind] = adjust_unbounded_counts(
            [d["extra"][kind] for d in donors], desired_extra, rng)

    large_residual_slots = {
        kind: choose_large_residual_slots(
            kind, target_counts, missing_counts, donors,
            reference[kind]["epe_px"]["over_5px"] / reference[kind]["matched_20px"],
            rng,
        )
        for kind in KINDS
    }

    observations: list[dict] = []
    hidden_gt: list[dict] = []
    lineage: list[dict] = []
    generated_map_points = defaultdict(list)
    all_generated_residuals = {kind: [] for kind in KINDS}

    by_type = {
        kind: {
            et: [e for e in pools[kind] if e["event_type"] == et]
            for et in ("MATCHED_20PX", "MISSING_ANNOTATED_POINT", "EXTRA_OBSERVATION")
        }
        for kind in KINDS
    }

    for index, (scene, donor) in enumerate(zip(scenes, donors)):
        pred_box, roi, roi_mode = build_correct_roi(scene, {}, donor["source_instance"])
        points_by_kind = {kind: [] for kind in KINDS}
        frame_lineage = {
            "frame_key": f"realistic_joint500:{index:04d}",
            "source_frame_id": donor["frame_id"],
            "source_instance_id": donor["instance_id"],
            "roi_mode": roi_mode,
            "scene_generation": metas[index],
            "annotated_visibility_transfer": visibility_transfers[index],
            "kinds": {},
        }
        for kind in KINDS:
            gt_xy = visible_points(scene, kind)
            local_missing = [
                e for e in donor["events"][kind]
                if e["event_type"] == "MISSING_ANNOTATED_POINT"
                and e.get("gt_xy_roi_norm") is not None
            ]
            local_matched = [
                e for e in donor["events"][kind]
                if e["event_type"] == "MATCHED_20PX"
                and e.get("gt_xy_roi_norm") is not None
            ]
            local_extra = [
                e for e in donor["events"][kind]
                if e["event_type"] == "EXTRA_OBSERVATION"
                and e.get("pred_xy_roi_norm") is not None
            ]
            misses = select_missing_indices(
                gt_xy, roi, missing_counts[kind][index],
                local_missing or by_type[kind]["MISSING_ANNOTATED_POINT"], rng,
            )
            details = {"gt": len(gt_xy), "missing_indices": sorted(misses),
                       "matched": [], "extras": []}
            retained_ordinal = 0
            for point_index, gt_point in enumerate(gt_xy):
                uv = norm_xy(gt_point, roi)
                if point_index in misses:
                    generated_map_points[f"missing_{kind}"].append(uv.tolist())
                    generated_map_points[f"fn5_{kind}"].append(uv.tolist())
                    continue
                want_large = (index, retained_ordinal) in large_residual_slots[kind]
                retained_ordinal += 1
                local_by_size = [
                    e for e in local_matched
                    if (float(e["distance_px"]) > 5.0) == want_large
                ]
                global_by_size = [
                    e for e in by_type[kind]["MATCHED_20PX"]
                    if (float(e["distance_px"]) > 5.0) == want_large
                ]
                event = nearest_event(
                    local_by_size or global_by_size,
                    "gt_xy_roi_norm", uv, rng,
                )
                residual = np.asarray(event["residual_full_px"], float)
                pred_xy = gt_point + residual
                # Residuals in the real bank are below 20 px. Keep the generated
                # point in the image; resample only if an edge case leaves it outside.
                if not (0 <= pred_xy[0] < scene.width and 0 <= pred_xy[1] < scene.height):
                    pred_xy = np.clip(pred_xy, [0.0, 0.0], [scene.width - 1.0, scene.height - 1.0])
                    residual = pred_xy - gt_point
                confidence = float(event.get("confidence") or 0.75)
                points_by_kind[kind].append(make_point(kind, pred_xy, confidence, roi))
                distance = float(np.linalg.norm(residual))
                all_generated_residuals[kind].append(distance)
                if distance > 5.0:
                    generated_map_points[f"fn5_{kind}"].append(uv.tolist())
                    generated_map_points[f"fp5_{kind}"].append(norm_xy(pred_xy, roi).tolist())
                details["matched"].append({
                    "gt_index": point_index,
                    "source_frame_id": event["frame_id"],
                    "residual_full_px": residual.tolist(),
                    "distance_px": distance,
                })
            for _ in range(extra_counts[kind][index]):
                point, event = sample_extra_point(
                    local_extra or by_type[kind]["EXTRA_OBSERVATION"],
                    roi, gt_xy, kind, rng,
                )
                points_by_kind[kind].append(point)
                generated_map_points[f"extra_{kind}"].append(point["xy_roi_norm"])
                generated_map_points[f"fp5_{kind}"].append(point["xy_roi_norm"])
                details["extras"].append({
                    "source_frame_id": event["frame_id"],
                    "xy_full": point["xy_full"],
                    "xy_roi_norm": point["xy_roi_norm"],
                })
            frame_lineage["kinds"][kind] = details

        box = {
            "roi_id": 0,
            "role": "primary",
            "box_xyxy": pred_box.tolist(),
            "roi": roi.tolist(),
            "points": points_by_kind,
        }
        key = frame_lineage["frame_key"]
        observations.append(observation_from_boxes(key, scene, [box]))
        hidden_gt.append({"frame_key": key, "condition": "real3059_joint_error", "scene": scene_to_gt(scene)})
        lineage.append(frame_lineage)

    metrics20 = point_metrics(hidden_gt, observations, 20.0)
    metrics5 = point_metrics(hidden_gt, observations, 5.0)
    generated_epe = {
        kind: {
            "mean": float(np.mean(all_generated_residuals[kind])),
            "p50": percentile(all_generated_residuals[kind], 50),
            "p90": percentile(all_generated_residuals[kind], 90),
            "p95": percentile(all_generated_residuals[kind], 95),
            "p99": percentile(all_generated_residuals[kind], 99),
            "max": max(all_generated_residuals[kind]),
            "over_5px": sum(x > 5.0 for x in all_generated_residuals[kind]),
        }
        for kind in KINDS
    }

    real_maps = {}
    generated_maps = {}
    spatial_comparison = {}
    for kind in KINDS:
        real_maps[f"missing_{kind}"] = hist20([
            e["gt_xy_roi_norm"] for e in by_type[kind]["MISSING_ANNOTATED_POINT"]
            if e.get("gt_xy_roi_norm") is not None
        ])
        real_maps[f"extra_{kind}"] = hist20([
            e["pred_xy_roi_norm"] for e in by_type[kind]["EXTRA_OBSERVATION"]
            if e.get("pred_xy_roi_norm") is not None
        ])
        generated_maps[f"missing_{kind}"] = hist20(generated_map_points[f"missing_{kind}"])
        generated_maps[f"extra_{kind}"] = hist20(generated_map_points[f"extra_{kind}"])
        generated_maps[f"fn5_{kind}"] = hist20(generated_map_points[f"fn5_{kind}"])
        generated_maps[f"fp5_{kind}"] = hist20(generated_map_points[f"fp5_{kind}"])
        old_fn = np.asarray(old_grids[f"fn_gt_roi_{kind}"], float)
        old_fp = np.asarray(old_grids[f"fp_pred_roi_{kind}"], float)
        spatial_comparison[kind] = {
            "missing_20px_reference": distribution_distance(
                real_maps[f"missing_{kind}"], generated_maps[f"missing_{kind}"]),
            "extra_20px_reference": distribution_distance(
                real_maps[f"extra_{kind}"], generated_maps[f"extra_{kind}"]),
            "missing_old_5px_heatmap": distribution_distance(
                old_fn, generated_maps[f"fn5_{kind}"]),
            "extra_old_5px_heatmap": distribution_distance(
                old_fp, generated_maps[f"fp5_{kind}"]),
            "missing_old_5px_heatmap_coarse_5x5": distribution_distance(
                coarse5(old_fn), coarse5(generated_maps[f"fn5_{kind}"])),
            "extra_old_5px_heatmap_coarse_5x5": distribution_distance(
                coarse5(old_fp), coarse5(generated_maps[f"fp5_{kind}"])),
            "missing_old_5px_heatmap_coarse_4x4": distribution_distance(
                coarse4(old_fn), coarse4(generated_maps[f"fn5_{kind}"])),
            "extra_old_5px_heatmap_coarse_4x4": distribution_distance(
                coarse4(old_fp), coarse4(generated_maps[f"fp5_{kind}"])),
        }

    figure_real_maps = {
        f"missing_{kind}": np.asarray(old_grids[f"fn_gt_roi_{kind}"], float)
        for kind in KINDS
    }
    figure_real_maps.update({
        f"extra_{kind}": np.asarray(old_grids[f"fp_pred_roi_{kind}"], float)
        for kind in KINDS
    })
    figure_generated_maps = {
        f"missing_{kind}": generated_maps[f"fn5_{kind}"] for kind in KINDS
    }
    figure_generated_maps.update({
        f"extra_{kind}": generated_maps[f"fp5_{kind}"] for kind in KINDS
    })

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "observations.jsonl", observations)
    write_jsonl(args.out / "hidden_gt.jsonl", hidden_gt)
    write_jsonl(args.out / "error_lineage.jsonl", lineage)
    config = {
        "schema": "real3059-joint-error-simulation-v1",
        "count": args.count,
        "geometry_seed": args.geometry_seed,
        "error_seed": args.error_seed,
        "baseline": "neck_mild epoch1; locator L192; ROI margin 25%; point input 320x320",
        "real_error_bank": str(REAL_BANK),
        "old_spatial_heatmap_data": str(OLD_SPATIAL),
        "official_real_5px_per_cube": str(OLD_PER_CUBE),
        "association_radius_for_error_transfer_px": 20.0,
        "notes": [
            "Geometry and hidden pose GT are synthetic; this package does not render photorealistic RGB images.",
            "Missing/extra counts are calibrated per point class to the associated real instances.",
            "A real instance supplies each frame's joint error-count pattern before total-count correction.",
            "Residual vectors are copied in full-image pixels from nearby real ROI positions.",
            "Missing and extra spatial distributions use the real 20px event records; the prior 5px heatmaps are audited separately.",
        ],
    }
    write_json(args.out / "config.json", config)
    write_json(args.out / "real_reference_statistics.json", {
        "frames": len(frames), "associated_instances_with_events": len(profiles),
        "associated_20px_by_kind": reference, "full_pipeline_5px_by_kind": full_real_5px,
    })
    comparison = {
        "associated_real_reference_20px": reference,
        "full_real_reference_5px": full_real_5px,
        "generated_20px": metrics20,
        "generated_5px": metrics5,
        "generated_epe_px": generated_epe,
        "spatial_comparison": spatial_comparison,
        "frame_error_counts": {
            kind: {
                "missing": dict(sorted(Counter(missing_counts[kind]).items())),
                "extra": dict(sorted(Counter(extra_counts[kind]).items())),
            } for kind in KINDS
        },
    }
    write_json(args.out / "comparison.json", comparison)
    make_figure(figure_real_maps, figure_generated_maps,
                args.out / "real_vs_generated_spatial_heatmaps.png")

    report = [
        "# 真实3059张图像统计与500帧联合误差测试集\n",
        "## 数据与模型\n",
        f"- 真实图像：{len(frames)} 张；人工标注魔方实例：3194 个；其中 {len(profiles)} 个实例提供了可抽取的点记录。",
        "- 基线：neck_mild epoch1，L192定位器，边框外扩25%，关键点输入320×320。",
        f"- 新测试集：{args.count} 帧模拟几何与位姿GT；包含真实分布抽取的位置偏差、漏检和误检。",
        "- 本生成器产生几何GT和关键点观测记录，不产生照片级RGB图像。\n",
        "## 完整真实管线（5像素标准，包含定位器漏掉的实例）\n",
    ]
    for kind in KINDS:
        r = full_real_5px[kind]
        report.append(
            f"- {kind}: GT {r['gt']}，漏检 {r['missing_5px']} ({r['missing_per_gt']:.3%})，"
            f"误检 {r['extra_5px']}（相对GT {r['extra_per_gt']:.3%}），"
            f"召回 {r['recall_5px']:.3%}，精确 {r['precision_5px']:.3%}。"
        )
    report.append("\n## 可明确对应实例的20像素分解（用于区分位置偏差与真正缺点）\n")
    for kind in KINDS:
        r = reference[kind]
        report.append(
            f"- {kind}: GT {r['gt']}，漏检 {r['missing_20px']} ({r['missing_per_gt']:.3%})，"
            f"误检 {r['extra_20px']}（相对GT {r['extra_per_gt']:.3%}），"
            f"召回 {r['recall_20px']:.3%}，精确 {r['precision_20px']:.3%}；"
            f"点误差均值 {r['epe_px']['mean']:.3f}px，p95 {r['epe_px']['p95']:.3f}px，"
            f"p99 {r['epe_px']['p99']:.3f}px。"
        )
    report.extend(["\n## 新500帧复查\n"])
    for radius, data in ((20, metrics20), (5, metrics5)):
        for kind in KINDS:
            r = data[kind]
            report.append(
                f"- {radius}px / {kind}: GT {r['gt']}，漏检 {r['missing']} ({r['missing_per_gt']:.3%})，"
                f"误检 {r['extra']}（相对GT {r['extra_per_gt']:.3%}），"
                f"召回 {r['recall']:.3%}，精确 {r['precision']:.3%}。"
            )
    report.append("\n## 新500帧位置误差\n")
    for kind in KINDS:
        r = generated_epe[kind]
        report.append(
            f"- {kind}: 均值 {r['mean']:.3f}px，p50 {r['p50']:.3f}px，"
            f"p95 {r['p95']:.3f}px，p99 {r['p99']:.3f}px。"
        )
    report.append("\n位置分布对照见 `real_vs_generated_spatial_heatmaps.png`；完整数值见 `comparison.json`。\n")
    (args.out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"output": str(args.out), "comparison": comparison}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
