"""Create fixed S3 tables and example selection from S1 instances."""
from __future__ import print_function

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RNG_SEED = 20260921
BOOTSTRAP_SEED = 2026092103
BOOTSTRAP_N = 1000
NEIGHBOR_RADIUS = 0.25
CONF_BINS = [0.25, 0.50, 0.75, 1.000001]
CONF_NAMES = ["0.25-0.50", "0.50-0.75", "0.75-1.00"]


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def confidence_bin(value):
    value = float(value)
    for left, right, name in zip(CONF_BINS[:-1], CONF_BINS[1:], CONF_NAMES):
        if left <= value < right:
            return name
    return None


def roi_uv(point):
    value = point.get("xy_roi_norm_recomputed")
    if value is None:
        value = point.get("xy_roi_norm")
    return value


def pair_rows_for_points(instance, entity_name, points):
    rows = []
    base = {
        "split": instance["observation_prior_split"],
        "entity": entity_name,
        "frame_id": instance["frame_id"],
        "instance_id": instance["instance_id"],
        "video_id": instance.get("video_id"),
    }
    by_kind = {
        "center": [
            p for p in points
            if p["kind"] == "center" and roi_uv(p) is not None
        ],
        "vertex": [
            p for p in points
            if p["kind"] == "vertex" and roi_uv(p) is not None
        ],
    }
    relation_specs = [
        ("center-center", "center", "center"),
        ("vertex-vertex", "vertex", "vertex"),
        ("center-to-vertex", "center", "vertex"),
    ]
    for relation, left_kind, right_kind in relation_specs:
        left = by_kind[left_kind]
        right = by_kind[right_kind]
        deltas = []
        if left_kind == right_kind:
            raw_pair_count = len(left) * (len(left) - 1) // 2
            for i in range(len(left)):
                for j in range(i + 1, len(left)):
                    a = np.asarray(roi_uv(left[i]), dtype=float)
                    b = np.asarray(roi_uv(left[j]), dtype=float)
                    delta = b - a
                    deltas.append(delta)
                    deltas.append(-delta)
        else:
            raw_pair_count = len(left) * len(right)
            for a_point in left:
                for b_point in right:
                    a = np.asarray(roi_uv(a_point), dtype=float)
                    b = np.asarray(roi_uv(b_point), dtype=float)
                    deltas.append(b - a)
        if not deltas:
            continue
        weight = 1.0 / len(deltas)
        for delta in deltas:
            distance = float(np.linalg.norm(delta))
            angle = None
            if distance > 1e-6:
                angle = float(math.degrees(math.atan2(delta[1], delta[0])))
            row = dict(base)
            row.update({
                "relation": relation,
                "dx": float(delta[0]), "dy": float(delta[1]),
                "distance": distance, "angle_deg": angle,
                "pair_weight": weight, "raw_pair_count": raw_pair_count,
            })
            rows.append(row)
    return rows


def make_point_rows(instance):
    points = []
    for item in instance["predicted_points"]:
        if roi_uv(item) is not None:
            points.append(item)
    rows = []
    for point in points:
        uv = np.asarray(roi_uv(point), dtype=float)
        same_coords = []
        other_coords = []
        for other_point in points:
            if other_point["point_id"] == point["point_id"]:
                continue
            coord = np.asarray(roi_uv(other_point), dtype=float)
            if other_point["kind"] == point["kind"]:
                same_coords.append(coord)
            else:
                other_coords.append(coord)
        same_dist = [float(np.linalg.norm(x - uv)) for x in same_coords]
        other_dist = [float(np.linalg.norm(x - uv)) for x in other_coords]
        if other_coords:
            centroid = np.mean(np.vstack(other_coords), axis=0)
            rel = uv - centroid
            rel_dx = float(rel[0])
            rel_dy = float(rel[1])
            rel_dist = float(np.linalg.norm(rel))
        else:
            rel_dx = None
            rel_dy = None
            rel_dist = None
        row = {
            "split": instance["observation_prior_split"],
            "frame_id": instance["frame_id"],
            "instance_id": instance["instance_id"],
            "video_id": instance.get("video_id"),
            "kind": point["kind"],
            "confidence": float(point["confidence"]),
            "confidence_bin": confidence_bin(point["confidence"]),
            "label": point["offline_label"],
            "u": float(uv[0]), "v": float(uv[1]),
            "nearest_same_norm": min(same_dist) if same_dist else None,
            "nearest_other_norm": min(other_dist) if other_dist else None,
            "same_neighbors_r025": sum(x <= NEIGHBOR_RADIUS for x in same_dist),
            "other_neighbors_r025": sum(x <= NEIGHBOR_RADIUS for x in other_dist),
            "rel_other_centroid_dx": rel_dx,
            "rel_other_centroid_dy": rel_dy,
            "rel_other_centroid_distance": rel_dist,
        }
        rows.append(row)
    return rows


def video_bootstrap(values_by_video, rng):
    values = np.asarray(list(values_by_video), dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    draws = []
    for _ in range(BOOTSTRAP_N):
        sample = rng.choice(values, size=len(values), replace=True)
        draws.append(float(np.mean(sample)))
    return {
        "estimate": float(np.mean(values)),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "videos": int(len(values)),
        "resamples": BOOTSTRAP_N,
    }


def quantile_bin(value, low, high):
    if pd.isna(value):
        return "missing"
    if value < low:
        return "small"
    if value < high:
        return "medium"
    return "large"


def mean_center_vertex_distance(points):
    centers = [
        np.asarray(roi_uv(p), dtype=float)
        for p in points if p["kind"] == "center" and roi_uv(p) is not None
    ]
    vertices = [
        np.asarray(roi_uv(p), dtype=float)
        for p in points if p["kind"] == "vertex" and roi_uv(p) is not None
    ]
    if not centers or not vertices:
        return None
    distances = []
    for center in centers:
        for vertex in vertices:
            distances.append(float(np.linalg.norm(vertex - center)))
    return float(np.mean(distances))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="20260921_run001")
    args = parser.parse_args()
    root = args.root.resolve()
    run = root / "artifacts/joint_roi_distribution_v1" / args.run_id
    tables = run / "s3/tables"
    tables.mkdir(parents=True, exist_ok=True)
    frames = read_jsonl(run / "s1/frames.jsonl")
    instances = read_jsonl(run / "s1/instances.jsonl")
    frame_by_id = {x["frame_id"]: x for x in frames}
    used_splits = {"calibration", "development"}
    instance_rows = []
    position_rows = []
    pair_rows = []
    point_rows = []
    for instance in instances:
        split_name = instance["observation_prior_split"]
        frame = frame_by_id[instance["frame_id"]]
        roi = instance.get("roi")
        label_counts = Counter(
            p.get("offline_label") for p in instance["predicted_points"]
        )
        match20 = instance["matches_by_threshold_px"]["20"]
        row = {
            "split": split_name,
            "frame_id": instance["frame_id"],
            "instance_id": instance["instance_id"],
            "video_id": instance.get("video_id"),
            "source": instance["source"],
            "relation": instance["association_relation"],
            "box_iou": instance.get("box_iou"),
            "gt_center": instance["counts"]["gt_center"],
            "gt_vertex": instance["counts"]["gt_vertex"],
            "pred_center": instance["counts"]["pred_center"],
            "pred_vertex": instance["counts"]["pred_vertex"],
            "match20": len(match20["pairs"]),
            "unmatched_gt20": len(match20["unmatched_gt_point_ids"]),
            "unmatched_pred20": len(match20["unmatched_pred_point_ids"]),
            "loc_5_to_20": label_counts["LOCALIZATION_5_TO_20PX"],
            "extra_reliable": label_counts["EXTRA_RELIABLE"],
            "unknown_pred": label_counts["UNKNOWN"],
            "roi_width": roi["width"] if roi else None,
            "roi_height": roi["height"] if roi else None,
            "roi_aspect": roi["aspect_ratio"] if roi else None,
            "roi_size_sqrt_area": (
                math.sqrt(roi["width"] * roi["height"]) if roi else None
            ),
            "touches_boundary": (
                any(roi["touches_boundary"].values()) if roi else None
            ),
            "multi_cube_frame": len(frame["gt_boxes"]) > 1,
            "gt_count_group": "c%d_v%d" % (
                instance["counts"]["gt_center"], instance["counts"]["gt_vertex"]
            ),
            "pred_count_group": "c%d_v%d" % (
                instance["counts"]["pred_center"], instance["counts"]["pred_vertex"]
            ),
            "mean_c2v_gt": mean_center_vertex_distance(instance["gt_points"]),
            "mean_c2v_pred": mean_center_vertex_distance(instance["predicted_points"]),
        }
        row["has_error"] = bool(
            row["unmatched_gt20"] or row["loc_5_to_20"]
            or row["extra_reliable"] or row["unknown_pred"]
            or row["relation"] != "ASSOCIATED"
        )
        instance_rows.append(row)

        if split_name not in used_splits:
            continue
        for point in instance["gt_points"]:
            uv = point.get("xy_roi_norm")
            if uv is None:
                continue
            position_rows.append({
                "split": split_name, "entity": "ground_truth",
                "kind": point["kind"], "u": uv[0], "v": uv[1],
                "outside_roi": bool(point.get("outside_roi")),
                "frame_id": instance["frame_id"],
                "instance_id": instance["instance_id"],
                "video_id": instance.get("video_id"),
            })
        for point in instance["predicted_points"]:
            uv = roi_uv(point)
            if uv is None:
                continue
            position_rows.append({
                "split": split_name, "entity": "prediction",
                "kind": point["kind"], "u": uv[0], "v": uv[1],
                "outside_roi": bool(
                    uv[0] < 0 or uv[0] > 1 or uv[1] < 0 or uv[1] > 1
                ),
                "frame_id": instance["frame_id"],
                "instance_id": instance["instance_id"],
                "video_id": instance.get("video_id"),
            })
        pair_rows.extend(
            pair_rows_for_points(instance, "ground_truth", instance["gt_points"])
        )
        pair_rows.extend(
            pair_rows_for_points(instance, "prediction", instance["predicted_points"])
        )
        point_rows.extend(make_point_rows(instance))
    instance_df = pd.DataFrame(instance_rows)
    position_df = pd.DataFrame(position_rows)
    pair_df = pd.DataFrame(pair_rows)
    point_df = pd.DataFrame(point_rows)

    cal_roi = instance_df[
        (instance_df["split"] == "calibration")
        & instance_df["roi_aspect"].notna()
    ]
    aspect_q = cal_roi["roi_aspect"].quantile([1.0 / 3.0, 2.0 / 3.0]).tolist()
    size_q = cal_roi["roi_size_sqrt_area"].quantile(
        [1.0 / 3.0, 2.0 / 3.0]
    ).tolist()
    instance_df["aspect_bin"] = instance_df["roi_aspect"].apply(
        lambda x: quantile_bin(x, aspect_q[0], aspect_q[1])
    )
    instance_df["size_bin"] = instance_df["roi_size_sqrt_area"].apply(
        lambda x: quantile_bin(x, size_q[0], size_q[1])
    )
    strata = {
        "defined_from_split": "calibration",
        "aspect_ratio_tertiles": aspect_q,
        "sqrt_roi_area_tertiles_px": size_q,
        "neighbor_radius_norm": NEIGHBOR_RADIUS,
        "confidence_bins": CONF_BINS,
    }
    write_json(tables / "strata_boundaries.json", strata)

    instance_df.to_csv(tables / "instance_summary.csv", index=False)
    position_df.to_csv(tables / "point_positions.csv", index=False)
    pair_df.to_csv(tables / "pair_relations.csv", index=False)
    point_df.to_csv(tables / "pred_point_features.csv", index=False)
    for split_name in ("calibration", "development"):
        subset = instance_df[instance_df["split"] == split_name]
        gt_matrix = pd.crosstab(subset["gt_center"], subset["gt_vertex"])
        pred_matrix = pd.crosstab(subset["pred_center"], subset["pred_vertex"])
        gt_matrix.to_csv(tables / ("gt_count_matrix_%s.csv" % split_name))
        pred_matrix.to_csv(tables / ("pred_count_matrix_%s.csv" % split_name))

    error_df = instance_df[
        instance_df["split"].isin(["calibration", "development"])
        & instance_df["has_error"]
    ].copy()
    error_df.to_csv(tables / "error_instances.csv", index=False)

    excluded = instance_df[
        ~instance_df["split"].isin(["calibration", "development"])
    ].copy()
    excluded["s3_reason"] = excluded["split"].map({
        "confirmation": "review_only_group_not_inspected_in_s3",
        "unresolved": "unknown_video_source_appendix_only",
    })
    excluded.to_csv(tables / "s3_excluded_instances.csv", index=False)

    video_stats = instance_df[
        instance_df["split"].isin(["calibration", "development"])
        & instance_df["video_id"].notna()
    ].groupby(["split", "video_id"]).agg(
        instances=("instance_id", "count"),
        mean_c2v_gt=("mean_c2v_gt", "mean"),
        mean_c2v_pred=("mean_c2v_pred", "mean"),
        error_instances=("has_error", "sum"),
    ).reset_index()
    video_stats.to_csv(tables / "video_layout_summary.csv", index=False)
    concentration_rows = []
    known = instance_df[
        instance_df["split"].isin(["calibration", "development"])
        & instance_df["video_id"].notna()
    ]
    for (split_name, group_name), group in known.groupby(
        ["split", "gt_count_group"]
    ):
        counts = group["video_id"].value_counts()
        if len(counts) == 0:
            continue
        concentration_rows.append({
            "split": split_name,
            "gt_count_group": group_name,
            "instances": int(len(group)),
            "videos": int(len(counts)),
            "largest_video_id": str(counts.index[0]),
            "largest_video_instances": int(counts.iloc[0]),
            "largest_video_fraction": float(counts.iloc[0] / float(len(group))),
        })
    concentration_df = pd.DataFrame(concentration_rows)
    concentration_df.to_csv(
        tables / "layout_group_video_concentration.csv", index=False
    )

    pair_instance_counts = pair_df.groupby(
        ["split", "entity", "relation", "instance_id"]
    ).agg(
        directional_rows=("distance", "count"),
        raw_pairs=("raw_pair_count", "max"),
        video_id=("video_id", "first"),
    ).reset_index()
    pair_count_summary = pair_instance_counts.groupby(
        ["split", "entity", "relation"]
    ).agg(
        directional_rows=("directional_rows", "sum"),
        weighted_instances=("instance_id", "count"),
        raw_pairs_reference=("raw_pairs", "sum"),
        videos=("video_id", "nunique"),
    ).reset_index()
    pair_count_summary.to_csv(tables / "pair_count_summary.csv", index=False)
    rng = np.random.RandomState(RNG_SEED)
    cal_visible = instance_df[
        (instance_df["split"] == "calibration")
        & instance_df["roi_width"].notna()
    ]
    group_counts = cal_visible["gt_count_group"].value_counts()
    major_groups = []
    cumulative = 0.0
    total_visible = float(max(len(cal_visible), 1))
    for group_name, count in group_counts.items():
        fraction = float(count) / total_visible
        if fraction >= 0.02 or cumulative < 0.80:
            major_groups.append(group_name)
            cumulative += fraction
        if len(major_groups) >= 8:
            break

    example_entries = []
    for group_name in major_groups:
        for split_name in ("calibration", "development"):
            candidates = instance_df[
                (instance_df["split"] == split_name)
                & (instance_df["gt_count_group"] == group_name)
                & instance_df["roi_width"].notna()
            ]
            if len(candidates) == 0:
                continue
            chosen_index = int(rng.choice(candidates.index.values, size=1)[0])
            chosen = instance_df.loc[chosen_index]
            example_entries.append({
                "category": "major_group",
                "gt_count_group": group_name,
                "split": split_name,
                "frame_id": chosen["frame_id"],
                "instance_id": chosen["instance_id"],
                "source": chosen["source"],
                "local_image": "examples_raw/%s.jpg" % chosen["frame_id"],
            })
    rare_candidates = instance_df[
        instance_df["split"].isin(["calibration", "development"])
        & (~instance_df["gt_count_group"].isin(major_groups))
        & instance_df["roi_width"].notna()
    ]
    if len(rare_candidates):
        take = min(4, len(rare_candidates))
        chosen_indices = rng.choice(
            rare_candidates.index.values, size=take, replace=False
        )
        for chosen_index in chosen_indices:
            chosen = instance_df.loc[int(chosen_index)]
            example_entries.append({
                "category": "rare_group",
                "gt_count_group": chosen["gt_count_group"],
                "split": chosen["split"],
                "frame_id": chosen["frame_id"],
                "instance_id": chosen["instance_id"],
                "source": chosen["source"],
                "local_image": "examples_raw/%s.jpg" % chosen["frame_id"],
            })

    example_manifest = {
        "seed": RNG_SEED,
        "selection_rule": {
            "major": "calibration groups with >=2% share or needed to cover 80%, capped at 8",
            "major_examples": "one random available ROI instance per major group per analysis split",
            "rare_examples": "four random non-major ROI instances across analysis splits",
            "error_listing": "all error instances are listed in tables/error_instances.csv",
        },
        "major_groups": major_groups,
        "entries": example_entries,
    }
    write_json(run / "s3/example_manifest.json", example_manifest)
    feature_names = [
        "nearest_same_norm",
        "nearest_other_norm",
        "same_neighbors_r025",
        "other_neighbors_r025",
        "rel_other_centroid_distance",
    ]
    compare_labels = [
        "LOCALIZATION_5_TO_20PX",
        "EXTRA_RELIABLE",
        "UNKNOWN",
    ]
    separation_rows = []
    for split_name in ("calibration", "development"):
        for kind in ("center", "vertex"):
            for conf_name in CONF_NAMES:
                part = point_df[
                    (point_df["split"] == split_name)
                    & (point_df["kind"] == kind)
                    & (point_df["confidence_bin"] == conf_name)
                ]
                base = part[part["label"] == "MATCH_5PX"]
                for alt_label in compare_labels:
                    alt = part[part["label"] == alt_label]
                    for feature in feature_names:
                        left = base[feature].dropna().astype(float).values
                        right = alt[feature].dropna().astype(float).values
                        overlap_value = None
                        if len(left) >= 2 and len(right) >= 2:
                            lo = min(float(left.min()), float(right.min()))
                            hi = max(float(left.max()), float(right.max()))
                            if hi <= lo:
                                overlap_value = 1.0
                            else:
                                edges = np.linspace(lo, hi, 25)
                                a = np.histogram(left, bins=edges)[0].astype(float)
                                b = np.histogram(right, bins=edges)[0].astype(float)
                                a = a / max(a.sum(), 1.0)
                                b = b / max(b.sum(), 1.0)
                                overlap_value = float(np.minimum(a, b).sum())
                        separation_rows.append({
                            "split": split_name,
                            "kind": kind,
                            "confidence_bin": conf_name,
                            "reference_label": "MATCH_5PX",
                            "comparison_label": alt_label,
                            "feature": feature,
                            "reference_n": int(len(left)),
                            "comparison_n": int(len(right)),
                            "histogram_overlap_0_separate_1_same": overlap_value,
                            "reference_mean": (
                                float(np.mean(left)) if len(left) else None
                            ),
                            "comparison_mean": (
                                float(np.mean(right)) if len(right) else None
                            ),
                        })
    separation_df = pd.DataFrame(separation_rows)
    separation_df.to_csv(tables / "feature_distribution_overlap.csv", index=False)
    bootstrap_rng = np.random.RandomState(BOOTSTRAP_SEED)
    bootstrap_rows = []
    pair_valid = pair_df[pair_df["video_id"].notna()].copy()
    pair_valid["weighted_distance"] = (
        pair_valid["distance"] * pair_valid["pair_weight"]
    )
    instance_pair = pair_valid.groupby(
        ["split", "entity", "relation", "video_id", "instance_id"]
    )["weighted_distance"].sum().reset_index()
    video_pair = instance_pair.groupby(
        ["split", "entity", "relation", "video_id"]
    )["weighted_distance"].mean().reset_index()
    for keys, group in video_pair.groupby(["split", "entity", "relation"]):
        result = video_bootstrap(group["weighted_distance"].values, bootstrap_rng)
        if result is None:
            continue
        bootstrap_rows.append({
            "metric": "mean_pair_distance_norm",
            "split": keys[0], "entity": keys[1], "relation": keys[2],
            "kind": None, "confidence_bin": None,
            "comparison_label": None, "feature": None,
            **result,
        })
    for split_name in ("calibration", "development"):
        for kind in ("center", "vertex"):
            for conf_name in CONF_NAMES:
                part = point_df[
                    (point_df["split"] == split_name)
                    & (point_df["kind"] == kind)
                    & (point_df["confidence_bin"] == conf_name)
                    & point_df["video_id"].notna()
                ]
                for feature in feature_names:
                    means = part.groupby(
                        ["video_id", "label"]
                    )[feature].mean().unstack()
                    if "MATCH_5PX" not in means.columns:
                        continue
                    for alt_label in ("LOCALIZATION_5_TO_20PX", "EXTRA_RELIABLE"):
                        if alt_label not in means.columns:
                            continue
                        valid = means[["MATCH_5PX", alt_label]].dropna()
                        differences = (
                            valid[alt_label] - valid["MATCH_5PX"]
                        ).values
                        result = video_bootstrap(differences, bootstrap_rng)
                        if result is None:
                            continue
                        row = {
                            "metric": "video_mean_difference_vs_match5",
                            "split": split_name,
                            "entity": "prediction",
                            "relation": None,
                            "kind": kind,
                            "confidence_bin": conf_name,
                            "comparison_label": alt_label,
                            "feature": feature,
                        }
                        row.update(result)
                        bootstrap_rows.append(row)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(tables / "video_bootstrap_summary.csv", index=False)

    label_counts = point_df.groupby(
        ["split", "kind", "confidence_bin", "label"]
    ).size().reset_index(name="points")
    label_counts.to_csv(tables / "point_label_counts.csv", index=False)

    analysis_summary = {
        "analysis_splits": ["calibration", "development"],
        "excluded_splits": ["confirmation", "unresolved"],
        "instances_in_analysis": int(
            instance_df["split"].isin(["calibration", "development"]).sum()
        ),
        "points_in_analysis": int(len(point_df)),
        "pair_rows_in_analysis": int(len(pair_df)),
        "error_instances_listed": int(len(error_df)),
        "major_count_groups": major_groups,
        "example_entries": len(example_entries),
        "bootstrap_resamples_by_video": BOOTSTRAP_N,
        "neighbor_radius_norm": NEIGHBOR_RADIUS,
        "confidence_bins": CONF_BINS,
    }
    write_json(tables / "analysis_summary.json", analysis_summary)
    print(json.dumps(analysis_summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    main()
