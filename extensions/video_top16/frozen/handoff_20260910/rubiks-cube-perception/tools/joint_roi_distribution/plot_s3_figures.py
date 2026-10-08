"""Render the fixed S3 figure atlas from already-built S3 tables."""
from __future__ import print_function

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "20260921_run001"
SEED = 2026092104
BOOTSTRAP_N = 1000

FIGURE_INDEX = []


def save_figure(fig, out_dir, stem, description):
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(str(out_dir / (stem + "." + ext)), bbox_inches="tight")
    plt.close(fig)
    FIGURE_INDEX.append({"stem": stem, "description": description})


def load_tables(run):
    tables = run / "s3/tables"
    names = [
        "instance_summary", "point_positions", "pair_relations",
        "pred_point_features", "feature_distribution_overlap",
        "video_bootstrap_summary", "video_layout_summary",
        "layout_group_video_concentration", "point_label_counts",
    ]
    return {name: pd.read_csv(tables / (name + ".csv")) for name in names}


def video_bootstrap_mean(group, value_col, rng):
    valid = group[["video_id", value_col]].dropna()
    if len(valid) == 0:
        return None
    video_means = valid.groupby("video_id")[value_col].mean().astype(float).values
    if len(video_means) == 0:
        return None
    draws = []
    for _ in range(BOOTSTRAP_N):
        sample = rng.choice(video_means, size=len(video_means), replace=True)
        draws.append(float(np.mean(sample)))
    return {
        "estimate": float(np.mean(video_means)),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "videos": int(len(video_means)),
        "instances": int(len(valid)),
    }


def plot_matrix(csv_path, out_dir, stem, title):
    matrix = pd.read_csv(csv_path, index_col=0)
    values = matrix.values.astype(float)
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    image = ax.imshow(values, aspect="auto", origin="lower")
    ax.set_xlabel("vertex count")
    ax.set_ylabel("center count")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if values[i, j] > 0:
                ax.text(j, i, "%d" % values[i, j], ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="instances")
    save_figure(fig, out_dir, stem, "Instance count table by center and vertex counts.")


def plot_example_overview(run, out_dir):
    manifest = json.loads((run / "s3/example_manifest.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    cols = 4
    rows = int(np.ceil(len(entries) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows))
    axes = np.asarray(axes).reshape(-1)
    image_dir = run / "s3/joint_examples_20260921"
    for ax, entry in zip(axes, entries):
        path = image_dir / (entry["frame_id"] + ".jpg")
        if path.exists():
            ax.imshow(mpimg.imread(str(path)))
        ax.set_title("%s | %s\n%s" % (
            entry["gt_count_group"], entry["split"], entry["frame_id"]
        ), fontsize=8)
        ax.axis("off")
    for ax in axes[len(entries):]:
        ax.axis("off")
    save_figure(
        fig, out_dir, "fig01_example_overview",
        "Fixed-seed overview of major and rare count groups using annotated source examples.",
    )


def position_hist(part, edges):
    hist, _, _ = np.histogram2d(
        part["u"].astype(float), part["v"].astype(float), bins=[edges, edges]
    )
    total = max(float(hist.sum()), 1.0)
    return hist.T / total


def plot_positions(point_df, out_dir, split_name):
    subset = point_df[point_df["split"] == split_name]
    edges = np.linspace(-0.25, 1.25, 46)
    specs = [
        ("ground_truth", "center"), ("ground_truth", "vertex"),
        ("prediction", "center"), ("prediction", "vertex"),
    ]
    hists = [position_hist(
        subset[(subset["entity"] == entity) & (subset["kind"] == kind)], edges
    ) for entity, kind in specs]
    vmax = max(float(x.max()) for x in hists) if hists else 1.0
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.6))
    for ax, spec, hist in zip(axes.reshape(-1), specs, hists):
        entity, kind = spec
        part = subset[(subset["entity"] == entity) & (subset["kind"] == kind)]
        outside = int(part["outside_roi"].fillna(False).astype(bool).sum())
        image = ax.imshow(
            hist, extent=[edges[0], edges[-1], edges[-1], edges[0]],
            vmin=0, vmax=vmax, aspect="equal"
        )
        ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, linewidth=1.5))
        ax.set_title("%s %s | n=%d | outside=%d" % (
            entity, kind, len(part), outside
        ))
        ax.set_xlabel("u in predicted ROI")
        ax.set_ylabel("v in predicted ROI")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="fraction of points per bin")
    save_figure(
        fig, out_dir, "fig02_point_density_%s" % split_name,
        "Normalized point-position density with the predicted ROI boundary retained.",
    )


def weighted_relation_hist(part, edges):
    hist, _, _ = np.histogram2d(
        part["dx"].astype(float), part["dy"].astype(float),
        bins=[edges, edges], weights=part["pair_weight"].astype(float)
    )
    total = max(float(hist.sum()), 1.0)
    return hist.T / total


def plot_relation_density(pair_df, out_dir, split_name):
    subset = pair_df[pair_df["split"] == split_name]
    relations = ["center-center", "vertex-vertex", "center-to-vertex"]
    entities = ["ground_truth", "prediction"]
    edges = np.linspace(-1.15, 1.15, 48)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0))
    hist_map = {}
    for r, entity in enumerate(entities):
        for c, relation in enumerate(relations):
            part = subset[
                (subset["entity"] == entity) & (subset["relation"] == relation)
            ]
            hist = weighted_relation_hist(part, edges)
            hist_map[(entity, relation)] = hist
            image = axes[r, c].imshow(
                hist, extent=[edges[0], edges[-1], edges[-1], edges[0]],
                aspect="equal"
            )
            axes[r, c].axhline(0, linewidth=0.6)
            axes[r, c].axvline(0, linewidth=0.6)
            axes[r, c].set_title("%s | %s\nrows=%d videos=%d" % (
                entity, relation, len(part), part["video_id"].nunique()
            ))
            axes[r, c].set_xlabel("dx / ROI width")
            axes[r, c].set_ylabel("dy / ROI height")
            fig.colorbar(image, ax=axes[r, c], fraction=0.046)
    save_figure(
        fig, out_dir, "fig03_relative_density_%s" % split_name,
        "Per-instance-weighted relative displacement density for the three point-pair relations.",
    )


def plot_relation_distance(pair_df, out_dir, split_name):
    subset = pair_df[pair_df["split"] == split_name]
    relations = ["center-center", "vertex-vertex", "center-to-vertex"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    edges = np.linspace(0, 1.5, 55)
    for ax, relation in zip(axes, relations):
        for entity in ("ground_truth", "prediction"):
            part = subset[
                (subset["entity"] == entity) & (subset["relation"] == relation)
            ]
            hist, bin_edges = np.histogram(
                part["distance"].astype(float), bins=edges,
                weights=part["pair_weight"].astype(float)
            )
            hist = hist / max(float(hist.sum()), 1.0)
            centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            ax.plot(centers, hist, label=entity)
        ax.set_title(relation)
        ax.set_xlabel("normalized distance")
        ax.set_ylabel("weighted fraction")
        ax.legend(fontsize=8)
    save_figure(
        fig, out_dir, "fig03_distance_%s" % split_name,
        "Per-instance-weighted normalized distance distributions.",
    )


def plot_center_reference(pair_df, point_df, out_dir, split_name):
    rel = pair_df[
        (pair_df["split"] == split_name)
        & (pair_df["entity"] == "ground_truth")
        & (pair_df["relation"] == "center-to-vertex")
    ]
    pos = point_df[
        (point_df["split"] == split_name)
        & (point_df["entity"] == "ground_truth")
        & (point_df["kind"] == "vertex")
    ]
    rel_edges = np.linspace(-1.0, 1.0, 45)
    pos_edges = np.linspace(-0.25, 1.25, 45)
    rel_hist = weighted_relation_hist(rel, rel_edges)
    pos_hist = position_hist(pos, pos_edges)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    a = axes[0].imshow(
        rel_hist, extent=[-1, 1, 1, -1], aspect="equal"
    )
    axes[0].axhline(0, linewidth=0.6)
    axes[0].axvline(0, linewidth=0.6)
    axes[0].set_title("vertex relative to each center")
    axes[0].set_xlabel("dx / ROI width")
    axes[0].set_ylabel("dy / ROI height")
    fig.colorbar(a, ax=axes[0], fraction=0.046)
    b = axes[1].imshow(
        pos_hist, extent=[-0.25, 1.25, 1.25, -0.25], aspect="equal"
    )
    axes[1].add_patch(Rectangle((0, 0), 1, 1, fill=False, linewidth=1.5))
    axes[1].set_title("vertex position without center reference")
    axes[1].set_xlabel("u in predicted ROI")
    axes[1].set_ylabel("v in predicted ROI")
    fig.colorbar(b, ax=axes[1], fraction=0.046)
    save_figure(
        fig, out_dir, "fig03_center_reference_%s" % split_name,
        "Ground-truth center-to-vertex relation versus unconditional vertex position density.",
    )


def build_condition_summary(instance_df, tables_dir):
    rng = np.random.RandomState(SEED)
    major = json.loads(
        (tables_dir / "analysis_summary.json").read_text(encoding="utf-8")
    )["major_count_groups"]
    rows = []
    for split_name in ("calibration", "development"):
        split = instance_df[
            (instance_df["split"] == split_name) & instance_df["video_id"].notna()
        ]
        specs = [
            ("gt_count_group", major),
            ("aspect_bin", ["small", "medium", "large"]),
            ("size_bin", ["small", "medium", "large"]),
            ("touches_boundary", [False, True]),
            ("multi_cube_frame", [False, True]),
        ]
        for field, order in specs:
            for value in order:
                part = split[split[field] == value]
                result = video_bootstrap_mean(part, "mean_c2v_gt", rng)
                if result is None:
                    continue
                row = {"split": split_name, "condition": field, "level": str(value)}
                row.update(result)
                rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(tables_dir / "fig04_condition_summary.csv", index=False)
    return summary, major


def plot_condition_summary(summary, major, out_dir, split_name):
    specs = [
        ("gt_count_group", major),
        ("aspect_bin", ["small", "medium", "large"]),
        ("size_bin", ["small", "medium", "large"]),
        ("touches_boundary", ["False", "True"]),
        ("multi_cube_frame", ["False", "True"]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12.0, 11.0))
    for ax, spec in zip(axes.reshape(-1), specs):
        field, order = spec
        part = summary[
            (summary["split"] == split_name) & (summary["condition"] == field)
        ].copy()
        part["level"] = part["level"].astype(str)
        part = part.set_index("level").reindex([str(x) for x in order]).dropna()
        x = np.arange(len(part))
        y = part["estimate"].astype(float).values
        low = y - part["ci_low"].astype(float).values
        high = part["ci_high"].astype(float).values - y
        ax.errorbar(x, y, yerr=np.vstack([low, high]), fmt="o", capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(part.index, rotation=35 if field == "gt_count_group" else 0)
        ax.set_ylabel("mean center-to-vertex distance")
        ax.set_title(field)
        for xi, (_, row) in zip(x, part.iterrows()):
            ax.text(xi, row["estimate"], " v%d" % row["videos"], fontsize=7, va="bottom")
    axes.reshape(-1)[-1].axis("off")
    save_figure(
        fig, out_dir, "fig04_layout_conditions_%s" % split_name,
        "Video-level bootstrap intervals for center-to-vertex layout under fixed strata.",
    )


def plot_video_layout(video_df, out_dir, split_name):
    part = video_df[video_df["split"] == split_name].dropna(
        subset=["mean_c2v_gt"]
    ).sort_values("mean_c2v_gt")
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    x = np.arange(len(part))
    ax.plot(x, part["mean_c2v_gt"].astype(float).values, marker="o", label="GT")
    ax.plot(x, part["mean_c2v_pred"].astype(float).values, marker=".", label="prediction")
    ax.set_xticks(x)
    ax.set_xticklabels(part["video_id"].astype(str).values, rotation=90, fontsize=7)
    ax.set_ylabel("mean center-to-vertex distance")
    ax.set_xlabel("video")
    ax.set_title("%s: layout variation by video" % split_name)
    ax.legend(fontsize=8)
    save_figure(
        fig, out_dir, "fig04_video_layout_%s" % split_name,
        "Per-video layout summary; prediction and ground truth are shown together.",
    )


def plot_video_concentration(conc_df, major, out_dir):
    part = conc_df[
        conc_df["gt_count_group"].isin(major)
        & conc_df["split"].isin(["calibration", "development"])
    ].copy()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    groups = major
    width = 0.38
    x = np.arange(len(groups))
    for offset, split_name in [(-width / 2, "calibration"), (width / 2, "development")]:
        vals = []
        for group in groups:
            row = part[
                (part["split"] == split_name) & (part["gt_count_group"] == group)
            ]
            vals.append(float(row["largest_video_fraction"].iloc[0]) if len(row) else np.nan)
        ax.bar(x + offset, vals, width=width, label=split_name)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=35)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("fraction from largest contributing video")
    ax.set_title("Video concentration of major layout groups")
    ax.legend()
    save_figure(
        fig, out_dir, "fig04_layout_video_concentration",
        "Checks whether a layout group is dominated by one video.",
    )


def plot_label_counts(label_df, out_dir):
    labels = ["MATCH_5PX", "LOCALIZATION_5_TO_20PX", "EXTRA_RELIABLE", "UNKNOWN"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    for ax, (split_name, kind) in zip(
        axes.reshape(-1),
        [("calibration", "center"), ("calibration", "vertex"),
         ("development", "center"), ("development", "vertex")],
    ):
        part = label_df[
            (label_df["split"] == split_name) & (label_df["kind"] == kind)
        ]
        pivot = part.pivot_table(
            index="confidence_bin", columns="label", values="points",
            aggfunc="sum", fill_value=0
        ).reindex(["0.25-0.50", "0.50-0.75", "0.75-1.00"])
        pivot = pivot.reindex(columns=labels, fill_value=0)
        denom = pivot.sum(axis=1).replace(0, np.nan)
        bottom = np.zeros(len(pivot))
        x = np.arange(len(pivot))
        for label in labels:
            values = (pivot[label] / denom).fillna(0).values
            ax.bar(x, values, bottom=bottom, label=label)
            bottom += values
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index)
        ax.set_ylim(0, 1.0)
        ax.set_title("%s | %s" % (split_name, kind))
        ax.set_ylabel("fraction of predicted points")
    axes[0, 0].legend(fontsize=7)
    save_figure(
        fig, out_dir, "fig05_point_label_fractions",
        "Observed point labels by class and original model confidence range.",
    )


def plot_overlap(overlap_df, out_dir, split_name, kind):
    features = [
        "nearest_same_norm", "nearest_other_norm", "same_neighbors_r025",
        "other_neighbors_r025", "rel_other_centroid_distance",
    ]
    comparisons = ["LOCALIZATION_5_TO_20PX", "EXTRA_RELIABLE", "UNKNOWN"]
    confs = ["0.25-0.50", "0.50-0.75", "0.75-1.00"]
    part = overlap_df[
        (overlap_df["split"] == split_name) & (overlap_df["kind"] == kind)
    ]
    values = np.full((len(features) * len(comparisons), len(confs)), np.nan)
    labels = []
    for ci, comparison in enumerate(comparisons):
        for fi, feature in enumerate(features):
            row_index = ci * len(features) + fi
            labels.append("%s | %s" % (comparison, feature))
            for xi, conf in enumerate(confs):
                row = part[
                    (part["comparison_label"] == comparison)
                    & (part["feature"] == feature)
                    & (part["confidence_bin"] == conf)
                ]
                if len(row):
                    values[row_index, xi] = row[
                        "histogram_overlap_0_separate_1_same"
                    ].iloc[0]
    fig, ax = plt.subplots(figsize=(8.0, 9.2))
    image = ax.imshow(values, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(confs)))
    ax.set_xticklabels(confs)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("model confidence range")
    ax.set_title("%s | %s: feature-distribution overlap" % (split_name, kind))
    fig.colorbar(image, ax=ax, label="0 = separated, 1 = highly overlapping")
    save_figure(
        fig, out_dir, "fig05_overlap_%s_%s" % (split_name, kind),
        "Within-class, within-confidence histogram overlap versus well-localized points.",
    )


def plot_bootstrap_feature_differences(boot_df, out_dir, split_name, kind):
    features = [
        "nearest_same_norm", "nearest_other_norm", "same_neighbors_r025",
        "other_neighbors_r025", "rel_other_centroid_distance",
    ]
    confs = ["0.25-0.50", "0.50-0.75", "0.75-1.00"]
    labels = ["LOCALIZATION_5_TO_20PX", "EXTRA_RELIABLE"]
    part = boot_df[
        (boot_df["metric"] == "video_mean_difference_vs_match5")
        & (boot_df["split"] == split_name)
        & (boot_df["kind"] == kind)
    ]
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 11.2))
    for ax, feature in zip(axes.reshape(-1), features):
        for label in labels:
            rows = part[
                (part["feature"] == feature)
                & (part["comparison_label"] == label)
            ].set_index("confidence_bin").reindex(confs)
            if rows["estimate"].notna().sum() == 0:
                continue
            x = np.arange(len(confs))
            y = rows["estimate"].astype(float).values
            low = y - rows["ci_low"].astype(float).values
            high = rows["ci_high"].astype(float).values - y
            ax.errorbar(x, y, yerr=np.vstack([low, high]), marker="o", capsize=3, label=label)
        ax.axhline(0, linewidth=0.7)
        ax.set_xticks(range(len(confs)))
        ax.set_xticklabels(confs, rotation=20)
        ax.set_title(feature)
        ax.set_ylabel("video-mean difference vs MATCH_5PX")
    axes.reshape(-1)[-1].axis("off")
    axes[0, 0].legend(fontsize=7)
    save_figure(
        fig, out_dir, "fig05_video_differences_%s_%s" % (split_name, kind),
        "Video-resampled feature differences relative to well-localized points.",
    )


def build_metrics(data, condition_summary, tables_dir):
    instances = data["instance_summary"]
    positions = data["point_positions"]
    overlap = data["feature_distribution_overlap"]
    boot = data["video_bootstrap_summary"]
    metrics = {
        "instances_by_split": instances["split"].value_counts().to_dict(),
        "points_by_split": positions.groupby(
            ["split", "entity"]
        ).size().reset_index(name="points").to_dict(orient="records"),
        "outside_roi": positions.groupby(
            ["split", "entity", "kind"]
        )["outside_roi"].sum().reset_index(name="points").to_dict(orient="records"),
    }
    pair_boot = boot[boot["metric"] == "mean_pair_distance_norm"].copy()
    metrics["pair_distance_bootstrap"] = pair_boot.to_dict(orient="records")
    reliable = overlap[
        overlap["comparison_label"].isin(["LOCALIZATION_5_TO_20PX", "EXTRA_RELIABLE"])
    ].copy()
    metrics["feature_overlap_mean"] = reliable.groupby(
        ["split", "kind", "comparison_label", "feature"]
    )["histogram_overlap_0_separate_1_same"].mean().reset_index().to_dict(orient="records")
    metrics["condition_summary"] = condition_summary.to_dict(orient="records")
    video = data["video_layout_summary"]
    metrics["video_layout_range"] = video.groupby("split").agg(
        videos=("video_id", "nunique"),
        gt_min=("mean_c2v_gt", "min"), gt_max=("mean_c2v_gt", "max"),
        pred_min=("mean_c2v_pred", "min"), pred_max=("mean_c2v_pred", "max"),
    ).reset_index().to_dict(orient="records")
    clean = json.loads(json.dumps(metrics, default=str))
    (tables_dir / "figure_metrics.json").write_text(
        json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default=RUN_ID)
    args = parser.parse_args()
    run = args.root.resolve() / "artifacts/joint_roi_distribution_v1" / args.run_id
    out_dir = run / "s3/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = run / "s3/tables"
    data = load_tables(run)

    for split_name in ("calibration", "development"):
        plot_matrix(
            tables_dir / ("gt_count_matrix_%s.csv" % split_name),
            out_dir, "fig01_gt_counts_%s" % split_name,
            "%s: ground-truth point-count groups" % split_name,
        )
        plot_matrix(
            tables_dir / ("pred_count_matrix_%s.csv" % split_name),
            out_dir, "fig01_pred_counts_%s" % split_name,
            "%s: predicted point-count groups" % split_name,
        )
    plot_example_overview(run, out_dir)

    for split_name in ("calibration", "development"):
        plot_positions(data["point_positions"], out_dir, split_name)
        plot_relation_density(data["pair_relations"], out_dir, split_name)
        plot_relation_distance(data["pair_relations"], out_dir, split_name)
        plot_center_reference(data["pair_relations"], data["point_positions"], out_dir, split_name)

    condition_summary, major = build_condition_summary(
        data["instance_summary"], tables_dir
    )
    for split_name in ("calibration", "development"):
        plot_condition_summary(condition_summary, major, out_dir, split_name)
        plot_video_layout(data["video_layout_summary"], out_dir, split_name)
    plot_video_concentration(
        data["layout_group_video_concentration"], major, out_dir
    )
    plot_label_counts(data["point_label_counts"], out_dir)
    for split_name in ("calibration", "development"):
        for kind in ("center", "vertex"):
            plot_overlap(data["feature_distribution_overlap"], out_dir, split_name, kind)
            plot_bootstrap_feature_differences(
                data["video_bootstrap_summary"], out_dir, split_name, kind
            )

    build_metrics(data, condition_summary, tables_dir)
    index_doc = {
        "run_id": args.run_id,
        "formats": ["png", "svg"],
        "figures": FIGURE_INDEX,
        "notes": [
            "Only calibration and development splits are plotted.",
            "Confirmation and unresolved-source splits are excluded from effect figures.",
            "scientific-visualization skill was not available in the current skill catalog; plan-specific plotting requirements were followed directly.",
        ],
    }
    (run / "s3/figure_index.json").write_text(
        json.dumps(index_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"figures": len(FIGURE_INDEX)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    main()
