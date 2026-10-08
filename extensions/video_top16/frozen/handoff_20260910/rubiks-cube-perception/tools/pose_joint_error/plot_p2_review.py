from __future__ import print_function
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def read_jsonl(path):
    with open(str(path), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def visible(scene, kind):
    if kind == "vertex":
        pts, mask = scene["corners_xy"], scene["visible_corners"]
    else:
        pts, mask = scene["centers_xy"], scene["visible_centers"]
    return np.asarray([p for p, keep in zip(pts, mask) if keep], float).reshape(-1, 2)


def count_points(row):
    return len(row.get("vertices_xy", [])) + len(row.get("centers_xy", []))


def save(fig, path):
    fig.tight_layout()
    fig.savefig(str(path.with_suffix(".png")), dpi=150, bbox_inches="tight")
    fig.savefig(str(path.with_suffix(".svg")), bbox_inches="tight")
    plt.close(fig)
def atlas(group_dir, migrations, out_dir, group):
    obs = read_jsonl(group_dir / "observations.jsonl")[:12]
    gt = read_jsonl(group_dir / "hidden_gt.jsonl")[:12]
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for i, (row, grow) in enumerate(zip(obs, gt)):
        ax = axes.reshape(-1)[i]
        scene = grow["scene"]
        for kind, marker in (("center", "o"), ("vertex", "D")):
            ideal = visible(scene, kind)
            if len(ideal):
                ax.scatter(ideal[:, 0], ideal[:, 1], marker="x", s=25,
                           label="GT " + kind if i == 0 else None)
            key = "centers_xy" if kind == "center" else "vertices_xy"
            pred = np.asarray(row.get(key, []), float).reshape(-1, 2)
            if len(pred):
                ax.scatter(pred[:, 0], pred[:, 1], marker=marker, facecolors="none",
                           s=35, label="obs " + kind if i == 0 else None)
        for roi in row.get("observed_rois", []):
            x0, y0, x1, y1 = roi["roi"]
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0,
                                   fill=False, linewidth=1.0))
        m = migrations[i]
        ax.set_title("%02d %s\nvideo=%s boxes=%d" % (
            i, group, m.get("source_video_id"),
            m.get("source_predicted_box_count", 0)), fontsize=7)
        ax.set_xlim(0, scene["width"])
        ax.set_ylim(scene["height"], 0)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    axes.reshape(-1)[0].legend(fontsize=6, loc="upper right")
    save(fig, out_dir / ("review12_" + group))
def distribution_plot(run, dev, out_dir):
    real_rows = read_jsonl(run / "p1/point_error_bank.jsonl")
    real = [r for r in real_rows if r.get("split") == "development"]
    real_res = [np.linalg.norm(r["residual_full_px"]) for r in real
                if r["event_type"] == "MATCHED_20PX"]
    real_conf = [r["confidence"] for r in real
                 if r.get("confidence") is not None and
                 r["event_type"] in ("MATCHED_20PX", "EXTRA_OBSERVATION")]
    real_by_frame = {}
    for r in real:
        d = real_by_frame.setdefault(r["frame_id"], {"extra": 0, "missing": 0})
        if r["event_type"] == "EXTRA_OBSERVATION":
            d["extra"] += 1
        if r["event_type"] == "MISSING_ANNOTATED_POINT":
            d["missing"] += 1

    c0 = read_jsonl(dev / "C0/observations.jsonl")
    jj = read_jsonl(dev / "J_empirical_v1/observations.jsonl")
    jgt = read_jsonl(dev / "J_empirical_v1/hidden_gt.jsonl")
    sim_res = []
    sim_conf = []
    deltas = []
    for c, row, grow in zip(c0, jj, jgt):
        deltas.append(count_points(row) - count_points(c))
        scene = grow["scene"]
        for kind, key in (("center", "centers_xy"), ("vertex", "vertices_xy")):
            ideal = visible(scene, kind)
            for p in row.get(key, []):
                if len(ideal):
                    sim_res.append(float(np.linalg.norm(ideal - np.asarray(p), axis=1).min()))
        for key in ("center_observations", "vertex_observations"):
            sim_conf.extend([p.get("confidence") for p in row.get(key, [])
                             if p.get("confidence") is not None])

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0,0].hist(real_res, bins=np.linspace(0, 20, 41), alpha=.6, density=True,
                   label="real matched")
    axes[0,0].hist(sim_res, bins=np.linspace(0, 20, 41), alpha=.6, density=True,
                   label="sim nearest GT")
    axes[0,0].set_title("Point error magnitude"); axes[0,0].set_xlabel("pixels")
    axes[0,0].legend(fontsize=8)
    axes[0,1].hist(real_conf, bins=np.linspace(0, 1, 21), alpha=.6, density=True,
                   label="real observations")
    axes[0,1].hist(sim_conf, bins=np.linspace(0, 1, 21), alpha=.6, density=True,
                   label="sim J")
    axes[0,1].set_title("Confidence distribution"); axes[0,1].set_xlabel("confidence")
    axes[0,1].legend(fontsize=8)

    real_extra = [v["extra"] for v in real_by_frame.values()]
    real_missing = [v["missing"] for v in real_by_frame.values()]
    axes[1,0].hist(real_extra, bins=np.arange(-.5, 5.6, 1), alpha=.6,
                   label="real extra/frame", density=True)
    axes[1,0].hist([max(x, 0) for x in deltas], bins=np.arange(-.5, 5.6, 1),
                   alpha=.6, label="sim net added/frame", density=True)
    axes[1,0].set_title("Added-point frequency"); axes[1,0].legend(fontsize=8)

    axes[1,1].hist(real_missing, bins=np.arange(-.5, 5.6, 1), alpha=.6,
                   label="real missing/frame", density=True)
    axes[1,1].hist([max(-x, 0) for x in deltas], bins=np.arange(-.5, 5.6, 1),
                   alpha=.6, label="sim net deleted/frame", density=True)
    axes[1,1].set_title("Missing-point frequency"); axes[1,1].legend(fontsize=8)
    save(fig, out_dir / "real_vs_sim_distribution")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run-id", default="20260922_run001")
    args = ap.parse_args()
    root = Path(args.root)
    run = root / "artifacts/pose_joint_error_v1" / args.run_id
    dev = run / "p2/development"
    out = dev / "review_figures"
    out.mkdir(parents=True, exist_ok=True)
    migrations = read_jsonl(dev / "migration_rows.jsonl")
    for group in ("C0", "L", "LF", "LM", "J_empirical_v1"):
        atlas(dev / group, migrations, out, group)
    distribution_plot(run, dev, out)
    print(json.dumps({"atlas_groups": 5, "scenes_per_group": 12,
                      "distribution_figure": True}))


if __name__ == "__main__":
    main()
