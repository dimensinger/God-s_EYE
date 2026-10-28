from __future__ import print_function
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


BASE_FEATURES = {
    "T0": ["confidence", "is_center"],
    "T1": ["confidence", "is_center", "u", "v", "u2", "uv", "v2"],
    "T2": [
        "confidence", "is_center", "u", "v", "u2", "uv", "v2",
        "nearest_same_norm", "nearest_other_norm",
        "same_neighbors_r025", "other_neighbors_r025",
        "rel_other_centroid_dx", "rel_other_centroid_dy",
        "rel_other_centroid_distance", "pred_center", "pred_vertex",
        "missing_nearest_same", "missing_nearest_other",
        "missing_other_centroid",
    ],
}


def prepare(root):
    base = root / "artifacts/joint_roi_distribution_v1/20260921_run001/s3/tables"
    p = pd.read_csv(str(base / "pred_point_features.csv"))
    inst = pd.read_csv(str(base / "instance_summary.csv"))
    p = p.merge(inst[["instance_id", "pred_center", "pred_vertex"]],
                on="instance_id", how="left")
    p = p[p["label"].isin(["MATCH_5PX", "LOCALIZATION_5_TO_20PX", "EXTRA_RELIABLE"])].copy()
    p["target"] = (p["label"] != "EXTRA_RELIABLE").astype(int)
    p["is_center"] = (p["kind"] == "center").astype(float)
    p["u2"] = p["u"] * p["u"]
    p["uv"] = p["u"] * p["v"]
    p["v2"] = p["v"] * p["v"]
    p["missing_nearest_same"] = p["nearest_same_norm"].isnull().astype(float)
    p["missing_nearest_other"] = p["nearest_other_norm"].isnull().astype(float)
    p["missing_other_centroid"] = p["rel_other_centroid_distance"].isnull().astype(float)
    return p
def scale_fit(frame, features):
    mean = {}
    std = {}
    for f in features:
        if f.startswith("missing_") or f == "is_center":
            mean[f] = 0.0; std[f] = 1.0
            continue
        values = frame[f].astype(float)
        m = float(values.mean()) if values.notnull().any() else 0.0
        s = float(values.std(ddof=0)) if values.notnull().any() else 1.0
        if not np.isfinite(s) or s < 1e-12:
            s = 1.0
        mean[f] = m; std[f] = s
    return mean, std


def transform(frame, features, mean, std):
    cols = []
    for f in features:
        values = frame[f].astype(float).fillna(0.0).values
        if f.startswith("missing_") or f == "is_center":
            cols.append(values)
        else:
            cols.append((values - mean[f]) / std[f])
    return np.column_stack(cols)


def grouped_folds(frame):
    videos = sorted(str(v) for v in frame["video_id"].dropna().unique())
    fold_for = {v: i % 5 for i, v in enumerate(videos)}
    return np.asarray([fold_for[str(v)] for v in frame["video_id"]], int), videos


def fit_one(cal, dev, arm):
    features = BASE_FEATURES[arm]
    folds, videos = grouped_folds(cal)
    cv = []
    for C in (0.1, 1.0, 10.0):
        losses = []
        fold_rows = []
        for fold in range(5):
            tr = cal[folds != fold]
            va = cal[folds == fold]
            mean, std = scale_fit(tr, features)
            Xtr = transform(tr, features, mean, std)
            Xva = transform(va, features, mean, std)
            model = LogisticRegression(C=C, penalty="l2", solver="liblinear",
                                       class_weight=None, max_iter=1000)
            model.fit(Xtr, tr["target"].values)
            prob = model.predict_proba(Xva)[:, 1]
            loss = float(log_loss(va["target"].values, prob, labels=[0, 1]))
            losses.append(loss)
            fold_rows.append({"fold": fold, "rows": len(va), "log_loss": loss})
        cv.append({"C": C, "mean_log_loss": float(np.mean(losses)),
                   "folds": fold_rows})
    best = sorted(cv, key=lambda x: (x["mean_log_loss"], x["C"]))[0]["C"]
    mean, std = scale_fit(cal, features)
    model = LogisticRegression(C=best, penalty="l2", solver="liblinear",
                               class_weight=None, max_iter=1000)
    model.fit(transform(cal, features, mean, std), cal["target"].values)
    pcal = np.clip(model.predict_proba(transform(cal, features, mean, std))[:, 1], .05, .95)
    pdev = np.clip(model.predict_proba(transform(dev, features, mean, std))[:, 1], .05, .95)

    positive = cal["target"].values == 1
    candidates = sorted(set([0.05, 0.95] + list(pcal)))
    threshold = 0.05
    for t in candidates:
        if float(np.mean(pcal[positive] < t)) <= .01 + 1e-12:
            threshold = float(t)

    def metrics(frame, prob):
        y = frame["target"].values.astype(int)
        out = {
            "rows": int(len(frame)),
            "positives": int(y.sum()),
            "negatives": int((1-y).sum()),
            "brier": float(np.mean((prob-y)**2)),
            "log_loss": float(log_loss(y, prob, labels=[0,1])),
            "positive_low_score_rate": float(np.mean(prob[y==1] < threshold)),
            "extra_low_score_rate": float(np.mean(prob[y==0] < threshold)) if np.any(y==0) else None,
        }
        for label in ("MATCH_5PX", "LOCALIZATION_5_TO_20PX", "EXTRA_RELIABLE"):
            mask = frame["label"].values == label
            out[label + "_rows"] = int(mask.sum())
            out[label + "_low_score_rate"] = (
                float(np.mean(prob[mask] < threshold)) if mask.any() else None)
            out[label + "_mean_score"] = (
                float(np.mean(prob[mask])) if mask.any() else None)
        return out

    per_video = []
    for video in sorted(str(v) for v in dev["video_id"].dropna().unique()):
        mask = dev["video_id"].astype(str).values == video
        m = metrics(dev.iloc[np.flatnonzero(mask)], pdev[mask])
        m["video_id"] = video
        per_video.append(m)
    spec = {
        "arm": arm, "features": features, "C": best,
        "cv": cv, "mean": mean, "std": std,
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "clip": [0.05, 0.95],
        "working_threshold": threshold,
        "calibration": metrics(cal, pcal),
        "development": metrics(dev, pdev),
        "development_per_video": per_video,
        "calibration_videos": videos,
    }
    pred = dev[["frame_id","instance_id","video_id","kind","confidence","label","target"]].copy()
    pred["credibility"] = pdev
    return spec, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run-id", default="20260922_run001")
    args = ap.parse_args()
    root = Path(args.root)
    data = prepare(root)
    cal = data[data["split"] == "calibration"].copy()
    dev = data[data["split"] == "development"].copy()
    out = root / "artifacts/pose_joint_error_v1" / args.run_id / "p4/credibility"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for arm in ("T0","T1","T2"):
        spec, pred = fit_one(cal, dev, arm)
        with open(str(out / (arm + "_model.json")), "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
        pred.to_csv(str(out / (arm + "_development_predictions.csv")), index=False)
        summary[arm] = {
            "C": spec["C"], "threshold": spec["working_threshold"],
            "calibration": spec["calibration"],
            "development": spec["development"],
        }
    with open(str(out / "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
