"""Fit the pre-registered covariance and reliability shrinkage tables."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from .prior import confidence_bin, position_bin
except ImportError:
    from prior import confidence_bin, position_bin


def covariance(rows: list[dict], delta: float,
               residual_key: str = "residual_roi320_px") -> np.ndarray:
    residual = np.asarray([row[residual_key] for row in rows], float)
    norm = np.linalg.norm(residual, axis=1)
    weight = np.minimum(1.0, delta / np.maximum(norm, 1e-12))
    value = np.einsum("n,ni,nj->ij", weight, residual, residual) / max(float(weight.sum()), 1.0)
    value += np.eye(2) * 1e-4
    return (value + value.T) / 2


def clamp_covariance(value: np.ndarray, parent: np.ndarray) -> np.ndarray:
    peig, pvec = np.linalg.eigh(parent)
    whitened = np.diag(1 / np.sqrt(peig)) @ pvec.T @ value @ pvec @ np.diag(1 / np.sqrt(peig))
    eig, vec = np.linalg.eigh((whitened + whitened.T) / 2)
    eig = np.clip(eig, 0.25, 4.0)
    result = pvec @ np.diag(np.sqrt(peig)) @ vec @ np.diag(eig) @ vec.T @ np.diag(np.sqrt(peig)) @ pvec.T
    return (result + result.T) / 2


def cov_row(rows: list[dict], parent: np.ndarray | None, delta: float,
            residual_key: str = "residual_roi320_px") -> dict:
    videos = {row["video_id"] for row in rows if row.get("video_id")}
    if parent is not None and (len(rows) < 100 or len(videos) < 3):
        return {"covariance": parent.tolist(), "n": len(rows), "videos": len(videos), "fallback": True}
    raw = covariance(rows, delta, residual_key)
    if parent is not None:
        alpha = len(rows) / (len(rows) + 100.0)
        raw = alpha * raw + (1 - alpha) * parent
        raw = clamp_covariance(raw, parent)
    return {"covariance": raw.tolist(), "n": len(rows), "videos": len(videos), "fallback": False}


def reliability_row(rows: list[dict], parent: float | None) -> dict:
    videos = {row["video_id"] for row in rows if row.get("video_id")}
    positive = sum(row["target"] for row in rows)
    raw = positive / len(rows) if rows else (parent if parent is not None else 0.5)
    fallback = parent is not None and (len(rows) < 100 or len(videos) < 3)
    if fallback:
        value = parent
    elif parent is not None:
        value = (len(rows) * raw + 100 * parent) / (len(rows) + 100)
    else:
        value = raw
    return {"r": float(np.clip(value, 0.05, 0.95)), "raw": raw, "n": len(rows),
            "positive": positive, "videos": len(videos), "fallback": fallback}


def gaussian_nll(error: np.ndarray, cov: np.ndarray) -> float:
    sign, logdet = np.linalg.slogdet(cov)
    return 0.5 * (2 * math.log(2 * math.pi) + logdet + float(error @ np.linalg.inv(cov) @ error))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output must be new: {args.output}")
    args.output.mkdir(parents=True)
    split_payload = json.loads(args.split.read_text(encoding="utf-8"))
    split = {row["frame_id"]: row["observation_prior_split"] for row in split_payload["frames"]}
    all_rows = [json.loads(line) for line in args.annotations.read_text(encoding="utf-8").splitlines() if line.strip()]
    prediction = [row for row in all_rows if row["entity"] == "prediction"]
    matched = [row for row in prediction if row.get("matched_at_20px") and not row.get("annotation_ambiguous")]
    calibration = [row for row in matched if split[row["frame_id"]] == "calibration"]
    development = [row for row in matched if split[row["frame_id"]] == "development"]
    delta = 3.0

    cov_tables = {"class_only": {}, "class_confidence": {}, "conditional": {},
                  "class_only_full_image": {}}
    for kind in ("center", "vertex"):
        rows = [row for row in calibration if row["kind"] == kind]
        cov_tables["class_only"][kind] = cov_row(rows, None, delta)
        cov_tables["class_only_full_image"][kind] = cov_row(
            rows, None, 5.0, residual_key="residual_full_px")
        parent_class = np.asarray(cov_tables["class_only"][kind]["covariance"])
        for conf in range(3):
            subset = [row for row in rows if confidence_bin(row["confidence"]) == conf]
            ckey = f"{kind}/c{conf}"
            cov_tables["class_confidence"][ckey] = cov_row(subset, parent_class, delta)
            parent_conf = np.asarray(cov_tables["class_confidence"][ckey]["covariance"])
            for x in range(4):
                for y in range(4):
                    cell = [row for row in subset if position_bin(row["xy_roi_norm"]) == (x, y)]
                    cov_tables["conditional"][f"{ckey}/x{x}y{y}"] = cov_row(cell, parent_conf, delta)

    rel_rows = []
    excluded = defaultdict(int)
    for row in prediction:
        if split[row["frame_id"]] not in ("calibration", "development"):
            excluded[f"split_{split[row['frame_id']]}"] += 1
            continue
        if row.get("annotation_ambiguous"):
            excluded["annotation_ambiguous"] += 1
            continue
        if row.get("matched_at_20px"):
            target = 1
        elif row["label"] == "EXTRA_PREDICTION_OVER_20PX":
            target = 0
        else:
            excluded["unknown_label"] += 1
            continue
        rel_rows.append({**row, "target": target})
    rel_cal = [row for row in rel_rows if split[row["frame_id"]] == "calibration"]
    rel_dev = [row for row in rel_rows if split[row["frame_id"]] == "development"]
    rel_tables = {"class_only": {}, "class_confidence": {}, "conditional": {}}
    for kind in ("center", "vertex"):
        rows = [row for row in rel_cal if row["kind"] == kind]
        rel_tables["class_only"][kind] = reliability_row(rows, None)
        parent_class = rel_tables["class_only"][kind]["r"]
        for conf in range(3):
            subset = [row for row in rows if confidence_bin(row["confidence"]) == conf]
            ckey = f"{kind}/c{conf}"
            rel_tables["class_confidence"][ckey] = reliability_row(subset, parent_class)
            parent_conf = rel_tables["class_confidence"][ckey]["r"]
            for x in range(4):
                for y in range(4):
                    cell = [row for row in subset if position_bin(row["xy_roi_norm"]) == (x, y)]
                    rel_tables["conditional"][f"{ckey}/x{x}y{y}"] = reliability_row(cell, parent_conf)

    payload = {"schema": "pose-observation-prior-v1", "fit_status": "IN_SAMPLE_EXPLORATORY",
               "mean_correction": [0.0, 0.0], "residual_unit": "ROI320 pixels",
               "covariance": cov_tables, "reliability": rel_tables,
               "fit_counts": {"matched20_nonambiguous_calibration": len(calibration),
                              "reliability_calibration": len(rel_cal), "reliability_development": len(rel_dev)},
               "excluded_reliability": dict(excluded)}
    (args.output / "prior_tables.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def covariance_for(row, model):
        if model == "class_only_full_image":
            return np.asarray(cov_tables[model][row["kind"]]["covariance"])
        if model == "class_only": key = row["kind"]
        elif model == "class_confidence": key = f"{row['kind']}/c{confidence_bin(row['confidence'])}"
        else:
            x, y = position_bin(row["xy_roi_norm"]); key = f"{row['kind']}/c{confidence_bin(row['confidence'])}/x{x}y{y}"
        return np.asarray(cov_tables[model][key]["covariance"])

    def reliability_for(row, model):
        if model == "class_only": key = row["kind"]
        elif model == "class_confidence": key = f"{row['kind']}/c{confidence_bin(row['confidence'])}"
        else:
            x, y = position_bin(row["xy_roi_norm"]); key = f"{row['kind']}/c{confidence_bin(row['confidence'])}/x{x}y{y}"
        return rel_tables[model][key]["r"]

    calibration_report = {"covariance": {}, "reliability": {}, "roi_scale_check": {}}
    for model in ("class_only", "class_confidence", "conditional", "class_only_full_image"):
        nll, mahal = [], []
        for row in development:
            cov = covariance_for(row, model)
            error = np.asarray(row["residual_full_px"] if model == "class_only_full_image"
                               else row["residual_roi320_px"], float)
            nll.append(gaussian_nll(error, cov))
            mahal.append(float(error @ np.linalg.inv(cov) @ error))
        calibration_report["covariance"][model] = {
            "n": len(nll), "mean_nll": float(np.mean(nll)),
            "coverage50": float(np.mean(np.asarray(mahal) <= 1.38629436112)),
            "coverage90": float(np.mean(np.asarray(mahal) <= 4.60517018599)),
            "coverage95": float(np.mean(np.asarray(mahal) <= 5.99146454711)),
        }
    for model in ("class_only", "class_confidence", "conditional"):
        brier = [(reliability_for(row, model) - row["target"]) ** 2 for row in rel_dev]
        calibration_report["reliability"][model] = {"n": len(brier), "brier": float(np.mean(brier))}

    sizes = np.asarray([math.sqrt(row["crop_side_x"] * row["crop_side_y"]) for row in development])
    edges = np.quantile(sizes, [0, 1 / 3, 2 / 3, 1])
    coverages = []
    for i in range(3):
        selected = [row for row, size in zip(development, sizes)
                    if (edges[i] <= size <= edges[i + 1] if i == 2 else edges[i] <= size < edges[i + 1])]
        mahal = []
        for row in selected:
            error = np.asarray(row["residual_roi320_px"], float)
            cov = covariance_for(row, "conditional")
            mahal.append(float(error @ np.linalg.inv(cov) @ error))
        coverage = float(np.mean(np.asarray(mahal) <= 4.60517018599))
        coverages.append(coverage)
        calibration_report["roi_scale_check"][f"tertile_{i}"] = {
            "range_full_px": [float(edges[i]), float(edges[i + 1])], "n": len(selected), "coverage90": coverage}
    mismatch = max(abs(value - 0.9) for value in coverages) > 0.10 or max(coverages) - min(coverages) > 0.15
    calibration_report["roi_scale_check"]["systematic_mismatch"] = mismatch
    calibration_report["selected_covariance_model"] = "class_only_full_image" if mismatch else "conditional"
    calibration_report["covariance_selection_reason"] = (
        "ROI320 conditional coverage varies systematically with full-image ROI scale; use original-pixel class scale"
        if mismatch else "ROI320 conditional scale passes the registered scale-stratified check")
    calibration_report["selected_reliability_model"] = min(
        calibration_report["reliability"], key=lambda key: calibration_report["reliability"][key]["brier"])
    (args.output / "calibration_report.json").write_text(
        json.dumps(calibration_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"fit_counts": payload["fit_counts"], "selection": {
        "covariance": calibration_report["selected_covariance_model"],
        "reliability": calibration_report["selected_reliability_model"]}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
