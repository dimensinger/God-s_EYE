"""Small deterministic summaries for paired validation rows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


def bootstrap_rate(rows: list[Mapping], key: str, n: int, seed: int = 20260913) -> tuple[float, float, float]:
    values = np.asarray([float(bool(r.get(key, False))) for r in rows], dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(n, dtype=np.float64)
    for i in range(n):
        estimates[i] = rng.choice(values, size=len(values), replace=True).mean()
    return float(values.mean()), float(np.quantile(estimates, .025)), float(np.quantile(estimates, .975))


def summarize(rows: list[dict], bootstrap: int = 1000) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(f"{row['condition']}|{row['solver']}|{row['fp_policy']}", []).append(row)
    result = {}
    for name, group in sorted(groups.items()):
        clean = [r for r in group if r.get("clean_solvable", False)]
        result[name] = {
            "frames": len(group),
            "solver_success_rate": float(np.mean([r["solve_success"] for r in group])) if group else None,
            "system_pass_rate": bootstrap_rate(group, "system_pass", bootstrap)[0],
            "system_pass_ci95": bootstrap_rate(group, "system_pass", bootstrap)[1:],
            "clean_solvable_denominator": len(clean),
            "pass_rate_on_clean_solvable": float(np.mean([r["system_pass"] for r in clean])) if clean else None,
            "min_iou_p05": float(np.quantile([r["min_output_iou_eval"] for r in group if r.get("min_output_iou_eval") is not None], .05)) if any(r.get("min_output_iou_eval") is not None for r in group) else None,
            "min_iou_p50": float(np.quantile([r["min_output_iou_eval"] for r in group if r.get("min_output_iou_eval") is not None], .50)) if any(r.get("min_output_iou_eval") is not None for r in group) else None,
            "threshold_sensitive_rate": float(np.mean([r["threshold_sensitive"] for r in group])) if group else None,
            "false_negative_mean": float(np.mean([r["false_negative_count"] for r in group])) if group else None,
            "false_positive_mean": float(np.mean([r["false_positive_count"] for r in group])) if group else None,
            "epe_mean_px": float(np.mean([r["matched_epe_mean_px"] for r in group if r.get("matched_epe_mean_px") is not None])) if any(r.get("matched_epe_mean_px") is not None for r in group) else None,
        }
    return result


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
