"""E_loc scale experiment: does the 81.25% hit rate survive at real cube scale?

Motivation.  The solver's internal matching radii (3 px saturation, 5 px
correct) are absolute pixels, but the synthetic cubes the E_loc condition is
built on are smaller than the cubes in the real footage the A192 error bank was
measured on.  So the injected residuals -- which are the real ones, rescaled --
land tighter against those fixed radii than the real ones do.

This script builds a control and a scaled copy of the E_loc split so the two can
be solved and evaluated through the identical pipeline.

The transform is a pure pinhole rescale: p' = s * p, K' = s * K (fx, fy, cx, cy
only; the homogeneous 1 is untouched), and the canvas scales with it.  The 3D
scene -- rvec, tvec, physical_to_slot, thetas -- is unchanged, so the projected
configuration is geometrically identical and only the absolute pixel magnitudes
move.  Because the canvas scales too, keypoints keep their relative position and
never leave the frame.

Nothing here is written under a frozen directory, and no existing source file is
touched.
"""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path

import numpy as np

from .contracts import append_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "external/evaluation_dev_full412/evaluation_manifest.jsonl"
A192_ROWS = ROOT / "artifacts/a192_gated_fallback_v1/cache/full412_a192_run001/rows.jsonl"
DEV = ROOT / "artifacts/top64_uniform_error_v1/data/dev"


def _long_side(x0, y0, x1, y1):
    return max(float(x1) - float(x0), float(y1) - float(y0))


def measure_real():
    """Long side of the real detector box, in original-frame pixels.

    Two independent estimates are reported because the manifest box is clipped
    where the cube meets the frame edge, which biases it low.
    """
    rows = [json.loads(x) for x in MANIFEST.read_text(encoding="utf-8").splitlines() if x.strip()]
    # The manifest's image_width/image_height fields are swapped relative to the
    # coordinates they contain (a box x1 of 854 in a frame labelled 720 wide), so
    # the true frame is the long field by the short field.
    fw = max(float(rows[0]["image_width"]), float(rows[0]["image_height"]))
    fh = min(float(rows[0]["image_width"]), float(rows[0]["image_height"]))
    sides, clipped = [], 0
    for r in rows:
        for inst in r["cube_instances"]:
            x0, y0, x1, y1 = inst["bbox_xyxy"]
            if x0 <= 0.5 or y0 <= 0.5 or x1 >= fw - 0.5 or y1 >= fh - 0.5:
                clipped += 1
            sides.append(_long_side(x0, y0, x1, y1))
    sides = np.asarray(sides, float)
    # Independent estimate: a192_raw_rois is a list of low/high crops in original
    # frame coordinates; each crop is a square centred on the detector box.
    roi_sides, ratios = [], []
    for line in A192_ROWS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for crop in rec.get("a192_raw_rois") or []:
            (cx0, cy0), (cx1, cy1) = crop["low"], crop["high"]
            roi_sides.append(_long_side(cx0, cy0, cx1, cy1))
        for crop, box in zip(rec.get("a192_raw_rois") or [], rec.get("boxes_xyxy") or []):
            (cx0, cy0), (cx1, cy1) = crop["low"], crop["high"]
            ratios.append(_long_side(cx0, cy0, cx1, cy1) / _long_side(*box))
    roi_sides = np.asarray(roi_sides, float) if roi_sides else np.empty(0)
    ratios = np.asarray(ratios, float) if ratios else np.empty(0)
    return {
        "frame_size": [fw, fh],
        "n_boxes": int(len(sides)),
        "n_border_clipped": int(clipped),
        "manifest_long_side_p50": float(np.quantile(sides, .5)),
        "manifest_long_side_p90": float(np.quantile(sides, .9)),
        "a192_roi_n": int(len(roi_sides)),
        "a192_roi_p50": float(np.quantile(roi_sides, .5)) if len(roi_sides) else None,
        "roi_over_box_p10_p50_p90": np.quantile(ratios, [.1, .5, .9]).tolist() if len(ratios) else None,
        "detector_box_from_roi_p50": float(np.quantile(roi_sides, .5) / np.quantile(ratios, .5)) if len(ratios) else None,
    }


def measure_synthetic():
    """Long side of the synthetic cube bbox -- the tight mesh box, i.e. the
    analog of the real detector box (not of the padded A192 crop)."""
    sides = []
    for line in (DEV / "hidden_gt.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["condition"] != "E_loc":
            continue
        _, _, w, h = rec["scene"]["cube_bbox"]
        sides.append(max(float(w), float(h)))
    sides = np.asarray(sides, float)
    return {"n": int(len(sides)),
            "cube_bbox_long_side_p50": float(np.quantile(sides, .5)),
            "cube_bbox_long_side_p90": float(np.quantile(sides, .9)),
            "cube_bbox_long_side_max": float(sides.max())}


def scale_k(K, s):
    out = np.asarray(K, float).copy()
    out[0, 0] *= s; out[1, 1] *= s
    out[0, 2] *= s; out[1, 2] *= s
    return out


def scale_observation(record, s):
    out = dict(record)
    out["K"] = scale_k(record["K"], s).tolist()
    out["image_size"] = [int(round(record["image_size"][0] * s)), int(round(record["image_size"][1] * s))]
    for key in ("vertices_xy", "centers_xy"):
        out[key] = [[float(x) * s, float(y) * s] for x, y in record[key]]
    return out


def scale_scene(scene, s):
    out = dict(scene)
    out["K"] = scale_k(scene["K"], s).tolist()
    out["width"] = int(round(scene["width"] * s))
    out["height"] = int(round(scene["height"] * s))
    out["cube_bbox"] = [float(v) * s for v in scene["cube_bbox"]]
    for key in ("centers_xy", "corners_xy"):
        out[key] = [[float(x) * s, float(y) * s] for x, y in scene[key]]
    # rvec_gt / tvec_gt / physical_to_slot / thetas are 3D and stay untouched.
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=None,
                    help="override; default = real detector-box p50 / synthetic cube-bbox p50")
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    real = measure_real()
    synth = measure_synthetic()
    s = args.scale if args.scale is not None else real["manifest_long_side_p50"] / synth["cube_bbox_long_side_p50"]

    obs = [json.loads(x) for x in (DEV / "observations.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    gt = [json.loads(x) for x in (DEV / "hidden_gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    gt_by_key = {r["frame_key"]: r for r in gt}
    eloc = [r for r in obs if gt_by_key[r["frame_key"]]["condition"] == "E_loc"]

    args.output.mkdir(parents=True)
    for tag, factor in (("unscaled", 1.0), ("scale", s)):
        with (args.output / f"observations_{tag}.jsonl").open("x", encoding="utf-8") as fo, \
             (args.output / f"hidden_gt_{tag}.jsonl").open("x", encoding="utf-8") as fg:
            for rec in eloc:
                g = gt_by_key[rec["frame_key"]]
                append_jsonl(fo, scale_observation(rec, factor))
                append_jsonl(fg, {"frame_key": g["frame_key"], "condition": g["condition"],
                                  "scene": scale_scene(g["scene"], factor), "error": g["error"],
                                  "scale_factor": factor})

    write_json(args.output / "scale_manifest.json", {
        "scale_factor": s,
        "scale_factor_source": "manifest_long_side_p50 / cube_bbox_long_side_p50" if args.scale is None else "cli override",
        "real": real, "synthetic": synth,
        "frames": len(eloc),
        "note": ("hidden_gt error.residuals are recorded in PRE-scale pixels and are not rescaled; "
                 "the evaluator does not read them."),
        "source_sha256": {
            "manifest": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            "a192_rows": hashlib.sha256(A192_ROWS.read_bytes()).hexdigest(),
            "dev_observations": hashlib.sha256((DEV / "observations.jsonl").read_bytes()).hexdigest(),
            "dev_hidden_gt": hashlib.sha256((DEV / "hidden_gt.jsonl").read_bytes()).hexdigest(),
        },
    })
    print(json.dumps({"scale_factor": s, "frames": len(eloc),
                      "real_p50": real["manifest_long_side_p50"],
                      "synthetic_p50": synth["cube_bbox_long_side_p50"],
                      "real_from_roi_p50": real["detector_box_from_roi_p50"],
                      "border_clipped": real["n_border_clipped"], "n_boxes": real["n_boxes"]}, indent=2))


if __name__ == "__main__":
    main()
