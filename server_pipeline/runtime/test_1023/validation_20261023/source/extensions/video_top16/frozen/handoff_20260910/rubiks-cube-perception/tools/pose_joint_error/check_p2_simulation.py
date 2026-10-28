from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def count_points(row):
    return len(row.get("vertices_xy", [])) + len(row.get("centers_xy", []))


def visible_gt(scene, kind):
    if kind == "vertex":
        pts, mask = scene["corners_xy"], scene["visible_corners"]
    else:
        pts, mask = scene["centers_xy"], scene["visible_centers"]
    return np.asarray([p for p, keep in zip(pts, mask) if keep], float).reshape(-1, 2)


def max_set_error(a, b):
    a = np.asarray(a, float).reshape(-1, 2)
    b = np.asarray(b, float).reshape(-1, 2)
    if len(a) != len(b):
        return float("inf")
    if not len(a):
        return 0.0
    d = np.linalg.norm(a[:, None] - b[None, :], axis=2)
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--run-id", default="20260922_run001")
    args = ap.parse_args()
    base = args.root.resolve() / "artifacts/pose_joint_error_v1" / args.run_id / "p2"
    dev = base / "development"

    groups = ["C0", "L", "LF", "LM", "J_empirical_v1", "J_pixel_sensitivity"]
    data = {g: rows(dev / g / "observations.jsonl") for g in groups}
    gt = {g: rows(dev / g / "hidden_gt.jsonl") for g in groups}
    assert all(len(v) == 128 for v in data.values())
    assert all(len(v) == 128 for v in gt.values())

    c0_err = []
    forbidden = ("rvec_gt", "tvec_gt", "physical_to_slot", "source_frame_id",
                 "source_video_id", "scene_seed", "donor", "gt_point_id")
    leaked = []
    for i, row in enumerate(data["C0"]):
        scene = gt["C0"][i]["scene"]
        c0_err.append(max(
            max_set_error(row["vertices_xy"], visible_gt(scene, "vertex")),
            max_set_error(row["centers_xy"], visible_gt(scene, "center"))))
    for group, group_rows in data.items():
        for row in group_rows:
            text = json.dumps(row, sort_keys=True)
            for key in forbidden:
                if f'"{key}"' in text:
                    leaked.append([group, row["frame_key"], key])

    counts = {g: np.asarray([count_points(r) for r in data[g]], int) for g in groups}
    assert np.all(counts["LM"] <= counts["L"])
    assert np.all(counts["LF"] >= counts["L"])
    assert np.max(c0_err) < 1e-8
    assert not leaked

    migration = rows(dev / "migration_rows.jsonl")
    target = sum(r["target_point_count"] for r in migration)
    final_bad = sum(r["insufficient_count"] for r in migration)
    assert final_bad / max(target, 1) <= 0.20

    jdiff = counts["J_empirical_v1"] - counts["L"]
    result = {
        "development_frames": 128,
        "c0_max_visible_point_error_px": float(np.max(c0_err)),
        "leaked_solver_fields": leaked,
        "LF_frames_with_added_points": int(np.sum(counts["LF"] > counts["L"])),
        "LM_frames_with_deleted_points": int(np.sum(counts["LM"] < counts["L"])),
        "J_frames_point_count_changed": int(np.sum(jdiff != 0)),
        "J_frames_with_fewer_points": int(np.sum(jdiff < 0)),
        "J_frames_with_more_points": int(np.sum(jdiff > 0)),
        "final_insufficient_correspondence": final_bad,
        "target_points": target,
        "final_insufficient_fraction": final_bad / max(target, 1),
        "S_occ_exists": (dev / "S_occ/observations.jsonl").exists(),
        "S_edge_exists": (dev / "S_edge/observations.jsonl").exists(),
        "pass": bool(np.sum(jdiff < 0) > 0 and np.sum(jdiff > 0) > 0),
    }
    out = base / "p2_checks.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    if not result["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
