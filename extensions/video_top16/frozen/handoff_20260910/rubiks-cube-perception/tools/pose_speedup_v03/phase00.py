"""Read-only inventory of the frozen C9 starting point and development inputs."""
from __future__ import annotations

import collections
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "artifacts/pose_speedup_v02/20260924_run001"
HISTORY = ROOT / "artifacts/pose_mixed_joint_v1/20260923_run001"
LEGACY = ROOT.parents[1] / "legacy/original_tree/handoff_20260910/rubiks-cube-perception"
OUT = ROOT / "artifacts/pose_speedup_v03/20260925_run001/phase00"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def save(name: str, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    import cv2
    import numpy
    import scipy
    from tools.pose_joint_error.run_p3_baseline import sub_observation

    frozen = read(V2 / "finalization_20260925/frozen_c9.json")
    sources = frozen["source_versions"]
    import hashlib
    changed = [path for path, expected in sources.items()
               if not Path(path).is_file() or hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected]
    if changed:
        save("status.json", {"state": "STOP_SOURCE_MISMATCH", "changed": changed})
        raise RuntimeError("Frozen source mismatch; do not start algorithm comparisons")

    registered = Path(read(HISTORY / "execution_inputs.json")["active_data"])
    active = registered
    if not (active / "observations.jsonl").is_file():
        active = LEGACY / "artifacts/pose_mixed_joint_v1/20260923_run001/p0/consistent_visibility_500_v1"
    if not (active / "observations.jsonl").is_file():
        save("status.json", {"state": "STOP_INPUT_MISSING", "registered": str(registered),
                             "legacy_checked": str(active)})
        raise RuntimeError("Registered development input and archived copy are absent")
    observations = list(lines(active / "observations.jsonl"))
    if len(observations) != 500 or len({row["frame_key"] for row in observations}) != 500:
        raise RuntimeError("Development input is not the registered unique 500 frames")
    timing_rows = V2 / "visibility_prepared/timing500/measurements.jsonl"
    if not timing_rows.is_file():
        timing_rows = LEGACY / "artifacts/pose_speedup_v02/20260924_run001/visibility_prepared/timing500/measurements.jsonl"
    expected_keys = {row["frame_key"] for row in lines(timing_rows)}
    if expected_keys != {row["frame_key"] for row in observations}:
        raise RuntimeError("Archived development keys differ from the frozen timing inputs")
    strata = collections.Counter()
    details = []
    for row in observations:
        rois = row.get("observed_rois", [])
        parts = [sub_observation(row, box) for box in rois]
        nv = sum(len(part["vertices_xy"]) for part in parts)
        nc = sum(len(part["centers_xy"]) for part in parts)
        if nc >= 2 and nv + nc >= 3:
            group = "two_or_more_centers"
        elif nc == 1:
            group = "one_center"
        elif nc == 0 and nv >= 4:
            group = "vertex_only_four_plus"
        else:
            group = "low_information"
        strata[group] += 1
        details.append({"frame_key": row["frame_key"], "group": group,
                        "rois": len(rois), "vertices": nv, "centers": nc})

    datasets = {
        "development500": str(active),
        "development500_registered_path": str(registered),
        "development500_archived_copy_used": active != registered,
        "diagnostic64": str(LEGACY / "artifacts/pose_mixed_joint_v1/20260923_run001/p1/A11"),
        "known512_first": str(LEGACY / "artifacts/pose_mixed_joint_v1/20260923_run001/p5/confirmation512_v1"),
        "known512_second": str(V2 / "finalization_20260925/independent512"),
        "timing12": str(V2 / "visibility_prepared/timing12"),
        "timing500_archived_record": str(timing_rows),
    }
    save("sources.json", {"frozen_variant": frozen["variant"], "entry": frozen["entry"],
                          "source_count": len(sources), "all_sources_match": True,
                          "python": sys.executable, "python_version": sys.version,
                          "numpy": numpy.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
                          "platform": platform.platform(), "logical_cores": os.cpu_count()})
    save("datasets.json", datasets)
    save("input_strata.json", {"counts": dict(strata), "frames": details})
    save("existing_evidence.json", {
        "C9_development_top16": 386, "C9_known512_first_top16": 396,
        "C9_known512_second_top16": 387,
        "C9_development_pose_p95_ms": 7866.801984998163,
        "source": str(V2 / "FINAL_SPEED_REPORT_v0.2.md"),
        "v03_final_confirmation_existing": False,
    })
    remote = LEGACY / "external/remote_godseye_v1"
    vision = LEGACY / "artifacts/vision_cpu"
    videos = sorted((remote / "validation_videos").glob("*.mp4"))
    video_rows = []
    for path in videos:
        stream = cv2.VideoCapture(str(path))
        ok, frame = stream.read()
        video_rows.append(dict(path=str(path), readable=bool(ok),
                               width=int(stream.get(cv2.CAP_PROP_FRAME_WIDTH)),
                               height=int(stream.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                               frames=int(stream.get(cv2.CAP_PROP_FRAME_COUNT))))
        stream.release()
    model_paths = [
        vision / "cube_cascade_locator_export_v1/locator_fp32.xml",
        vision / "cube_cascade_points_export_v1/points_fp32.xml",
        vision / "cube_points_alignment_v2_recipe_export/points_fp32.xml",
        remote / "models/cp_detect_v6.pt",
        remote / "models/seg_best_edition3.pt",
    ]
    save("vision_inventory.json", {
        "videos": video_rows,
        "models": [{"path": str(path), "exists": path.is_file()} for path in model_paths],
        "possible_cpu_entry": str(ROOT / "tools/benchmark_aligned_roi_pipeline_cpu.py"),
        "runtime_python": str(ROOT / ".venv-runtime/Scripts/python.exe"),
        "runtime_exists": (ROOT / ".venv-runtime/Scripts/python.exe").is_file(),
        "caveat": "RGB and model files are archived; this is an inventory, not an end-to-end timing or accuracy test",
    })
    save("prior_audit.json", {
        "plan": str(ROOT / "doc/lightweight_observation_prior_execution_plan_20260921.md"),
        "plan_header_status": "PENDING_IN_DOCUMENT",
        "current_repo_matching_artifact_directory_found": False,
        "use_in_v03": "No unverified prior is enabled in G0 or G1",
        "legacy_thresholds_inapplicable": True,
    })
    (OUT / "CONTRACT.md").write_text(
        "# v0.3 starting contract\n\n"
        "C9 is the frozen parent. R_work is the cumulative quality reference. "
        "All development and both historical 512-frame sets are known data. "
        "A new confirmation set may be generated only after a useful version is frozen.\n\n"
        "The online solver may read observations and camera parameters only. "
        "Ground truth is used after prediction for offline evaluation. "
        "Return at most 16 legal candidates; preserve all inputs in denominators. "
        "The final application target is measured full-path p95 <= 100 ms.\n",
        encoding="utf-8")
    save("status.json", {"state": "COMPLETE", "frames": 500, "strata": dict(strata),
                         "frozen_sources_match": True, "next": "phase01 saved-evidence diagnosis"})


if __name__ == "__main__":
    main()
