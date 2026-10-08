"""Audit the exact L0 index, data roles, frozen parent and local environment."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import platform
import shutil
import sys
import re
from pathlib import Path

import cv2
import numpy as np
import scipy

from tools.pose_speedup_v03.l0_retrieval import MAX, RUN as OLD_L0, feature, gt_state, primary
from tools.pose_speedup_v03.phase00 import ROOT, lines

RUN = ROOT / "artifacts/pose_speedup_v031/20260926_run001"
OUT = RUN / "phase00"
TRAIN = OLD_L0 / "train1024"
VALID = OLD_L0 / "validation256"
INDEX = OLD_L0 / "index.npz"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                            encoding="utf-8")


def strata(records):
    counts = collections.Counter()
    rows = []
    area_fractions = []
    edge_touch = 0
    outside_roi = 0
    outside_image = 0
    for record in records:
        boxes = record.get("observed_rois", [])
        width, height = record["image_size"]
        centers = sum(len(b.get("points", {}).get("center", [])) for b in boxes)
        vertices = sum(len(b.get("points", {}).get("vertex", [])) for b in boxes)
        for box in boxes:
            x1, y1, x2, y2 = box["roi"]
            area_fractions.append((x2-x1)*(y2-y1)/(width*height))
            edge_touch += int(x1 <= 0 or y1 <= 0 or x2 >= width or y2 >= height)
            for kind in ("center", "vertex"):
                for point in box.get("points", {}).get(kind, []):
                    x, y = point["xy_full"]
                    outside_roi += int(x < x1 or x > x2 or y < y1 or y > y2)
                    outside_image += int(x < 0 or x >= width or y < 0 or y >= height)
        group = ("centers_2plus" if centers >= 2 else
                 "center_1" if centers == 1 else
                 "vertex_only_4plus" if vertices >= 4 else "low_information")
        counts[group] += 1
        rows.append(dict(frame_key=record["frame_key"], group=group,
                         roi_count=len(boxes), center_count=centers,
                         vertex_count=vertices, image_size=record.get("image_size")))
    return dict(counts=dict(counts), roi_counts=dict(collections.Counter(x["roi_count"] for x in rows)),
                empty_inputs=sum(x["center_count"]+x["vertex_count"] == 0 for x in rows),
                roi_area_fraction_percentiles={str(p): float(np.percentile(area_fractions, p))
                    for p in (0, 5, 50, 95, 100)},
                roi_touches_image_edge=edge_touch, points_outside_roi=outside_roi,
                points_outside_image=outside_image, rows=rows)


def unique_check(rows, label, signature):
    values = [signature(x) for x in rows]
    if len(values) != len(set(values)):
        raise RuntimeError("Duplicate " + label)
    return set(values)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def observation_id(row):
    return canonical([row["K"], row["image_size"], row.get("observed_rois", [])])


def geometry_id(row):
    scene = row["scene"]
    return canonical([scene[k] for k in ("rvec_gt", "tvec_gt", "axis",
                      "theta1_deg", "theta2_deg", "K", "width", "height", "physical_to_slot")])


def main():
    old_model = json.loads((OLD_L0 / "model.json").read_text(encoding="utf-8"))
    train_obs = list(lines(TRAIN / "observations.jsonl"))
    train_gt = list(lines(TRAIN / "hidden_gt.jsonl"))
    valid_obs = list(lines(VALID / "observations.jsonl"))
    valid_gt = list(lines(VALID / "hidden_gt.jsonl"))
    if (len(train_obs), len(train_gt), len(valid_obs), len(valid_gt)) != (1024, 1024, 256, 256):
        raise RuntimeError("Unexpected training/validation length")
    gt_by_key = {x["frame_key"]: x for x in train_gt}
    if len(gt_by_key) != 1024:
        raise RuntimeError("Duplicate training GT key")
    saved = np.load(INDEX, allow_pickle=False)
    expected_keys = []
    expected_features = []
    expected_states = []
    expected_boxes = []
    expected_cameras = []
    for record in train_obs:
        vec = feature(record)
        if vec is None or record["frame_key"] not in gt_by_key:
            continue
        q = gt_state(gt_by_key[record["frame_key"]])
        if not np.isfinite(q).all():
            continue
        expected_keys.append(record["frame_key"])
        expected_features.append(vec)
        expected_states.append(q)
        expected_boxes.append(primary(record)["roi"])
        expected_cameras.append(record["K"])
    expected = dict(keys=np.asarray(expected_keys),
                    features=np.asarray(expected_features, np.float32),
                    states=np.asarray(expected_states, np.float64),
                    boxes=np.asarray(expected_boxes, np.float64),
                    cameras=np.asarray(expected_cameras, np.float64))
    fields_equal = {name: np.array_equal(saved[name], value) for name, value in expected.items()}
    if set(saved.files) != set(expected) or not all(fields_equal.values()):
        raise RuntimeError("Original index differs from training records")
    if len(expected_keys) != 1024 or len(set(expected_keys)) != 1024:
        raise RuntimeError("Original index filtered or duplicated training records")
    raw_state_equal = fields_equal["states"]
    train_axes = collections.Counter(x["scene"]["axis"] or "static" for x in train_gt)
    indexed_axes = collections.Counter(gt_by_key[k]["scene"]["axis"] or "static" for k in expected_keys)

    train_config = json.loads((TRAIN / "config.json").read_text(encoding="utf-8"))
    valid_config = json.loads((VALID / "config.json").read_text(encoding="utf-8"))
    train_geometry = {x["scene"]["seed"] for x in train_gt}
    valid_geometry = {x["scene"]["seed"] for x in valid_gt}
    if [x["frame_key"] for x in train_obs] != [x["frame_key"] for x in train_gt]:
        raise RuntimeError("Training observation/GT rows differ")
    if [x["frame_key"] for x in valid_obs] != [x["frame_key"] for x in valid_gt]:
        raise RuntimeError("Validation observation/GT rows differ")
    for role, config, truth in (("train", train_config, train_gt), ("validation", valid_config, valid_gt)):
        if [x["scene"]["seed"] for x in truth] != list(range(config["geometry_seed"], config["geometry_seed"]+len(truth))):
            raise RuntimeError(role + " geometry seed sequence differs")
    if len(train_geometry) != 1024 or len(valid_geometry) != 256:
        raise RuntimeError("Duplicate geometry seed inside dataset")
    if train_geometry & valid_geometry:
        raise RuntimeError("Training and validation geometry seeds overlap")
    def pose_id(row):
        scene = row["scene"]
        return json.dumps([scene["rvec_gt"], scene["tvec_gt"], scene["axis"],
                           scene["theta1_deg"], scene["theta2_deg"]], sort_keys=True)
    if {pose_id(x) for x in train_gt} & {pose_id(x) for x in valid_gt}:
        raise RuntimeError("Exact pose overlap across datasets")
    unique_check(train_gt, "training poses", pose_id)
    unique_check(valid_gt, "validation poses", pose_id)
    train_observations = unique_check(train_obs, "training observations", observation_id)
    valid_observations = unique_check(valid_obs, "validation observations", observation_id)
    train_geometries = unique_check(train_gt, "training geometries", geometry_id)
    valid_geometries = unique_check(valid_gt, "validation geometries", geometry_id)
    if train_observations & valid_observations or train_geometries & valid_geometries:
        raise RuntimeError("Exact observation or geometry shared across train/validation")
    valid_predictions = sorted((OLD_L0 / "validation64/predictions").glob("*.json"))
    g1_predictions = sorted((OLD_L0 / "validation64_g1/predictions").glob("*.json"))
    seen_keys = {json.loads(p.read_text(encoding="utf-8"))["frame_key"]
                 for p in valid_predictions + g1_predictions}
    valid_keys = [x["frame_key"] for x in valid_obs]
    if seen_keys != set(valid_keys[:64]) or len(valid_predictions) != 64 or len(g1_predictions) != 64:
        raise RuntimeError("Old validation exposure differs from first 64 rows")
    consumer_sources = [ROOT / "tools/pose_speedup_v03" / name for name in
                        ("run_l0.py", "compare_g1_val.py", "time_l0_pair.py")]
    consumers = []
    for path in consumer_sources:
        source = path.read_text(encoding="utf-8")
        limit = 12 if path.name == "time_l0_pair.py" else 64
        if not re.search(r"\[:"+str(limit)+r"\]", source):
            raise RuntimeError("Historical validation consumer limit not found: " + str(path))
        consumers.append(dict(path=str(path), digest=digest(path), input_limit=limit))
    figure_source = ROOT / "tools/pose_speedup_v03/mark_optional_figure.py"
    consumers.append(dict(path=str(figure_source), digest=digest(figure_source),
                          input_limit=None, role="corrected generated dataset report metadata; does not predict"))

    bank = Path(train_config["real_error_bank"])
    if not bank.is_file() or bank != Path(valid_config["real_error_bank"]):
        raise RuntimeError("Empirical error bank is missing or differs between splits")
    generator = ROOT / "tools/pose_joint_error/generate_realistic_joint_error_500.py"
    source = generator.read_text(encoding="utf-8")
    if "np.random.default_rng(args.error_seed)" not in source:
        raise RuntimeError("Error-seed implementation changed")
    lineage = {}
    for role, data, count in (("train", TRAIN, 1024), ("validation", VALID, 256)):
        path = data / "error_lineage.jsonl"
        rows = list(lines(path))
        if len(rows) != count:
            raise RuntimeError("Error lineage length differs: " + role)
        lineage[role] = dict(path=str(path), digest=digest(path), rows=len(rows))

    frozen = json.loads((ROOT / "artifacts/pose_speedup_v02/20260924_run001/finalization_20260925/frozen_c9.json").read_text())
    changed = [p for p, version in frozen["source_versions"].items()
               if not Path(p).is_file() or digest(p) != version]
    if changed:
        raise RuntimeError("Frozen C9 source differs")

    backup_dir = OUT / "source_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    originals = [INDEX, OLD_L0 / "model.json", TRAIN / "observations.jsonl",
                 TRAIN / "hidden_gt.jsonl", TRAIN / "config.json",
                 TRAIN / "error_lineage.jsonl", VALID / "observations.jsonl",
                 VALID / "hidden_gt.jsonl", VALID / "config.json",
                 VALID / "error_lineage.jsonl", bank]
    backup = []
    for path in originals:
        target = backup_dir / (path.parent.name + "__" + path.name)
        if target.exists():
            if digest(target) != digest(path):
                raise RuntimeError("Existing source copy differs: " + str(target))
        else:
            shutil.copy2(path, target)
        backup.append(dict(source=str(path), copy=str(target), source_digest=digest(path),
                           copy_matches=digest(path) == digest(target), bytes=path.stat().st_size))

    save("index_provenance.json", dict(index=str(INDEX), index_bytes=INDEX.stat().st_size,
        arrays=list(saved.files), fields_exactly_match_current_builder=fields_equal,
        rows=len(expected_keys), keys_unique=len(set(expected_keys)) == len(expected_keys),
        original_states_are_unconverted_scene_pose=raw_state_equal,
        training_axes=dict(train_axes), indexed_axes=dict(indexed_axes),
        model_json=old_model,
        historical_entry_source_identity="not_registered_at_original_v03_run",
        original_result_reproduction_needed_before_reusing_old_quality=True))
    save("datasets.json", dict(train1024=str(TRAIN), validation256=str(VALID),
        dev64_keys=valid_keys[:64], holdout192_keys=valid_keys[64:],
        train_geometry_seed=train_config["geometry_seed"],
        validation_geometry_seed=valid_config["geometry_seed"],
        train_error_seed=train_config["error_seed"],
        validation_error_seed=valid_config["error_seed"],
        exact_pose_overlap=False, exact_geometry_seed_overlap=False,
        exact_observation_overlap=False, exact_full_geometry_overlap=False,
        train_observations_unique=len(train_observations), validation_observations_unique=len(valid_observations),
        train_geometries_unique=len(train_geometries), validation_geometries_unique=len(valid_geometries),
        error_donor_bank_shared=train_config["real_error_bank"] == valid_config["real_error_bank"],
        error_donor_bank=dict(path=str(bank), digest=digest(bank)),
        generator=dict(path=str(generator), digest=digest(generator)), error_lineage=lineage,
        exposed_old_prediction_keys=sorted(seen_keys),
        historical_consumers=consumers,
        holdout_exposure_scope="Scanned current local v0.3 sources and saved L0/G1 predictions; external use cannot be excluded",
        recovered_development500=str(ROOT / "artifacts/pose_speedup_v03/20260925_run001/phase00/recovered_development500"),
        recovered_development_byte_identity="unproven"))
    save("input_strata.json", dict(train=strata(train_obs), dev64=strata(valid_obs[:64]),
                                   holdout192=strata(valid_obs[64:])))
    save("sources.json", dict(old_sources=[dict(path=str(p), digest=digest(p)) for p in (
        ROOT / "tools/pose_speedup_v03/l0_retrieval.py",
        ROOT / "tools/pose_speedup_v03/l0_solver.py",
        ROOT / "tools/pose_speedup_v03/run_l0.py")],
        old_index_digest=digest(INDEX), backup=backup,
        frozen_c9_source_count=len(frozen["source_versions"]), frozen_c9_changed=changed,
        python=sys.executable, python_version=sys.version, numpy=np.__version__,
        scipy=scipy.__version__, opencv=cv2.__version__, platform=platform.platform(),
        logical_cores=os.cpu_count(), opencv_threads=cv2.getNumThreads()))
    (OUT / "CONTRACT.md").write_text(
        "# v0.3.1 input contract\n\n"
        "The old L0 files are read-only. All five index arrays match the present builder row by row. "
        "The original run did not register source content, so its saved predictions require a direct reproduction check. "
        "Validation rows 0-63 are development data. Rows 64-255 have no predictions in the scanned local L0/G1 outputs; external exposure is unknown and the scope is recorded in datasets.json. "
        "Training and validation use disjoint geometry and error seeds but share the empirical error-donor bank. "
        "The recovered development500 is not assumed byte-identical to the missing original. "
        "No old C9 result is paired with it without an input identity check.\n",
        encoding="utf-8")
    save("status.json", dict(state="COMPLETE", index_fields_match=all(fields_equal.values()),
                             train_rows=1024, dev_rows=64, sealed_rows=192,
                             old_source_identity="needs_prediction_reproduction",
                             next="Astra review before Phase 1"))


if __name__ == "__main__":
    main()
