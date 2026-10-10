"""Small input-contract check; uses an untrained network, not an accuracy test."""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from tools.pose_speedup_v041.geometry import visible
from tools.pose_speedup_v041.refine import assign, input_points
from tools.pose_speedup_v042.reference import adapt, affine, transformed
from tools.pose_speedup_v05.baseline import canonical_reference_input

from .dataset_067 import DATA, WORK, write_json
from .model_067 import CandidateCorrection
from .pipeline_067 import Pipeline


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def run() -> dict:
    obs = read(DATA / "observations.jsonl")
    lineage = read(DATA / "error_lineage.jsonl")
    extra = next(i for i, row in enumerate(lineage) if any(
        row["kinds"][kind]["extras"] for kind in ("vertex", "center")))
    empty = copy.deepcopy(obs[22])
    empty["vertex_observations"] = []
    empty["center_observations"] = []
    empty["vertices_xy"] = []
    empty["centers_xy"] = []
    empty["observed_rois"][0]["points"] = {"vertex": [], "center": []}
    cases = (("empty", empty), ("one_point", obs[22]),
             ("extra_point", obs[extra]), ("ordinary", obs[0]))
    result = {"untrained_model_only": True, "cases": []}
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "random.pt"
        torch.save({"model": CandidateCorrection().state_dict()}, checkpoint)
        pipeline = Pipeline.from_files(WORK / "artifacts/066/final_config.json", checkpoint)
        for label, observation in cases:
            prediction, selection, _ = pipeline.infer(observation)
            data, status = input_points(canonical_reference_input(observation))
            max_cost_difference = 0.
            hidden_matched = False
            for item in prediction["candidates"]:
                q = np.r_[item["rvec"], item["tvec"],
                          np.deg2rad([item["theta1_deg"], item["theta2_deg"]])]
                cost, slots, _ = assign(q, data)
                max_cost_difference = max(max_cost_difference,
                                          abs(cost - float(item["observation_cost"])))
                mask = visible(q, data["K"], data["image"])
                used = slots[slots >= 0]
                hidden_matched |= bool(len(used) and not np.all(mask[used]))
            item = {"case": label, "source_frame": 22 if label in
                    ("empty", "one_point") else extra if label == "extra_point" else 0,
                    "observation_status": status,
                    "candidate_count": len(prediction["candidates"]),
                    "max_cost_difference": max_cost_difference,
                    "matched_hidden_point": hidden_matched,
                    "all_parent_indices_valid": all(
                        0 <= c.get("parent_index", -1) < 16
                        for c in prediction["candidates"]),
                    "at_most_16": len(prediction["candidates"]) <= 16}
            result["cases"].append(item)
        native, selection, _ = pipeline.infer(obs[0])
        matrix = affine(.5, .5)
        shifted = adapt(transformed(obs[0], matrix, [640, 360]), matrix)
        shifted_prediction, shifted_selection, _ = pipeline.infer(shifted)
        original = native["candidates"]
        comparison = shifted_prediction["candidates"]
        parameters = lambda c: c["rvec"] + c["tvec"] + [c["theta1_deg"], c["theta2_deg"]]
        maximum = (max((max(abs(float(x)-float(y)) for x, y in
                            zip(parameters(a), parameters(b)))
                        for a, b in zip(original, comparison)), default=0.)
                   if len(original) == len(comparison) else float("inf"))
        result["coordinate_half"] = {
            "same_starts": selection["template_ids"] == shifted_selection["template_ids"],
            "same_candidate_count": len(original) == len(comparison),
            "max_parameter_difference": maximum}
    result["passed"] = (all(row["at_most_16"] and row["all_parent_indices_valid"]
                            and not row["matched_hidden_point"] and
                            row["max_cost_difference"] <= 1e-8
                            for row in result["cases"]) and
                        result["coordinate_half"]["same_starts"] and
                        result["coordinate_half"]["same_candidate_count"] and
                        result["coordinate_half"]["max_parameter_difference"] <= 1e-6)
    write_json(WORK / "artifacts" / "067" / "contract_check.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
