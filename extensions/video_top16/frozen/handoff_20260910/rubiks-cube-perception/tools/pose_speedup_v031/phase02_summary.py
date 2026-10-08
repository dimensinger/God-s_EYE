"""Phase 2 loss categories and strict identity check for paired timing."""
import json
import hashlib
from collections import Counter
import numpy as np

from .phase00 import RUN, OLD_L0
from .phase01 import OUT as A0, write

OUT = RUN / "phase02"
B1 = OUT / "B1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stable_prediction(value):
    result = dict(value)
    result.pop("timings", None)
    return result


def state_id(q):
    return hashlib.sha1(np.ascontiguousarray(np.asarray(q,float)).view(np.uint8)).hexdigest()[:16]


def main():
    chosen = read(OUT / "diagnostic_selection.json")["indices"]
    diagnostics = {i:read(OUT / "offline32" / f"{i:04d}.json") for i in chosen}
    categories = []
    stages = []
    timing_matches = []
    for i in range(64):
        a0 = read(A0 / "predictions/A0" / f"{i:04d}.json")
        b1 = read(B1 / "predictions" / f"{i:04d}.json")
        a0_j = read(A0 / "judgments/A0" / f"{i:04d}.json")
        b1_j = read(B1 / "judgments" / f"{i:04d}.json")
        if not (a0["frame_key"] == b1["frame_key"] == a0_j["frame_key"] == b1_j["frame_key"]):
            raise RuntimeError("Phase 2 frame mismatch")
        for name, source in (("A0",a0["prediction"]),("B1",b1["prediction"])):
            if i >= 12:
                continue
            for repeat in range(3):
                timed = read(B1 / "timing12_pair/outputs" / name / f"{repeat}_{i:04d}.json")
                timing_matches.append(stable_prediction(source) == stable_prediction(timed["prediction"]))
        stages.append(dict(frame_index=i, frame_key=a0["frame_key"],
                           A0_retrieved=[p["source_key"] for p in a0["proposals"]],
                           A0_checked=a0["candidate_trace"],
                           A0_final=a0["prediction"]["candidates"],
                           B1_screening=b1["screening"],
                           B1_candidate_trace=b1["candidate_trace"],
                           B1_stage_ms=b1["stage_ms"],
                           B1_final=b1["prediction"]["candidates"],
                           A0_strict=a0_j["top16"], B1_strict=b1_j["top16"]))
        if i not in diagnostics:
            continue
        row = diagnostics[i]
        g1 = read(OLD_L0 / "validation64_g1/judgments" / f"{i:04d}.json")
        a0_hit = a0_j["top16"]
        recovery_keys = [p["source_key"] for p in row["proposals"] if p["isolated_final_strict"]]
        isolated_ids = {c["candidate_id"] for p in row["proposals"] if p["isolated_final_strict"]
                        for c,j in zip(p["final_candidates"],p["candidate_judgments"]) if j["pass_all"]}
        combined_checked = {state_id(e["q"]) for e in a0["candidate_trace"]
                            if e["stage"] == "checked_candidate" and e.get("accepted")}
        combined_final = {c["candidate_id"] for c in a0["prediction"]["candidates"]}
        if a0_hit:
            category = "A0_SUCCESS"
        elif row["top32_initial_strict"] and not row["top32_recoverable"]:
            category = "INITIAL_SUCCESS_NOT_IN_ISOLATED_FINAL"
        elif row["top32_refined_state_strict"] and not row["top32_recoverable"]:
            category = "REFINED_SUCCESS_NOT_IN_ISOLATED_FINAL"
        elif row["top32_recoverable"] and not row["top4_recoverable"]:
            category = "RECOVERABLE_START_EXCLUDED_BY_NEAREST4"
        elif row["top4_recoverable"]:
            category = ("ISOLATED_SUCCESS_LOST_IN_COMBINED_SELECTION" if isolated_ids & combined_checked else
                        "ISOLATED_SUCCESS_NOT_REPRODUCED_IN_COMBINED_CHECK")
        elif row["migration_strict_loss"]:
            category = "MIGRATION_STRICT_LOSS_OBSERVED_NO_RECOVERY_IN_32"
        elif g1.get("hit"):
            category = "NO_RECOVERY_IN_32_WITH_G1_SUCCESS"
        else:
            category = "NO_RECOVERY_IN_32_REFERENCE_ALSO_FAILED_UNDETERMINED"
        selected = b1["screening"]["selected"]
        categories.append(dict(frame_index=i, frame_key=a0["frame_key"], category=category,
                               A0_success=a0_hit, B1_success=b1_j["top16"],
                               G1_reference_success=g1.get("hit"),
                               migration_strict_loss=row["migration_strict_loss"],
                               top32_initial_strict=row["top32_initial_strict"],
                               top32_refined_state_strict=row["top32_refined_state_strict"],
                               isolated_passing_candidate_ids=sorted(isolated_ids),
                               combined_checked_matching_ids=sorted(isolated_ids & combined_checked),
                               combined_final_matching_ids=sorted(isolated_ids & combined_final),
                               inspected_templates=row["inspected"],
                               recovered_source_keys=recovery_keys,
                               B1_selected_recovered_source_keys=sorted(set(recovery_keys)&set(selected)),
                               limitations="Only 32 nearest templates inspected; reference failure and unknown input constraint remain undetermined"))
    if not all(timing_matches):
        raise RuntimeError("Timed B1/A0 output differs from judged prediction")
    for name,rows in (("failure_categories.jsonl",categories),("stage_records.jsonl",stages)):
        path = OUT / name
        path.write_text("".join(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n" for x in rows),encoding="utf-8")
    quality = read(B1 / "paired_quality.json")
    timing_rows = read(B1 / "timing12_pair/measurements.json")
    def median(values):
        return float(np.median(values))
    stage_costs = {}
    for name in ("A0", "B1"):
        entries = [x for x in timing_rows if x["variant"] == name]
        stage_costs[name] = {stage+"_median_ms":median([x["stage_ms"][stage] for x in entries])
                             for stage in ("full_checks", "refinements", "selection", "final_guard", "retrieval_and_other")}
        if name == "B1":
            stage_costs[name]["retrieval_median_ms"] = median([x["screening"]["retrieval_ms"] for x in entries])
            stage_costs[name]["screening_and_ranking_median_ms"] = median(
                [x["screening"]["screening_and_ranking_ms"] for x in entries])
    write(OUT / "DECISION.json", dict(
          diagnostic_frames=16, category_counts=dict(Counter(x["category"] for x in categories)),
          top32_recoverable=read(OUT / "offline32_summary.json")["top32_recoverable"],
          top4_recoverable=read(OUT / "offline32_summary.json")["top4_recoverable"],
          B1_selected_recoverable_frames=sum(bool(x["B1_selected_recovered_source_keys"]) for x in categories),
          paired_quality=quality,
          stage_costs=stage_costs,
          timed_output_non_timing_fields_match=sum(timing_matches),
          timed_output_calls=len(timing_matches),
          keep_B1_as_parent=False,
          reason="No net dev64 quality improvement; B1 median latency higher. Paired 12-frame p95 varies between runs and cannot establish an improvement. Keep as negative result and test coverage/representation separately."))


if __name__ == "__main__": main()
