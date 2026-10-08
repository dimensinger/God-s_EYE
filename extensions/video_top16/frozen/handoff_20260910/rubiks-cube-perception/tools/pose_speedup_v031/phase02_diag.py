"""Fixed 16-frame, 32-template offline recovery diagnosis."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.phase00 import lines
from tools.pose_mixed_joint.judge_cache import MemoJudge
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from .phase00 import VALID, RUN
from .phase01 import OUT as A0, common_axis_state, write
from .phase01_eval import predict_traced

OUT = RUN / "phase02"
INDEX = None


def init():
    global INDEX
    INDEX = Index(A0 / "index.npz")
    INDEX.row_for_key = {str(key):i for i,key in enumerate(INDEX.keys)}


class FixedOne:
    def __init__(self, proposal):
        self.proposal = proposal

    def propose(self, record, top=4):
        return [self.proposal]


def candidate(proposal):
    return dict(candidate_id=proposal["candidate_id"], rank=1,
                rvec=proposal["rvec"], tvec=proposal["tvec"], axis="z",
                theta1_deg=proposal["theta1_deg"], theta2_deg=proposal["theta2_deg"])


def q_candidate(q):
    q = np.asarray(q,float)
    return dict(candidate_id="offline_state", rank=1, rvec=q[:3].tolist(),
                tvec=q[3:6].tolist(), axis="z",
                theta1_deg=float(np.degrees(q[6])), theta2_deg=float(np.degrees(q[7])))


def proxy_error(proposal, truth):
    scene = truth["scene"]
    gtq, _ = common_axis_state(scene)
    from tools.pose_mixed_joint.candidate_helpers import state
    a = project_state(state(proposal), np.asarray(scene["K"],float), geometry())
    b = project_state(gtq, np.asarray(scene["K"],float), geometry())
    errors = []
    for x,y in zip(a,b):
        d = np.linalg.norm(x[:, None]-y[None, :], axis=2)
        rr, cc = linear_sum_assignment(d)
        errors.extend(d[rr, cc].tolist())
    return float(np.percentile(errors, 90))


def diagnose(task):
    number, record, truth = task
    proposals = INDEX.propose(record, top=32)
    oracle = MemoJudge(truth)
    results = []
    for proposal in proposals:
        first = oracle(dict(candidates=[candidate(proposal)]))["candidates"][0]
        source_q = INDEX.states[INDEX.row_for_key[proposal["source_key"]]]
        source_first = oracle(dict(candidates=[q_candidate(source_q)]))["candidates"][0]
        try:
            refined, events, stage_ms = predict_traced(record, FixedOne(proposal))
            checked = [oracle(dict(candidates=[c]))["candidates"][0]
                       for c in refined["candidates"]]
            refined_checks = [oracle(dict(candidates=[q_candidate(e["q"])]))["candidates"][0]
                              for e in events if e["stage"] == "refinement" and e.get("legal") and e.get("changed")]
            error = None
        except Exception as exc:
            refined = None
            checked = []
            refined_checks = []
            events = []
            stage_ms = {}
            error = dict(type=type(exc).__name__, message=str(exc))
        try:
            near_error = proxy_error(proposal, truth)
        except Exception:
            near_error = None
        results.append(dict(rank=proposal["rank"], source_key=proposal["source_key"],
                            retrieval_distance=proposal["retrieval_distance"],
                            source_template_initial_strict=source_first["pass_all"],
                            initial_strict=first["pass_all"],
                            refined_state_strict=any(x["pass_all"] for x in refined_checks),
                            after_refinement_strict=any(x["pass_all"] for x in checked),
                            isolated_final_strict=any(x["pass_all"] for x in checked),
                            geometry_proxy_p90_px=near_error,
                            geometry_proxy_near=near_error is not None and near_error <= 10.,
                            checked_candidates=len(checked), final_candidates=[] if refined is None else refined["candidates"],
                            candidate_judgments=checked, refined_judgments=refined_checks,
                            candidate_trace=events, stage_ms=stage_ms,
                            work_counts=None if refined is None else refined.get("work_counts"),
                            error=error))
    return dict(frame_index=number, frame_key=record["frame_key"],
                offline_diagnostic_only=True, inspected=len(results),
                top32_recoverable=any(x["after_refinement_strict"] for x in results),
                top4_recoverable=any(x["after_refinement_strict"] for x in results[:4]),
                top32_initial_strict=any(x["initial_strict"] for x in results),
                top32_refined_state_strict=any(x["refined_state_strict"] for x in results),
                migration_strict_loss=any(x["source_template_initial_strict"] and not x["initial_strict"] for x in results),
                top32_proxy_near=any(x["geometry_proxy_near"] for x in results),
                proposals=results)


def main():
    observations = list(lines(VALID / "observations.jsonl"))[:64]
    truths = {x["frame_key"]:x for x in lines(VALID / "hidden_gt.jsonl")}
    groups = {"centers_2plus":[], "center_1":[], "vertex_only_4plus":[], "low_information":[]}
    for i, record in enumerate(observations):
        centers = sum(len(b["points"].get("center", [])) for b in record.get("observed_rois", []))
        vertices = sum(len(b["points"].get("vertex", [])) for b in record.get("observed_rois", []))
        key = "centers_2plus" if centers >= 2 else "center_1" if centers == 1 else "vertex_only_4plus" if vertices >= 4 else "low_information"
        groups[key].append(i)
    chosen = []
    positions = {}
    for group in groups:
        chosen.extend(groups[group][:4])
        positions[group] = min(4, len(groups[group]))
    while len(chosen) < 16:
        progressed = False
        for group in groups:
            if positions[group] < len(groups[group]):
                chosen.append(groups[group][positions[group]])
                positions[group] += 1
                progressed = True
                if len(chosen) == 16:
                    break
        if not progressed:
            raise RuntimeError("Not enough development frames")
    chosen = sorted(chosen[:16])
    write(OUT / "diagnostic_selection.json", dict(indices=chosen,
          selection="First four by stable input order in each of four point-count groups; absent groups filled round-robin in remaining group order",
          group_counts={name:len(items) for name,items in groups.items()},
          maximum_templates_per_frame=32, offline_diagnostic_only=True,
          geometry_proxy="90th percentile of 14 anonymous projected model-point assignment errors <=10 original-image pixels"))
    tasks = [(i,observations[i],truths[observations[i]["frame_key"]]) for i in chosen]
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        futures = {pool.submit(diagnose, task): task[0] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            write(OUT / "offline32" / f"{result['frame_index']:04d}.json", result)
    results = [json.loads((OUT / "offline32" / f"{i:04d}.json").read_text()) for i in chosen]
    write(OUT / "offline32_summary.json", dict(frames=len(results),
          top32_recoverable=sum(x["top32_recoverable"] for x in results),
          top4_recoverable=sum(x["top4_recoverable"] for x in results),
          top32_initial_strict=sum(x["top32_initial_strict"] for x in results),
          top32_refined_state_strict=sum(x["top32_refined_state_strict"] for x in results),
          migration_strict_loss_frames=sum(x["migration_strict_loss"] for x in results),
          top32_proxy_near=sum(x["top32_proxy_near"] for x in results),
          total_inspected=sum(x["inspected"] for x in results),
          total_errors=sum(x["error"] is not None for r in results for x in r["proposals"])))


if __name__ == "__main__":
    main()
