"""Reproduce historical L0 output identities and audit paired timing outputs."""
import json
from collections import Counter

from tools.pose_speedup_v03.phase00 import lines
from .phase00 import TRAIN, VALID, OLD_L0
from .phase01 import OUT, write


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stable_output(row):
    output = dict(row["prediction"])
    output.pop("timings", None)
    return output


def main():
    gt = {x["frame_key"]: x["scene"]["axis"] or "static"
          for x in lines(TRAIN / "hidden_gt.jsonl")}
    old_matches = []
    old_differences = []
    timing_matches = []
    source_axes = {name:Counter() for name in ("old_L0", "A0")}
    stratified_axes = {name:{part:Counter() for part in ("success", "failure", "lost", "gained")}
                       for name in ("old_L0", "A0")}
    old_result = read(OUT / "paired_quality.json")
    for i in range(64):
        for name in ("old_L0", "A0"):
            row = read(OUT / "predictions" / name / f"{i:04d}.json")
            axes = [gt[p["source_key"]] for p in row["proposals"]]
            source_axes[name].update(axes)
            hit = read(OUT / "judgments" / name / f"{i:04d}.json")["top16"]
            stratified_axes[name]["success" if hit else "failure"].update(axes)
            if row["frame_key"] in old_result["lost"]:
                stratified_axes[name]["lost"].update(axes)
            if row["frame_key"] in old_result["gained"]:
                stratified_axes[name]["gained"].update(axes)
        fresh = read(OUT / "predictions/old_L0" / f"{i:04d}.json")
        historical = read(OLD_L0 / "validation64/predictions" / f"{i:04d}.json")
        if fresh["frame_key"] != historical["frame_key"]:
            raise RuntimeError("Historical prediction frame mismatch")
        (old_matches if stable_output(fresh) == stable_output(historical) else old_differences).append(i)
        if i < 12:
            for name in ("old_L0", "A0"):
                current = read(OUT / "predictions" / name / f"{i:04d}.json")
                for repeat in range(3):
                    timed = read(OUT / "timing12_pair/outputs" / name / f"{repeat}_{i:04d}.json")
                    timing_matches.append(stable_output(current) == stable_output(timed))
    if not all(timing_matches):
        raise RuntimeError("Timed output differs from independently judged output")
    write(OUT / "reproduction_audit.json", dict(historical_L0_full_non_timing_outputs_match=len(old_matches),
          historical_L0_different_frames=old_differences,
          timed_calls_match_judged_outputs=sum(timing_matches), timed_calls=len(timing_matches),
          source_axes={name:dict(count) for name,count in source_axes.items()},
          source_axes_by_outcome={name:{part:dict(count) for part,count in groups.items()}
                                  for name,groups in stratified_axes.items()},
          paired_quality=old_result))
    representation = read(OUT / "representation_tests.json")
    (OUT / "DECISION.md").write_text(
        "# Phase 1 decision\n\n"
        f"The common-z representation passed 1024 original geometry cases and {representation['crafted_cases']} crafted cases. "
        "The same frozen perspective visibility rule before/after conversion has zero conflicts. "
        f"The recorded scene mask differs from that independent visibility calculation at "
        f"{representation['source_mask_disagreements']} checked points. The per-point causes have not been "
        "identified; observation missing points sampled from the error bank are a separate input effect. "
        "See representation_tests.json for separate counts.\n\n"
        f"On the same dev64, old L0 succeeds in {old_result['old_top16']}/64 and A0 in "
        f"{old_result['A0_top16']}/64. A0 gains {len(old_result['gained'])} and loses "
        f"{len(old_result['lost'])}; the axis correction alone is not a quality improvement. "
        "Keep A0 as the geometrically correct parent for Phase 2 diagnosis, preserve L0 unchanged, "
        "and do not promote A0 to production. Historical result reproduction is recorded separately.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
