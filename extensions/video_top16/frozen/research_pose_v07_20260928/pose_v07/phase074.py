"""Evidence-first entry for optional v0.7.4 training.

The phase is intentionally idle until both upstream decisions are complete.
No training or quality scoring is performed merely to decide whether training
is warranted.
"""
from __future__ import annotations

import json
from pathlib import Path

from pose_v07.common import WORK, val200_indices


ART = WORK / "artifacts/074"
EVIDENCE = WORK / "artifacts/072/decision_073_074.json"
BUDGET = WORK / "artifacts/073/decision_074.json"
CANDIDATES = WORK / "artifacts/073/validation_candidates.json"


def _read(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required prior-stage decision is missing: {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Decision must be an object: {path}")
    return result


def _save(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def training_decision() -> dict:
    """Use only the frozen VAL200 and machine-readable 072/073 conclusions."""
    ids = val200_indices()
    if len(ids) != 200:
        raise RuntimeError("The VAL200 manifest is incomplete")
    evidence = _read(EVIDENCE)
    budget = _read(BUDGET)
    manifest = _read(CANDIDATES)
    if type(evidence.get("train074_evidence_at_least_five")) is not bool:
        raise ValueError("072 must state train074_evidence_at_least_five")
    if budget.get("dataset") != "val200" or budget.get("frames") != 200:
        raise ValueError("073 decision must refer to the fixed VAL200")
    if manifest.get("dataset") != "val200" or manifest.get("frames") != 200:
        raise ValueError("073 candidate manifest must refer to the fixed VAL200")
    if type(budget.get("train_074")) is not bool:
        raise ValueError("073 must explicitly decide whether training is needed")
    passing = [row for row in manifest.get("candidates", [])
               if row.get("dataset") == "val200" and row.get("frames") == 200
               and int(row.get("top16", 0)) >= 151 and float(row.get("p95_ms", float("inf"))) <= 180.]
    declared = set(budget.get("passing_variants", []))
    if declared != {row["name"] for row in passing}:
        raise ValueError("073 decision and candidate manifest disagree")
    if budget["train_074"] == bool(passing):
        raise ValueError("073 training decision conflicts with qualifying candidates")
    named = evidence.get("model_direction_or_acceptance_frames", [])
    if not isinstance(named, list):
        raise ValueError("072 evidence frames must be a list")
    if evidence["train074_evidence_at_least_five"] and len(set(named)) < 5:
        raise ValueError("072 claims five model-problem frames without five identities")
    if passing:
        status, reason = "skipped", "073已有达到151/200且p95不超过180毫秒的方案"
    elif not evidence["train074_evidence_at_least_five"]:
        status, reason = "skipped", "072未发现至少5个明确与模型有关的VAL200问题帧"
    else:
        selected = budget.get("fixed_m_budget")
        if not isinstance(selected, str) or not selected.startswith("M"):
            raise ValueError("073 must freeze a model-route M budget before training")
        status, reason = "training_required", "073未达质量与速度要求，072已有模型问题证据"
    return dict(status=status, reason=reason, validation_set="VAL200",
                validation_count=200, validation_indices_path=str(
                    WORK / "artifacts/071/val200_indices.json"),
                evidence_path=str(EVIDENCE), budget_path=str(BUDGET),
                candidate_manifest_path=str(CANDIDATES),
                qualifying_candidates=[dict(name=row["name"], top16=int(row["top16"]),
                                            p95_ms=float(row["p95_ms"])) for row in passing],
                evidence_frames=named,
                fixed_m_budget=budget.get("fixed_m_budget") if status == "training_required" else None)


def main(argv: list[str] | None = None) -> None:
    if argv:
        raise ValueError("Phase 074 has no command-line options")
    decision = training_decision()
    _save(ART / "training_decision.json", decision)
    _save(ART / "config.json", dict(phase="v0.7.4", validation_set="VAL200",
                                    quality_minimum_successes=151,
                                    maximum_qualifying_p95_ms=180,
                                    evidence_minimum_frames=5,
                                    variants_allowed=["I", "P"], maximum_new_variants=2,
                                    teacher_training_frames=10_000,
                                    validation_frames=200))
    if decision["status"] == "skipped":
        _save(ART / "STATUS.json", dict(status="skipped", reason=decision["reason"],
                                        validation_count=200,
                                        qualifying_candidates=decision["qualifying_candidates"]))
        (ART / "REPORT.md").write_text(
            "# v0.7.4\n\n" + decision["reason"] + "。\n\n"
            + "已有合格方案：" + "、".join(
                f"{item['name']}（{item['top16']}/200，p95 {item['p95_ms']:.2f}毫秒）"
                for item in decision["qualifying_candidates"]) + "。\n\n"
            + f"072确认的模型相关问题帧为{len(decision['evidence_frames'])}帧，未达到训练条件要求的5帧。"
              "本阶段无训练、无新增质量评分。\n", encoding="utf-8")
        return
    _save(ART / "STATUS.json", dict(status="waiting_for_training",
                                    reason=decision["reason"], validation_count=200))
    raise RuntimeError("v0.7.4 training is required; execute the pre-registered I/P variants after CPU coordination")


if __name__ == "__main__":
    main()
