"""位姿观测关联的可审计诊断。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .association import AssociationResult


@dataclass(frozen=True)
class AssociationDiagnostics:
    true_positive: int
    false_positive: int
    false_negative: int
    wrong_identity: int
    precision: float
    recall: float


def evaluate_association(result: AssociationResult,
                         truth_by_candidate_id: Mapping[int, int | None]) -> AssociationDiagnostics:
    """按候选身份评估关联；``None`` 表示已知外点。"""
    predicted = result.candidate_to_model
    true_positive = 0
    false_positive = 0
    false_negative = 0
    wrong_identity = 0
    for candidate_id, truth_model in truth_by_candidate_id.items():
        predicted_model = predicted.get(candidate_id)
        if truth_model is None:
            false_positive += int(predicted_model is not None)
        elif predicted_model == truth_model:
            true_positive += 1
        elif predicted_model is None:
            false_negative += 1
        else:
            false_positive += 1
            false_negative += 1
            wrong_identity += 1
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    return AssociationDiagnostics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        wrong_identity=wrong_identity,
        precision=(true_positive / precision_denominator
                   if precision_denominator else 1.0),
        recall=true_positive / recall_denominator if recall_denominator else 1.0,
    )
