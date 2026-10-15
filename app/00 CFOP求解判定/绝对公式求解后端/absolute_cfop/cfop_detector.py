from __future__ import annotations

from dataclasses import dataclass

from .constants import CROSS_SLOTS, F2L_SLOTS
from .cube_state import CubeState
from .frame import AnalysisFrame
from .labels import f2l_label, piece_label
from .notation import CompiledEvent
from .vectors import dot

STAGES = ("C", "F", "O", "P")


@dataclass(frozen=True)
class ProgressPoint:
    token_index: int
    turn_index: int
    token: str

    def as_dict(self) -> dict[str, int | str]:
        return {
            "token_index": self.token_index,
            "turn_index": self.turn_index,
            "token": self.token,
        }


def _cross_edge_done(state: CubeState, frame: AnalysisFrame, local_slot: str) -> bool:
    return state.slot_is_solved(frame.fixed_faces(local_slot))


def _cross_done(state: CubeState, frame: AnalysisFrame) -> bool:
    return all(_cross_edge_done(state, frame, slot) for slot in CROSS_SLOTS)


def _f2l_slot_done(state: CubeState, frame: AnalysisFrame, corner: str, edge: str) -> bool:
    return state.slot_is_solved(frame.fixed_faces(corner)) and state.slot_is_solved(
        frame.fixed_faces(edge)
    )


def _f2l_done(state: CubeState, frame: AnalysisFrame) -> bool:
    return _cross_done(state, frame) and all(
        _f2l_slot_done(state, frame, corner, edge) for corner, edge in F2L_SLOTS.items()
    )


def _oll_done(state: CubeState, frame: AnalysisFrame) -> bool:
    return _f2l_done(state, frame) and state.layer_is_oriented(frame.local_to_fixed["U"])


def _pll_done(state: CubeState, frame: AnalysisFrame) -> bool:
    return _oll_done(state, frame) and state.is_fully_solved()


def _conditions(state: CubeState, frame: AnalysisFrame) -> dict[str, bool]:
    return {
        "C": _cross_done(state, frame),
        "F": _f2l_done(state, frame),
        "O": _oll_done(state, frame),
        "P": _pll_done(state, frame),
    }


def _empty_goal_map(frame: AnalysisFrame) -> tuple[dict, dict]:
    cross_goals = {
        slot: {
            "slot": slot,
            "label": piece_label(frame, slot),
            "completed_at": None,
        }
        for slot in CROSS_SLOTS
    }
    f2l_goals = {
        corner: {
            "slot": corner,
            "edge_slot": edge,
            "label": f2l_label(frame, corner, edge),
            "completed_at": None,
        }
        for corner, edge in F2L_SLOTS.items()
    }
    return cross_goals, f2l_goals


def _current_stage_name(milestones: dict[str, dict | None]) -> str:
    if milestones["F"] is not None:
        if milestones["O"] is None:
            return "O"
        if milestones["P"] is None:
            return "P"
        return "Solved"
    if milestones["C"] is not None:
        return "F"
    return "C"


def analyze_cfop(initial_state: CubeState, events: list[CompiledEvent], frame: AnalysisFrame) -> dict:
    state = initial_state.clone()
    milestones: dict[str, dict | None] = {stage: None for stage in STAGES}
    cross_goals, f2l_goals = _empty_goal_map(frame)
    timeline: list[dict] = []
    stage_events: list[dict] = []

    def capture(token_index: int, token: str) -> None:
        point = ProgressPoint(token_index=token_index, turn_index=token_index, token=token)

        for slot, goal in cross_goals.items():
            if goal["completed_at"] is None and _cross_edge_done(state, frame, slot):
                goal["completed_at"] = point.as_dict()
                stage_events.append(
                    {
                        "event": "cross_edge_completed",
                        "slot": slot,
                        "label": goal["label"],
                        "at": point.as_dict(),
                    }
                )

        for corner, edge in F2L_SLOTS.items():
            goal = f2l_goals[corner]
            if goal["completed_at"] is None and _f2l_slot_done(state, frame, corner, edge):
                goal["completed_at"] = point.as_dict()
                stage_events.append(
                    {
                        "event": "f2l_slot_completed",
                        "slot": corner,
                        "edge_slot": edge,
                        "label": goal["label"],
                        "at": point.as_dict(),
                    }
                )

        conditions = _conditions(state, frame)
        for stage in STAGES:
            if milestones[stage] is None and conditions[stage]:
                milestones[stage] = point.as_dict()
                stage_events.append(
                    {
                        "event": "stage_completed",
                        "stage": stage,
                        "at": point.as_dict(),
                    }
                )

        timeline.append(
            {
                "token_index": token_index,
                "token": token,
                "stage": _current_stage_name(milestones),
                "conditions": conditions,
                "cross_done_slots": [
                    slot for slot in CROSS_SLOTS if _cross_edge_done(state, frame, slot)
                ],
                "f2l_done_slots": [
                    corner
                    for corner, edge in F2L_SLOTS.items()
                    if _f2l_slot_done(state, frame, corner, edge)
                ],
            }
        )

    capture(0, "Start")
    for token_index, event in enumerate(events, start=1):
        state.apply_turn(event.physical_turn)
        capture(token_index, event.token.normalized)

    return {
        "base_color": frame.base_color,
        "base_color_zh": frame.base_color_zh,
        "basis": frame.basis_summary(),
        "basis_faces": frame.local_to_fixed,
        "milestones": milestones,
        "cross_goals": cross_goals,
        "f2l_goals": f2l_goals,
        "events": stage_events,
        "timeline": timeline,
        "score": _score_milestones(milestones),
    }


def _score_milestones(milestones: dict[str, dict | None]) -> int:
    score = 0
    for weight, stage in zip((1000, 800, 500, 300), STAGES):
        point = milestones[stage]
        if point is not None:
            score += weight - int(point["token_index"])
    return score


def compute_piece_levels(state: CubeState, frame: AnalysisFrame) -> dict[int, int]:
    levels: dict[int, int] = {}
    cross_done = _cross_done(state, frame)
    f2l_done = _f2l_done(state, frame)
    cross_piece_sets = {frozenset(frame.fixed_faces(slot)) for slot in CROSS_SLOTS}
    f2l_piece_sets_by_slot = {
        corner: (
            frozenset(frame.fixed_faces(corner)),
            frozenset(frame.fixed_faces(edge)),
        )
        for corner, edge in F2L_SLOTS.items()
    }

    if not cross_done:
        for cubie in state.cubies:
            if cubie.kind == "center":
                levels[cubie.id] = 2
            elif cubie.home_faces in cross_piece_sets:
                local_slot = next(
                    slot for slot in CROSS_SLOTS if frozenset(frame.fixed_faces(slot)) == cubie.home_faces
                )
                levels[cubie.id] = 2 if _cross_edge_done(state, frame, local_slot) else 1
            else:
                levels[cubie.id] = 3
        return levels

    if not f2l_done:
        active_sets: set[frozenset[str]] = set()
        for corner, edge in F2L_SLOTS.items():
            if not _f2l_slot_done(state, frame, corner, edge):
                active_sets = set(f2l_piece_sets_by_slot[corner])
                break
        solved_sets = set(cross_piece_sets)
        for corner, edge in F2L_SLOTS.items():
            if _f2l_slot_done(state, frame, corner, edge):
                solved_sets.update(f2l_piece_sets_by_slot[corner])
        for cubie in state.cubies:
            if cubie.kind == "center" or cubie.home_faces in solved_sets:
                levels[cubie.id] = 2
            elif cubie.home_faces in active_sets:
                levels[cubie.id] = 1
            else:
                levels[cubie.id] = 3
        return levels

    top_axis = state.center_position(frame.local_to_fixed["U"])
    for cubie in state.cubies:
        if cubie.kind == "core":
            levels[cubie.id] = 2
        elif dot(cubie.position, top_axis) == 1:
            levels[cubie.id] = 1
        else:
            levels[cubie.id] = 2
    return levels
