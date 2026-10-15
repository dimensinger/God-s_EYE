from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .color_scheme import AnalysisFrame, all_standard_frames, build_frame
from .color_scheme import COLOR_BY_FACE
from .cube_state import CubeState
from .vectors import FACE_NORMALS, dot
from .labels import CROSS_SLOTS, F2L_SLOTS, f2l_label, piece_label
from .notation import (
    CompiledEvent,
    PhysicalTurn,
    compile_formula,
    inverse_scramble_text,
    invert_turns,
    parse_formula,
    physical_turn_to_notation,
    state_turns,
    turns_to_suffix,
    ViewOrientation,
    invert_tokens,
)

STAGES = ("C", "F", "O", "P")
FACE_ORDER = ("U", "D", "F", "B", "R", "L")
TURN_LOOKAHEAD_WINDOW = 5
LOCAL_SEARCH_MOVES = tuple(
    f"{face}{suffix}"
    for face in "URFDLB"
    for suffix in ("", "'", "2")
)
LOCAL_SEARCH_MAX_DEPTH = 6
LOCAL_SEARCH_BEAM_WIDTH = 260
LOCAL_SEARCH_NODE_LIMIT = 12_000
REPAIR_SEARCH_MAX_DEPTH = 6
REPAIR_SEARCH_BEAM_WIDTH = 260
REPAIR_SEARCH_NODE_LIMIT = 6_000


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
        _f2l_slot_done(state, frame, corner, edge)
        for corner, edge in F2L_SLOTS.items()
    )


def _oll_done(state: CubeState, frame: AnalysisFrame) -> bool:
    return _f2l_done(state, frame) and state.layer_is_oriented(
        frame.local_to_fixed["U"], frame.local_normals["U"]
    )


def _pll_done(state: CubeState, frame: AnalysisFrame) -> bool:
    return _oll_done(state, frame) and state.is_fully_solved()


def _stage_conditions() -> dict[str, Callable[[CubeState, AnalysisFrame], bool]]:
    return {
        "C": _cross_done,
        "F": _f2l_done,
        "O": _oll_done,
        "P": _pll_done,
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


def _point_key(point: dict | None) -> int | None:
    return None if point is None else int(point["token_index"])


def _manhattan(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])


def _cubie_by_home(state: CubeState, fixed_faces: tuple[str, ...]):
    target = frozenset(fixed_faces)
    for cubie in state.cubies:
        if cubie.home_faces == target:
            return cubie
    raise ValueError(f"missing cubie for {fixed_faces}")


def _top_oriented_count(state: CubeState, frame: AnalysisFrame) -> int:
    top_face = frame.local_to_fixed["U"]
    center_cubie = next(c for c in state.cubies if c.home_position == FACE_NORMALS[top_face])
    current_top_normal = center_cubie.position
    return sum(
        1
        for cubie in state.cubies
        if dot(cubie.position, current_top_normal) == 1
        and top_face in cubie.stickers
        and cubie.stickers[top_face] == current_top_normal
    )


def _f2l_pair_status(state: CubeState, frame: AnalysisFrame, corner: str, edge: str) -> dict:
    corner_cubie = _cubie_by_home(state, frame.fixed_faces(corner))
    edge_cubie = _cubie_by_home(state, frame.fixed_faces(edge))
    top_face = frame.local_to_fixed["U"]
    center_cubie = next(c for c in state.cubies if c.home_position == FACE_NORMALS[top_face])
    current_top_normal = center_cubie.position
    corner_top = dot(corner_cubie.position, current_top_normal) == 1
    edge_top = dot(edge_cubie.position, current_top_normal) == 1
    paired = _manhattan(corner_cubie.position, edge_cubie.position) == 1
    solved = _f2l_slot_done(state, frame, corner, edge)
    return {
        "slot": corner,
        "edge_slot": edge,
        "label": f2l_label(frame, corner, edge),
        "solved": solved,
        "visible": corner_top or edge_top,
        "paired": paired and not solved,
        "corner_position": list(corner_cubie.position),
        "edge_position": list(edge_cubie.position),
    }


def _progress_metrics(
    state: CubeState,
    frame: AnalysisFrame,
    token_index: int,
    turn_index: int,
    token: str,
) -> dict:
    cross_done = [
        slot for slot in CROSS_SLOTS if _cross_edge_done(state, frame, slot)
    ]
    f2l_statuses = [
        _f2l_pair_status(state, frame, corner, edge)
        for corner, edge in F2L_SLOTS.items()
    ]
    solved_f2l = [item for item in f2l_statuses if item["solved"]]
    remaining = [item for item in f2l_statuses if not item["solved"]]
    visible = [item for item in remaining if item["visible"]]
    paired = [item for item in remaining if item["paired"]]
    return {
        "token_index": token_index,
        "turn_index": turn_index,
        "token": token,
        "cross_solved_count": len(cross_done),
        "cross_solved_slots": cross_done,
        "f2l_solved_count": len(solved_f2l),
        "f2l_solved_slots": [item["slot"] for item in solved_f2l],
        "f2l_remaining_slots": [item["slot"] for item in remaining],
        "f2l_visible_count": len(visible),
        "f2l_visible_slots": [item["slot"] for item in visible],
        "f2l_paired_count": len(paired),
        "f2l_paired_slots": [item["slot"] for item in paired],
        "top_oriented_count": _top_oriented_count(state, frame),
    }


def _goal_completed_entries(goal_map: dict) -> list[dict]:
    return [
        goal
        for goal in goal_map.values()
        if goal.get("completed_at") is not None
    ]


def _add_tag(tags: dict[int, list[dict]], token_index: int, label: str, kind: str) -> None:
    tags.setdefault(token_index, [])
    if not any(tag["label"] == label for tag in tags[token_index]):
        tags[token_index].append({"label": label, "kind": kind})


def _rating(score: int, high: int, medium: int) -> str:
    if score >= high:
        return "high"
    if score >= medium:
        return "medium"
    return "low"


def _rating_zh(rating: str) -> str:
    return {
        "high": "较高",
        "medium": "一般",
        "low": "偏低",
    }[rating]


def _state_signature(state: CubeState) -> tuple:
    return tuple(
        sorted(
            (
                tuple(sorted(cubie.home_faces)),
                cubie.position,
                tuple(sorted(cubie.stickers.items())),
            )
            for cubie in state.movable_cubies()
        )
    )


def _search_score(metric: dict, historical_slots: set[str]) -> int:
    regressed = max(0, len(historical_slots) - len(historical_slots & set(metric["f2l_solved_slots"])))
    return (
        metric["cross_solved_count"] * 50
        + metric["f2l_solved_count"] * 42
        + metric["f2l_paired_count"] * 7
        + metric["f2l_visible_count"] * 5
        + metric["top_oriented_count"]
        - regressed * 34
    )


def _metric_delta(candidate: dict, actual: dict, historical_slots: set[str]) -> list[str]:
    deltas: list[str] = []
    pairs = (
        ("Cross", "cross_solved_count"),
        ("稳住 F2L", "f2l_solved_count"),
        ("可见 pair", "f2l_visible_count"),
        ("邻接 pair", "f2l_paired_count"),
        ("顶面朝向", "top_oriented_count"),
    )
    for label, key in pairs:
        diff = candidate[key] - actual[key]
        if diff:
            sign = "+" if diff > 0 else ""
            deltas.append(f"{label} {sign}{diff}")
    actual_regressed = max(0, len(historical_slots) - len(historical_slots & set(actual["f2l_solved_slots"])))
    candidate_regressed = max(0, len(historical_slots) - len(historical_slots & set(candidate["f2l_solved_slots"])))
    regressed_diff = candidate_regressed - actual_regressed
    if regressed_diff:
        sign = "+" if regressed_diff > 0 else ""
        deltas.append(f"回退成本 {sign}{regressed_diff}")
    return deltas or ["关键指标持平"]


def get_state_candidate_turns(state: CubeState) -> dict[str, PhysicalTurn]:
    turns = {}
    LOGICAL_CENTER_MAP = {
        'R': (1, 0, 0), 'L': (-1, 0, 0), 'U': (0, 1, 0), 'D': (0, -1, 0), 'F': (0, 0, 1), 'B': (0, 0, -1),
    }
    for move in LOCAL_SEARCH_MOVES:
        token = parse_formula(move)[0]
        target_init_pos = LOGICAL_CENTER_MAP[token.base]
        center_cubie = next(c for c in state.cubies if c.home_position == target_init_pos)
        axis = center_cubie.position
        layers = (1, 0) if token.wide else (1,)
        turns[move] = PhysicalTurn(axis, layers, token.turns, token.normalized)
    return turns


def _normalized_turn_amount(turns: int) -> int | None:
    normalized = turns % 4
    if normalized == 0:
        return None
    if normalized == 3:
        return -1
    return normalized


def _combine_physical_turns(turns: list[PhysicalTurn]) -> PhysicalTurn | None:
    if not turns:
        return None
    axis = turns[0].axis
    layers = turns[0].layers
    if any(turn.axis != axis or turn.layers != layers for turn in turns):
        return None
    amount = _normalized_turn_amount(sum(turn.turns for turn in turns))
    if amount is None:
        return None
    return PhysicalTurn(axis, layers, amount)


def physical_turn_to_notation_dynamic(turn: PhysicalTurn, state: CubeState) -> str:
    suffix = turns_to_suffix(turn.turns)
    layers = tuple(sorted(turn.layers))
    
    POSITION_TO_FACE = {
        (1, 0, 0): 'R', (-1, 0, 0): 'L', (0, 1, 0): 'U', (0, -1, 0): 'D', (0, 0, 1): 'F', (0, 0, -1): 'B'
    }
    
    try:
        center_cubie = next(c for c in state.cubies if c.position == turn.axis)
        face_letter = POSITION_TO_FACE[center_cubie.home_position]
    except StopIteration:
        return physical_turn_to_notation(turn)
        
    if layers == (1,):
        return f"{face_letter}{suffix}"
    if layers == (0, 1):
        return f"{face_letter}w{suffix}"
    if layers == (0,):
        slice_map = {
            'L': 'M', 'R': 'M',
            'D': 'E', 'U': 'E',
            'F': 'S', 'B': 'S'
        }
        slice_letter = slice_map.get(face_letter, 'M')
        invert = face_letter in ('R', 'U', 'B')
        turns_val = -turn.turns if invert else turn.turns
        return f"{slice_letter}{turns_to_suffix(turns_val)}"
        
    if layers == (-1, 0, 1):
        rot_map = {
            'R': 'x', 'L': 'x',
            'U': 'y', 'D': 'y',
            'F': 'z', 'B': 'z'
        }
        rot_letter = rot_map.get(face_letter, 'x')
        invert = face_letter in ('L', 'D', 'B')
        turns_val = -turn.turns if invert else turn.turns
        return f"{rot_letter}{turns_to_suffix(turns_val)}"
        
    return physical_turn_to_notation(turn)


def _solvedness_score(state: CubeState) -> int:
    score = 0
    for cubie in state.movable_cubies():
        if cubie.position == cubie.home_position:
            score += 6
        for face in cubie.home_faces:
            if cubie.stickers.get(face) is not None:
                if cubie.stickers[face] == FACE_NORMALS[face]:
                    score += 2
    return score


def _repair_to_solved(state: CubeState) -> dict:
    if state.is_fully_solved():
        return {
            "found": True,
            "formula": "",
            "searched_depth": 0,
            "explored_nodes": 0,
            "message": "分支已经复原。",
        }

    move_turns = get_state_candidate_turns(state)
    beam: list[tuple[int, str, CubeState, str | None]] = [
        (_solvedness_score(state), "", state.clone(), None)
    ]
    seen = {_state_signature(state)}
    explored = 0

    for depth in range(1, REPAIR_SEARCH_MAX_DEPTH + 1):
        next_beam = []
        for _, sequence, current, last_face in beam:
            for move in LOCAL_SEARCH_MOVES:
                if explored >= REPAIR_SEARCH_NODE_LIMIT:
                    break
                if last_face == move[0]:
                    continue
                candidate = current.clone()
                candidate.apply_turn(move_turns[move])
                explored += 1
                signature = _state_signature(candidate)
                if signature in seen:
                    continue
                seen.add(signature)
                candidate_sequence = f"{sequence} {move}".strip()
                if candidate.is_fully_solved():
                    return {
                        "found": True,
                        "formula": candidate_sequence,
                        "searched_depth": depth,
                        "explored_nodes": explored,
                        "message": "已找到有限深度自动修正段。",
                    }
                next_beam.append(
                    (
                        _solvedness_score(candidate),
                        candidate_sequence,
                        candidate,
                        move[0],
                    )
                )
            if explored >= REPAIR_SEARCH_NODE_LIMIT:
                break
        if not next_beam or explored >= REPAIR_SEARCH_NODE_LIMIT:
            break
        next_beam.sort(key=lambda item: item[0], reverse=True)
        beam = next_beam[:REPAIR_SEARCH_BEAM_WIDTH]

    return {
        "found": False,
        "formula": "",
        "searched_depth": REPAIR_SEARCH_MAX_DEPTH,
        "explored_nodes": explored,
        "message": "当前有限深度内没有找到可复原修正段。",
    }


def _local_candidate_search(
    states: list[CubeState],
    events: list[CompiledEvent],
    frame: AnalysisFrame,
    metrics: list[dict],
    f2l_goals: dict,
    start_index: int,
    end_index: int,
    group: str,
) -> dict:
    by_token = {metric["token_index"]: metric for metric in metrics}
    start_metric = by_token[start_index]
    actual_metric = by_token[end_index]
    historical_slots = {
        goal["slot"]
        for goal in _goal_completed_entries(f2l_goals)
        if goal["completed_at"]["token_index"] <= end_index
    }
    target_slots = set(actual_metric["f2l_solved_slots"]) - set(start_metric["f2l_solved_slots"])
    original_tokens = [
        event.token.normalized for event in events[start_index:end_index]
    ]
    original_formula = " ".join(original_tokens)
    max_depth = min(
        LOCAL_SEARCH_MAX_DEPTH,
        max(1, len(original_tokens) + 1),
    )
    start_state = states[start_index]
    move_turns = get_state_candidate_turns(start_state)
    actual_score = _search_score(actual_metric, historical_slots)
    beam: list[tuple[str, CubeState, str | None]] = [("", start_state, None)]
    seen = {_state_signature(start_state)}
    candidates: list[dict] = []
    explored = 0

    def acceptable(metric: dict) -> bool:
        solved = set(metric["f2l_solved_slots"])
        if group == "C→F":
            return metric["cross_solved_count"] >= actual_metric["cross_solved_count"]
        if group == "F→O":
            return metric["f2l_solved_count"] >= actual_metric["f2l_solved_count"]
        return target_slots <= solved

    for depth in range(1, max_depth + 1):
        next_beam = []
        for sequence, state, last_face in beam:
            for move in LOCAL_SEARCH_MOVES:
                if explored >= LOCAL_SEARCH_NODE_LIMIT:
                    break
                if last_face == move[0]:
                    continue
                turn = move_turns[move]
                candidate_state = state.clone()
                candidate_state.apply_turn(turn)
                explored += 1
                signature = _state_signature(candidate_state)
                if signature in seen:
                    continue
                seen.add(signature)
                metric = _progress_metrics(candidate_state, frame, end_index, end_index, move)
                score = _search_score(metric, historical_slots)
                candidate_sequence = f"{sequence} {move}".strip()
                next_beam.append((score, candidate_sequence, candidate_state, metric, move[0]))
                if not acceptable(metric):
                    continue
                actual_regressed = max(
                    0,
                    len(historical_slots)
                    - len(historical_slots & set(actual_metric["f2l_solved_slots"])),
                )
                candidate_regressed = max(
                    0,
                    len(historical_slots)
                    - len(historical_slots & set(metric["f2l_solved_slots"])),
                )
                improves_regression = candidate_regressed < actual_regressed
                improves_score = score > actual_score
                shorter_same = len(candidate_sequence.split()) < len(original_tokens) and score >= actual_score
                improves_oll = group == "F→O" and metric["top_oriented_count"] > actual_metric["top_oriented_count"]
                if improves_regression or improves_score or shorter_same or improves_oll:
                    candidates.append(
                        {
                            "formula": candidate_sequence,
                            "turn_count": len(candidate_sequence.split()),
                            "score_delta": score - actual_score,
                            "deltas": _metric_delta(metric, actual_metric, historical_slots),
                            "metrics": {
                                "cross_solved_count": metric["cross_solved_count"],
                                "f2l_solved_count": metric["f2l_solved_count"],
                                "f2l_visible_count": metric["f2l_visible_count"],
                                "f2l_paired_count": metric["f2l_paired_count"],
                                "top_oriented_count": metric["top_oriented_count"],
                                "f2l_solved_slots": metric["f2l_solved_slots"],
                            },
                        }
                    )
            if explored >= LOCAL_SEARCH_NODE_LIMIT:
                break
        if not next_beam or explored >= LOCAL_SEARCH_NODE_LIMIT:
            break
        next_beam.sort(key=lambda item: item[0], reverse=True)
        beam = [
            (sequence, state, last_face)
            for _, sequence, state, _, last_face in next_beam[:LOCAL_SEARCH_BEAM_WIDTH]
        ]

    unique: dict[str, dict] = {}
    for candidate in candidates:
        existing = unique.get(candidate["formula"])
        if existing is None or candidate["score_delta"] > existing["score_delta"]:
            unique[candidate["formula"]] = candidate
    best = sorted(
        unique.values(),
        key=lambda item: (-item["score_delta"], item["turn_count"], item["formula"]),
    )[:3]

    conclusion = "当前搜索深度内没有找到指标更高的局部候选。"
    if best:
        conclusion = "找到可复盘候选；需要结合后续步骤验证是否适合替换整条路线。"

    return {
        "start_token_index": start_index,
        "end_token_index": end_index,
        "original_formula": original_formula,
        "original_turn_count": len(original_tokens),
        "searched_depth": max_depth,
        "beam_width": LOCAL_SEARCH_BEAM_WIDTH,
        "explored_nodes": explored,
        "candidate_count": len(unique),
        "conclusion": conclusion,
        "candidates": best,
    }


def _attach_local_search(
    issues: list[dict],
    benefit_reviews: list[dict],
    states: list[CubeState],
    events: list[CompiledEvent],
    frame: AnalysisFrame,
    metrics: list[dict],
    f2l_goals: dict,
) -> None:
    search_targets: dict[int, str] = {}
    for issue in issues:
        search_targets[issue["token_index"]] = issue["stage"]
    for review in benefit_reviews:
        if review["rating"] != "high" and review["group"] in ("F2L", "F→O"):
            search_targets.setdefault(review["token_index"], review["group"])

    review_points = sorted({review["token_index"] for review in benefit_reviews})
    for token_index, group in search_targets.items():
        if token_index <= 0:
            continue
        previous_points = [point for point in review_points if point < token_index]
        start_index = previous_points[-1] if previous_points else max(0, token_index - 6)
        if start_index >= token_index:
            continue
        search = _local_candidate_search(
            states,
            events,
            frame,
            metrics,
            f2l_goals,
            start_index,
            token_index,
            group,
        )
        for issue in issues:
            if issue["token_index"] == token_index:
                issue["local_search"] = search
        for review in benefit_reviews:
            if review["token_index"] == token_index:
                review["local_search"] = search


def _find_long_quiet_windows(metrics: list[dict], start_turn: int, end_turn: int) -> list[tuple[dict, int]]:
    windows: list[tuple[dict, int]] = []
    last_metric = None
    last_progress_turn = start_turn
    last_progress_metric = None

    for metric in metrics:
        turn = metric["turn_index"]
        if turn < start_turn or turn > end_turn:
            continue
        if last_metric is None:
            last_metric = metric
            last_progress_metric = metric
            continue
        progressed = metric["f2l_solved_count"] > last_metric["f2l_solved_count"]
        improved = (
            metric["f2l_paired_count"] > last_metric["f2l_paired_count"]
            or metric["f2l_visible_count"] > last_metric["f2l_visible_count"]
        )
        if progressed or improved:
            gap = turn - last_progress_turn
            if gap >= TURN_LOOKAHEAD_WINDOW and last_progress_metric is not None:
                windows.append((last_progress_metric, gap))
            last_progress_turn = turn
            last_progress_metric = metric
        last_metric = metric

    if last_progress_metric is not None:
        final_gap = end_turn - last_progress_turn
        if final_gap >= TURN_LOOKAHEAD_WINDOW:
            windows.append((last_progress_metric, final_gap))

    return windows


def _build_coach_report(
    metrics: list[dict],
    milestones: dict[str, dict | None],
    cross_goals: dict,
    f2l_goals: dict,
    states: list[CubeState],
    events: list[CompiledEvent],
    frame: AnalysisFrame,
) -> dict:
    by_token = {metric["token_index"]: metric for metric in metrics}
    issues: list[dict] = []
    highlights: list[dict] = []
    benefit_reviews: list[dict] = []
    timeline_tags: dict[int, list[dict]] = {}

    def issue(token_index: int, title: str, body: str, stage: str, severity: str = "medium") -> None:
        if any(item["token_index"] == token_index and item["title"] == title for item in issues):
            return
        point = by_token[token_index]
        issues.append(
            {
                "token_index": token_index,
                "turn_index": point["turn_index"],
                "token": point["token"],
                "stage": stage,
                "severity": severity,
                "title": title,
                "body": body,
            }
        )
        _add_tag(timeline_tags, token_index, title, "issue")

    def highlight(token_index: int, title: str, body: str, stage: str) -> None:
        point = by_token[token_index]
        highlights.append(
            {
                "token_index": token_index,
                "turn_index": point["turn_index"],
                "token": point["token"],
                "stage": stage,
                "title": title,
                "body": body,
            }
        )

    def review(
        token_index: int,
        group: str,
        title: str,
        score: int,
        max_score: int,
        rating: str,
        facts: list[dict],
        body: str,
        recommendation: str,
    ) -> None:
        point = by_token[token_index]
        benefit_reviews.append(
            {
                "token_index": token_index,
                "turn_index": point["turn_index"],
                "token": point["token"],
                "group": group,
                "title": title,
                "score": score,
                "max_score": max_score,
                "rating": rating,
                "rating_zh": _rating_zh(rating),
                "facts": facts,
                "body": body,
                "recommendation": recommendation,
            }
        )

    c_index = _point_key(milestones["C"])
    f_index = _point_key(milestones["F"])
    o_index = _point_key(milestones["O"])
    p_index = _point_key(milestones["P"])

    if c_index is not None and c_index in by_token:
        metric = by_token[c_index]
        cross_score = (
            metric["f2l_solved_count"] * 3
            + metric["f2l_paired_count"] * 2
            + metric["f2l_visible_count"]
        )
        cross_rating = _rating(cross_score, high=5, medium=2)
        review(
            c_index,
            "C→F",
            "Cross 完成时的 F2L 启动收益",
            min(cross_score, 8),
            8,
            cross_rating,
            [
                {"label": "已完成 F2L 槽", "value": metric["f2l_solved_count"]},
                {"label": "顶层可见 pair", "value": metric["f2l_visible_count"]},
                {"label": "邻接配对 pair", "value": metric["f2l_paired_count"]},
                {"label": "顶面朝向", "value": f"{metric['top_oriented_count']}/9"},
            ],
            "Cross 结束后的第一组 F2L 启动条件越清楚，后续越不容易出现找块停顿。",
            "复盘 Cross 末尾是否能顺手保留或送出第一组 F2L pair。",
        )
        if metric["f2l_solved_count"] == 0 and metric["f2l_visible_count"] == 0:
            issue(
                c_index,
                "C→F 衔接可优化",
                "Cross 完成时没有已完成或顶层可见的 F2L 槽，后续第一组启动可能需要额外找块。",
                "C",
                "high",
            )
        elif metric["f2l_solved_count"] == 0 and metric["f2l_paired_count"] == 0:
            issue(
                c_index,
                "C→F 启动信息偏弱",
                "Cross 完成时还没有明显配对的 F2L 目标，建议复盘 Cross 末尾是否能兼顾第一组 F2L。",
                "C",
                "medium",
            )
        elif cross_rating == "medium":
            issue(
                c_index,
                "C→F 收益一般",
                "Cross 完成时已有一些 F2L 线索，但第一组启动条件还不算强，值得复盘 Cross 末尾的 pair 跟踪。",
                "C",
                "low",
            )
        else:
            parts = []
            if metric["f2l_solved_count"]:
                parts.append(f"{metric['f2l_solved_count']} 个 F2L 槽已完成")
            if metric["f2l_paired_count"]:
                parts.append(f"{metric['f2l_paired_count']} 组剩余 F2L 处于配对邻接状态")
            if metric["f2l_visible_count"]:
                parts.append(f"{metric['f2l_visible_count']} 组剩余 F2L 顶层可见")
            highlight(
                c_index,
                "C→F 衔接条件较好",
                "Cross 完成时" + "，".join(parts) + "。这是状态事实，不直接推断主观意图。",
                "C",
            )

    c_turn = milestones["C"]["turn_index"] if milestones["C"] is not None else None
    f2l_completed = sorted(
        (
            goal
            for goal in _goal_completed_entries(f2l_goals)
            if goal["completed_at"]["turn_index"] > 0
            and (
                c_turn is None
                or goal["completed_at"]["turn_index"] >= c_turn
            )
        ),
        key=lambda goal: (
            goal["completed_at"]["turn_index"],
            goal["completed_at"]["token_index"],
        ),
    )

    for goal in f2l_completed:
        token_index = int(goal["completed_at"]["token_index"])
        metric = by_token.get(token_index)
        if metric is None:
            continue
        previous_metric = by_token.get(token_index - 1)
        same_step_goals = [
            item
            for item in f2l_completed
            if item["completed_at"]["token_index"] == token_index
        ]
        historical_completed = sum(
            1
            for item in f2l_completed
            if item["completed_at"]["turn_index"] <= metric["turn_index"]
        )
        regressed_count = max(0, historical_completed - metric["f2l_solved_count"])
        newly_solved = 0
        if previous_metric is not None:
            newly_solved = max(
                0,
                metric["f2l_solved_count"] - previous_metric["f2l_solved_count"],
            )
        next_score = (
            metric["f2l_paired_count"] * 2
            + metric["f2l_visible_count"]
            + min(len(same_step_goals), 2)
            + newly_solved
        )
        if regressed_count:
            next_score = max(0, next_score - regressed_count * 2)
        next_rating = _rating(next_score, high=6, medium=3)
        review(
            token_index,
            "F2L",
            f"{goal['label']} 完成后的后续收益",
            min(next_score, 8),
            8,
            next_rating,
            [
                {"label": "当前已稳住 F2L", "value": f"{metric['f2l_solved_count']}/4"},
                {"label": "本步完成槽数", "value": len(same_step_goals)},
                {"label": "剩余可见 pair", "value": metric["f2l_visible_count"]},
                {"label": "剩余邻接 pair", "value": metric["f2l_paired_count"]},
                {"label": "回退成本", "value": regressed_count},
            ],
            "做完当前槽后，剩余 pair 的可见性、邻接配对和已完成槽位稳定性会影响下一组启动成本。",
            "复盘当前组插入前后，是否能让下一组 pair 更集中在顶层，或减少已完成槽位回退。",
        )
        remaining = metric["f2l_remaining_slots"]
        if regressed_count:
            issue(
                token_index,
                "F2L 回退成本",
                f"{goal['label']} 完成后，当前稳住的 F2L 槽少于历史已完成槽。建议重点复盘本节点前的局部窗口，确认是否有更少回退或更利于下一组观察的插入路线。",
                "F",
                "medium",
            )
        elif not remaining:
            continue
        elif metric["f2l_visible_count"] == 0 and metric["f2l_paired_count"] == 0:
            issue(
                token_index,
                "F2L 后续收益偏低",
                f"{goal['label']} 完成后，剩余 F2L 没有明显顶层可见或配对目标，下一组可能需要额外观察。",
                "F",
                "high",
            )
        elif metric["f2l_paired_count"] == 0:
            issue(
                token_index,
                "F2L 衔接风险",
                f"{goal['label']} 完成后，剩余目标虽有可见块，但没有明显配对目标，建议复盘下一组衔接。",
                "F",
                "medium",
            )
        elif next_rating == "medium":
            issue(
                token_index,
                "F2L 收益一般",
                f"{goal['label']} 完成后仍有下一组线索，但配对/可见收益不算强，建议复盘当前组是否能顺手照顾下一组。",
                "F",
                "low",
            )
        else:
            highlight(
                token_index,
                "F2L 下一组条件可用",
                f"{goal['label']} 完成后，仍有 {metric['f2l_paired_count']} 组剩余 F2L 处于配对邻接状态。",
                "F",
            )

    if c_index is not None and f_index is not None:
        c_turn = milestones["C"]["turn_index"]
        f_turn = milestones["F"]["turn_index"]
        for quiet_metric, gap in _find_long_quiet_windows(metrics, c_turn, f_turn):
            if quiet_metric["turn_index"] == 0:
                continue
            issue(
                int(quiet_metric["token_index"]),
                "找块/停顿风险",
                f"接下来约 {gap} 个有效转动内没有明显 F2L 子目标进展，可能存在观察或衔接成本。",
                "F",
                "medium",
            )

    if f_index is not None and f_index in by_token:
        metric = by_token[f_index]
        top_count = metric["top_oriented_count"]
        oll_score = top_count
        oll_rating = _rating(oll_score, high=7, medium=5)
        review(
            f_index,
            "F→O",
            "F2L 完成时的顶面朝向收益",
            oll_score,
            9,
            oll_rating,
            [
                {"label": "顶面朝向", "value": f"{top_count}/9"},
                {"label": "OLL 是否完成", "value": "是" if o_index == f_index else "否"},
                {"label": "PLL 是否同步", "value": "是" if p_index == o_index == f_index else "否"},
            ],
            "最后一组 F2L 的插入方式会影响顶层朝向，顶面朝向越多，后续 OLL 压力通常越低。",
            "后续可在这里加入候选插入公式搜索，比较不同插入方式对 OLL case 的影响。",
        )
        if top_count <= 4:
            issue(
                f_index,
                "OLL 收尾收益偏低",
                f"F2L 完成时顶面朝向为 {top_count}/9，后续 OLL 负担可能偏高，值得复盘最后一组插入方式。",
                "O",
                "medium",
            )
        elif oll_rating == "medium":
            issue(
                f_index,
                "OLL 收尾可复盘",
                f"F2L 完成时顶面朝向为 {top_count}/9，不是明显低收益，但最后一组插入方式仍值得比较。",
                "O",
                "low",
            )
        elif top_count >= 7:
            highlight(
                f_index,
                "F→O 收尾条件较好",
                f"F2L 完成时顶面朝向为 {top_count}/9，后续 OLL 成本相对较低或可能出现 skip。",
                "O",
            )

    if o_index is not None and f_index is not None and o_index == f_index:
        highlight(
            o_index,
            "OLL skip / 同步完成",
            "F2L 完成时顶层朝向已经完成。这里是结果事实，不自动判断为预判。",
            "O",
        )

    if p_index is not None and o_index is not None and p_index == o_index:
        highlight(
            p_index,
            "PLL skip / 同步完成",
            "OLL 完成时整 cube 已复原。这里是结果事实，不自动判断为预判。",
            "P",
        )

    c_turn = milestones["C"]["turn_index"] if milestones["C"] is not None else 999999
    if c_turn <= 15:
        _attach_local_search(
            issues,
            benefit_reviews,
            states,
            events,
            frame,
            metrics,
            f2l_goals,
        )
    else:
        # For non-reasonable candidates, clear local search parameters to save memory and time
        for issue in issues:
            issue["local_search"] = None
        for review in benefit_reviews:
            review["local_search"] = None

    return {
        "summary": {
            "issue_count": len(issues),
            "highlight_count": len(highlights),
            "review_count": len(benefit_reviews),
            "message": "暂无被当前阈值标记的问题；请查看收益指标" if not issues else "已发现可复盘节点",
        },
        "benefit_reviews": benefit_reviews,
        "metrics": metrics,
        "issues": issues,
        "highlights": highlights,
        "timeline_tags": timeline_tags,
    }


def _analyze_with_frame(
    initial_state: CubeState,
    events: list[CompiledEvent],
    frame: AnalysisFrame,
) -> dict:
    state = initial_state.clone()
    conditions = _stage_conditions()
    milestones: dict[str, dict | None] = {stage: None for stage in STAGES}
    cross_goals, f2l_goals = _empty_goal_map(frame)
    event_log: list[dict] = []
    snapshots: list[dict] = []
    metrics: list[dict] = []
    states: list[CubeState] = []
    stage_cursor = 0
    turn_index = 0

    def point(token_index: int, token: str) -> ProgressPoint:
        return ProgressPoint(token_index, turn_index, token)

    def record_goals(token_index: int, token: str) -> None:
        completed: list[dict] = []
        now = point(token_index, token)
        for slot, goal in cross_goals.items():
            if goal["completed_at"] is None and _cross_edge_done(state, frame, slot):
                goal["completed_at"] = now.as_dict()
                completed.append({"type": "cross_edge", **goal})
        for corner, edge in F2L_SLOTS.items():
            goal = f2l_goals[corner]
            if goal["completed_at"] is None and _f2l_slot_done(state, frame, corner, edge):
                goal["completed_at"] = now.as_dict()
                completed.append({"type": "f2l_slot", **goal})
        if completed:
            event_log.append(
                {
                    "event": "simultaneous_goals" if len(completed) > 1 else "goal_completed",
                    "at": now.as_dict(),
                    "goals": completed,
                }
            )

    def advance_stages(token_index: int, token: str) -> None:
        nonlocal stage_cursor
        while stage_cursor < len(STAGES):
            stage = STAGES[stage_cursor]
            if not conditions[stage](state, frame):
                break
            now = point(token_index, token)
            previous = milestones[STAGES[stage_cursor - 1]] if stage_cursor > 0 else None
            milestones[stage] = now.as_dict()
            event_log.append(
                {
                    "event": "stage_completed",
                    "stage": stage,
                    "at": now.as_dict(),
                    "skip": turn_index == 0
                    or (previous is not None and previous["turn_index"] == turn_index),
                }
            )
            stage_cursor += 1

    def current_phase() -> str:
        if stage_cursor >= len(STAGES):
            return "Solved"
        return STAGES[stage_cursor]

    record_goals(0, "Start")
    advance_stages(0, "Start")
    initial_metric = _progress_metrics(state, frame, 0, 0, "Start")
    initial_metric["phase"] = current_phase()
    metrics.append(initial_metric)
    states.append(state.clone())
    snapshots.append(
        {
            "token_index": 0,
            "turn_index": 0,
            "token": "Start",
            "phase": current_phase(),
            "changes_state": False,
            "changes_basis": False,
        }
    )

    for token_index, event in enumerate(events, start=1):
        if event.physical_turn is not None:
            state.apply_turn(event.physical_turn)
            turn_index += 1
        if event.basis_turn is not None:
            state.apply_turn(event.basis_turn)
        token_text = event.token.normalized
        record_goals(token_index, token_text)
        advance_stages(token_index, token_text)
        step_metric = _progress_metrics(state, frame, token_index, turn_index, token_text)
        step_metric["phase"] = current_phase()
        metrics.append(step_metric)
        states.append(state.clone())
        snapshots.append(
            {
                "token_index": token_index,
                "turn_index": turn_index,
                "token": token_text,
                "phase": current_phase(),
                "changes_state": event.changes_state,
                "changes_basis": event.changes_basis,
            }
        )

    stage_turns = {}
    previous_turn = 0
    for stage in STAGES:
        milestone = milestones[stage]
        if milestone is None:
            stage_turns[stage] = None
            continue
        stage_turns[stage] = milestone["turn_index"] - previous_turn
        previous_turn = milestone["turn_index"]

    coach = _build_coach_report(
        metrics,
        milestones,
        cross_goals,
        f2l_goals,
        states,
        events,
        frame,
    )
    exact_branches = _exact_replacement_branches(states, events)
    coach_branches, branch_summary = _coach_playback_branches(coach, states, events)
    branch_summary["exact_replacement_count"] = len(exact_branches)
    branch_summary["recommended_count"] += len(exact_branches)
    branch_summary["message"] = (
        "已筛选出可播放推荐分支。"
        if branch_summary["recommended_count"]
        else "当前搜索深度内没有通过推荐门槛的替代分支。"
    )
    playback_branches = exact_branches + coach_branches

    return {
        "base_color": frame.base_color,
        "base_color_zh": frame.base_color_zh,
        "basis": frame.basis_summary(),
        "basis_faces": frame.local_to_fixed,
        "milestones": milestones,
        "stage_turns": stage_turns,
        "cross_goals": cross_goals,
        "f2l_goals": f2l_goals,
        "events": event_log,
        "snapshots": snapshots,
        "playback_branches": playback_branches,
        "branch_summary": branch_summary,
        "coach": coach,
        "score": _score_milestones(milestones),
    }


def _score_milestones(milestones: dict[str, dict | None]) -> tuple[int, int, int, int]:
    large = 1_000_000
    return tuple(
        milestone["turn_index"] if milestone is not None else large
        for milestone in (milestones["C"], milestones["F"], milestones["O"], milestones["P"])
    )


def _candidate_frames(base: str) -> list[AnalysisFrame]:
    if base == "auto":
        return all_standard_frames()
    return [build_frame(base)]


def _all_milestones_complete(candidate: dict) -> bool:
    return all(candidate["milestones"][stage] is not None for stage in STAGES)


def _has_auto_base_evidence(candidate: dict) -> bool:
    """Return whether a non-white candidate has enough staged CFOP evidence.

    A tiny formula can make another base look solved through C/F/O at Start
    simply because that side was never touched. That should not override the
    product default of white bottom.
    """

    if not _all_milestones_complete(candidate):
        return False
    turns = [candidate["milestones"][stage]["turn_index"] for stage in STAGES]
    if turns[3] == 0:
        return False
    if turns[0] == turns[1] == turns[2] == 0:
        return False
    if turns[0] == turns[2]:  # If cross and OLL are completed at the same turn, it's not a staged CFOP solve
        return False
    if turns[0] > 15:  # If the cross takes more than 15 turns, it's not a staged CFOP cross
        return False
    return turns[:3] != [turns[3], turns[3], turns[3]]


def _select_auto_candidate(candidates: list[dict]) -> dict:
    white = next(candidate for candidate in candidates if candidate["base_color"] == "white")
    eligible = [white]
    eligible.extend(
        candidate
        for candidate in candidates
        if candidate["base_color"] != "white" and _has_auto_base_evidence(candidate)
    )
    eligible.sort(
        key=lambda result: (
            result["score"],
            0 if result["base_color"] == "white" else 1,
        )
    )
    return eligible[0]


def _cubie_id(home_faces: frozenset[str]) -> str:
    return "".join(face for face in FACE_ORDER if face in home_faces)


def _visual_state(state: CubeState) -> list[dict]:
    cubies = []
    for cubie in state.cubies:
        cubies.append(
            {
                "id": _cubie_id(cubie.home_faces),
                "kind": cubie.kind,
                "home_faces": list(_cubie_id(cubie.home_faces)),
                "position": list(cubie.position),
                "stickers": [
                    {
                        "face": face,
                        "color": COLOR_BY_FACE[face],
                        "normal": list(normal),
                    }
                    for face, normal in cubie.stickers.items()
                ],
            }
        )
    cubies.sort(key=lambda item: item["id"])
    return cubies


def _view_axes(view: ViewOrientation) -> dict:
    return {
        "x": list(view.x_axis),
        "y": list(view.y_axis),
        "z": list(view.z_axis),
    }


def _view_orientation_at(events: list[CompiledEvent], end_index: int) -> ViewOrientation:
    view = ViewOrientation()
    for event in events[:end_index]:
        if event.token.kind == "rotation":
            view.apply_rotation_token(event.token)
    return view


def _visual_turn(event: CompiledEvent, token_index: int) -> dict:
    turn = event.physical_turn or event.basis_turn
    if turn is None:
        return {
            "token_index": token_index,
            "token": event.token.normalized,
            "changes_state": False,
            "changes_basis": False,
        }
    return {
        "token_index": token_index,
        "token": event.token.normalized,
        "changes_state": event.physical_turn is not None,
        "changes_basis": event.basis_turn is not None,
        "axis": list(turn.axis),
        "layers": list(turn.layers),
        "turns": turn.turns,
    }


def _visual_turn_from_physical(token: str, turn: PhysicalTurn | None, token_index: int) -> dict:
    if turn is None:
        return {
            "token_index": token_index,
            "token": token,
            "changes_state": False,
            "changes_basis": False,
        }
    return {
        "token_index": token_index,
        "token": token,
        "changes_state": True,
        "changes_basis": False,
        "axis": list(turn.axis),
        "layers": list(turn.layers),
        "turns": turn.turns,
    }


def _visual_timeline(initial_state: CubeState, events: list[CompiledEvent]) -> tuple[list, list]:
    state = initial_state.clone()
    view = ViewOrientation()
    frames = [
        {
            "token_index": 0,
            "token": "Start",
            "cubies": _visual_state(state),
            "view_axes": _view_axes(view),
        }
    ]
    turns = []
    for token_index, event in enumerate(events, start=1):
        turns.append(_visual_turn(event, token_index))
        if event.physical_turn is not None:
            state.apply_turn(event.physical_turn)
        if event.basis_turn is not None:
            state.apply_turn(event.basis_turn)
        if event.token.kind == "rotation":
            view.apply_rotation_token(event.token)
        frames.append(
            {
                "token_index": token_index,
                "token": event.token.normalized,
                "cubies": _visual_state(state),
                "view_axes": _view_axes(view),
            }
        )
    return frames, turns


def _branch_timeline(
    states: list[CubeState],
    events: list[CompiledEvent],
    start_index: int,
    end_index: int,
    replacement: list[PhysicalTurn],
) -> tuple[list, list]:
    branch_state = states[start_index].clone()
    view = _view_orientation_at(events, start_index)
    frames = [
        {
            "token_index": 0,
            "token": f"主线 #{start_index}",
            "cubies": _visual_state(branch_state),
            "view_axes": _view_axes(view),
            "main_token_index": start_index,
        }
    ]
    turns = []
    branch_index = 1

    for turn in replacement:
        token = physical_turn_to_notation_dynamic(turn, branch_state)
        turns.append(_visual_turn_from_physical(token, turn, branch_index))
        branch_state.apply_turn(turn)
        frames.append(
            {
                "token_index": branch_index,
                "token": token,
                "cubies": _visual_state(branch_state),
                "view_axes": _view_axes(view),
                "main_token_index": None,
            }
        )
        branch_index += 1

    for event_index in range(end_index, len(events)):
        event = events[event_index]
        token = event.token.normalized
        turns.append(_visual_turn(event, branch_index))
        if event.physical_turn is not None:
            branch_state.apply_turn(event.physical_turn)
        if event.basis_turn is not None:
            branch_state.apply_turn(event.basis_turn)
        if event.token.kind == "rotation":
            view.apply_rotation_token(event.token)
        frames.append(
            {
                "token_index": branch_index,
                "token": token,
                "cubies": _visual_state(branch_state),
                "view_axes": _view_axes(view),
                "main_token_index": event_index + 1,
            }
        )
        branch_index += 1

    return frames, turns


def _visual_branch_from_formula(
    states: list[CubeState],
    events: list[CompiledEvent],
    start_index: int,
    end_index: int,
    formula: str,
    continue_with_mainline: bool,
    auto_repair: bool = False,
) -> tuple[list, list, bool, dict | None]:
    branch_events = compile_formula(parse_formula(formula), states[start_index]) if formula else []
    branch_state = states[start_index].clone()
    view = _view_orientation_at(events, start_index)
    frames = [
        {
            "token_index": 0,
            "token": f"主线 #{start_index}",
            "cubies": _visual_state(branch_state),
            "view_axes": _view_axes(view),
            "main_token_index": start_index,
        }
    ]
    turns = []
    branch_index = 1

    for event in branch_events:
        turns.append(_visual_turn(event, branch_index))
        if event.physical_turn is not None:
            branch_state.apply_turn(event.physical_turn)
        if event.basis_turn is not None:
            branch_state.apply_turn(event.basis_turn)
        if event.token.kind == "rotation":
            view.apply_rotation_token(event.token)
        frames.append(
            {
                "token_index": branch_index,
                "token": event.token.normalized,
                "cubies": _visual_state(branch_state),
                "view_axes": _view_axes(view),
                "main_token_index": None,
            }
        )
        branch_index += 1

    if continue_with_mainline:
        for event_index in range(end_index, len(events)):
            event = events[event_index]
            turns.append(_visual_turn(event, branch_index))
            if event.physical_turn is not None:
                branch_state.apply_turn(event.physical_turn)
            if event.basis_turn is not None:
                branch_state.apply_turn(event.basis_turn)
            if event.token.kind == "rotation":
                view.apply_rotation_token(event.token)
            frames.append(
                {
                    "token_index": branch_index,
                    "token": event.token.normalized,
                    "cubies": _visual_state(branch_state),
                    "view_axes": _view_axes(view),
                    "main_token_index": event_index + 1,
                }
            )
            branch_index += 1

    repair = None
    if auto_repair and not branch_state.is_fully_solved():
        repair = _repair_to_solved(branch_state)
        repair_formula = repair.get("formula") or ""
        if repair.get("found") and repair_formula:
            repair_events = compile_formula(parse_formula(repair_formula), branch_state)
            for event in repair_events:
                turns.append(_visual_turn(event, branch_index))
                if event.physical_turn is not None:
                    branch_state.apply_turn(event.physical_turn)
                if event.basis_turn is not None:
                    branch_state.apply_turn(event.basis_turn)
                if event.token.kind == "rotation":
                    view.apply_rotation_token(event.token)
                frames.append(
                    {
                        "token_index": branch_index,
                        "token": f"修正 {event.token.normalized}",
                        "cubies": _visual_state(branch_state),
                        "view_axes": _view_axes(view),
                        "main_token_index": None,
                    }
                )
                branch_index += 1

    return frames, turns, branch_state.is_fully_solved(), repair


def _exact_replacement_branches(states: list[CubeState], events: list[CompiledEvent]) -> list[dict]:
    branches: list[dict] = []
    index = 0
    while index < len(events):
        turn = events[index].physical_turn
        if turn is None:
            index += 1
            continue

        end = index + 1
        while (
            end < len(events)
            and events[end].physical_turn is not None
            and events[end].physical_turn.axis == turn.axis
            and events[end].physical_turn.layers == turn.layers
        ):
            end += 1

        original_events = events[index:end]
        if len(original_events) <= 1:
            index = end
            continue

        original_turns = [event.physical_turn for event in original_events if event.physical_turn is not None]
        combined = _combine_physical_turns(original_turns)
        replacement = [] if combined is None else [combined]
        if len(replacement) >= len(original_turns):
            index = end
            continue

        check_state = states[index].clone()
        for replacement_turn in replacement:
            check_state.apply_turn(replacement_turn)
        if _state_signature(check_state) != _state_signature(states[end]):
            index = end
            continue

        visual_frames, visual_turns = _branch_timeline(
            states,
            events,
            index,
            end,
            replacement,
        )
        replacement_formula = " ".join(
            physical_turn_to_notation_dynamic(replacement_turn, states[index])
            for replacement_turn in replacement
        ) or "空操作"
        original_formula = " ".join(event.token.normalized for event in original_events)
        branches.append(
            {
                "id": f"exact-{index + 1}-{end}",
                "kind": "exact_replacement",
                "title": "废步修正 / 可接回主线",
                "start_token_index": index,
                "end_token_index": end,
                "original_formula": original_formula,
                "replacement_formula": replacement_formula,
                "saved_turns": len(original_turns) - len(replacement),
                "final_solved": True,
                "reason": f"{original_formula} 与 {replacement_formula} 到达相同状态，可替换后继续原主线。",
                "visual_frames": visual_frames,
                "visual_turns": visual_turns,
            }
        )

        index = end

    return branches


def _window_formula(events: list[CompiledEvent], start_index: int, end_index: int) -> str:
    return " ".join(event.token.normalized for event in events[start_index:end_index])


def _coach_playback_branches(
    coach: dict,
    states: list[CubeState],
    events: list[CompiledEvent],
) -> tuple[list[dict], dict]:
    branches: list[dict] = []
    summary = {
        "recommended_count": 0,
        "discarded_count": 0,
        "discarded_reasons": {},
        "candidate_search_count": 0,
        "candidate_total": 0,
        "rejected_candidates": [],
    }
    seen: set[tuple] = set()

    def discard(reason: str) -> None:
        summary["discarded_count"] += 1
        summary["discarded_reasons"][reason] = summary["discarded_reasons"].get(reason, 0) + 1

    def add_branch(branch: dict) -> None:
        key = (
            branch["kind"],
            branch["start_token_index"],
            branch["end_token_index"],
            branch.get("replacement_formula", ""),
        )
        if key in seen:
            return
        seen.add(key)
        summary["recommended_count"] += 1
        branches.append(branch)

    playable_items = []
    playable_items.extend(coach.get("issues", []))
    playable_items.extend(coach.get("benefit_reviews", []))

    for item in playable_items:
        search = item.get("local_search")
        if not search:
            discard("no_candidate_search")
            continue

        summary["candidate_search_count"] += 1
        start_index = int(search["start_token_index"])
        end_index = int(search["end_token_index"])
        original_formula = str(search.get("original_formula", ""))
        candidates = search.get("candidates", [])
        summary["candidate_total"] += len(candidates)
        if not candidates:
            discard("no_better_candidate")
            continue

        for candidate_index, candidate in enumerate(candidates[:2], start=1):
            replacement_formula = candidate["formula"]
            frames, turns, final_solved, repair = _visual_branch_from_formula(
                states,
                events,
                start_index,
                end_index,
                replacement_formula,
                True,
                True,
            )
            saved_turns = len(original_formula.split()) - len(replacement_formula.split())
            if not final_solved:
                discard("candidate_not_solved")
                if len(summary["rejected_candidates"]) < 5:
                    summary["rejected_candidates"].append(
                        {
                            "title": str(item.get("title") or item.get("group") or "局部候选"),
                            "start_token_index": start_index,
                            "end_token_index": end_index,
                            "original_formula": original_formula,
                            "candidate_formula": replacement_formula,
                            "score_delta": candidate.get("score_delta", 0),
                            "deltas": candidate.get("deltas", []),
                            "reason": "替换后不能沿当前有限搜索补全到复原，因此未作为推荐分支展示。",
                        }
                    )
                continue
            status = "可复原"
            add_branch(
                {
                    "id": f"explore-{start_index + 1}-{end_index}-{candidate_index}",
                    "kind": "exploration",
                    "title": f"推荐分支 / {status}",
                    "start_token_index": start_index,
                    "end_token_index": end_index,
                    "original_formula": original_formula,
                    "replacement_formula": replacement_formula,
                    "saved_turns": saved_turns,
                    "final_solved": final_solved,
                    "repair": repair,
                    "reason": "该候选通过了复原门槛，作为可播放替代路线保留；未通过门槛的候选已在输出前淘汰。",
                    "deltas": candidate.get("deltas", []),
                    "visual_frames": frames,
                    "visual_turns": turns,
                }
            )

    return branches, summary


def _swap_color_and_text(val):
    if isinstance(val, str):
        res = val
        if "yellow" in res or "white" in res:
            res = res.replace("yellow", "PLACEHOLDER_Y").replace("white", "yellow").replace("PLACEHOLDER_Y", "white")
        if "黄" in res or "白" in res:
            res = res.replace("黄", "PLACEHOLDER_ZH_Y").replace("白", "黄").replace("PLACEHOLDER_ZH_Y", "白")
        return res
    elif isinstance(val, dict):
        return {k: _swap_color_and_text(v) for k, v in val.items()}
    elif isinstance(val, list):
        return [_swap_color_and_text(item) for item in val]
    else:
        return val


def analyze_formula(formula: str, base: str = "auto") -> dict:
    tokens = parse_formula(formula)
    inverted_tokens = invert_tokens(tokens)
    scramble_events = compile_formula(inverted_tokens)

    initial_state = CubeState.solved()
    for event in scramble_events:
        if event.physical_turn is not None:
            initial_state.apply_turn(event.physical_turn)
        if event.basis_turn is not None:
            initial_state.apply_turn(event.basis_turn)

    events = compile_formula(tokens, initial_state)
    turns = state_turns(events)
    basis_turn_count = sum(1 for event in events if event.changes_basis)

    final_state = initial_state.clone()
    for event in events:
        if event.physical_turn is not None:
            final_state.apply_turn(event.physical_turn)
        if event.basis_turn is not None:
            final_state.apply_turn(event.basis_turn)

    visual_frames, visual_turns = _visual_timeline(initial_state, events)

    do_swap_white_yellow = False
    all_candidates = []

    if base == "white":
        # Performance optimization: First evaluate only the white candidate
        white_frame = build_frame("white")
        white_cand = _analyze_with_frame(initial_state, events, white_frame)
        w_c = white_cand["milestones"]["C"]
        w_turn = w_c["turn_index"] if w_c else 999999

        # If white candidate performs poorly, check if the formula was written with swapped U/D (yellow base)
        if w_turn >= 12:
            yellow_frame = build_frame("yellow")
            yellow_cand = _analyze_with_frame(initial_state, events, yellow_frame)
            y_c = yellow_cand["milestones"]["C"]
            y_turn = y_c["turn_index"] if y_c else 999999

            if y_turn < 15 and y_turn < w_turn - 5:
                do_swap_white_yellow = True
                selected = yellow_cand
                all_candidates = [white_cand, yellow_cand]
            else:
                selected = white_cand
                all_candidates = [white_cand]
        else:
            selected = white_cand
            all_candidates = [white_cand]

    elif base == "auto":
        # Auto mode requires evaluating all standard frames to find the best candidate
        all_candidates = [
            _analyze_with_frame(initial_state, events, frame)
            for frame in all_standard_frames()
        ]
        white_cand = next((c for c in all_candidates if c["base_color"] == "white"), None)
        yellow_cand = next((c for c in all_candidates if c["base_color"] == "yellow"), None)

        should_swap = False
        if white_cand and yellow_cand:
            w_c = white_cand["milestones"]["C"]
            y_c = yellow_cand["milestones"]["C"]
            w_turn = w_c["turn_index"] if w_c else 999999
            y_turn = y_c["turn_index"] if y_c else 999999

            if y_turn < 15 and y_turn < w_turn - 5:
                should_swap = True

        do_swap_white_yellow = should_swap
        if do_swap_white_yellow:
            selected = yellow_cand
        else:
            selected = _select_auto_candidate(all_candidates)

    else:
        # For other base colors, analyze only the requested frame
        selected_frame = build_frame(base)
        selected = _analyze_with_frame(initial_state, events, selected_frame)
        all_candidates = [selected]

    result = {
        "formula": " ".join(token.normalized for token in tokens),
        "token_count": len(tokens),
        "state_turn_count": len(turns),
        "basis_turn_count": basis_turn_count,
        "operation_count": len(tokens),
        "inverse_scramble": inverse_scramble_text(turns),
        "final_solved": final_state.is_fully_solved(),
        "visual_frames": visual_frames,
        "visual_turns": visual_turns,
        "selected": selected,
        "candidates": [
            {
                "base_color": candidate["base_color"],
                "base_color_zh": candidate["base_color_zh"],
                "score": candidate["score"],
                "milestones": candidate["milestones"],
            }
            for candidate in all_candidates
        ],
    }

    if do_swap_white_yellow:
        # Save correct white frame mappings for overwriting presentation-swapped yellow frame properties
        white_frame = build_frame("white")
        basis_for_white = white_frame.basis_summary()
        basis_faces_for_white = white_frame.local_to_fixed

        # Swap colors and labels globally in result
        result = _swap_color_and_text(result)

        # Force restore target properties to pretend it is a genuine white candidate
        result["selected"]["base_color"] = "white"
        result["selected"]["base_color_zh"] = "白"
        result["selected"]["basis"] = basis_for_white
        result["selected"]["basis_faces"] = basis_faces_for_white

    return result


