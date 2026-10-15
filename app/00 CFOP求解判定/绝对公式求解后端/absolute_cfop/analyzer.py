from __future__ import annotations

from .cfop_detector import analyze_cfop
from .constants import COLOR_ZH
from .cube_state import CubeState
from .frame import build_frame
from .moves import apply_events, compile_formula
from .notation import invert_tokens, parse_formula, tokens_to_text
from .visual_export import visual_timeline

AUTO_BASE_COLORS = tuple(COLOR_ZH.keys())


def _point_index(candidate: dict, stage: str) -> int:
    point = candidate["milestones"].get(stage)
    return 999_999 if point is None else int(point["token_index"])


def _auto_base_candidates(initial_state: CubeState, events) -> list[dict]:
    candidates = []
    for color in AUTO_BASE_COLORS:
        frame = build_frame(color)
        selected = analyze_cfop(initial_state, events, frame)
        selected["auto_detection"] = {
            "requested_base": "auto",
            "detected": False,
            "reason": "candidate",
        }
        candidates.append({"frame": frame, "selected": selected})

    candidates.sort(
        key=lambda item: (
            _point_index(item["selected"], "C"),
            _point_index(item["selected"], "F"),
            _point_index(item["selected"], "O"),
            _point_index(item["selected"], "P"),
        )
    )
    return candidates


def _base_candidate_summary(candidates: list[dict]) -> list[dict]:
    return [
        {
            "base_color": item["selected"]["base_color"],
            "base_color_zh": item["selected"]["base_color_zh"],
            "cross_completed_at": item["selected"]["milestones"]["C"],
            "f2l_completed_at": item["selected"]["milestones"]["F"],
            "oll_completed_at": item["selected"]["milestones"]["O"],
            "pll_completed_at": item["selected"]["milestones"]["P"],
            "score": item["selected"]["score"],
        }
        for item in candidates
    ]


def analyze_formula(formula: str, base: str = "auto") -> dict:
    tokens = parse_formula(formula)
    inverse_tokens = invert_tokens(tokens)

    solved = CubeState.solved()
    scramble_events = compile_formula(inverse_tokens, solved)
    initial_state = apply_events(solved, scramble_events)

    events = compile_formula(tokens, initial_state)
    final_state = apply_events(initial_state, events)

    requested_base = (base or "auto").strip().lower()
    base_candidates: list[dict] = []
    if requested_base == "auto":
        auto_candidates = _auto_base_candidates(initial_state, events)
        best = auto_candidates[0]
        frame = best["frame"]
        selected = best["selected"]
        selected["auto_detection"] = {
            "requested_base": "auto",
            "detected": True,
            "reason": "selected earliest completed Cross candidate, then F/O/P as tie breakers",
            "bottom_color": selected["base_color"],
            "bottom_color_zh": selected["base_color_zh"],
            "bottom_face": selected["basis_faces"]["D"],
        }
        base_candidates = _base_candidate_summary(auto_candidates)
    else:
        frame = build_frame(base)
        selected = analyze_cfop(initial_state, events, frame)
        selected["auto_detection"] = {
            "requested_base": selected["base_color"],
            "detected": False,
            "reason": "explicit base was requested",
            "bottom_color": selected["base_color"],
            "bottom_color_zh": selected["base_color_zh"],
            "bottom_face": selected["basis_faces"]["D"],
        }

    visual_frames, visual_turns = visual_timeline(initial_state, events, frame)

    return {
        "formula": tokens_to_text(tokens),
        "token_count": len(tokens),
        "state_turn_count": len(events),
        "basis_turn_count": sum(1 for event in events if event.changes_basis),
        "operation_count": len(tokens),
        "inverse_scramble": tokens_to_text(inverse_tokens),
        "final_solved": final_state.is_fully_solved(),
        "visual_frames": visual_frames,
        "visual_turns": visual_turns,
        "selected": selected,
        "base_candidates": base_candidates,
        "absolute_mapping": {
            "R": "red",
            "L": "orange",
            "U": "white",
            "D": "yellow",
            "F": "green",
            "B": "blue",
            "M": "middle-LR",
            "E": "middle-UD",
            "S": "middle-FB",
        },
    }
