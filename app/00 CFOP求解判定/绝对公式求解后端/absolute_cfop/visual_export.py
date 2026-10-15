from __future__ import annotations

from .cfop_detector import compute_piece_levels
from .constants import COLOR_BY_FACE
from .cube_state import CubeState
from .frame import AnalysisFrame
from .notation import CompiledEvent, PhysicalTurn
from .vectors import FACE_ORDER


def _ordered_faces(faces: frozenset[str]) -> list[str]:
    return [face for face in FACE_ORDER if face in faces]


def visual_state(state: CubeState, levels: dict[int, int] | None = None) -> list[dict]:
    out: list[dict] = []
    for cubie in sorted(state.cubies, key=lambda item: item.id):
        home_faces = _ordered_faces(cubie.home_faces)
        out.append(
            {
                "id": cubie.id,
                "kind": cubie.kind,
                "home_faces": home_faces,
                "position": list(cubie.position),
                "level": 2 if levels is None else levels.get(cubie.id, 2),
                "stickers": [
                    {
                        "face": face,
                        "color": COLOR_BY_FACE[face],
                        "normal": list(cubie.stickers[face]),
                    }
                    for face in home_faces
                ],
            }
        )
    return out


def visual_turn(token: str, turn: PhysicalTurn, token_index: int, changes_basis: bool) -> dict:
    return {
        "token_index": token_index,
        "token": token,
        "changes_state": True,
        "changes_basis": changes_basis,
        "axis": list(turn.axis),
        "layers": list(turn.layers),
        "turns": turn.turns,
    }


def visual_timeline(
    initial_state: CubeState,
    events: list[CompiledEvent],
    frame: AnalysisFrame,
) -> tuple[list[dict], list[dict]]:
    state = initial_state.clone()
    frames = [
        {
            "token_index": 0,
            "token": "Start",
            "cubies": visual_state(state, compute_piece_levels(state, frame)),
            "view_axes": _view_axes(frame),
        }
    ]
    turns: list[dict] = []
    for token_index, event in enumerate(events, start=1):
        turns.append(
            visual_turn(
                event.token.normalized,
                event.physical_turn,
                token_index,
                event.changes_basis,
            )
        )
        state.apply_turn(event.physical_turn)
        frames.append(
            {
                "token_index": token_index,
                "token": event.token.normalized,
                "cubies": visual_state(state, compute_piece_levels(state, frame)),
                "view_axes": _view_axes(frame),
            }
        )
    return frames, turns


def _view_axes(frame: AnalysisFrame) -> dict[str, list[int]]:
    return {
        "x": list(frame.local_normals["R"]),
        "y": list(frame.local_normals["U"]),
        "z": list(frame.local_normals["F"]),
    }
