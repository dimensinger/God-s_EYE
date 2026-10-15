from __future__ import annotations

from .constants import ROTATION_REFERENCE_FACE, SLICE_REFERENCE_FACE
from .cube_state import CubeState
from .notation import CompiledEvent, MoveToken, PhysicalTurn


def resolve_turn(token: MoveToken, state: CubeState) -> PhysicalTurn:
    if token.kind == "face":
        axis = state.center_position(token.base)
        layers = (1,)
    elif token.kind == "slice":
        axis = state.center_position(SLICE_REFERENCE_FACE[token.base])
        layers = (0,)
    elif token.kind == "rotation":
        axis = state.center_position(ROTATION_REFERENCE_FACE[token.base])
        layers = (-1, 0, 1)
    else:
        raise ValueError(f"unsupported token kind: {token.kind}")
    return PhysicalTurn(axis=axis, layers=layers, turns=token.turns, source=token.normalized)


def compile_formula(tokens: list[MoveToken], state: CubeState | None = None) -> list[CompiledEvent]:
    current = state.clone() if state is not None else CubeState.solved()
    events: list[CompiledEvent] = []
    for token in tokens:
        turn = resolve_turn(token, current)
        current.apply_turn(turn)
        events.append(CompiledEvent(token=token, physical_turn=turn))
    return events


def apply_events(state: CubeState, events: list[CompiledEvent]) -> CubeState:
    current = state.clone()
    for event in events:
        current.apply_turn(event.physical_turn)
    return current
