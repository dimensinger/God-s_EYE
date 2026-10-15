from __future__ import annotations

from dataclasses import dataclass

from .vectors import FACE_NORMALS, Vec, face_from_vector, rotate_vec


class FormulaSyntaxError(ValueError):
    pass


@dataclass(frozen=True)
class MoveToken:
    raw: str
    kind: str
    base: str
    turns: int
    wide: bool = False

    @property
    def normalized(self) -> str:
        suffix = turns_to_suffix(self.turns)
        if self.kind == "face":
            return f"{self.base}{'w' if self.wide else ''}{suffix}"
        return f"{self.base}{suffix}"


@dataclass(frozen=True)
class PhysicalTurn:
    axis: Vec
    layers: tuple[int, ...]
    turns: int
    source: str = ""

    def inverse(self) -> "PhysicalTurn":
        return PhysicalTurn(self.axis, self.layers, -self.turns, self.source)


@dataclass(frozen=True)
class CompiledEvent:
    token: MoveToken
    physical_turn: PhysicalTurn | None
    basis_turn: PhysicalTurn | None = None

    @property
    def changes_state(self) -> bool:
        return self.physical_turn is not None

    @property
    def changes_basis(self) -> bool:
        return self.basis_turn is not None


def clean_formula(formula: str) -> str:
    return (
        formula.replace("’", "'")
        .replace("‘", "'")
        .replace("´", "'")
        .replace("`", "'")
    )


def turns_to_suffix(turns: int) -> str:
    if abs(turns) == 2:
        return "2"
    if turns == -1:
        return "'"
    if turns == 1:
        return ""
    raise ValueError(f"unsupported turn amount: {turns}")


def parse_turn_suffix(suffix: str, raw: str) -> int:
    if suffix == "":
        return 1
    if suffix == "'":
        return -1
    if suffix == "2":
        return 2
    raise FormulaSyntaxError(f"invalid move token {raw!r}")


def parse_token(raw: str) -> MoveToken:
    if not raw:
        raise FormulaSyntaxError("empty move token")

    base = raw[0]
    if base in "xyz":
        return MoveToken(raw, "rotation", base, parse_turn_suffix(raw[1:], raw))

    if base in "MES":
        return MoveToken(raw, "slice", base, parse_turn_suffix(raw[1:], raw))

    if base in "URFDLB":
        wide = len(raw) >= 2 and raw[1] == "w"
        suffix = raw[2:] if wide else raw[1:]
        return MoveToken(raw, "face", base, parse_turn_suffix(suffix, raw), wide)

    if base in "urfdlb":
        return MoveToken(raw, "face", base.upper(), parse_turn_suffix(raw[1:], raw), True)

    raise FormulaSyntaxError(f"unknown move token {raw!r}")


def parse_formula(formula: str) -> list[MoveToken]:
    cleaned = clean_formula(formula)
    return [parse_token(part) for part in cleaned.split()]


class ViewOrientation:
    """Maps user-view axes to fixed cube axes."""

    def __init__(self) -> None:
        self.x_axis: Vec = (1, 0, 0)
        self.y_axis: Vec = (0, 1, 0)
        self.z_axis: Vec = (0, 0, 1)

    def map_vec(self, v: Vec) -> Vec:
        return (
            self.x_axis[0] * v[0] + self.y_axis[0] * v[1] + self.z_axis[0] * v[2],
            self.x_axis[1] * v[0] + self.y_axis[1] * v[1] + self.z_axis[1] * v[2],
            self.x_axis[2] * v[0] + self.y_axis[2] * v[1] + self.z_axis[2] * v[2],
        )

    def apply_rotation_token(self, token: MoveToken) -> None:
        axis_user = {"x": FACE_NORMALS["R"], "y": FACE_NORMALS["U"], "z": FACE_NORMALS["F"]}[
            token.base
        ]
        axis_fixed = self.map_vec(axis_user)
        self.x_axis = rotate_vec(self.x_axis, axis_fixed, token.turns)
        self.y_axis = rotate_vec(self.y_axis, axis_fixed, token.turns)
        self.z_axis = rotate_vec(self.z_axis, axis_fixed, token.turns)


def compile_formula(tokens: list[MoveToken], state: CubeState | None = None) -> list[CompiledEvent]:
    from .cube_state import CubeState
    if state is not None:
        state = state.clone()
    else:
        state = CubeState.solved()

    events: list[CompiledEvent] = []
    LOGICAL_CENTER_MAP = {
        'R': (1, 0, 0), 'L': (-1, 0, 0), 'U': (0, 1, 0), 'D': (0, -1, 0), 'F': (0, 0, 1), 'B': (0, 0, -1),
        'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1),
        'M': (-1, 0, 0), 'E': (0, -1, 0), 'S': (0, 0, 1)
    }

    for token in tokens:
        target_init_pos = LOGICAL_CENTER_MAP.get(token.base)
        if target_init_pos is None:
            raise FormulaSyntaxError(f"unsupported token base {token.base!r}")

        center_cubie = next(c for c in state.cubies if c.home_position == target_init_pos)
        cx, cy, cz = center_cubie.position
        axis = (cx, cy, cz)

        if token.kind == "rotation":
            layers = (-1, 0, 1)
            physical_turn = None
            basis_turn = PhysicalTurn(axis, layers, token.turns, token.normalized)
        elif token.kind == "slice":
            layers = (0,)
            physical_turn = PhysicalTurn(axis, layers, token.turns, token.normalized)
            basis_turn = None
        elif token.kind == "face":
            layers = (1, 0) if token.wide else (1,)
            physical_turn = PhysicalTurn(axis, layers, token.turns, token.normalized)
            basis_turn = None
        else:
            raise FormulaSyntaxError(f"unsupported token kind {token.kind!r}")

        turn_to_apply = physical_turn if physical_turn is not None else basis_turn
        if turn_to_apply is not None:
            state.apply_turn(turn_to_apply)

        events.append(CompiledEvent(token, physical_turn, basis_turn))

    return events


def state_turns(events: list[CompiledEvent]) -> list[PhysicalTurn]:
    return [event.physical_turn for event in events if event.physical_turn is not None]


def invert_turns(turns: list[PhysicalTurn]) -> list[PhysicalTurn]:
    return [turn.inverse() for turn in reversed(turns)]


def invert_tokens(tokens: list[MoveToken]) -> list[MoveToken]:
    inverted = []
    for token in reversed(tokens):
        inverted.append(
            MoveToken(
                raw=token.raw,
                kind=token.kind,
                base=token.base,
                turns=-token.turns,
                wide=token.wide,
            )
        )
    return inverted


def physical_turn_to_notation(turn: PhysicalTurn) -> str:
    suffix = turns_to_suffix(turn.turns)
    layers = tuple(sorted(turn.layers))
    if layers == (1,):
        return f"{face_from_vector(turn.axis)}{suffix}"
    if layers == (0, 1):
        return f"{face_from_vector(turn.axis)}w{suffix}"
    if layers == (0,):
        face = face_from_vector(turn.axis)
        if face in ("L", "R"):
            base = "M"
            suffix = turns_to_suffix(turn.turns if face == "L" else -turn.turns)
        elif face in ("D", "U"):
            base = "E"
            suffix = turns_to_suffix(turn.turns if face == "D" else -turn.turns)
        else:
            base = "S"
            suffix = turns_to_suffix(turn.turns if face == "F" else -turn.turns)
        return f"{base}{suffix}"
    layer_text = ",".join(str(layer) for layer in turn.layers)
    return f"{face_from_vector(turn.axis)}[{layer_text}]{suffix}"


def inverse_scramble_text(turns: list[PhysicalTurn]) -> str:
    return " ".join(physical_turn_to_notation(turn) for turn in invert_turns(turns))

