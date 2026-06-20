from __future__ import annotations

from dataclasses import dataclass

from .vectors import Vec


class FormulaSyntaxError(ValueError):
    pass


@dataclass(frozen=True)
class MoveToken:
    raw: str
    kind: str
    base: str
    turns: int

    @property
    def normalized(self) -> str:
        return f"{self.base}{turns_to_suffix(self.turns)}"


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
    physical_turn: PhysicalTurn

    @property
    def changes_state(self) -> bool:
        return True

    @property
    def changes_basis(self) -> bool:
        return self.token.kind == "rotation"


def clean_formula(formula: str) -> str:
    return (
        formula.replace("’", "'")
        .replace("‘", "'")
        .replace("´", "'")
        .replace("`", "'")
    )


def turns_to_suffix(turns: int) -> str:
    normalized = turns % 4
    if normalized == 0:
        return ""
    if normalized == 1:
        return ""
    if normalized == 2:
        return "2"
    if normalized == 3:
        return "'"
    raise ValueError(f"unsupported turn amount: {turns}")


def inverse_turn_amount(turns: int) -> int:
    if abs(turns) == 2:
        return 2
    return -turns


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
    suffix = raw[1:]

    if base in "RLUDFB":
        return MoveToken(raw, "face", base, parse_turn_suffix(suffix, raw))
    if base in "MES":
        return MoveToken(raw, "slice", base, parse_turn_suffix(suffix, raw))
    if base in "xyz":
        return MoveToken(raw, "rotation", base, parse_turn_suffix(suffix, raw))

    raise FormulaSyntaxError(f"unknown move token {raw!r}")


def parse_formula(formula: str) -> list[MoveToken]:
    cleaned = clean_formula(formula).strip()
    if not cleaned:
        return []
    return [parse_token(part) for part in cleaned.split()]


def invert_tokens(tokens: list[MoveToken]) -> list[MoveToken]:
    return [
        MoveToken(
            raw=token.raw,
            kind=token.kind,
            base=token.base,
            turns=inverse_turn_amount(token.turns),
        )
        for token in reversed(tokens)
    ]


def tokens_to_text(tokens: list[MoveToken]) -> str:
    return " ".join(token.normalized for token in tokens)
