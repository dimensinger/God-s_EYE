from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

from .notation import PhysicalTurn
from .vectors import FACE_NORMALS, Vec, dot, faces_from_vector, rotate_vec


@dataclass
class Cubie:
    id: int
    home_faces: frozenset[str]
    home_position: Vec
    position: Vec
    stickers: dict[str, Vec]

    @property
    def kind(self) -> str:
        count = len(self.home_faces)
        if count == 0:
            return "core"
        if count == 1:
            return "center"
        if count == 2:
            return "edge"
        return "corner"

    def clone(self) -> "Cubie":
        return Cubie(
            self.id,
            self.home_faces,
            self.home_position,
            self.position,
            dict(self.stickers),
        )


class CubeState:
    def __init__(self, cubies: list[Cubie] | None = None) -> None:
        self.cubies = cubies if cubies is not None else self._solved_cubies()

    @staticmethod
    def _solved_cubies() -> list[Cubie]:
        cubies: list[Cubie] = []
        cubie_id = 0
        for x, y, z in product((-1, 0, 1), repeat=3):
            position = (x, y, z)
            faces = faces_from_vector(position)
            stickers = {face: FACE_NORMALS[face] for face in faces}
            cubies.append(Cubie(cubie_id, frozenset(faces), position, position, stickers))
            cubie_id += 1
        return cubies

    @classmethod
    def solved(cls) -> "CubeState":
        return cls()

    def clone(self) -> "CubeState":
        return CubeState([cubie.clone() for cubie in self.cubies])

    def apply_turn(self, turn: PhysicalTurn) -> None:
        math_quarters = -turn.turns
        for cubie in self.cubies:
            if dot(cubie.position, turn.axis) not in turn.layers:
                continue
            cubie.position = rotate_vec(cubie.position, turn.axis, math_quarters)
            cubie.stickers = {
                face: rotate_vec(normal, turn.axis, math_quarters)
                for face, normal in cubie.stickers.items()
            }

    def apply_turns(self, turns: Iterable[PhysicalTurn]) -> None:
        for turn in turns:
            self.apply_turn(turn)

    def cubie_at(self, position: Vec) -> Cubie | None:
        for cubie in self.cubies:
            if cubie.position == position:
                return cubie
        return None

    def center_cubie(self, face: str) -> Cubie:
        target = frozenset({face})
        for cubie in self.cubies:
            if cubie.home_faces == target:
                return cubie
        raise ValueError(f"missing center cubie for {face}")

    def center_position(self, face: str) -> Vec:
        return self.center_cubie(face).position

    def cubie_by_home_faces(self, faces: Iterable[str]) -> Cubie:
        target = frozenset(faces)
        for cubie in self.cubies:
            if cubie.home_faces == target:
                return cubie
        raise ValueError(f"missing cubie for {tuple(faces)}")

    def target_position_for_faces(self, faces: Iterable[str]) -> Vec:
        centers = [self.center_position(face) for face in faces]
        return (
            sum(center[0] for center in centers),
            sum(center[1] for center in centers),
            sum(center[2] for center in centers),
        )

    def slot_is_solved(self, fixed_faces: Iterable[str]) -> bool:
        faces = tuple(fixed_faces)
        target_pos = self.target_position_for_faces(faces)
        cubie = self.cubie_at(target_pos)
        if cubie is None or cubie.home_faces != frozenset(faces):
            return False
        return all(cubie.stickers.get(face) == self.center_position(face) for face in faces)

    def movable_cubies(self) -> list[Cubie]:
        return [cubie for cubie in self.cubies if cubie.kind in ("edge", "corner")]

    def is_fully_solved(self) -> bool:
        for cubie in self.movable_cubies():
            if cubie.position != self.target_position_for_faces(cubie.home_faces):
                return False
            for face in cubie.home_faces:
                if cubie.stickers.get(face) != self.center_position(face):
                    return False
        return True

    def layer_is_oriented(self, top_face: str) -> bool:
        current_top_normal = self.center_position(top_face)
        for cubie in self.movable_cubies():
            if dot(cubie.position, current_top_normal) != 1:
                continue
            if top_face not in cubie.stickers:
                return False
            if cubie.stickers[top_face] != current_top_normal:
                return False
        return True
