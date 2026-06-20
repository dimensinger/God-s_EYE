from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

from .notation import PhysicalTurn
from .vectors import FACE_NORMALS, Vec, dot, faces_from_vector, rotate_vec, slot_vector


@dataclass
class Cubie:
    home_faces: frozenset[str]
    home_position: Vec
    position: Vec
    stickers: dict[str, Vec]

    @property
    def kind(self) -> str:
        count = len(self.home_faces)
        if count == 1:
            return "center"
        if count == 2:
            return "edge"
        return "corner"

    def clone(self) -> "Cubie":
        return Cubie(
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
        for x, y, z in product((-1, 0, 1), repeat=3):
            if (x, y, z) == (0, 0, 0):
                continue
            position = (x, y, z)
            faces = faces_from_vector(position)
            stickers = {face: FACE_NORMALS[face] for face in faces}
            cubies.append(Cubie(frozenset(faces), position, position, stickers))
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
                face: rotate_vec(axis, turn.axis, math_quarters)
                for face, axis in cubie.stickers.items()
            }

    def apply_turns(self, turns: Iterable[PhysicalTurn]) -> None:
        for turn in turns:
            self.apply_turn(turn)

    def cubie_at(self, position: Vec) -> Cubie | None:
        for cubie in self.cubies:
            if cubie.position == position:
                return cubie
        return None

    def slot_is_solved(self, fixed_faces: Iterable[str]) -> bool:
        faces = tuple(fixed_faces)
        center_positions = {}
        for face in faces:
            center_cubie = next(c for c in self.cubies if c.home_position == FACE_NORMALS[face])
            center_positions[face] = center_cubie.position
            
        target_pos = (
            sum(center_positions[face][0] for face in faces),
            sum(center_positions[face][1] for face in faces),
            sum(center_positions[face][2] for face in faces),
        )
        cubie = self.cubie_at(target_pos)
        if cubie is None or cubie.home_faces != frozenset(faces):
            return False
        return all(cubie.stickers.get(face) == center_positions[face] for face in faces)

    def movable_cubies(self) -> list[Cubie]:
        return [cubie for cubie in self.cubies if cubie.kind in ("edge", "corner")]

    def is_fully_solved(self) -> bool:
        for cubie in self.movable_cubies():
            center_positions = {}
            for face in cubie.home_faces:
                center_cubie = next(c for c in self.cubies if c.home_position == FACE_NORMALS[face])
                center_positions[face] = center_cubie.position
                
            target_pos = (
                sum(center_positions[face][0] for face in cubie.home_faces),
                sum(center_positions[face][1] for face in cubie.home_faces),
                sum(center_positions[face][2] for face in cubie.home_faces),
            )
            if cubie.position != target_pos:
                return False
            for face in cubie.home_faces:
                if cubie.stickers.get(face) != center_positions[face]:
                    return False
        return True

    def layer_is_oriented(self, top_face: str, top_normal: Vec) -> bool:
        center_cubie = next(c for c in self.cubies if c.home_position == FACE_NORMALS[top_face])
        current_top_normal = center_cubie.position
        for cubie in self.movable_cubies():
            if dot(cubie.position, current_top_normal) != 1:
                continue
            if top_face not in cubie.stickers:
                return False
            if cubie.stickers[top_face] != current_top_normal:
                return False
        return True
