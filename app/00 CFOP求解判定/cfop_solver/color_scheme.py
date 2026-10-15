from __future__ import annotations

from dataclasses import dataclass

from .vectors import FACE_NORMALS, OPPOSITE_FACE, Vec, cross, face_from_vector

COLOR_BY_FACE = {
    "U": "yellow",
    "D": "white",
    "F": "green",
    "B": "blue",
    "R": "red",
    "L": "orange",
}

FACE_BY_COLOR = {color: face for face, color in COLOR_BY_FACE.items()}

COLOR_ZH = {
    "white": "白",
    "yellow": "黄",
    "green": "绿",
    "blue": "蓝",
    "red": "红",
    "orange": "橙",
}

COLOR_ALIASES = {
    "white": "white",
    "w": "white",
    "白": "white",
    "yellow": "yellow",
    "y": "yellow",
    "黄": "yellow",
    "green": "green",
    "g": "green",
    "绿": "green",
    "blue": "blue",
    "b": "blue",
    "蓝": "blue",
    "red": "red",
    "r": "red",
    "红": "red",
    "orange": "orange",
    "o": "orange",
    "橙": "orange",
}

FRONT_PREFERENCE_BY_BASE_FACE = {
    "D": "F",
    "U": "F",
    "F": "U",
    "B": "U",
    "R": "U",
    "L": "U",
}


@dataclass(frozen=True)
class AnalysisFrame:
    base_color: str
    local_to_fixed: dict[str, str]
    local_normals: dict[str, Vec]

    @property
    def base_color_zh(self) -> str:
        return COLOR_ZH[self.base_color]

    def fixed_faces(self, local_slot: str) -> tuple[str, ...]:
        return tuple(self.local_to_fixed[face] for face in local_slot)

    def color_label(self, local_slot: str) -> str:
        return "".join(COLOR_ZH[COLOR_BY_FACE[face]] for face in self.fixed_faces(local_slot))

    def basis_summary(self) -> dict[str, str]:
        return {
            local: f"{COLOR_ZH[COLOR_BY_FACE[fixed]]}({fixed})"
            for local, fixed in self.local_to_fixed.items()
        }


def normalize_color(color: str) -> str:
    key = color.strip().lower()
    try:
        return COLOR_ALIASES[key]
    except KeyError as exc:
        raise ValueError(f"unsupported base color: {color!r}") from exc


def build_frame(base_color: str) -> AnalysisFrame:
    normalized = normalize_color(base_color)
    base_face = FACE_BY_COLOR[normalized]
    top_face = OPPOSITE_FACE[base_face]
    front_face = FRONT_PREFERENCE_BY_BASE_FACE[base_face]

    top_normal = FACE_NORMALS[top_face]
    front_normal = FACE_NORMALS[front_face]
    right_face = face_from_vector(cross(top_normal, front_normal))
    back_face = OPPOSITE_FACE[front_face]
    left_face = OPPOSITE_FACE[right_face]

    local_to_fixed = {
        "D": base_face,
        "U": top_face,
        "F": front_face,
        "B": back_face,
        "R": right_face,
        "L": left_face,
    }
    local_normals = {
        local: FACE_NORMALS[fixed] for local, fixed in local_to_fixed.items()
    }
    return AnalysisFrame(normalized, local_to_fixed, local_normals)


def all_standard_frames() -> list[AnalysisFrame]:
    return [build_frame(color) for color in COLOR_ZH]
