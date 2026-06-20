from __future__ import annotations

from typing import Iterable

Vec = tuple[int, int, int]

FACE_NORMALS: dict[str, Vec] = {
    "R": (1, 0, 0),
    "L": (-1, 0, 0),
    "U": (0, 1, 0),
    "D": (0, -1, 0),
    "F": (0, 0, 1),
    "B": (0, 0, -1),
}

FACE_ORDER = ("U", "D", "F", "B", "R", "L")
VECTOR_TO_FACE = {normal: face for face, normal in FACE_NORMALS.items()}

OPPOSITE_FACE = {
    "U": "D",
    "D": "U",
    "F": "B",
    "B": "F",
    "R": "L",
    "L": "R",
}


def add_vec(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def dot(a: Vec, b: Vec) -> int:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def face_from_vector(v: Vec) -> str:
    try:
        return VECTOR_TO_FACE[v]
    except KeyError as exc:
        raise ValueError(f"not a face normal: {v}") from exc


def faces_from_vector(v: Vec) -> tuple[str, ...]:
    faces: list[str] = []
    if v[1] == 1:
        faces.append("U")
    elif v[1] == -1:
        faces.append("D")
    if v[2] == 1:
        faces.append("F")
    elif v[2] == -1:
        faces.append("B")
    if v[0] == 1:
        faces.append("R")
    elif v[0] == -1:
        faces.append("L")
    return tuple(faces)


def slot_vector(faces: Iterable[str]) -> Vec:
    out = (0, 0, 0)
    for face in faces:
        out = add_vec(out, FACE_NORMALS[face])
    return out


def rotate_vec(v: Vec, axis: Vec, quarter_turns: int) -> Vec:
    """Rotate exactly by quarter turns around a signed unit axis.

    `quarter_turns` follows the right-hand rule for the given signed axis.
    The cube move resolver converts notation turns into this math direction.
    """

    if axis not in VECTOR_TO_FACE:
        raise ValueError(f"axis must be a signed unit vector: {axis}")

    axis_index = next(i for i, value in enumerate(axis) if value)
    axis_sign = axis[axis_index]
    k = (quarter_turns * axis_sign) % 4

    x, y, z = v
    if k == 0:
        return v
    if axis_index == 0:
        if k == 1:
            return (x, -z, y)
        if k == 2:
            return (x, -y, -z)
        return (x, z, -y)
    if axis_index == 1:
        if k == 1:
            return (z, y, -x)
        if k == 2:
            return (-x, y, -z)
        return (-z, y, x)
    if k == 1:
        return (-y, x, z)
    if k == 2:
        return (-x, -y, z)
    return (y, -x, z)
