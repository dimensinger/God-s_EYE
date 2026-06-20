from __future__ import annotations

from .vectors import FACE_NORMALS

COLOR_BY_FACE = {
    "R": "red",
    "L": "orange",
    "U": "white",
    "D": "yellow",
    "F": "green",
    "B": "blue",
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

CROSS_SLOTS = ("DF", "DR", "DB", "DL")
F2L_SLOTS = {
    "DFR": "FR",
    "DRB": "RB",
    "DBL": "BL",
    "DLF": "LF",
}

SLICE_REFERENCE_FACE = {
    "M": "L",
    "E": "D",
    "S": "F",
}

ROTATION_REFERENCE_FACE = {
    "x": "R",
    "y": "U",
    "z": "F",
}

FRONT_PREFERENCE_BY_BASE_FACE = {
    "D": "F",
    "U": "F",
    "F": "U",
    "B": "U",
    "R": "U",
    "L": "U",
}

FACE_HOME_POSITIONS = {face: FACE_NORMALS[face] for face in COLOR_BY_FACE}
