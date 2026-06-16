from __future__ import annotations

from .color_scheme import AnalysisFrame

CROSS_SLOTS = ("DF", "DR", "DB", "DL")
F2L_SLOTS = {
    "DFR": "FR",
    "DRB": "RB",
    "DBL": "BL",
    "DLF": "LF",
}


def piece_label(frame: AnalysisFrame, local_slot: str) -> str:
    suffix = "棱块" if len(local_slot) == 2 else "角块"
    return f"{frame.color_label(local_slot)}{suffix}"


def f2l_label(frame: AnalysisFrame, corner_slot: str, edge_slot: str) -> str:
    return f"{piece_label(frame, corner_slot)} + {piece_label(frame, edge_slot)}"
