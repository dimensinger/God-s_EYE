from __future__ import annotations

from .frame import AnalysisFrame


def piece_label(frame: AnalysisFrame, local_slot: str) -> str:
    suffix = "棱块" if len(local_slot) == 2 else "角块"
    return f"{frame.color_label(local_slot)}{suffix}"


def f2l_label(frame: AnalysisFrame, corner_slot: str, edge_slot: str) -> str:
    return f"{piece_label(frame, corner_slot)} + {piece_label(frame, edge_slot)}"
