"""生产姿态入口；旧类名保留兼容，默认已替换为Top16解算器。"""
from .top16_solver import Top16GeometrySolver

PnPGeometrySolver = Top16GeometrySolver

__all__ = ["Top16GeometrySolver", "PnPGeometrySolver"]
