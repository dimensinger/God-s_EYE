"""通用工具模块: 不依赖具体管线模块, 供 A/B/C/D 各模块复用。"""

from core.shared.mask_refiner import refine_cube_mask
from core.shared.cube_model import (
    CENTERS_3D,
    CORNERS_3D_BASE,
    CORNER_NAMES,
    FACE_NORMALS,
    FACE_ID_TO_LETTER,
    LETTER_TO_FACE_ID,
    FACELET_TO_FACE,
    LAYER_FACELETS,
    AXIS_MAP,
    BASE_POSITIONS,
    BASE_UV_AXES,
    HALF,
    rotate_x,
    rotate_y,
    rotate_z,
    camera_matrix,
    calculate_keypoints,
    get_dynamic_corners,
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    facelet_outward_normals_with_morphology,
    get_facelet_polygon_3d,
    project_facelet_polygon,
    visible_faces,
    model_edges_3d,
)

__all__ = [
    "VideoReader",
    "refine_cube_mask",
    # 常量
    "CENTERS_3D",
    "CORNERS_3D_BASE",
    "CORNER_NAMES",
    "FACE_NORMALS",
    "FACE_ID_TO_LETTER",
    "LETTER_TO_FACE_ID",
    "FACELET_TO_FACE",
    "LAYER_FACELETS",
    "AXIS_MAP",
    "BASE_POSITIONS",
    "BASE_UV_AXES",
    "HALF",
    # 函数
    "rotate_x",
    "rotate_y",
    "rotate_z",
    "camera_matrix",
    "calculate_keypoints",
    "get_dynamic_corners",
    "facelet_positions_with_morphology",
    "facelet_uv_axes_with_morphology",
    "facelet_outward_normals_with_morphology",
    "get_facelet_polygon_3d",
    "project_facelet_polygon",
    "visible_faces",
    "model_edges_3d",
]


def __getattr__(name: str):
    """按需加载带 PyAV 依赖的视频读取器。"""
    if name == "VideoReader":
        from core.shared.video_reader import VideoReader
        return VideoReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# 该工具在部分开发分支才存在；避免一个可选符号阻断其余几何工具的干净导入。
try:
    from core.shared.cube_model import compute_unreliable_layers
except ImportError:
    pass
else:
    __all__.append("compute_unreliable_layers")
