"""通用工具模块: 不依赖具体管线模块, 供 A/B/C/D 各模块复用。"""

from typing import TYPE_CHECKING

from core.utils.mask_refiner import refine_cube_mask
from core.utils.cube_model import (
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
    FACELET_LAYOUT_VERSION,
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

if TYPE_CHECKING:
    from core.utils.video_reader import VideoReader


def __getattr__(name: str):
    """Load optional video I/O only when the public symbol is requested.

    Geometry and pose consumers do not require PyAV.  Caching the resolved
    class in this module preserves the existing ``from core.utils import
    VideoReader`` interface for callers that do use video I/O.
    """

    if name == "VideoReader":
        from core.utils.video_reader import VideoReader

        globals()[name] = VideoReader
        return VideoReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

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
    "FACELET_LAYOUT_VERSION",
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

# 该工具在部分开发分支才存在；避免一个可选符号阻断其余几何工具的干净导入。
try:
    from core.utils.cube_model import compute_unreliable_layers
except ImportError:
    pass
else:
    __all__.append("compute_unreliable_layers")
