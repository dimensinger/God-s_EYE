"""重写期间必须保持的跨模块契约。"""

from dataclasses import fields
import inspect
import unittest

import numpy as np

from core.pipeline.interfaces import (
    BaseBitboardSynthesizer,
    BaseDetector,
    BaseGeometrySolver,
    BaseHandSegmenter,
)
from core.pipeline.observation import FrameObservation
from core.shared.cube_model import (
    AXIS_MAP,
    BASE_POSITIONS,
    BASE_UV_AXES,
    CENTERS_3D,
    CORNERS_3D_BASE,
    FACELET_TO_FACE,
    FACE_NORMALS,
    LAYER_FACELETS,
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    get_dynamic_corners,
)


class ContractTests(unittest.TestCase):
    def test_frame_observation_required_bus_fields_are_stable(self):
        names = {field.name for field in fields(FrameObservation)}
        required = {
            "frame_id", "image_bgr", "image_gray",
            "cube_bbox", "centers_2d", "corners_2d",
            "hand_mask", "cube_mask",
            "rvec", "tvec", "axis", "theta1_deg", "theta2_deg",
            "colors_array", "cube_state",
        }
        self.assertLessEqual(required, names)
        image = np.zeros((4, 5, 3), dtype=np.uint8)
        observation = FrameObservation(7, image, image[:, :, 0])
        self.assertEqual(observation.frame_id, 7)
        self.assertIsNone(observation.rvec)
        self.assertIsNone(observation.colors_array)

    def test_module_process_signatures_are_stable(self):
        expected = {
            BaseDetector: ["self", "obs", "raw_labels"],
            BaseHandSegmenter: ["self", "obs"],
            BaseGeometrySolver: ["self", "obs"],
            BaseBitboardSynthesizer: ["self", "obs"],
        }
        for interface, parameter_names in expected.items():
            self.assertEqual(interface.__abstractmethods__, {"process"})
            self.assertEqual(
                list(inspect.signature(interface.process).parameters), parameter_names
            )

    def test_shared_cube_geometry_and_facelet_order_are_stable(self):
        self.assertEqual(CENTERS_3D.shape, (6, 3))
        self.assertEqual(CORNERS_3D_BASE.shape, (8, 3))
        self.assertEqual(BASE_POSITIONS.shape, (54, 3))
        self.assertEqual(BASE_UV_AXES.shape, (54, 2, 3))
        self.assertEqual(set(AXIS_MAP), {"x", "y", "z"})
        self.assertEqual(len(FACELET_TO_FACE), 54)
        self.assertEqual(set(FACE_NORMALS), {"U", "D", "L", "R", "F", "B"})
        self.assertTrue(
            all(list(FACELET_TO_FACE.values()).count(face) == 9 for face in FACE_NORMALS)
        )
        self.assertEqual(set(LAYER_FACELETS), {"U", "D", "L", "R", "F", "B"})

    def test_zero_morphology_is_static_geometry_identity(self):
        for axis in ("x", "y", "z"):
            np.testing.assert_allclose(get_dynamic_corners(axis, 0.0, 0.0), CORNERS_3D_BASE)
            np.testing.assert_allclose(
                facelet_positions_with_morphology(axis, 0.0, 0.0), BASE_POSITIONS
            )
            np.testing.assert_allclose(
                facelet_uv_axes_with_morphology(axis, 0.0, 0.0), BASE_UV_AXES
            )


if __name__ == "__main__":
    unittest.main()
