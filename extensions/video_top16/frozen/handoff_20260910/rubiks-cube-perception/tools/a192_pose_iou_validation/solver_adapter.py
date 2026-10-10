"""Adapters for the production pose solvers used by the propagation study."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

try:
    from core.modules.geometry_pnp import solve_pose_v1
    from core.modules.geometry_pnp_color import solve_pose_color_aware
except ModuleNotFoundError as exc:
    # The study is allowed to run in the lightweight perception venv, where
    # numba is absent.  These three production helpers are numerically plain
    # Python kernels; an identity decorator preserves the exact formulas and
    # leaves the production module untouched.
    if exc.name != "numba":
        raise
    import sys
    import types
    sys.modules["numba"] = types.SimpleNamespace(jit=lambda *args, **kwargs: (lambda fn: fn))
    from core.modules.geometry_pnp import solve_pose_v1
    from core.modules.geometry_pnp_color import solve_pose_color_aware

from .inject_errors import InjectedObservation, PointObservation
from .scene_generator import Scene


@dataclass(frozen=True)
class SolveResult:
    solver: str
    fp_policy: str
    success: bool
    output: dict
    centers_used: int
    vertices_used: int
    center_fp_used: int
    vertex_fp_used: int
    out_of_frame_rejected: int = 0


def _in_frame(point: PointObservation, scene: Scene) -> bool:
    x, y = np.asarray(point.xy, dtype=np.float64).reshape(2)
    return bool(np.isfinite(x) and np.isfinite(y) and
                0.0 <= x < scene.width and 0.0 <= y < scene.height)


def _arrays(observation: InjectedObservation, scene: Scene, fp_policy: str) -> tuple[np.ndarray, np.ndarray]:
    centers = [p for p in observation.centers if _in_frame(p, scene)]
    if fp_policy == "center_fp_optimistic":
        centers = [p for p in centers if not p.is_false_positive]
    elif fp_policy == "center_fp_stress":
        # The caller resolves identities below; this policy keeps FP positions
        # in the anonymous array for the v1 track, while the color-aware track
        # handles the deterministic physical-ID assignment in solve().
        pass
    center_xy = np.asarray([p.xy for p in centers], dtype=np.float64).reshape(-1, 2)
    vertex_xy = np.asarray(
        [p.xy for p in observation.vertices if _in_frame(p, scene)],
        dtype=np.float64,
    ).reshape(-1, 2)
    return center_xy, vertex_xy


def _stress_center_mapping(observation: InjectedObservation, scene: Scene) -> dict[int, np.ndarray]:
    true = [p for p in observation.centers
            if not p.is_false_positive and _in_frame(p, scene)]
    false = [p for p in observation.centers
             if p.is_false_positive and _in_frame(p, scene)]
    mapping = {int(p.source_id): p.xy.copy() for p in true if p.source_id is not None}
    visible = set(int(i) for i in np.flatnonzero(scene.gt_visible_center_mask))
    occupied = set(mapping) & visible
    # Assign each FP to the nearest known GT center in image space. If its
    # target is occupied, replace that target only when it is closer than the
    # current detection, making the stress rule deterministic and observable.
    projected = scene.centers_xy
    for fp in false:
        distances = np.linalg.norm(projected - fp.xy.reshape(1, 2), axis=1)
        order = [int(i) for i in np.argsort(distances, kind="stable") if int(i) in visible]
        if not order:
            continue
        target = next((i for i in order if i not in occupied), order[0])
        mapping[target] = fp.xy.copy()
        occupied.add(target)
    return mapping


def solve_observation(scene: Scene, observation: InjectedObservation,
                      solver: str = "color_oracle_id",
                      fp_policy: str = "center_fp_optimistic") -> SolveResult:
    if solver not in {"color_oracle_id", "anonymous_v1"}:
        raise ValueError(solver)
    centers, vertices = _arrays(observation, scene, fp_policy)
    empty_edges = np.empty((0, 4), dtype=np.float64)
    empty_buckets = np.empty((0,), dtype=np.int32)
    if solver == "anonymous_v1":
        try:
            output = solve_pose_v1(
                centers if len(centers) else None,
                vertices if len(vertices) else None,
                empty_edges, empty_buckets, scene.cube_bbox, scene.K,
                n_candidates=40, top_k=4, max_nfev=50,
            )
        except Exception as exc:
            output = {"error": f"{type(exc).__name__}:{exc}"}
    else:
        if fp_policy == "center_fp_stress":
            centers_dict = _stress_center_mapping(observation, scene)
        else:
            centers_dict = {
                int(p.source_id): p.xy.copy()
                for p in observation.centers
                if not p.is_false_positive and p.source_id is not None
            }
        try:
            output = solve_pose_color_aware(
                centers if len(centers) else None,
                vertices if len(vertices) else None,
                empty_edges, empty_buckets, scene.cube_bbox,
                np.zeros((scene.height, scene.width, 3), dtype=np.uint8),
                scene.K,
                max_nfev=50,
                parallel_axes=False,
                override_centers_dict=centers_dict,
            )
        except Exception as exc:
            output = {"error": f"{type(exc).__name__}:{exc}"}
    rvec = output.get("rvec") if isinstance(output, dict) else None
    success = bool(rvec is not None and output.get("tvec") is not None and
                   output.get("axis") in (None, "zero", "x", "y", "z") and
                   np.all(np.isfinite(np.asarray(rvec))) and
                   np.all(np.isfinite(np.asarray(output.get("tvec")))) and
                   float(np.asarray(output["tvec"]).reshape(-1)[2]) > 0.0)
    return SolveResult(
        solver=solver, fp_policy=fp_policy, success=success, output=output,
        centers_used=len(centers), vertices_used=len(vertices),
        center_fp_used=sum(p.is_false_positive and _in_frame(p, scene)
                           for p in observation.centers)
        if fp_policy == "center_fp_stress" else 0,
        vertex_fp_used=sum(p.is_false_positive and _in_frame(p, scene)
                           for p in observation.vertices),
        out_of_frame_rejected=sum(not _in_frame(p, scene)
                                  for p in (*observation.centers, *observation.vertices)),
    )
