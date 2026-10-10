"""Build the fixed-size, 5–20 cube-side evaluation set from the real error bank.

The source 500-frame generator is reused for its full-frame pixel residuals,
joint missing/extra counts, confidence values, and ROI detector errors.
The optional focal-length experiment is a pixel-scale hypothesis, not a
measurement of the real cameras.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from core.metrics.facelet_geometry import render_facelet_regions
from core.utils.cube_model import CENTERS_3D, CORNERS_3D_BASE, HALF, get_dynamic_corners
from tools.a192_pose_iou_validation.scene_generator import (
    _AXIS_INDEX, _axis_rotation, _build_mesh, _project_bbox,
)
from tools.pose_joint_error import generate_realistic_joint_error_500 as source
from tools.pose_mixed_joint.perspective_generator import (
    corrected_generator_visibility, visible_points_perspective,
)
from tools.top64_uniform_error.generator_adapter import (
    generate_scene_unfiltered as original_generate_scene,
    scene_to_gt as original_scene_to_gt,
)


HERE = Path(__file__).resolve().parents[2]
DEFAULT_OUT = HERE / "inputs" / "standard500_d5_20_57mm"
CUBE_SIDE_MM = 57.0
MODEL_SIDE_UNITS = 3.0
COUNT = 500
DISTANCE_MIN_SIDES = 5.0
DISTANCE_MAX_SIDES = 20.0
BASE_FOCAL_PX = 390.0


def distances_by_frame(count: int, seed: int) -> np.ndarray:
    """Randomized log strata give even coverage in each doubling of distance."""
    rng = np.random.default_rng(seed)
    strata = rng.permutation(count)
    u = (strata + rng.random(count)) / count
    return np.exp(
        np.log(DISTANCE_MIN_SIDES)
        + u * np.log(DISTANCE_MAX_SIDES / DISTANCE_MIN_SIDES)
    )


def at_distance(scene, distance_sides: float, focal_px: float = BASE_FOCAL_PX):
    K = np.asarray(scene.K, np.float64).copy()
    base_focal = float(K[0, 0])
    K[0, 0] = K[1, 1] = focal_px
    old_t = np.asarray(scene.tvec_gt, np.float64).reshape(3).copy()
    # Keep the cube's approximate image-center offset when changing focal length.
    old_t[:2] *= base_focal / focal_px
    t = old_t * (distance_sides * MODEL_SIDE_UNITS / np.linalg.norm(old_t))
    mesh = _build_mesh(scene.axis, scene.theta1_deg, scene.theta2_deg)
    bounds = _project_bbox(mesh, scene.rvec_gt, t, K)
    bbox = (
        int(round(bounds[0])), int(round(bounds[1])),
        int(round(bounds[2] - bounds[0])), int(round(bounds[3] - bounds[1])),
    )
    if bbox[2] <= 0 or bbox[3] <= 0:
        raise ValueError(f"degenerate projected bbox at {distance_sides} sides")

    cubie_xyz = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)))
    centers = CENTERS_3D.astype(np.float64)
    center_normals = (centers / HALF)[:, None, :]
    center_owners = np.asarray([
        np.flatnonzero(np.all(cubie_xyz == np.sign(p / HALF), axis=1))[0]
        for p in centers
    ], np.int32)
    corners = get_dynamic_corners(
        scene.axis or "x", scene.theta1_deg, scene.theta2_deg,
    ).astype(np.float64)
    corner_normals = np.zeros((8, 3, 3), np.float64)
    for i, point in enumerate(CORNERS_3D_BASE):
        signs = np.sign(point).astype(np.int8)
        turn = np.eye(3, dtype=np.float64)
        if scene.axis is not None:
            layer = int(signs[_AXIS_INDEX[scene.axis]])
            if layer == 1:
                turn = _axis_rotation(scene.axis, -math.radians(scene.theta1_deg))
            elif layer == -1:
                turn = _axis_rotation(scene.axis, math.radians(scene.theta2_deg))
        corner_normals[i] = np.diag(signs.astype(np.float64)) @ turn.T
    corner_owners = np.asarray([
        np.flatnonzero(np.all(cubie_xyz == np.sign(p), axis=1))[0]
        for p in CORNERS_3D_BASE
    ], np.int32)
    cv = visible_points_perspective(
        centers, center_normals, center_owners, mesh,
        scene.rvec_gt, t, K, scene.width, scene.height,
    )
    vv = visible_points_perspective(
        corners, corner_normals, corner_owners, mesh,
        scene.rvec_gt, t, K, scene.width, scene.height,
    )
    R = cv2.Rodrigues(scene.rvec_gt)[0]
    render = render_facelet_regions(
        scene.gt_geometry, camera_matrix=K,
        rotation_model_to_camera=R, translation_model_to_camera=t,
        image_size=(scene.width, scene.height),
    )
    if render.status.value != "OK" or not render.visible_physical_ids:
        raise ValueError(f"render failed at {distance_sides} sides")
    return replace(
        scene, K=K, tvec_gt=t, cube_bbox=bbox,
        centers_xy=cv2.projectPoints(
            centers, scene.rvec_gt, t, K, None,
        )[0].reshape(-1, 2),
        corners_xy=cv2.projectPoints(
            corners, scene.rvec_gt, t, K, None,
        )[0].reshape(-1, 2),
        gt_visible_center_mask=cv, gt_visible_corner_mask=vv,
        gt_render=render,
    )


def rewrite_keys(path: Path, prefix: str) -> None:
    lines = []
    for row in source.read_jsonl(path):
        row["frame_key"] = row["frame_key"].replace(
            "realistic_joint500:", prefix,
        )
        lines.append(row)
    source.write_jsonl(path, lines)


def audit(out: Path, requested: np.ndarray, focal_px: float = BASE_FOCAL_PX) -> None:
    gt = source.read_jsonl(out / "hidden_gt.jsonl")
    obs = source.read_jsonl(out / "observations.jsonl")
    lineage = source.read_jsonl(out / "error_lineage.jsonl")
    assert len(gt) == len(obs) == len(lineage) == COUNT
    keys = [r["frame_key"] for r in gt]
    assert len(set(keys)) == COUNT
    assert keys == [r["frame_key"] for r in obs]
    assert keys == [r["frame_key"] for r in lineage]
    d = np.asarray([
        np.linalg.norm(r["scene"]["tvec_gt"]) / MODEL_SIDE_UNITS
        for r in gt
    ])
    assert np.allclose(d, requested, rtol=0, atol=1e-10)
    assert np.all((d >= DISTANCE_MIN_SIDES) & (d <= DISTANCE_MAX_SIDES))
    assert all(r["scene"]["cube_side_mm"] == CUBE_SIDE_MM for r in gt)
    assert all(np.isclose(r["scene"]["K"][0][0], focal_px) and
               np.isclose(r["scene"]["K"][1][1], focal_px) for r in gt)
    assert all(np.allclose(
        r["scene"]["tvec_gt_mm"],
        np.asarray(r["scene"]["tvec_gt"]) * CUBE_SIDE_MM / MODEL_SIDE_UNITS,
        rtol=0, atol=1e-10,
    ) for r in gt)
    reprojection_max = 0.0
    for record in gt:
        scene = record["scene"]
        centers_px = cv2.projectPoints(
            CENTERS_3D.astype(float),
            np.asarray(scene["rvec_gt"], float),
            np.asarray(scene["tvec_gt"], float),
            np.asarray(scene["K"], float), None,
        )[0].reshape(-1, 2)
        reprojection_max = max(reprojection_max, float(np.max(np.abs(
            centers_px - np.asarray(scene["centers_xy"], float),
        ))))
    assert reprojection_max < 1e-8
    bbox_short = np.asarray([
        min(r["scene"]["cube_bbox"][2:]) for r in gt
    ])
    outside_image = 0
    for record in gt:
        scene = record["scene"]
        x, y, w, h = scene["cube_bbox"]
        outside_image += int(
            x < 0 or y < 0 or x + w > scene["width"] or y + h > scene["height"]
        )
    count_by_band = {
        "5-10": int(np.sum((d >= 5) & (d < 10))),
        "10-20": int(np.sum((d >= 10) & (d <= 20))),
    }
    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    stats = {
        "count": COUNT,
        "distance_sides": {
            "minimum": float(d.min()), "median": float(np.median(d)),
            "p95": float(np.percentile(d, 95)), "maximum": float(d.max()),
            "bands": count_by_band,
        },
        "distance_m": [float(d.min() * 0.057), float(d.max() * 0.057)],
        "cube_side_mm": CUBE_SIDE_MM,
        "assumed_focal_px": focal_px,
        "focal_provenance": "synthetic image-scale assumption, not a measured real-camera calibration",
        "model_side_units": MODEL_SIDE_UNITS,
        "bbox_short_side_px": {
            "minimum": int(bbox_short.min()),
            "median": float(np.median(bbox_short)),
            "p95": float(np.percentile(bbox_short, 95)),
            "below_16_px": int(np.sum(bbox_short < 16)),
            "below_32_px": int(np.sum(bbox_short < 32)),
            "partly_outside_image": int(outside_image),
        },
        "five_pixel_error_rates": comparison["generated_5px"],
        "pixel_residuals": comparison["generated_epe_px"],
        "visibility_correction": "camera-to-point-facing plus cubie occlusion",
        "maximum_center_reprojection_difference_px": reprojection_max,
    }
    source.write_json(out / "DISTANCE_AUDIT.json", stats)
    report = [
        "# 标准三阶魔方 5–20 边长距离：500 帧固定测试集",
        "",
        "这份数据只包含模拟几何、姿态真值、关键点和外框观测，没有真实 RGB 图像。",
        "魔方外边长统一设为 57 mm（每层对应 19 mm）；求解器内部仍用边长 3 的单位模型。",
        f"模拟相机焦距为 {focal_px:.1f} px；若不是 390 px，此数值只是配平像素尺度的假设，不能当成真实相机标定。",
        "相机到魔方中心的距离在 5–20 个外边长之间，即约 0.285–1.14 m。",
        "500 个距离按对数分层抽取，两个倍增区间各占一半；其他姿态和转层角从旧几何生成器抽取。",
        "关键点像素误差、漏点、误点和定位框误差由此前的 3059 张真实图像统计迁移。",
        "生成时重新计算投影和自身遮挡后的可见点。",
        "",
        "| 距离（边长） | 帧数 |",
        "|---|---:|",
        *[f"| {k} | {v} |" for k, v in count_by_band.items()],
        "",
        f"外框较短边中位数 {np.median(bbox_short):.1f} px；小于 16 px 的帧数 {np.sum(bbox_short < 16)}。",
        f"有 {outside_image} 帧的完整投影外框延伸到画面外，相关观测点仍按画面可见性处理。",
        (f"最小的魔方外框较短边只有 {bbox_short.min()} px；这份数据适合检验几何求解对距离和像素误差的敏感性。"
         if focal_px == BASE_FOCAL_PX else
         "本次仅按真实人工框的大小选择假设焦距；每帧真实相机焦距及深度尚无真值，不能称为实拍几何匹配。"),
        "模型在对应像素尺度上的实际漏检、误检表现仍需真实图像验证。",
        "",
        "三个主文件按相同 frame_key 一一对应；评估时不应向求解器输入 hidden_gt.jsonl。",
        "几何及误差抽取种子和数据来源见 config.json；逐点误差来源见 error_lineage.jsonl。",
        "误差统计见 comparison.json，距离和物理尺寸检查见 DISTANCE_AUDIT.json。",
        "57 mm 尺寸依据：https://www.megahouse.co.jp/megatoy/products/item/3745/",
    ]
    report_text = "\n".join(report) + "\n"
    (out / "README.md").write_text(report_text, encoding="utf-8")
    (out / "REPORT.md").write_text(report_text, encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--geometry-seed", type=int, default=2026092705)
    parser.add_argument("--error-seed", type=int, default=2026092715)
    parser.add_argument("--distance-seed", type=int, default=2026092737)
    parser.add_argument("--focal-px", type=float, default=BASE_FOCAL_PX)
    args = parser.parse_args()
    if not np.isfinite(args.focal_px) or args.focal_px <= 0:
        raise ValueError("focal-px must be positive and finite")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"refusing to overwrite dataset: {args.out}")
    requested = distances_by_frame(COUNT, args.distance_seed)
    index = 0

    def generate(scene_id, seed):
        nonlocal index
        assert scene_id == index
        with corrected_generator_visibility():
            original, meta = original_generate_scene(scene_id, seed)
        result = at_distance(original, float(requested[index]), args.focal_px)
        index += 1
        return result, {**meta, "distance_sides": float(requested[scene_id])}

    def gt_record(scene):
        record = original_scene_to_gt(scene)
        record["cube_side_mm"] = CUBE_SIDE_MM
        record["canonical_cube_side_units"] = MODEL_SIDE_UNITS
        record["tvec_gt_mm"] = (
            np.asarray(scene.tvec_gt, float) * (CUBE_SIDE_MM / MODEL_SIDE_UNITS)
        ).tolist()
        return record

    saved_generate, saved_gt, saved_argv = (
        source.generate_scene_unfiltered, source.scene_to_gt, sys.argv,
    )
    try:
        source.generate_scene_unfiltered = generate
        source.scene_to_gt = gt_record
        sys.argv = [
            "generate_realistic_joint_error_500", "--count", str(COUNT),
            "--geometry-seed", str(args.geometry_seed),
            "--error-seed", str(args.error_seed),
            "--out", str(args.out),
        ]
        source.main()
    finally:
        source.generate_scene_unfiltered = saved_generate
        source.scene_to_gt = saved_gt
        sys.argv = saved_argv
    assert index == COUNT

    key_prefix = ("distance5_20_joint500:" if args.focal_px == BASE_FOCAL_PX
                  else f"distance5_20_f{args.focal_px:g}_joint500:")
    for name in ("hidden_gt.jsonl", "observations.jsonl", "error_lineage.jsonl"):
        rewrite_keys(args.out / name, key_prefix)
    config_path = args.out / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update({
        "schema": "real3059-joint-error-simulation-distance5-20-v1",
        "physical_cube_side_mm": CUBE_SIDE_MM,
        "model_cube_side_units": MODEL_SIDE_UNITS,
        "distance_sides": [DISTANCE_MIN_SIDES, DISTANCE_MAX_SIDES],
        "distance_sampling": "randomized-log-stratified",
        "distance_seed": args.distance_seed,
        "assumed_focal_px": args.focal_px,
        "focal_provenance": "synthetic image-scale hypothesis; not measured in real 3059 images",
        "visibility_method": "perspective-facing and self-occlusion",
        "source_generator": str(Path(source.__file__).resolve()),
    })
    source.write_json(config_path, config)
    audit(args.out, requested, args.focal_px)


if __name__ == "__main__":
    main()
