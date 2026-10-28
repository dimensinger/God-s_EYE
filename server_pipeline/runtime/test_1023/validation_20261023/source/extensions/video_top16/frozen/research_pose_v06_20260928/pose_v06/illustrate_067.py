"""Six-panel illustration of the completed, unselected v0.6.7 experiment.

Run with the PYTHONPATH and interpreter from run_067.cmd. This figure uses
development frame 0018, actual lookup starts/model proposals/final candidates.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
import numpy as np
from PIL import Image

from tools.a192_pose_iou_validation.scene_generator import _build_mesh
from tools.pose_speedup_v041.geometry import anchors, normalize_rays, to_camera
from tools.pose_speedup_v041.refine import input_points
from tools.pose_speedup_v05.baseline import canonical_reference_input
from modules.v057.composition import select_composed
from .composition_066 import OPTIONS
from .pipeline_067 import Pipeline
from .intrinsics_adapter import reference_observation


WORK = Path(__file__).resolve().parents[1]
GODSEYE = WORK.parent
DATA = GODSEYE / "research_pose_v041_20260927/inputs/size_trial500_d5_20_57mm_f1920"
ROW = WORK / "artifacts/067/eval/dev100_pass1/rows/00018.json"
OUT = WORK / "artifacts/067/figures/pipeline_illustration"
FACES = np.array(((4, 5, 7, 6), (0, 2, 3, 1), (2, 6, 7, 3),
                  (0, 1, 5, 4), (1, 3, 7, 5), (0, 4, 6, 2)))


def read_line(path: Path, index: int) -> dict:
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if i == index:
                return json.loads(line)
    raise IndexError(index)


def mesh_camera(q: np.ndarray) -> np.ndarray:
    mesh = _build_mesh("z", *np.degrees(q[6:8]))
    return mesh.vertices @ cv2.Rodrigues(np.asarray(q[:3]))[0].T + q[3:6]


def polygons(q: np.ndarray, K: np.ndarray):
    blocks = mesh_camera(q).reshape(27, 8, 3)
    faces = []
    for block in blocks:
        center = block.mean(axis=0)
        for ids in FACES:
            face = block[ids]
            mid = face.mean(axis=0)
            normal = np.cross(face[1] - face[0], face[2] - face[1])
            if normal @ (mid - center) < 0:
                normal = -normal
            normal /= np.linalg.norm(normal)
            if normal @ mid >= 0:
                continue
            h = face @ K.T
            faces.append((mid[2], h[:, :2] / h[:, 2, None], abs(normal[2])))
    return sorted(faces, key=lambda row: -row[0])


def setup(ax, limits):
    ax.set_xlim(*limits[:2])
    ax.set_ylim(limits[3], limits[2])
    ax.set_aspect("equal")
    ax.set_axis_off()


def observed(ax, data, large=False):
    for kind, marker, color in ((0, "^", "#56368C"), (1, "o", "#007F66")):
        xy = data["xy"][data["kind"] == kind]
        if len(xy):
            ax.scatter(xy[:, 0], xy[:, 1], s=90 if large else 20,
                       marker=marker, facecolors="none", edgecolors=color,
                       linewidths=1.6 if large else .85, zorder=5)


def draw(ax, q, K, limits, color, data=None, large=False):
    setup(ax, limits)
    base = np.array(to_rgb(color))
    for _, xy, light in polygons(q, K):
        fill = 1 - (1 - base) * (.10 + .17 * light)
        ax.add_patch(Polygon(xy, facecolor=fill, edgecolor=color,
                             lw=.75 if large else .52, joinstyle="round"))
    if data is not None:
        observed(ax, data, large)


def to_state(item):
    return np.r_[item["rvec"], item["tvec"],
                 np.deg2rad([item["theta1_deg"], item["theta2_deg"]])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = 18
    observation = read_line(DATA / "observations.jsonl", frame)
    archived = json.loads(ROW.read_text(encoding="utf-8"))
    assert observation["frame_key"] == archived["frame_key"]
    pipe = Pipeline.from_files(WORK / "artifacts/066/final_config.json",
                               WORK / "artifacts/067/model/best.pt", passes=1)
    current = canonical_reference_input(reference_observation(observation))
    data, status = input_points(current)
    assert data is not None and status != "NO_OBSERVATIONS"
    starts, selection = select_composed(current, pipe.context, OPTIONS, index=pipe.index)
    assert len(starts) == 16 and selection["pool"] == 4096
    proposals, counts, _ = pipe._suggest(starts, data)
    assert counts["accepted"] == archived["prediction"]["model_counts"]["accepted"]
    replay, _, _ = pipe.infer(observation)
    assert len(replay["candidates"]) == len(archived["prediction"]["candidates"]) == 16
    assert np.allclose([to_state(c) for c in replay["candidates"]],
                       [to_state(c) for c in archived["prediction"]["candidates"]],
                       atol=1e-7)

    K, roi = data["K"], data["roi"]
    anchor = anchors(roi)[0]
    extent = max(roi[2] - roi[0], roi[3] - roi[1]) * 1.22
    limits = [anchor[0]-extent/2, anchor[0]+extent/2,
              anchor[1]-extent/2, anchor[1]+extent/2]
    normalized = normalize_rays(data["xy"], anchor, K)
    pool, _ = pipe.index.query(normalized, data["kind"], K[0, 0], 4096)
    assert len(pool) == 4096
    pool_ids = [int(pool[i][1]) for i in np.linspace(0, 4095, 9).round().astype(int)]
    pool_states = [to_camera(pipe.index.core[i], anchor, K) for i in pool_ids]
    library_ids = [int(i) for i in np.linspace(0, len(pipe.index.core)-1, 16).round()]
    library_states = [to_camera(pipe.index.core[i], anchor, K) for i in library_ids]
    # These are displayed examples; the index used the full 294,912-template library.
    uv = []
    for q in library_states:
        cam = mesh_camera(q)
        h = cam @ K.T
        uv.append(h[:, :2] / h[:, 2, None])
    span = np.max(np.abs(np.vstack(uv) - anchor)) * 2.15
    lib_limits = [anchor[0]-span/2, anchor[0]+span/2,
                  anchor[1]-span/2, anchor[1]+span/2]
    changed = [i for i in range(16) if not np.allclose(starts[i], proposals[i])]
    assert len(changed) == counts["accepted"] and changed
    final_parents = {int(c["parent_index"]) for c in replay["candidates"]}
    sample_parent = next((i for i in changed if i in final_parents), changed[0])
    final_match = next((c for c in replay["candidates"]
                        if int(c["parent_index"]) == sample_parent),
                       replay["candidates"][0])
    outputs = [to_state(c) for c in replay["candidates"]]

    with plt.rc_context({"axes.linewidth": .5, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "font.family": "Microsoft YaHei",
                         "axes.unicode_minus": False}):
        fig = plt.figure(figsize=(18, 12.7), facecolor="white", layout="constrained")
        outer = fig.add_gridspec(2, 3, wspace=.045, hspace=.065)
        titles = ["01  预先建立姿态库", "02  读取这一帧的观测", "03  快速查找：留下4096项",
                  "04  几何筛选16个起点", "05  小模型建议与几何核验", "06  排序输出Top-16"]
        bullets = [
            "• 采样朝向、层角与距离；建立点位索引\n• 总计294,912项；下方仅示16项",
            "• 输入魔方框与匿名关键点\n• 紫色△顶点，绿色○中心点",
            "• 按观测点查索引，再核对投影\n• 保留4096项；下方仅示9项",
            "• 检查可见性、匹配和相似性\n• 留16个起点；下方仅示4个",
            "• 模型对各起点建议小幅修正\n• 真几何评分筛选，再做短程调整",
            "• 原起点与调整结果一起排序、去重\n• 输出16项；蓝色不保证都正确",
        ]
        panels = []
        for i in range(6):
            section = outer[i//3, i%3].subgridspec(2, 1,
                                                      height_ratios=[1, 4.3], hspace=.04)
            header = fig.add_subplot(section[0]); header.set_axis_off()
            header.text(.02, .96, titles[i], transform=header.transAxes,
                        ha="left", va="top", fontsize=16, fontweight="bold", color="#24364B")
            header.text(.02, .57, bullets[i], transform=header.transAxes,
                        ha="left", va="top", fontsize=11.5, linespacing=1.65,
                        color="#37475A")
            panels.append(section[1])

        def gallery(spec, states, shape, color, with_observed=False, view=None):
            grid = spec.subgridspec(*shape, wspace=.02, hspace=.025)
            for j, q in enumerate(states):
                ax = fig.add_subplot(grid[j//shape[1], j%shape[1]])
                draw(ax, q, K, limits if view is None else view, color,
                     data if with_observed else None)

        gallery(panels[0], library_states, (4, 4), "#64748B", view=lib_limits)
        ax = fig.add_subplot(panels[1]); setup(ax, limits)
        x, y, right, bottom = roi
        ax.add_patch(Rectangle((x, y), right-x, bottom-y, facecolor="#F4F8FC",
                               edgecolor="#68839A", lw=2, ls=(0, (7, 4))))
        observed(ax, data, True)
        gallery(panels[2], pool_states, (3, 3), "#64748B", with_observed=True)
        gallery(panels[3], [starts[i] for i in (0, 5, 10, 15)],
                (2, 2), "#B76C1D", with_observed=True)
        triptych = panels[4].subgridspec(1, 3, wspace=.025)
        for j, (q, color, label) in enumerate(((starts[sample_parent], "#64748B", "原起点"),
                                                (proposals[sample_parent], "#B76C1D", "模型建议"),
                                                (to_state(final_match), "#0072B2", "几何调整后"))):
            ax = fig.add_subplot(triptych[0, j]); draw(ax, q, K, limits, color, data, True)
            ax.set_title(label, fontsize=11, color=color, pad=12)
        gallery(panels[5], outputs, (4, 4), "#0072B2", with_observed=True)
        for xline in (1/3, 2/3):
            fig.add_artist(plt.Line2D([xline, xline], [.025, .975],
                                      transform=fig.transFigure, color="#DDE3EA", lw=.8))
        fig.supxlabel("开发集第0018帧的实际计算记录  ·  图中各格显示倍率不同  ·  v0.6.7实验方案未被选为正式基线",
                      fontsize=10, color="#536174")
        for ext in ("png", "pdf", "svg"):
            fig.savefig(OUT / f"pipeline_v067.{ext}",
                        dpi=220 if ext == "png" else None, facecolor="white")
        plt.close(fig)
    png = OUT / "pipeline_v067.png"
    with Image.open(png) as rendered:
        rendered.convert("RGB").save(png, dpi=(220, 220))

    manifest = {
        "frame_index": frame, "frame_key": observation["frame_key"],
        "source_observation": str(DATA / "observations.jsonl"),
        "source_prediction": str(ROW),
        "source_library": str(pipe.context.library),
        "model": str(WORK / "artifacts/067/model/best.pt"),
        "library_size": len(pipe.index.core), "pool_size": len(pool),
        "start_count": len(starts), "model_accepted": counts["accepted"],
        "sample_parent": sample_parent,
        "final_count": len(outputs), "actual_top16_success": bool(archived["judgment"]["top16"]),
        "displayed_library_ids": library_ids, "displayed_pool_ids": pool_ids,
        "displayed_start_indices": [0, 5, 10, 15],
        "camera": {"image_size": observation["image_size"], "K": observation["K"]},
        "source_and_figure_notes": [
            "All states in panels 1,3,4,5,6 are replayed from real v0.6.7 computation.",
            "Panel galleries show samples, not all 294,912/4096 states.",
            "ROI and observed points come from the synthetic development observation.",
            "The experimental model failed the predeclared quality criterion; v0.6.6 remains selected.",
            "Panel 1 uses a separate common view; panels 2-6 use the same image coordinates.",
        ],
    }
    (OUT / "source_data.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(OUT / "pipeline_v067.png")


if __name__ == "__main__":
    main()
