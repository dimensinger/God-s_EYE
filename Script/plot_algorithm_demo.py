"""复用生产缓存，绘制视频→关键点→姿态轮廓→叠加的 PPT 四联图。

帧号从 0 开始；按顺序解码确保与生产逐帧读取一致。
轮廓调用 core 几何模型生成，仅移除同一平面上共享的贴纸内部边。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from core.shared.video_reader import VideoReader
from core.shared.cube_model import camera_matrix, model_edges_3d

CENTER_COLOR = '#D93B5C'
CORNER_COLOR = '#146CC0'
OUTLINE_COLOR = '#008F77'
TITLES = ['01  Video frame', '02  Detected keypoints',
          '03  Estimated cube geometry', '04  Geometry overlaid on video']


def read_frame(video: Path, frame_id: int) -> np.ndarray:
    """顺序解码指定帧，沿用 core 的视频色彩转换。"""
    reader = VideoReader(str(video))
    try:
        for _ in range(frame_id + 1):
            ok, image = reader.read()
            if not ok:
                raise ValueError(f'Cannot decode frame_id={frame_id}: {video}')
        return image
    finally:
        reader.release()


def project_boundary(data: dict, K: np.ndarray) -> np.ndarray:
    """在 core 的真实形态模型上剔除背面和贴纸内部共享边。"""
    edges, normals = model_edges_3d(data['axis'], data['theta1_deg'], data['theta2_deg'])
    R = cv2.Rodrigues(np.asarray(data['rvec'], dtype=float))[0]
    visible = (normals @ R.T)[:, 2] < 0
    records = []
    for edge, normal in zip(edges[visible], normals[visible]):
        endpoints = sorted(tuple(np.round(p, 7)) for p in edge)
        key = (tuple(endpoints), tuple(np.round(normal, 7)))
        records.append((key, edge))
    counts = Counter(key for key, _ in records)
    boundary = {}
    for key, edge in records:
        if counts[key] == 1:
            boundary[key[0]] = edge
    if not boundary:
        raise ValueError('No visible model boundary')
    edges3d = np.asarray(list(boundary.values()))
    projected, _ = cv2.projectPoints(edges3d.reshape(-1, 3),
                                    np.asarray(data['rvec'], dtype=float),
                                    np.asarray(data['tvec'], dtype=float), K, None)
    return projected.reshape(-1, 2, 2)


def render_panel(ax, index, rgb, data, lines, limits):
    """四面板统一视野，散点使用红色中心与蓝色角点。"""
    if index in (0, 3):
        ax.imshow(rgb)
    if index in (2, 3):
        ax.add_collection(LineCollection(lines, colors=OUTLINE_COLOR,
                                         linewidths=2.2, zorder=3))
    if index in (1, 2, 3):
        for name, color in [('centers_2d', CENTER_COLOR), ('corners_2d', CORNER_COLOR)]:
            points = np.asarray(data[name], dtype=float).reshape(-1, 2)
            ax.scatter(points[:, 0], points[:, 1], s=85, color=color,
                       edgecolors='white', linewidths=1.15, zorder=5)
    x0, x1, y0, y1 = limits
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect('equal')
    ax.set_facecolor('white')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color('#DDE3E8')
        spine.set_linewidth(0.8)


def save_view(output, name, rgb, data, lines, limits, dpi):
    """导出大图的 PNG/SVG/PDF，以及不含标题的四张独立面板。"""
    x0, x1, y0, y1 = limits
    aspect = (y1 - y0) / (x1 - x0)
    fig, axes = plt.subplots(2, 2, figsize=(12, 12 * aspect + 1.7))
    for i, ax in enumerate(axes.flat):
        render_panel(ax, i, rgb, data, lines, limits)
        ax.set_title(TITLES[i], loc='left', fontsize=14, fontweight='semibold',
                     color='#273744', pad=12)
    handles = [Line2D([], [], linestyle='', marker='o', color=CENTER_COLOR, label='Face centers'),
               Line2D([], [], linestyle='', marker='o', color=CORNER_COLOR, label='Cube corners'),
               Line2D([], [], color=OUTLINE_COLOR, linewidth=2, label='Estimated geometry')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=11)
    fig.subplots_adjust(left=0.035, right=0.975, top=0.96, bottom=0.065,
                        wspace=0.08, hspace=0.14)
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'algorithm_demo_{name}.{extension}', dpi=dpi, facecolor='white')
    plt.close(fig)
    for i in range(4):
        fig = plt.figure(figsize=(6, 6 * aspect))
        ax = fig.add_axes([0, 0, 1, 1])
        render_panel(ax, i, rgb, data, lines, limits)
        ax.set_axis_off()
        fig.savefig(output / f'{name}_{i + 1:02d}.png', dpi=dpi, facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, default=ROOT / 'test_Vedio/yyf_三速.mp4')
    parser.add_argument('--frame', type=int, default=6, help='0-based frame_id')
    parser.add_argument('--pkl', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    if args.frame < 0:
        parser.error('--frame must be nonnegative')
    source = args.pkl or ROOT / f'run/yyf_三速_baseline_e29240e/f{args.frame}_data.pkl'
    output = args.output or ROOT / f'run/ppt_algorithm_demo_f{args.frame}'
    with source.open('rb') as handle:
        data = pickle.load(handle)
    if data.get('frame_id') != args.frame:
        raise ValueError('Cache frame_id does not match requested frame')
    rgb = cv2.cvtColor(read_frame(args.video, args.frame), cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    K = camera_matrix(width, height, focal_mm=13.0, sensor_h_mm=24.0)
    lines = project_boundary(data, K)
    points = np.concatenate([lines.reshape(-1, 2), np.asarray(data['centers_2d']).reshape(-1, 2),
                             np.asarray(data['corners_2d']).reshape(-1, 2)])
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) / 2
    half = max(upper - lower) * 0.70
    crop = (max(0, center[0] - half), min(width, center[0] + half),
            max(0, center[1] - half), min(height, center[1] + half))
    output.mkdir(parents=True, exist_ok=True)
    save_view(output, 'full_frame', rgb, data, lines, (0, width, 0, height), args.dpi)
    save_view(output, 'cube_crop', rgb, data, lines, crop, args.dpi)
    metadata = {'video': str(args.video.resolve()), 'frame_id': args.frame,
                'frame_number_one_based': args.frame + 1, 'source_pkl': str(source.resolve()),
                'image_size': [width, height], 'camera_matrix': K.tolist(),
                'axis': data['axis'], 'theta1_deg': data['theta1_deg'],
                'theta2_deg': data['theta2_deg'], 'rvec': np.asarray(data['rvec']).tolist(),
                'tvec': np.asarray(data['tvec']).tolist(),
                'centers_count': len(data['centers_2d']), 'corners_count': len(data['corners_2d']),
                'crop_xyxy': [float(crop[0]), float(crop[2]), float(crop[1]), float(crop[3])],
                'boundary_segments': len(lines), 'dpi': args.dpi,
                'geometry_source': 'core.shared.cube_model.model_edges_3d',
                'description': 'Shared coplanar facelet edges removed; visible face and layer boundaries retained.'}
    (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
