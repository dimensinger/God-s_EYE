"""逐帧诊断记录与容错绘图, 独立于可靠性判定。"""
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
import traceback

import cv2
import numpy as np

from .observation import FrameObservation


_FIELDS = (
    'cube_bbox', 'cube_confidence', 'raw_detections', 'raw_centers_2d',
    'raw_corners_2d', 'centers_2d', 'corners_2d', 'refined_corners',
    'rvec', 'tvec', 'axis', 'theta1_deg', 'theta2_deg', 'unreliable_layers',
    'pose_candidates', 'pose_reliability',
    'colors_array', 'cube_state', 'sigma', 'facelet_lab', 'facelet_confidences',
    'facelet_vis_mask', 'facelet_mahal_dist', 'facelet_locked', 'facelet_r90_mask',
)


def serializable(value):
    """转换 NumPy 和非有限浮点数, 保证诊断 JSON 可移植。"""
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, np.generic):
        return serializable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [serializable(v) for v in value]
    return value


def snapshot(obs):
    data = {name: serializable(getattr(obs, name)) for name in _FIELDS}
    if obs.cube_mask is not None:
        try:
            data['mask_shape'] = list(obs.cube_mask.shape)
            contours, _ = cv2.findContours((obs.cube_mask > 0).astype(np.uint8),
                                          cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            data['mask_contours'] = [c.reshape(-1, 2).tolist() for c in contours]
        except Exception as error:
            data['mask_snapshot_error'] = f'{type(error).__name__}: {error}'
    if obs.facelet_sample_pixels is not None:
        data['sample_pixel_counts'] = [len(p) if p is not None else 0
                                       for p in obs.facelet_sample_pixels]
    return data


@dataclass
class FrameDiagnostic:
    """保存当前观测、阶段进展与每次重算快照。"""
    obs: FrameObservation
    stage: str = 'input'
    status: str = 'pending'
    reason: str = ''
    events: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    render_errors: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    diagnostic_seconds: float = 0.0

    def enter(self, stage, directory=None):
        self.stage = stage
        self.reason = ''
        self.checkpoint(directory)

    def record(self, stage, status, reason='', **details):
        self.events.append(serializable(dict(stage=stage, status=status,
                                             reason=reason, **details)))

    def capture(self, label, **details):
        started = time.perf_counter()
        self.attempts.append(dict(label=label, observation=snapshot(self.obs),
                                  **serializable(details)))
        self.diagnostic_seconds += time.perf_counter() - started

    def exception(self, error):
        self.status = 'error'
        self.reason = f'{type(error).__name__}: {error}'
        self.record(self.stage, 'error', self.reason, traceback=traceback.format_exc())

    def payload(self):
        return dict(frame_id=self.obs.frame_id, stage=self.stage, status=self.status,
                    reason=self.reason, events=self.events, attempts=self.attempts,
                    observation=snapshot(self.obs), render_errors=self.render_errors,
                    timings=serializable(self.timings))

    def checkpoint(self, directory):
        if directory is None:
            return
        started = time.perf_counter()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f'f{self.obs.frame_id}_diag.json'
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(self.payload(), ensure_ascii=False, indent=2) + '\n')
        temporary.replace(target)
        self.diagnostic_seconds += time.perf_counter() - started

    def restore(self, directory):
        """主进程在子进程异常退出后恢复最后一次可用快照。"""
        started = time.perf_counter()
        target = Path(directory) / f'f{self.obs.frame_id}_diag.json'
        if not target.exists():
            return
        try:
            data = json.loads(target.read_text())
            if not all(key in data for key in ('stage', 'events', 'attempts', 'observation')):
                raise ValueError('诊断快照缺少必要字段')
        except (OSError, ValueError) as error:
            self.record('checkpoint', 'warning', f'checkpoint_restore_failed: {error}')
            self.diagnostic_seconds += time.perf_counter() - started
            return
        self.stage = data['stage']
        self.events = data['events']
        self.attempts = data['attempts']
        self.render_errors = data.get('render_errors', [])
        array_fields = {'raw_detections', 'raw_centers_2d', 'raw_corners_2d',
                        'centers_2d', 'corners_2d', 'refined_corners', 'rvec',
                        'tvec', 'sigma', 'facelet_lab', 'facelet_confidences',
                        'facelet_vis_mask', 'facelet_locked', 'facelet_r90_mask'}
        for name in _FIELDS:
            value = data['observation'].get(name)
            if value is not None:
                setattr(self.obs, name, np.asarray(value) if name in array_fields else value)
        self.diagnostic_seconds += time.perf_counter() - started

    def emit(self, K, directory):
        """完整绘图失败时输出原帧和状态; 写盘失败明确抛出。"""
        if directory is None:
            return
        started = time.perf_counter()
        try:
            canvas = render(self, K)
        except Exception as error:
            self.render_errors.append(f'render: {type(error).__name__}: {error}')
            canvas = self.obs.image_bgr.copy()
            canvas = cv2.copyMakeBorder(canvas, 80, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(canvas, f'f{self.obs.frame_id} {self.stage} {self.status}',
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
            cv2.putText(canvas, 'Fallback diagnostic; details in JSON', (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 180, 255), 1)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f'f{self.obs.frame_id}_diag.jpg'
        try:
            if not cv2.imwrite(str(target), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(f'诊断图写入失败: {target}')
        except Exception as error:
            self.render_errors.append(f'image_write: {type(error).__name__}: {error}')
            self.checkpoint(directory)
            raise
        self.diagnostic_seconds += time.perf_counter() - started
        self.timings['diagnostic'] = self.diagnostic_seconds
        self.checkpoint(directory)


def render(context, K):
    """各组件单独容错, 没获得的字段显示 N/A。"""
    obs = context.obs
    image = obs.image_bgr.copy()
    errors = context.render_errors

    def component(name, fn):
        try:
            fn()
        except Exception as error:
            errors.append(f'{name}: {type(error).__name__}: {error}')

    def detections():
        if obs.raw_detections is not None:
            for x1, y1, x2, y2, cls, conf in obs.raw_detections:
                cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (130, 130, 130), 1)
                cv2.putText(image, f'{int(cls)}:{conf:.2f}', (int(x1), int(y1)),
                            cv2.FONT_HERSHEY_SIMPLEX, .35, (200, 200, 200), 1)
        if obs.cube_bbox is not None:
            x, y, w, h = map(int, obs.cube_bbox)
            cv2.rectangle(image, (x, y), (x+w, y+h), (255, 180, 0), 2)
        for points, color in ((obs.raw_centers_2d, (150, 150, 150)),
                              (obs.raw_corners_2d, (150, 150, 150)),
                              (obs.centers_2d, (0, 255, 0)),
                              (obs.corners_2d, (0, 255, 255))):
            if points is not None:
                for x, y in points:
                    cv2.circle(image, (int(x), int(y)), 4, color, -1)
        identities = next((e['centers_dict'] for e in reversed(context.events)
                           if 'centers_dict' in e), {})
        face_names = {'0': 'U', '1': 'D', '2': 'F', '3': 'B', '4': 'L', '5': 'R'}
        for identity, point in identities.items():
            cv2.putText(image, face_names.get(str(identity), str(identity)),
                        tuple(np.asarray(point).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (255, 255, 255), 2)
    component('detections', detections)

    def mask():
        contours, _ = cv2.findContours((obs.cube_mask > 0).astype(np.uint8),
                                      cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (255, 0, 255), 2)
    if obs.cube_mask is not None:
        component('mask', mask)

    def pose():
        from core.shared.cube_model import model_edges_3d
        edges, normals = model_edges_3d(obs.axis or 'z', obs.theta1_deg or 0., obs.theta2_deg or 0.)
        R, _ = cv2.Rodrigues(obs.rvec)
        visible = normals @ R.T
        pts, _ = cv2.projectPoints(edges[visible[:, 2] < -1e-3].reshape(-1, 3),
                                   obs.rvec, obs.tvec, K, None)
        for p1, p2 in pts.reshape(-1, 2, 2):
            cv2.line(image, tuple(p1.astype(int)), tuple(p2.astype(int)), (30, 30, 30), 2)
    if obs.rvec is not None and obs.tvec is not None:
        component('pose', pose)

    def color_markers():
        from core.shared.cube_model import (facelet_positions_with_morphology,
            facelet_uv_axes_with_morphology, facelet_outward_normals_with_morphology,
            project_facelet_polygon)
        from core.temporal.beam_core.visualizer import COLOR_BGR
        axis, t1, t2 = obs.axis or 'z', obs.theta1_deg or 0., obs.theta2_deg or 0.
        positions = facelet_positions_with_morphology(axis, t1, t2)
        uv = facelet_uv_axes_with_morphology(axis, t1, t2)
        normals = facelet_outward_normals_with_morphology(axis, t1, t2)
        R, _ = cv2.Rodrigues(obs.rvec)
        for i, cid in enumerate(obs.colors_array):
            if (R @ normals[i])[2] >= 0:
                continue
            poly = project_facelet_polygon(positions[i], uv[i, 0], uv[i, 1],
                                           obs.rvec, obs.tvec, K)
            if poly is not None:
                point = tuple(np.mean(poly, axis=0).astype(int))
                cv2.circle(image, point, 9, COLOR_BGR.get(int(cid), (100, 100, 100)), -1)
                cv2.putText(image, str(i), point, cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 0, 0), 1)
    if obs.colors_array is not None and obs.rvec is not None and obs.tvec is not None:
        component('colors', color_markers)

    panels = []
    def nets():
        from core.temporal.beam_core.visualizer import draw_unfolded_net
        from core.temporal.beam_core.beam_search import align_observed_to_standard, swap_d_rows
        panels.append(draw_unfolded_net(list(obs.colors_array), title='RAW (body-frame)'))
        aligned = swap_d_rows(align_observed_to_standard(list(obs.colors_array)))
        panels.append(draw_unfolded_net(aligned, title='ALIGNED (standard)'))
    if obs.colors_array is not None:
        component('nets', nets)
    if panels:
        panels = [cv2.resize(p, (520, max(1, int(p.shape[0]*520/p.shape[1])))) for p in panels]
        right = np.vstack(panels)
        right = cv2.resize(right, (520, image.shape[0]))
    else:
        right = np.full((image.shape[0], 520, 3), 40, dtype=np.uint8)
        cv2.putText(right, 'Color state: N/A', (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (200, 200, 200), 1)
    canvas = np.hstack((image, right))
    canvas = cv2.copyMakeBorder(canvas, 160, 0, 0, 0, cv2.BORDER_CONSTANT)
    fmt = lambda value: 'N/A' if value is None else f'{value:.2f}'
    fallback_mask = any(e['stage'] == 'B' and e['status'] == 'fallback'
                        for e in context.events)
    detail = next((e for e in reversed(context.events)
                   if e['stage'] == context.stage and e['status'] == 'rejected'), {})
    metrics = ' '.join(f'{k}={detail[k]}' for k in ('corner_rms', 'threshold', 'known_centers')
                       if k in detail)
    lines = [f'f{obs.frame_id} status={context.status} stage={context.stage}',
             context.reason or 'No failure recorded',
             f'axis={obs.axis or "N/A"} theta1={fmt(obs.theta1_deg)} theta2={fmt(obs.theta2_deg)}',
             f'centers={len(obs.centers_2d) if obs.centers_2d is not None else 0} '
             f'corners={len(obs.corners_2d) if obs.corners_2d is not None else 0}; details in JSON',
             f'mask={"bbox_fallback" if fallback_mask else "available" if obs.cube_mask is not None else "N/A"} {metrics}']
    if obs.pose_reliability is not None:
        q = obs.pose_reliability
        lines[4] = (f'pose cost={fmt(q.get("top1_cost"))} C={fmt(q.get("confusion"))} '
                    f'groups={q.get("group_count")} pose_reliable={q.get("reliable")}')
    for i, line in enumerate(lines):
        cv2.putText(canvas, line[:160], (12, 25+i*30), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (80, 220, 80) if context.status == 'passed' else (0, 180, 255), 1)
    return canvas
