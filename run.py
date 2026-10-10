"""统一入口: 预处理 → 束搜索(含人工介入) → 可视化 MP4。

用法:
    python run.py <video_path> [--scramble SCRAMBLE] [--output-dir DIR] [--s0-frame N]

示例:
    python run.py finaltest.MOV
    python run.py finaltest.MOV --scramble "L2 U B2 D' R F' L B' U2 R2 D' L2 U' R2 D F2 D"
"""

import sys
import re
import time
import pickle
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent

from core.shared.cube_model import camera_matrix
from core.temporal.beam_core.solver import run_table_search

# ── 默认路径 ────────────────────────────────────────────────
DEFAULT_KP_MODEL = str(_ROOT / "models" / "keypoint_detection" / "v6_best_epoch26_map50_0.942.pt")
DEFAULT_SEG_MODEL = str(_ROOT / "models" / "segmentation" / "seg_best_edition3.pt")
DEFAULT_MAHAL_PARAMS = str(
    _ROOT / "test" / "module_d_state" / "development" / "color_analysis" / "mahal_params.json"
)
DEFAULT_TABLE_DIR = str(_ROOT / "models" / "bfs_tables")
# ── 日志 ──


def _open_video(video_path: str):
    """延迟加载 PyAV，使 CLI/配置检查不要求视频运行时依赖。"""
    from core.shared.video_reader import VideoReader
    return VideoReader(video_path)


def _video_K(video_path: str) -> np.ndarray:
    """从视频实际分辨率推算内参矩阵."""
    cap = _open_video(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return camera_matrix(w, h, focal_mm=13.0, sensor_h_mm=24.0)


def setup_logging(log_dir: Path, name: str) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{name}_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(str(log_path), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(name)


# ── 步骤 1: 预处理 ──────────────────────────────────────────


def _process_batch(
    batch_fids: List[int], video_path: str, out_dir: Path,
    detector, segmenter, K: np.ndarray, mahal_params: str,
    all_reliable: List[int], diag_dir, logger, pre_read_frames: dict = None,
) -> dict:
    """批量 A/B 与多进程 C/D; 每个已读取帧均有独立诊断收尾。"""
    from core.pipeline.observation import FrameObservation
    from core.pipeline.diagnostics import FrameDiagnostic
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import os

    batch_timing = {'io': 0.0, 'diagnostic_ab': 0.0}
    logger.info(f"  Batch f{min(batch_fids)}-f{max(batch_fids)} ({len(batch_fids)} 帧)")
    if pre_read_frames is not None:
        frames = {fid: pre_read_frames[fid] for fid in batch_fids if fid in pre_read_frames}
    else:
        started = time.perf_counter()
        cap = _open_video(video_path)
        frames = {}
        try:
            for fid in batch_fids:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
                ok, img = cap.read()
                if ok:
                    frames[fid] = img
        finally:
            cap.release()
        batch_timing['io'] = time.perf_counter() - started
    result = {'ok': 0, 'ab_fail': 0, 'cd_fail': 0, 'cached': 0,
              'timing': batch_timing, 'cd_details': [], 'frame_details': []}
    contexts = []
    for fid, image in sorted(frames.items()):
        obs = FrameObservation(fid, image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        context = FrameDiagnostic(obs)
        context.record('input', 'completed')
        # 先落原帧图与记录, 批量推理或工作进程意外退出也有基础证据。
        context.emit(K, diag_dir)
        contexts.append(context)

    def finish_ab(context, reason, error=None):
        context.reason = reason
        context.status = 'rejected'
        if error is not None:
            context.exception(error)
        else:
            context.record(context.stage, 'rejected', reason)
        context.emit(K, diag_dir)
        result['ab_fail'] += 1
        result['frame_details'].append(dict(
            frame_id=context.obs.frame_id, status=context.status,
            stop_stage=context.stage, failure_reason=context.reason,
            is_reliable=False, diagnostic=context.diagnostic_seconds))

    for stage, model, timing_name in (('A', detector, 'detector'),
                                       ('B', segmenter, 'segmenter')):
        if not contexts:
            break
        for context in contexts:
            context.enter(stage, diag_dir)
        started = time.perf_counter()
        try:
            if model is None:
                raise RuntimeError(f'{stage} model initialization failed')
            model.process_batch([context.obs for context in contexts])
        except Exception as error:
            batch_timing[timing_name] = time.perf_counter() - started
            logger.exception(f"{stage} 批处理异常, 为每帧保留现有诊断")
            for context in contexts:
                finish_ab(context, 'batch_exception', error)
            contexts = []
        finally:
            batch_timing.setdefault(timing_name, time.perf_counter() - started)
        remaining = []
        for context in contexts:
            obs = context.obs
            if stage == 'A':
                if obs.cube_bbox is None:
                    finish_ab(context, 'no_cube_bbox')
                    continue
                if min(obs.cube_bbox[2:]) < 10:
                    finish_ab(context, 'cube_bbox_too_small')
                    continue
            elif obs.cube_mask is None:
                x, y, w, h = obs.cube_bbox
                obs.cube_mask = np.zeros(obs.image_bgr.shape[:2], dtype=np.uint8)
                obs.cube_mask[max(y, 0):max(y+h, 0), max(x, 0):max(x+w, 0)] = 255
                context.record('B', 'fallback', 'segmentation_missing; using bbox mask')
            context.record(stage, 'completed')
            context.checkpoint(diag_dir)
            remaining.append(context)
        contexts = remaining

    batch_timing['diagnostic_ab'] = sum(
        d.get('diagnostic', 0.0) for d in result['frame_details'])
    batch_timing['diagnostic_ab'] += sum(c.diagnostic_seconds for c in contexts)
    logger.info(f"    A/B 过滤: {len(contexts)}/{len(frames)} 通过 (refine 已禁用)")
    pending = []
    for context in contexts:
        obs = context.obs
        pkl_path = out_dir / f'f{obs.frame_id}_data.pkl'
        if pkl_path.exists():
            try:
                with pkl_path.open('rb') as handle:
                    saved = pickle.load(handle)
                if 'axis' in saved and 'colors_array' in saved:
                    for name in ('rvec', 'tvec', 'axis', 'theta1_deg', 'theta2_deg', 'colors_array'):
                        setattr(obs, name, saved.get(name))
                    context.stage, context.status = 'cache', 'cached'
                    context.emit(K, diag_dir)
                    all_reliable.append(obs.frame_id)
                    result['cached'] += 1
                    result['frame_details'].append(dict(frame_id=obs.frame_id,
                        status='cached', stop_stage='cache', is_reliable=True,
                        failure_reason='', diagnostic=context.diagnostic_seconds))
                    continue
            except (OSError, ValueError, EOFError, pickle.UnpicklingError) as error:
                context.record('cache', 'warning', str(error))
        pending.append(context)

    started = time.perf_counter()
    if pending:
        completed = set()
        for context in pending:
            context.enter('worker_dispatch', diag_dir)
        try:
            with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 4, 8)) as pool:
                futures = {}
                for context in pending:
                    obs = context.obs
                    args = (obs.frame_id, obs.image_bgr, obs.centers_2d, obs.corners_2d,
                            obs.cube_bbox, obs.cube_mask, K, mahal_params, 80)
                    try:
                        future = pool.submit(_process_cd, args, out_dir, diag_dir)
                        futures[future] = context
                    except Exception as error:
                        context.enter('worker_dispatch', diag_dir)
                        context.exception(error)
                        context.emit(K, diag_dir)
                        result['cd_fail'] += 1
                        completed.add(obs.frame_id)
                        result['frame_details'].append(dict(frame_id=obs.frame_id,
                            status='error', stop_stage=context.stage, is_reliable=False,
                            failure_reason=context.reason, diagnostic=context.diagnostic_seconds))
                for future in as_completed(futures):
                    context = futures[future]
                    try:
                        fid, ok, timing = future.result()
                    except Exception as error:
                        logger.exception(f'f{context.obs.frame_id} 子进程异常')
                        if diag_dir is not None:
                            context.restore(diag_dir)
                        context.exception(error)
                        context.record('worker', 'error', 'worker_result_unavailable')
                        context.emit(K, diag_dir)
                        fid, ok = context.obs.frame_id, False
                        timing = dict(frame_id=fid, is_reliable=False, status='error',
                                      stop_stage=context.stage, failure_reason=context.reason,
                                      diagnostic=context.diagnostic_seconds)
                    completed.add(fid)
                    result['frame_details'].append(timing)
                    result['cd_details'].append(timing)
                    if ok:
                        result['ok'] += 1
                        all_reliable.append(fid)
                    else:
                        result['cd_fail'] += 1
        except Exception as error:
            logger.exception('C/D 进程池未能正常完成, 为未收尾帧生成兜底诊断')
            for context in pending:
                if context.obs.frame_id in completed:
                    continue
                if diag_dir is not None:
                    context.restore(diag_dir)
                context.exception(error)
                context.record('worker', 'error', 'pool_unavailable_or_interrupted')
                context.emit(K, diag_dir)
                result['cd_fail'] += 1
                result['frame_details'].append(dict(frame_id=context.obs.frame_id,
                    is_reliable=False, status='error', stop_stage=context.stage,
                    failure_reason=context.reason, diagnostic=context.diagnostic_seconds))
    batch_timing['cd_wall'] = time.perf_counter() - started if pending else 0.0
    logger.info(f"    C+D: {result['ok']} ok / {result['cd_fail']} fail "
                f"({batch_timing['cd_wall']:.1f}s wall)")
    return result


def step_preprocess(
    video_path: str, out_dir: Path, kp_model: str, seg_model: str,
    mahal_params: str, K: np.ndarray, batch_size: int = 8, device: str = "mps",
    diagnostics: bool = False, max_valid_frames: int = 0,
    start_seconds: float = 0., pose_python: Optional[str] = None,
) -> bool:
    """主管线默认使用新视觉模型、Top16姿态和可靠帧筛选；D保持现有实现。

    kp_model/batch_size保留调用兼容；新视觉模型来自models/video_top16。
    max_valid_frames包含所有处理帧，start_seconds指定片段起点。
    """
    from core.pipeline.preprocess import process_video
    if batch_size <= 0:
        raise ValueError("batch_size必须为正数")
    return process_video(video_path, out_dir, seg_model, mahal_params, K,
                         device=device, diagnostics=diagnostics,
                         max_frames=max_valid_frames, start_seconds=start_seconds,
                         pose_python=pose_python, reader_factory=_open_video)


def _process_cd(args, out_dir: Path, diagnostics_dir: Optional[Path] = None):
    """所有退出路径均输出诊断, 保留最后获得的观测与重算记录。"""
    from core.pipeline.observation import FrameObservation
    from core.pipeline.diagnostics import FrameDiagnostic
    started = time.perf_counter()
    fid, image, centers, corners, bbox, mask, K = args[:7]
    obs = FrameObservation(fid, image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                           cube_bbox=bbox, cube_mask=mask,
                           centers_2d=centers, corners_2d=corners)
    context = FrameDiagnostic(obs)
    if diagnostics_dir is not None:
        context.restore(diagnostics_dir)
    context.timings = {}
    ok = False
    try:
        _, ok, _ = _process_cd_impl(args, out_dir, context, diagnostics_dir)
    except Exception as error:
        context.exception(error)
    finally:
        context.emit(K, diagnostics_dir)
    timing = context.timings
    timing.update(frame_id=fid, is_reliable=ok, status=context.status,
                  stop_stage=context.stage, failure_reason=context.reason,
                  cd_total=time.perf_counter() - started)
    timing['algorithm_total'] = timing['cd_total'] - context.diagnostic_seconds
    context.checkpoint(diagnostics_dir)
    return fid, ok, timing


def _process_cd_impl(args, out_dir: Path, context, diagnostics_dir=None):
    """旧单帧入口适配新生产C/D；不再调用有色PnP或颜色驱动重算。"""
    from core.module_c_pose.top16_solver import Top16GeometrySolver
    from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
    from core.pipeline.preprocess import process_observation
    K_arr, color_stats_path = args[6:8]
    with Top16GeometrySolver(K_arr) as solver:
        synth = BitboardSynthesizer(K_arr, color_stats_path=color_stats_path)
        ok = process_observation(context, solver, synth, K_arr, out_dir, diagnostics_dir)
    return context.obs.frame_id, ok, context.timings


def _draw_pkl_diagnostic(frame_id: int, pkl_data: dict,
                         img_bgr: np.ndarray, K: np.ndarray, diag_dir: Path):
    """从缓存的 PKL 数据绘制诊断图 (不重跑 C+D)."""
    from core.pipeline.observation import FrameObservation

    obs = FrameObservation(
        frame_id=frame_id,
        image_bgr=img_bgr,
        image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
    )
    obs.rvec = pkl_data.get('rvec')
    obs.tvec = pkl_data.get('tvec')
    obs.axis = pkl_data.get('axis', 'z')
    obs.theta1_deg = pkl_data.get('theta1_deg', 0.0) or 0.0
    obs.theta2_deg = pkl_data.get('theta2_deg', 0.0) or 0.0
    obs.colors_array = np.array(pkl_data.get('colors_array', [7] * 54), dtype=np.uint8)
    # 关键点不在 PKL 里则留空 (不影响诊断图主体)
    obs.centers_2d = pkl_data.get('centers_2d')
    obs.corners_2d = pkl_data.get('corners_2d')
    _draw_diagnostic(obs, img_bgr, K, diag_dir)


def _draw_diagnostic(obs: "FrameObservation", img_bgr: np.ndarray,
                     K: np.ndarray, diag_dir: Path):
    """缓存诊断入口, 使用与新处理帧相同的容错绘图。"""
    from core.pipeline.diagnostics import FrameDiagnostic
    context = FrameDiagnostic(obs, stage='cache', status='cached')
    context.emit(K, diag_dir)


# ── 步骤 2: 束搜索 ──────────────────────────────────────────


def step_beam_search(
    pkl_dir: Path,
    table_dir: Path,
    scramble_str: str,
    s0_frame_id: int,
    *,
    review_callback=None,
    max_depth: int = 7,
    max_gap: int = 80,
) -> dict:
    """运行束搜索, 返回 run_table_search 的 results dict."""
    logger = logging.getLogger("run.beam_search")

    frame_index_path = pkl_dir / "frame_index.txt"
    if not frame_index_path.exists():
        logger.error(f"帧索引不存在: {frame_index_path}")
        return {'solved': False, 'candidates': []}

    with open(frame_index_path, 'r') as f:
        all_frames = sorted(int(x) for x in f.read().strip().split(','))
    frame_list = [x for x in all_frames if x > s0_frame_id]
    logger.info(f"帧列表: {len(all_frames)} 总帧, {len(frame_list)} 帧 after S0(f{s0_frame_id})")

    results = run_table_search(
        pkl_dir=pkl_dir,
        table_dir=table_dir,
        scramble_str=scramble_str,
        s0_frame_id=s0_frame_id,
        frame_list=frame_list,
        review_callback=review_callback,
        max_depth=max_depth,
        max_gap=max_gap,
        steps_per_move_fast=7,
        steps_per_move_slow=7,
        fast_threshold=0,
    )
    return results


# ── 步骤 3: 可视化 MP4 ──────────────────────────────────────


def step_visualize(
    video_path: str,
    pkl_dir: Path,
    log_dir: Path,
    out_path: str,
    K: np.ndarray,
    fps_divisor: float = 3.0,
) -> bool:
    """生成 3 面板可视化 MP4。

    复用 video_final_visualizer 的核心逻辑。
    """
    from core.shared import (
        model_edges_3d, FACELET_TO_FACE, FACE_NORMALS,
        facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
        project_facelet_polygon, visible_faces,
    )
    from core.temporal.beam_core.visualizer import draw_unfolded_net, COLOR_BGR, FACE_NAMES
    from core.temporal.beam_core.beam_search import (
        align_observed_to_standard, swap_d_rows, UNKNOWN,
        GEO_FACE_OF_CENTER, FACE_START as GEO_FACE_START,
        VIRT_COLOR_TO_FACE,
    )

    logger = logging.getLogger("run.visualize")

    # ── 配置 ──
    VIDEO_W, VIDEO_H = 640, 360
    NET_ROW_H = 400
    GAP = 8
    RIGHT_MARGIN = 40
    CENTER_H = VIDEO_H + GAP + NET_ROW_H
    CANVAS_W = VIDEO_W * 3
    CANVAS_H = CENTER_H
    CENTER_IDX = [4, 13, 22, 31, 40, 49]

    # ── 解析日志找 hit frames ──
    hit_re = re.compile(r"f\s*(?P<frame>\d+)\s+✓")
    path_re = re.compile(r"shortest=(?P<path>.*)$")

    log_files = sorted(log_dir.glob("run_*.log"),
                       key=lambda p: p.stat().st_mtime)
    hits: Dict[int, str] = {}
    if log_files:
        pending = None
        with open(log_files[-1], 'r') as f:
            for line in f:
                m = hit_re.search(line)
                if m:
                    pending = int(m.group("frame"))
                    continue
                if pending is not None:
                    mp = path_re.search(line)
                    if mp:
                        hits[pending] = mp.group("path").strip()
                    pending = None
        logger.info(f"解析日志: {len(hits)} 个命中帧")
    else:
        logger.warning("未找到日志文件, 解法路径将为空")

    # ── 加载 PKL ──
    frame_index = pkl_dir / "frame_index.txt"
    with open(frame_index, 'r') as f:
        pkl_frames = sorted(int(x) for x in f.read().strip().split(','))
    pkl_set = set(pkl_frames)

    pkl_cache: Dict[int, dict] = {}
    for fid in pkl_frames:
        pkl_path = pkl_dir / f"f{fid}_data.pkl"
        if not pkl_path.exists():
            continue
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        colors = list(data.get('colors_array', [7] * 54))
        aligned = swap_d_rows(align_observed_to_standard(colors))
        data['target'] = np.array(aligned, dtype=np.uint8)
        pkl_cache[fid] = data
    logger.info(f"预加载 {len(pkl_cache)} 帧 PKL")

    # ── 打开视频 ──
    cap = _open_video(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = src_fps / fps_divisor

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, out_fps, (CANVAS_W, CANVAS_H))
    logger.info(f"输出: {CANVAS_W}x{CANVAS_H} @ {out_fps:.1f}fps → {out_path}")

    cached_net = None
    current_moves: List[str] = []
    prev_moves: List[str] = []
    hit_count = 0
    # 输出局部帧号与源视频帧号对齐，支持从非零秒开始的预处理。
    source_offset = min((int(d.get('source_frame_id', f))-f for f,d in pkl_cache.items()), default=0)
    if source_offset:
        cap.set(cv2.CAP_PROP_POS_FRAMES, source_offset)
    frame_idx = 0

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        pkl_data = pkl_cache.get(frame_idx)

        # Left: raw video
        left = cv2.resize(frame_bgr, (VIDEO_W, VIDEO_H),
                          interpolation=cv2.INTER_LANCZOS4)

        # Center top: annotated
        center_top = cv2.resize(frame_bgr, (VIDEO_W, VIDEO_H),
                                interpolation=cv2.INTER_LANCZOS4)
        if pkl_data is not None:
            rvec = pkl_data.get('rvec')
            tvec = pkl_data.get('tvec')
            colors_arr = pkl_data.get('colors_array')
            axis = pkl_data.get('axis', 'z')
            t1 = pkl_data.get('theta1_deg', 0.0) or 0.0
            t2 = pkl_data.get('theta2_deg', 0.0) or 0.0
            scale_x = VIDEO_W / frame_bgr.shape[1]
            scale_y = VIDEO_H / frame_bgr.shape[0]

            # Centers
            centers = pkl_data.get('centers_2d')
            if centers is not None and colors_arr is not None:
                for i, idx in enumerate(CENTER_IDX):
                    if i < len(centers):
                        px, py = int(centers[i][0] * scale_x), int(centers[i][1] * scale_y)
                        bgr = COLOR_BGR.get(int(colors_arr[idx]), (100, 100, 100))
                        cv2.circle(center_top, (px, py), 8, (0, 0, 0), 2)
                        cv2.circle(center_top, (px, py), 6, bgr, -1)

            # Corners
            corners = pkl_data.get('corners_2d')
            if corners is not None:
                for pt in corners:
                    px, py = int(pt[0] * scale_x), int(pt[1] * scale_y)
                    cv2.drawMarker(center_top, (px, py), (0, 255, 255),
                                   cv2.MARKER_DIAMOND, 8, 2)

            # Wireframe
            if rvec is not None and tvec is not None:
                try:
                    edges_3d, normals_3d = model_edges_3d(axis, t1, t2)
                    R_mat2, _ = cv2.Rodrigues(rvec)
                    n_cam = normals_3d @ R_mat2.T
                    vis_mask = n_cam[:, 2] < -1e-3
                    vis_idx_arr = np.where(vis_mask)[0]
                    if len(vis_idx_arr) > 0:
                        pts_3d = edges_3d[vis_idx_arr].reshape(-1, 3)
                        pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
                        pts_2d = pts_2d.reshape(-1, 2)
                        pts_2d[:, 0] *= scale_x
                        pts_2d[:, 1] *= scale_y
                        for (p1, p2) in pts_2d.reshape(-1, 2, 2).astype(int):
                            cv2.line(center_top, tuple(p1), tuple(p2),
                                     (0, 0, 0), 2, cv2.LINE_AA)
                except Exception:
                    pass

        cv2.putText(center_top, f"f{frame_idx}", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Center bottom: net
        if pkl_data is not None:
            cached_net = draw_unfolded_net(
                list(pkl_data['target']), title=f"f{frame_idx}")
        center_bot = np.full((NET_ROW_H, VIDEO_W, 3), 20, dtype=np.uint8)
        if cached_net is not None:
            nh, nw = cached_net.shape[:2]
            scale_n = min(VIDEO_W / nw, NET_ROW_H / nh)
            nw2, nh2 = int(nw * scale_n), int(nh * scale_n)
            scaled_net = cv2.resize(cached_net, (nw2, nh2),
                                    interpolation=cv2.INTER_LANCZOS4)
            y0 = (NET_ROW_H - nh2) // 2
            x0 = (VIDEO_W - nw2) // 2
            center_bot[y0:y0 + nh2, x0:x0 + nw2] = scaled_net

        # Center assembly
        center = np.full((CENTER_H, VIDEO_W, 3), 20, dtype=np.uint8)
        center[0:VIDEO_H, :] = center_top
        cv2.line(center, (0, VIDEO_H + GAP // 2),
                 (VIDEO_W, VIDEO_H + GAP // 2), (50, 50, 50), 2)
        center[VIDEO_H + GAP:, :] = center_bot

        # Right: solution
        if frame_idx in hits:
            hit_count += 1
            prev_moves = list(current_moves)
            current_moves = [m for m in hits[frame_idx].split() if m != 'None']
            logger.info(f"  f{frame_idx} hit #{hit_count}: {len(current_moves)} moves")

        right = _draw_solution_panel(hit_count, len(hits), current_moves,
                                     prev_moves, CANVAS_H, VIDEO_W)

        # Left panel
        left_panel = np.full((CANVAS_H, VIDEO_W, 3), 10, dtype=np.uint8)
        y0 = (CANVAS_H - VIDEO_H) // 2
        left_panel[y0:y0 + VIDEO_H, :] = left

        canvas = np.hstack([left_panel, center, right])
        writer.write(canvas)
        frame_idx += 1

        if frame_idx % 200 == 0:
            logger.info(f"  进度: {frame_idx}/{total_frames}")

    cap.release()
    writer.release()
    logger.info(f"可视化完成: {frame_idx} 帧 → {out_path}")
    return True


def _draw_solution_panel(
    hit_count: int,
    total_hits: int,
    moves: List[str],
    prev_moves: List[str],
    canvas_h: int,
    panel_w: int,
) -> np.ndarray:
    panel = np.full((canvas_h, panel_w, 3), 15, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    margin = 40

    title = f"Solution: {hit_count}/{total_hits} hits"
    if moves:
        title += f" | {len(moves)} moves"
    (tw, th), _ = cv2.getTextSize(title, font, 0.6, 2)
    cv2.putText(panel, title, ((panel_w - tw) // 2, 35), font, 0.6, (200, 200, 200), 2)
    cv2.line(panel, (margin, 50), (panel_w - margin, 50), (80, 80, 80), 1)

    y = 80
    line = ""
    line_w = 0
    n_prev = len(prev_moves)

    for i, move in enumerate(moves):
        line += move + " "
        line_w += 1
        if line_w >= 8 or i == len(moves) - 1:
            tokens = line.strip().split()
            first_new = -1
            for j, tok in enumerate(tokens):
                if i - line_w + 1 + j >= n_prev:
                    first_new = j
                    break
            if first_new >= 0:
                old_part = " ".join(tokens[:first_new])
                if old_part:
                    old_part += " "
                new_part = " ".join(tokens[first_new:])
                x_off = margin
                if old_part.strip():
                    (tw_o, _), _ = cv2.getTextSize(old_part, font, 0.5, 2)
                    cv2.putText(panel, old_part, (x_off, y), font, 0.5,
                                (180, 180, 180), 2)
                    x_off += tw_o
                cv2.putText(panel, new_part, (x_off, y), font, 0.5,
                            (0, 220, 100), 2)
            else:
                cv2.putText(panel, line, (margin, y), font, 0.5,
                            (180, 180, 180), 2)
            y += 26
            line = ""
            line_w = 0

    return panel


# ── 主入口 ──────────────────────────────────────────────────


def main():
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="魔方感知 + 束搜索 + 可视化 统一入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run.py ../finaltest.MOV
  python run.py ../finaltest.MOV --scramble "L2 U B2 D' R F' L B' U2 R2 D' L2 U' R2 D F2 D"
  python run.py ../finaltest.MOV --skip-preprocess --skip-visualize
        """,
    )
    parser.add_argument("video", help="输入视频路径")
    parser.add_argument("--scramble", default=None,
                        help="WCA 打乱公式 (默认从 ../finaltest_scramble.md 读取)")
    parser.add_argument("--output-dir", default=None,
                        help="输出目录 (默认 output/<video_stem>/)")
    parser.add_argument("--s0-frame", type=int, default=None,
                        help="打乱状态帧号 (默认 121)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="兼容旧参数；当前预处理逐帧运行")
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR,
                        help="C6/C3 表目录")
    parser.add_argument("--kp-model", default=DEFAULT_KP_MODEL,
                        help="兼容旧参数；当前使用models/video_top16的新视觉模型")
    parser.add_argument("--seg-model", default=DEFAULT_SEG_MODEL,
                        help="YOLO 分割模型路径")
    parser.add_argument("--mahal-params", default=DEFAULT_MAHAL_PARAMS,
                        help="Mahalanobis 颜色参数路径")
    parser.add_argument("--device", default="mps",
                        help="推理设备 (mps/cuda/cpu)")
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="跳过预处理 (PKL 已存在)")
    parser.add_argument("--skip-beam-search", action="store_true",
                        help="跳过束搜索")
    parser.add_argument("--skip-visualize", action="store_true",
                        help="跳过可视化")
    parser.add_argument("--no-review", action="store_true",
                        help="禁用人工介入 (自动跳过问题帧)")
    parser.add_argument("--max-depth", type=int, default=8,
                        help="单帧最大搜索深度 (默认 8, 超出则触发人工介入)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="顺序读取的处理帧数上限 (0=不限制)")
    parser.add_argument("--diagnostics", action="store_true",
                        help="每帧输出诊断图 (视频+标注 | 展开图) 到 diagnostics/")
    parser.add_argument("--camera-json", help="内参JSON（K与零畸变；替代焦距估计）")
    parser.add_argument("--start-seconds", type=float, default=0., help="截取片段的起始秒数")
    parser.add_argument("--pose-python", help="隔离Top16工作进程的Python（需安装其requirements）")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"错误: 视频不存在: {video_path}")
        sys.exit(1)

    # 输出目录
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = _ROOT / "output" / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "log"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(log_dir, "run")
    logger.info(f"视频: {video_path}")
    logger.info(f"输出: {out_dir}")

    # 打乱公式
    scramble_str = args.scramble
    if scramble_str is None and not args.skip_beam_search:
        scramble_file = _ROOT.parent / "finaltest_scramble.md"
        if scramble_file.exists():
            scramble_str = Path(scramble_file).read_text().strip()
            logger.info(f"打乱公式 (文件): {scramble_str}")
        else:
            logger.error("未提供 --scramble 且未找到 finaltest_scramble.md")
            sys.exit(1)

    # S0 帧号
    s0_frame_id = args.s0_frame
    if s0_frame_id is None:
        s0_frame_id = 121  # 默认值
    logger.info(f"S0 帧号: {s0_frame_id}")

    # ── 步骤 1: 预处理 ──
    try:
        if args.camera_json:
            camera_config = json.loads(Path(args.camera_json).read_text())
            K = np.asarray(camera_config['K'], dtype=float)
            if np.any(np.asarray(camera_config.get('distortion_coefficients', [0.]), float) != 0):
                raise ValueError('Top16需要已矫正的视频和K，不能忽略非零畸变')
        else:
            K = _video_K(str(video_path))
        if K.shape != (3,3) or not np.all(np.isfinite(K)) or K[0,0] <= 0 or K[1,1] <= 0:
            raise ValueError('相机K必须是有限的3×3矩阵且焦距为正')
    except Exception as error:
        if args.diagnostics:
            from core.pipeline.observation import FrameObservation
            from core.pipeline.diagnostics import FrameDiagnostic
            image = np.zeros((360, 640, 3), dtype=np.uint8)
            context = FrameDiagnostic(FrameObservation(0, image, image[:, :, 0]), stage='input')
            context.exception(error)
            context.record('input', 'error', 'video_metadata_unavailable', placeholder=True)
            context.emit(np.eye(3), out_dir / 'diagnostics')
        raise
    logger.info(f"视频: {video_path}")
    logger.info(f"内参: fx={K[0,0]:.0f} ({K.shape[1]}x{K.shape[0]})")
    if not args.skip_preprocess:
        logger.info("=" * 56)
        logger.info("步骤 1/3: 预处理")
        logger.info("=" * 56)
        ok = step_preprocess(
            video_path=str(video_path),
            out_dir=out_dir,
            kp_model=args.kp_model,
            seg_model=args.seg_model,
            mahal_params=args.mahal_params,
            K=K,
            batch_size=args.batch_size,
            device=args.device,
            diagnostics=args.diagnostics,
            max_valid_frames=args.max_frames,
            start_seconds=args.start_seconds,
            pose_python=args.pose_python,
        )
        if not ok:
            logger.error("预处理失败, 无可靠帧")
            sys.exit(1)
    else:
        logger.info("跳过预处理 (--skip-preprocess)")

    # ── 步骤 2: 束搜索 ──
    if not args.skip_beam_search:
        logger.info("=" * 56)
        logger.info("步骤 2/3: 束搜索")
        logger.info("=" * 56)

        review_cb = None
        if not args.no_review:
            from scripts.review import create_review_callback
            review_cb = create_review_callback(
                video_path=str(video_path),
                kp_model_path=args.kp_model,
                seg_model_path=args.seg_model,
                mahal_params_path=args.mahal_params,
                K=K,
                device=args.device,
            )

        results = step_beam_search(
            pkl_dir=out_dir,
            table_dir=Path(args.table_dir),
            scramble_str=scramble_str,
            s0_frame_id=s0_frame_id,
            review_callback=review_cb,
            max_depth=args.max_depth,
            max_gap=80,
        )
        logger.info(f"束搜索完成: solved={results['solved']}, "
                     f"cands={len(results['candidates'])}")
        if results['solved']:
            for colors, path, depth in results['candidates']:
                from core.temporal.engine.cube_state import CubeStateEngine
                SOLVED = np.array(CubeStateEngine.solved().get_all_facelets(),
                                  dtype=np.uint8)
                if np.array_equal(np.asarray(colors, dtype=np.uint8), SOLVED):
                    eff = ' '.join(a for a in path if a != 'None')
                    logger.info(f"解法: depth={depth}  [{eff}]")
    else:
        logger.info("跳过束搜索 (--skip-beam-search)")

    # ── 步骤 3: 可视化 MP4 ──
    if not args.skip_visualize:
        logger.info("=" * 56)
        logger.info("步骤 3/3: 可视化 MP4")
        logger.info("=" * 56)
        out_video = str(out_dir / "final_visualization.mp4")
        step_visualize(
            video_path=str(video_path),
            pkl_dir=out_dir,
            log_dir=log_dir,
            out_path=out_video,
            K=K,
        )
    else:
        logger.info("跳过可视化 (--skip-visualize)")

    elapsed = time.perf_counter() - run_started
    summary_path = out_dir / "timing_summary.json"
    if not args.skip_preprocess and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        summary['run_total_seconds'] = elapsed
        count = summary['processed_frames']
        summary['run_wall_seconds_per_processed_frame'] = elapsed / count if count else None
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    logger.info(f"全部完成. 总耗时={elapsed:.3f}s")


if __name__ == "__main__":
    main()
