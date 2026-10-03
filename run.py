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
    batch_fids: List[int],
    video_path: str,
    out_dir: Path,
    detector, segmenter,
    K: np.ndarray,
    mahal_params: str,
    all_reliable: List[int],
    diag_dir,
    logger,
    pre_read_frames: dict = None,
) -> dict:
    """处理一批帧: I/O → A+B → 过滤 → C+D。返回计数字典 + 耗时字典。

    pre_read_frames: 如果提供, 跳过 seek I/O, 直接使用内存中的帧.
    """
    from core.pipeline.observation import FrameObservation
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import os

    MAX_WORKERS = min(os.cpu_count() or 4, 8)
    n_ab_fail = 0
    n_cd_fail = 0
    batch_timing = {}

    logger.info(f"  Batch f{min(batch_fids)}-f{max(batch_fids)} ({len(batch_fids)} 帧)")

    # I/O
    if pre_read_frames is not None:
        frames = {fid: pre_read_frames[fid] for fid in batch_fids if fid in pre_read_frames}
        batch_timing['io'] = 0.0
    else:
        t0 = time.perf_counter()
        cap = _open_video(video_path)
        frames = {}
        for fid in batch_fids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ok, img = cap.read()
            if ok:
                frames[fid] = img
        cap.release()
        batch_timing['io'] = time.perf_counter() - t0
    logger.info(f"    I/O: {len(frames)}/{len(batch_fids)} ({batch_timing['io']:.1f}s)")

    if not frames:
        return {'ok': 0, 'ab_fail': len(batch_fids), 'cd_fail': 0, 'cached': 0,
                'timing': batch_timing, 'cd_details': []}

    # A+B
    obs_list = [FrameObservation(
        frame_id=fid, image_bgr=img,
        image_gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
    ) for fid, img in sorted(frames.items())]

    t0 = time.perf_counter()
    detector.process_batch(obs_list)
    batch_timing['detector'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    segmenter.process_batch(obs_list)
    batch_timing['segmenter'] = time.perf_counter() - t0
    logger.info(f"    A+B: det={batch_timing['detector']:.1f}s  seg={batch_timing['segmenter']:.1f}s")

    # 过滤: 直接使用分割掩码, 不做 refine
    cd_tasks = []
    for obs in obs_list:
        fid = obs.frame_id
        if obs.cube_bbox is None:
            n_ab_fail += 1
            continue
        xb, yb, wb, hb = obs.cube_bbox
        if min(wb, hb) < 10:
            n_ab_fail += 1
            continue
        if obs.cube_mask is None:
            mask = np.zeros(obs.image_bgr.shape[:2], dtype=np.uint8)
            mask[yb:yb + hb, xb:xb + wb] = 255
            obs.cube_mask = mask
        cd_tasks.append((
            fid, obs.image_bgr, obs.centers_2d, obs.corners_2d,
            obs.cube_bbox, obs.cube_mask,
        ))
    logger.info(f"    A/B 过滤: {len(cd_tasks)}/{len(obs_list)} 通过 (refine 已禁用)")

    # 检查缓存: 已有有效 PKL 则跳过 C+D, 但诊断图仍需生成
    pending_cd = []
    n_cached = 0
    for t in cd_tasks:
        fid = t[0]
        pkl_path = out_dir / f"f{fid}_data.pkl"
        if pkl_path.exists():
            try:
                with open(pkl_path, 'rb') as f:
                    saved = pickle.load(f)
                if 'axis' in saved and 'colors_array' in saved:
                    all_reliable.append(fid)
                    n_cached += 1
                    if diag_dir is not None:
                        _draw_pkl_diagnostic(fid, saved, t[1], K, diag_dir)
                    continue
            except Exception:
                pass
        pending_cd.append(t)

    if n_cached:
        logger.info(f"    缓存命中: {n_cached}")

    # C+D
    cd_details = []
    if pending_cd:
        task_args = [
            (fid, img, centers, corners, bbox, mask,
             K, mahal_params, 80)
            for (fid, img, centers, corners, bbox, mask) in pending_cd
        ]
        t0 = time.perf_counter()
        n_ok, n_fail = 0, 0
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(_process_cd, ta, out_dir, diag_dir): ta[0]
                       for ta in task_args}
            for fut in as_completed(futures):
                fid, ok, cd_timing = fut.result()
                cd_details.append(cd_timing)
                if ok:
                    n_ok += 1
                    all_reliable.append(fid)
                else:
                    n_fail += 1
                    n_cd_fail += 1
        batch_timing['cd_wall'] = time.perf_counter() - t0
        logger.info(f"    C+D: {n_ok} ok / {n_fail} fail "
                     f"({batch_timing['cd_wall']:.1f}s wall, "
                     f"{len(cd_details)} 次尝试)")
        return {'ok': n_ok, 'ab_fail': n_ab_fail, 'cd_fail': n_cd_fail,
                'cached': n_cached, 'timing': batch_timing, 'cd_details': cd_details}

    batch_timing['cd_wall'] = 0.0
    return {'ok': 0, 'ab_fail': n_ab_fail, 'cd_fail': 0, 'cached': n_cached,
            'timing': batch_timing, 'cd_details': []}


def step_preprocess(
    video_path: str,
    out_dir: Path,
    kp_model: str,
    seg_model: str,
    mahal_params: str,
    K: np.ndarray,
    batch_size: int = 8,
    device: str = "mps",
    diagnostics: bool = False,
    max_valid_frames: int = 0,
) -> bool:
    """顺序读取全部帧, 批量 A/B 推理与多进程 C/D, 不做跳帧或掩码精修。

    max_valid_frames: 处理帧数上限 (0=不限), 包含未通过筛选的帧。
    所有通过筛选的帧均写入索引, 不再剔除相邻帧。
    """
    from core.module_a_detection.detector_yolo import YOLODetector
    from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter

    if batch_size <= 0 or max_valid_frames < 0:
        raise ValueError("batch_size 必须为正数, max_valid_frames 不能为负数")
    started = time.perf_counter()
    logger = logging.getLogger("run.preprocess")
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = out_dir / "diagnostics" if diagnostics else None
    logger.info(f"关键点模型: {kp_model}")
    logger.info(f"分割模型: {seg_model}")
    logger.info("顺序逐帧读取; mask refine 和 12° 转角门槛已禁用")
    detector = YOLODetector(kp_model, conf_threshold=0.25, device=device)
    segmenter = YOLOCubeSegmenter(seg_model, conf_threshold=0.1, device=device)

    all_reliable: List[int] = []
    details: List[dict] = []
    totals = {'ok': 0, 'ab_fail': 0, 'cd_fail': 0, 'cached': 0}
    stages = {'io': 0.0, 'detector': 0.0, 'segmenter': 0.0, 'cd_wall': 0.0}
    cap = _open_video(video_path)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"视频报告 {reported} 帧, batch_size={batch_size}")
    frame_id = 0
    reached_eof = False
    try:
        while not reached_eof:
            frames = {}
            t_io = time.perf_counter()
            for _ in range(batch_size):
                if max_valid_frames and frame_id >= max_valid_frames:
                    break
                ok, img = cap.read()
                if not ok:
                    reached_eof = True
                    break
                frames[frame_id] = img
                frame_id += 1
            stages['io'] += time.perf_counter() - t_io
            if not frames:
                break
            res = _process_batch(
                list(frames), video_path, out_dir, detector, segmenter,
                K, mahal_params, all_reliable, diag_dir, logger,
                pre_read_frames=frames,
            )
            for key in totals:
                totals[key] += res[key]
            for key in ('detector', 'segmenter', 'cd_wall'):
                stages[key] += res['timing'].get(key, 0.0)
            details.extend(res['cd_details'])
            logger.info(f"顺序处理进度: {frame_id}/{reported} 帧")
    finally:
        cap.release()

    reliable = sorted(set(all_reliable))
    (out_dir / 'frame_index.txt').write_text(','.join(map(str, reliable)))
    elapsed = time.perf_counter() - started
    valid_details = [d for d in details if d['is_reliable']]

    def averages(items):
        return {
            key: sum(d.get(key, 0.0) for d in items) / len(items) if items else None
            for key in ('pose', 'bitboard', 'pkl_write', 'diagnostic', 'cd_total')
        }

    summary = {
        'video': str(Path(video_path).resolve()),
        'kp_model': str(Path(kp_model).resolve()),
        'seg_model': str(Path(seg_model).resolve()),
        'camera_matrix': K.tolist(),
        'sampling': 'sequential_all_frames', 'mask_refine': False,
        'theta_limit_deg': None, 'batch_size': batch_size,
        'reported_frames': reported, 'processed_frames': frame_id,
        'reliable_frames': len(reliable), **totals,
        'preprocess_total_seconds': elapsed,
        'wall_seconds_per_processed_frame': elapsed / frame_id if frame_id else None,
        'stage_wall_seconds': stages,
        'cd_attempts': len(details),
        'cd_mean_seconds_all_attempts': averages(details),
        'cd_mean_seconds_reliable_frames': averages(valid_details),
    }
    (out_dir / 'timing_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (out_dir / 'frame_timings.jsonl').open('w') as handle:
        for detail in sorted(details, key=lambda d: d['frame_id']):
            handle.write(json.dumps(detail, ensure_ascii=False) + "\n")
    logger.info(f"预处理完成: 读取 {frame_id} 帧, 保存 {len(reliable)} 帧; "
                f"A/B 失败={totals['ab_fail']}, C+D 失败={totals['cd_fail']}")
    logger.info(f"预处理总耗时: {elapsed:.3f}s; 吞吐均值: "
                f"{elapsed / frame_id if frame_id else 0:.3f}s/读取帧")
    logger.info(f"阶段 wall-clock: {stages}")
    logger.info(f"C+D 单帧均值 (所有尝试): {averages(details)}")
    logger.info(f"C+D 单帧均值 (保存帧): {averages(valid_details)}")
    return bool(reliable)


def _process_cd(args, out_dir: Path, diagnostics_dir: Optional[Path] = None):
    """记录所有 C/D 尝试的实际耗时, 包含未通过筛选的帧。"""
    started = time.perf_counter()
    fid, ok, timing = _process_cd_impl(args, out_dir, diagnostics_dir)
    timing.update(frame_id=fid, is_reliable=ok,
                  cd_total=time.perf_counter() - started)
    return fid, ok, timing


def _process_cd_impl(args, out_dir: Path, diagnostics_dir: Optional[Path] = None):
    """Module C+D (子进程), 返回 (frame_id, is_reliable, timing_dict)."""
    (fid, img_bgr, centers_2d, corners_2d, cube_bbox, cube_mask,
     K_arr, color_stats_path, max_nfev) = args

    from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware
    from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
    from core.pipeline.observation import FrameObservation
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    timing = {}

    t0 = time.perf_counter()
    sol = solve_pose_color_aware(
        centers_2d, corners_2d,
        None, None,
        cube_bbox, img_bgr, K_arr,
        mahal_params_path=color_stats_path,
        w_center=1.0, w_corner=1.0, max_nfev=max_nfev,
        parallel_axes=False,
        cube_mask=cube_mask,
    )
    timing['pose'] = time.perf_counter() - t0
    if sol['rvec'] is None:
        return (fid, False, timing)

    obs = FrameObservation(
        frame_id=fid, image_bgr=img_bgr,
        image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
    )
    obs.centers_2d = centers_2d
    obs.corners_2d = corners_2d
    obs.cube_bbox = cube_bbox
    obs.cube_mask = cube_mask
    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    from core.shared.cube_model import compute_unreliable_layers
    obs.unreliable_layers = compute_unreliable_layers(
        obs.axis, obs.rvec, obs.tvec, K_arr, obs.corners_2d,
    )

    t0 = time.perf_counter()
    synthesizer = BitboardSynthesizer(K_arr, color_stats_path=color_stats_path)
    try:
        synthesizer.process(obs)
    except Exception:
        return (fid, False, timing)
    timing['bitboard'] = time.perf_counter() - t0

    if obs.colors_array is None:
        return (fid, False, timing)

    # ── C/D 中心颜色一致性检查 ──
    from core.module_c_pose.geometry_pnp_color import (
        _PHYS_ID_TO_CENTER_IDX, _PHYS_ID_TO_COLOR_ID, _COLOR_ID_TO_PHYSICAL,
        _PHYS_ID_TO_FACE, _load_mahal_params, _mahal_distance,
    )
    centers_dict = sol.get('centers_dict', {})
    center_details = sol.get('center_details', {})
    if centers_dict:
        new_centers_dict = {}
        c_trusted = []
        d_trusted = []
        for phys_id, pt in centers_dict.items():
            center_idx = _PHYS_ID_TO_CENTER_IDX[phys_id]
            d_color = obs.colors_array[center_idx]
            if d_color != 7:
                d_phys_id = _COLOR_ID_TO_PHYSICAL[d_color]
                if d_phys_id == phys_id:
                    new_centers_dict[phys_id] = pt.copy()
                else:
                    detail = center_details.get(phys_id, {})
                    if detail.get('in_r90', False):
                        new_centers_dict[phys_id] = pt.copy()
                        c_color = _PHYS_ID_TO_COLOR_ID[phys_id]
                        obs.colors_array[center_idx] = c_color
                        c_trusted.append(f"{_PHYS_ID_TO_FACE.get(phys_id, phys_id)}(C={c_color} r90)")
                    else:
                        new_centers_dict[d_phys_id] = pt.copy()
                        d_trusted.append(f"{_PHYS_ID_TO_FACE.get(phys_id, phys_id)}(C={_PHYS_ID_TO_COLOR_ID[phys_id]}→D={d_color})")
            else:
                if phys_id not in new_centers_dict:
                    new_centers_dict[phys_id] = pt.copy()
        if c_trusted or d_trusted:
            parts = []
            if c_trusted:
                parts.append(f"信C: {', '.join(c_trusted)}")
            if d_trusted:
                parts.append(f"信D: {', '.join(d_trusted)}")
            print(f"  [C/D check] {' | '.join(parts)}")

        # 检查是否有变化
        mismatch = (set(new_centers_dict.keys()) != set(centers_dict.keys()) or
                    any(not np.array_equal(new_centers_dict[k], centers_dict[k])
                        for k in centers_dict if k in new_centers_dict))

        if mismatch:
            n_c = len(new_centers_dict)
            if n_c >= 2:
                t_retry = time.perf_counter()
                sol2 = solve_pose_color_aware(
                    centers_2d, corners_2d,
                    None, None,
                    cube_bbox, img_bgr, K_arr,
                    mahal_params_path=color_stats_path,
                    w_center=1.0, w_corner=1.0, max_nfev=max_nfev,
                    parallel_axes=False,
                    override_centers_dict=new_centers_dict,
                    cube_mask=cube_mask,
                )
                if sol2['rvec'] is not None:
                    obs2 = FrameObservation(
                        frame_id=fid, image_bgr=img_bgr,
                        image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
                    )
                    obs2.centers_2d = centers_2d
                    obs2.corners_2d = corners_2d
                    obs2.cube_bbox = cube_bbox
                    obs2.cube_mask = cube_mask
                    obs2.rvec = sol2['rvec']
                    obs2.tvec = sol2['tvec']
                    obs2.axis = sol2.get('axis', 'z')
                    obs2.theta1_deg = sol2['theta1_deg']
                    obs2.theta2_deg = sol2['theta2_deg']
                    from core.shared.cube_model import compute_unreliable_layers
                    obs2.unreliable_layers = compute_unreliable_layers(
                        obs2.axis, obs2.rvec, obs2.tvec, K_arr, obs2.corners_2d,
                    )

                    synth2 = BitboardSynthesizer(K_arr, color_stats_path=color_stats_path)
                    synth2.process(obs2)

                    # 第二次检查
                    mismatch2 = False
                    for phys_id, pt in new_centers_dict.items():
                        center_idx = _PHYS_ID_TO_CENTER_IDX[phys_id]
                        d2_color = obs2.colors_array[center_idx]
                        expected = _PHYS_ID_TO_COLOR_ID[phys_id]
                        if d2_color != 7 and d2_color != expected:
                            mismatch2 = True
                            break

                    if not mismatch2:
                        obs = obs2
                        sol = sol2
                        timing['bitboard'] += time.perf_counter() - t_retry
                        timing['retry'] = True
                    else:
                        c_str = ", ".join(
                            f"{_PHYS_ID_TO_FACE.get(p,p)}:C{_PHYS_ID_TO_COLOR_ID.get(p,'?')}≠D{obs2.colors_array[_PHYS_ID_TO_CENTER_IDX[p]]}"
                            for p in sorted(new_centers_dict.keys())
                        )
                        print(f"  [C/D retry] FAIL: 修正后仍不一致 {c_str}")
                        return (fid, False, timing)
                else:
                    print(f"  [C/D retry] FAIL: 修正后位姿解算失败")
                    return (fid, False, timing)
            else:
                print(f"  [C/D retry] SKIP: 修正后仅 {n_c} 个中心")
                # 继续用原结果，不阻塞

    # ── 非中心 R/O 面元 C/D 交叉验证 ──
    R, O = 4, 5
    _CENTER_IDX_SET = set(_PHYS_ID_TO_CENTER_IDX.values())
    if obs.facelet_lab is not None:
        x_mahal = _load_mahal_params(color_stats_path)
        n_xval = 0
        for i in range(54):
            if obs.colors_array[i] not in (R, O):
                continue
            if i in _CENTER_IDX_SET:
                continue
            lab = obs.facelet_lab[i]
            best_cid = None
            best_dist = np.inf
            for cid in range(6):
                d = _mahal_distance(lab, x_mahal[cid]["center"], x_mahal[cid]["inv_cov"])
                if d < best_dist:
                    best_dist = d
                    best_cid = cid
            if best_cid is not None and best_cid != obs.colors_array[i]:
                obs.colors_array[i] = 7
                n_xval += 1
        if n_xval > 0:
            print(f"  [C/D xval] {n_xval} non-center R/O facelets → UNKNOWN (C disagrees with D)")

    # ── 几何-物理面一致性检查 (sigma 验证 + 24-旋转重匹配) ──
    from core.module_d_state.bitboard_synthesizer import (
        check_geo_phys_consistency, find_correct_rotation_from_colors,
        rebuild_centers_dict,
    )
    _is_consistent, _inconsistent = check_geo_phys_consistency(obs.colors_array)
    if not _is_consistent:
        _inc_str = ", ".join(
            f"body[{i}]={obs.colors_array[i]}≠expected"
            for i in _inconsistent
        )
        print(f"  [Geo-Phys] INCONSISTENT: {_inc_str}")
        if obs.colors_array is not None:
            _result = find_correct_rotation_from_colors(obs.colors_array)
            if _result is not None:
                _corrected_layout, _corrected_sigma = _result
                # 用投影关系将 YOLO 中心点重新分配到正确物理 ID
                _new_centers_dict = rebuild_centers_dict(
                    centers_dict, _corrected_layout,
                    obs.rvec, obs.tvec, K_arr,
                )
                if len(_new_centers_dict) >= 2:
                    _t_retry = time.perf_counter()
                    _sol2 = solve_pose_color_aware(
                        centers_2d, corners_2d,
                        None, None,
                        cube_bbox, img_bgr, K_arr,
                        mahal_params_path=color_stats_path,
                        w_center=1.0, w_corner=1.0, max_nfev=max_nfev,
                        parallel_axes=False,
                        override_centers_dict=_new_centers_dict,
                        cube_mask=cube_mask,
                    )
                    if _sol2['rvec'] is not None:
                        _obs2 = FrameObservation(
                            frame_id=fid, image_bgr=img_bgr,
                            image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
                        )
                        _obs2.centers_2d = centers_2d
                        _obs2.corners_2d = corners_2d
                        _obs2.cube_bbox = cube_bbox
                        _obs2.cube_mask = cube_mask
                        _obs2.rvec = _sol2['rvec']
                        _obs2.tvec = _sol2['tvec']
                        _obs2.axis = _sol2.get('axis', 'z')
                        _obs2.theta1_deg = _sol2['theta1_deg']
                        _obs2.theta2_deg = _sol2['theta2_deg']
                        from core.shared.cube_model import compute_unreliable_layers
                        _obs2.unreliable_layers = compute_unreliable_layers(
                            _obs2.axis, _obs2.rvec, _obs2.tvec, K_arr, _obs2.corners_2d,
                        )
                        _synth2 = BitboardSynthesizer(K_arr, color_stats_path=color_stats_path)
                        try:
                            _synth2.process(_obs2)
                        except Exception:
                            _synth2 = None
                        if _synth2 is not None and _obs2.colors_array is not None:
                            _is_ok, _ = check_geo_phys_consistency(_obs2.colors_array)
                            if _is_ok:
                                obs = _obs2
                                sol = _sol2
                                timing['bitboard'] += time.perf_counter() - _t_retry
                                timing['geo_phys_retry'] = True
                                print(f"  [Geo-Phys] 修正成功, "
                                      f"sigma={_obs2.sigma.diagonal().round(2) if _obs2.sigma is not None else 'None'}")
                            else:
                                print(f"  [Geo-Phys] 修正后仍不一致, 放弃")
                        else:
                            print(f"  [Geo-Phys] 修正后 Module D 失败")
                    else:
                        print(f"  [Geo-Phys] 修正后位姿解算失败")
                else:
                    print(f"  [Geo-Phys] 修正后仅 {len(_new_centers_dict)} 个中心, 跳过")
            else:
                print(f"  [Geo-Phys] 24-旋转匹配无唯一解, 跳过修正")

    centers_n = len(centers_2d) if centers_2d is not None else 0
    corners_n = len(corners_2d) if corners_2d is not None else 0
    if centers_n < 2 or corners_n < 4:
        return (fid, False, timing)

    known_centers = sum(1 for i in [4, 13, 22, 31, 40, 49]
                        if obs.colors_array[i] != 7)
    if known_centers <= 1:
        return (fid, False, timing)

    # 保留角点残差检查, 允许非归位的层转角
    from core.module_c_pose.geometry_pnp_color import r_corner_color_residual
    VRMS_MAX = 25.0
    rvr = r_corner_color_residual(
        obs.rvec, obs.tvec, obs.axis,
        obs.theta1_deg, obs.theta2_deg,
        obs.corners_2d, K_arr, weight=1.0).reshape(-1, 2)
    nz = rvr[np.any(rvr != 0, axis=1)]
    vRMS = float(np.sqrt(np.mean(np.sum(nz ** 2, axis=1)))) if len(nz) else 0.0
    if vRMS >= VRMS_MAX:
        return (fid, False, timing)

    data = {
        'frame_id': obs.frame_id,
        'colors_array': list(obs.colors_array),
        'rvec': obs.rvec.copy(),
        'tvec': obs.tvec.copy(),
        'centers_2d': obs.centers_2d.copy(),
        'corners_2d': obs.corners_2d.copy(),
        'axis': obs.axis,
        'theta1_deg': obs.theta1_deg,
        'theta2_deg': obs.theta2_deg,
    }
    t0 = time.perf_counter()
    with open(out_dir / f"f{obs.frame_id}_data.pkl", 'wb') as f:
        pickle.dump(data, f)
    timing['pkl_write'] = time.perf_counter() - t0

    if diagnostics_dir is not None:
        t0 = time.perf_counter()
        _draw_diagnostic(obs, img_bgr, K_arr, diagnostics_dir)
        timing['diagnostic'] = time.perf_counter() - t0
    else:
        timing['diagnostic'] = 0.0

    return (fid, True, timing)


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
    """绘制诊断图: 视频帧 + 关键点/线框/颜色圆点 | RAW + ALIGNED 展开图."""
    from core.shared import (
        model_edges_3d, FACE_NORMALS, FACELET_TO_FACE,
        facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
        project_facelet_polygon, visible_faces,
    )
    from core.temporal.beam_core.visualizer import draw_unfolded_net, COLOR_BGR, FACE_NAMES, FACE_RANGES
    from core.temporal.beam_core.beam_search import align_observed_to_standard, swap_d_rows

    H, W = img_bgr.shape[:2]
    s = W / 3840.0  # size scale relative to 4K

    # ── 左: 视频帧 + 标注 ──
    ann = img_bgr.copy()

    # 关键点
    if obs.centers_2d is not None:
        for pt in obs.centers_2d:
            px, py = int(pt[0]), int(pt[1])
            cv2.circle(ann, (px, py), max(4, int(10 * s)), (0, 0, 0), max(1, int(2 * s)))
            cv2.circle(ann, (px, py), max(3, int(8 * s)), (0, 255, 0), -1)

    if obs.corners_2d is not None:
        for pt in obs.corners_2d:
            px, py = int(pt[0]), int(pt[1])
            ms = max(4, int(10 * s))
            cv2.drawMarker(ann, (px, py), (0, 255, 255),
                           cv2.MARKER_DIAMOND, ms, max(1, int(2 * s)))

    # 线框
    rv, tv = obs.rvec, obs.tvec
    ax = getattr(obs, 'axis', 'z') or 'z'
    t1 = getattr(obs, 'theta1_deg', 0.0) or 0.0
    t2 = getattr(obs, 'theta2_deg', 0.0) or 0.0

    if rv is not None and tv is not None:
        try:
            edges_3d, normals_3d = model_edges_3d(ax, t1, t2)
            R_mat, _ = cv2.Rodrigues(rv)
            n_cam = normals_3d @ R_mat.T
            vis_idx = np.where(n_cam[:, 2] < -1e-3)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, rv, tv, K, None)
                for (p1, p2) in pts_2d.reshape(-1, 2, 2).astype(int):
                    cv2.line(ann, tuple(p1), tuple(p2), (0, 0, 0), 2, cv2.LINE_AA)
        except Exception:
            pass

    # 面元颜色圆点 + 大号 ID
    if rv is not None and tv is not None and obs.colors_array is not None:
        try:
            positions = facelet_positions_with_morphology(ax, t1, t2)
            uv = facelet_uv_axes_with_morphology(ax, t1, t2)
            R_mat2, _ = cv2.Rodrigues(rv)
            vis_faces_set = visible_faces(rv)
            for i in range(54):
                face = FACELET_TO_FACE[i]
                if face not in vis_faces_set:
                    continue
                if (R_mat2 @ FACE_NORMALS[face])[2] >= -1e-3:
                    continue
                poly = project_facelet_polygon(
                    positions[i], uv[i, 0], uv[i, 1], rv, tv, K)
                if poly is None:
                    continue
                cx = int(np.mean(poly[:, 0]))
                cy = int(np.mean(poly[:, 1]))
                cid = int(obs.colors_array[i])
                bgr = COLOR_BGR.get(cid, (100, 100, 100))
                cv2.circle(ann, (cx, cy), max(8, int(28 * s)), (0, 0, 0), max(1, int(2 * s)))
                cv2.circle(ann, (cx, cy), max(7, int(26 * s)), bgr, -1)
                label = str(i)
                fs = max(0.4, s)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, int(2 * s)))
                cv2.putText(ann, label, (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, int(3 * s)))
                cv2.putText(ann, label, (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, int(2 * s)))
        except Exception:
            pass

    # HUD
    n_known = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array is not None else 0
    cv2.putText(ann, f"f{obs.frame_id}  known={n_known}/54  axis={ax}  t1={t1:.1f}  t2={t2:.1f}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ── 右: RAW + ALIGNED 两个展开图 ──
    right_panels = []
    if obs.colors_array is not None:
        colors_list = list(obs.colors_array)
        # RAW body-frame
        raw_net = draw_unfolded_net(colors_list, title=f"f{obs.frame_id} RAW (body-frame)")
        # ALIGNED standard
        try:
            aligned = swap_d_rows(align_observed_to_standard(colors_list))
        except Exception:
            aligned = colors_list
        aligned_net = draw_unfolded_net(aligned, title="ALIGNED (standard)")

        # 缩放到相同宽度并排
        target_w = 520
        for net in [raw_net, aligned_net]:
            nh, nw = net.shape[:2]
            scale = target_w / nw
            scaled = cv2.resize(net, (target_w, int(nh * scale)), interpolation=cv2.INTER_LANCZOS4)
            right_panels.append(scaled)

        gap = np.full((8, target_w, 3), 40, dtype=np.uint8)
        right = np.vstack([right_panels[0], gap, right_panels[1]])
    else:
        right = np.full((300, 520, 3), 50, dtype=np.uint8)

    # 对齐高度
    rh = right.shape[0]
    if rh < H:
        pad_top = (H - rh) // 2
        pad_bot = H - rh - pad_top
        right = cv2.copyMakeBorder(right, pad_top, pad_bot, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    elif rh > H:
        right = right[:H, :]

    canvas = np.hstack([ann, right])
    diag_dir.mkdir(parents=True, exist_ok=True)
    out_path = diag_dir / f"f{obs.frame_id}_diag.jpg"
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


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
                        help="预处理批大小 (默认 8)")
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR,
                        help="C6/C3 表目录")
    parser.add_argument("--kp-model", default=DEFAULT_KP_MODEL,
                        help="YOLO 关键点模型路径")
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
    if scramble_str is None:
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
    K = _video_K(str(video_path))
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
