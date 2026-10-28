"""批量 YOLO 预处理: 带记忆的自适应采样 + 批量推理 + 多进程 PnP.

单次顺序遍历视频 (PyAV), batch 间暂停处理, 永不重解码.

用法:
    python Vedio_beam_search/script/beam_search_preprocess_batch.py
"""

import sys
import os
import pickle
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.beam_core.batch_sampler import AdaptiveBatchSampler

VIDEO = str(_ROOT.parent / "finaltest.MOV")
KP_MODEL = _ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _ROOT / "test" / "color_analysis" / "mahal_params.json"
_cap_tmp = cv2.VideoCapture(VIDEO)
K = camera_matrix(
    int(_cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH)),
    int(_cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    focal_mm=13.0, sensor_h_mm=24.0)
_cap_tmp.release()

MAX_GAP = 25
OUT_DIR = _ROOT / "archive" / "Vedio_beam_search" / "output" / f"test_YOLObatch_gap{MAX_GAP}"
LOG_DIR = OUT_DIR / "log"
BATCH_SIZE = 8
CENTER_FACELET_IDX = [4, 13, 22, 31, 40, 49]
UNKNOWN = 7
_MAX_WORKERS = min(os.cpu_count() or 4, 8)

# logger 由 main() 初始化, 子进程不写日志
_logger: logging.Logger | None = None


def _get_logger():
    global _logger
    if _logger is None:
        _logger = logging.getLogger('preprocess_batch')
    return _logger


# ═══════════════════════════════════════════════════════════════════
# 模块级函数 (供 ProcessPoolExecutor pickle)
# ═══════════════════════════════════════════════════════════════════

def _process_cd_star(args: Tuple) -> Tuple[int, bool]:
    """Module C+D (子进程), 返回 (frame_id, is_reliable)."""
    (fid, img_bgr, centers_2d, corners_2d, cube_bbox, cube_mask,
     K_arr, color_stats_path, max_nfev) = args

    H, W = img_bgr.shape[:2]
    xb, yb, wb, hb = cube_bbox

    # Hough lines
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(cube_mask > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, 40, 140)
    inner = cv2.erode(cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    min_len = max(20, int(min(wb, hb) * 1.0 / 8))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                            minLineLength=min_len, maxLineGap=12)
    if lines is None:
        hsegs = np.empty((0, 4), dtype=np.float64)
        hbuck = np.array([], dtype=np.int32)
    else:
        hsegs = lines.reshape(-1, 4).astype(np.float64)
        hbuck = np.array([line_angle_bucket(s) for s in hsegs], dtype=np.int32)

    # Module C
    sol = solve_pose_color_aware(
        centers_2d, corners_2d,
        hsegs if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        cube_bbox, img_bgr, K_arr,
        mahal_params_path=color_stats_path,
        w_center=1.0, w_corner=1.0, max_nfev=max_nfev,
        parallel_axes=False,
    )
    if sol['rvec'] is None:
        return (fid, False)

    # Module D
    obs = FrameObservation(frame_id=fid, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    obs.centers_2d = centers_2d
    obs.corners_2d = corners_2d
    obs.cube_bbox = cube_bbox
    obs.cube_mask = cube_mask
    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    from core.utils.cube_model import compute_unreliable_layers
    obs.unreliable_layers = compute_unreliable_layers(
        obs.axis, obs.rvec, obs.tvec, K_arr, obs.corners_2d,
    )

    synthesizer = BitboardSynthesizer(K_arr)
    try:
        synthesizer.process(obs)
    except Exception:
        return (fid, False)

    if obs.colors_array is None:
        return (fid, False)

    # 可靠性判定
    centers_n = len(centers_2d) if centers_2d is not None else 0
    corners_n = len(corners_2d) if corners_2d is not None else 0
    if centers_n < 2 or corners_n < 4:
        return (fid, False)
    colored_centers = sum(1 for i in CENTER_FACELET_IDX if obs.colors_array[i] != UNKNOWN)
    if colored_centers <= 1:
        return (fid, False)

    # 保存 PKL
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
    out_path = OUT_DIR / f"f{obs.frame_id}_data.pkl"
    with open(out_path, 'wb') as f:
        pickle.dump(data, f)

    visible = sum(1 for c in obs.colors_array if c != UNKNOWN)
    _get_logger().info(
        f"  f{fid:>4d} OK  c={centers_n} k={corners_n} vis={visible} "
        f"axis={sol['axis']} theta=({sol['theta1_deg']:+.1f},{sol['theta2_deg']:+.1f})"
    )
    return (fid, True)


# ═══════════════════════════════════════════════════════════════════
# 批量帧数据 (A+B 后, C+D 前)
# ═══════════════════════════════════════════════════════════════════

class _FrameAB:
    __slots__ = ('fid', 'img_bgr', 'cube_bbox', 'cube_mask', 'centers_2d', 'corners_2d')

    def __init__(self, fid, img_bgr, cube_bbox, cube_mask, centers_2d, corners_2d):
        self.fid = fid
        self.img_bgr = img_bgr
        self.cube_bbox = cube_bbox
        self.cube_mask = cube_mask
        self.centers_2d = centers_2d
        self.corners_2d = corners_2d


# ═══════════════════════════════════════════════════════════════════
# 批量抽帧 (OpenCV CAP_PROP_POS_FRAMES — macOS VideoToolbox 硬解)
# ═══════════════════════════════════════════════════════════════════

def _read_batch_sequential(cap: cv2.VideoCapture, target_ids: Set[int]) -> Dict[int, np.ndarray]:
    """顺序解码: seek 到 min(target_ids), read() 遍历到 max(target_ids), 只保留目标帧."""
    if not target_ids:
        return {}
    min_fid = min(target_ids)
    max_fid = max(target_ids)
    target_set = set(target_ids)

    cap.set(cv2.CAP_PROP_POS_FRAMES, min_fid)
    frames: Dict[int, np.ndarray] = {}
    for fid in range(min_fid, max_fid + 1):
        ok, img = cap.read()
        if not ok:
            break
        if fid in target_set:
            frames[fid] = img
    return frames


# ═══════════════════════════════════════════════════════════════════
# 主循环
# ═══════════════════════════════════════════════════════════════════

def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # ── 日志: 时间戳命名, 行缓冲避免延迟 ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"preprocess_{ts}.log"

    # 用 StreamHandler + 行缓冲文件对象 替代 FileHandler, 确保每行立即 flush
    file_stream = open(str(log_file), 'a', encoding='utf-8', buffering=1)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%H:%M:%S',
        handlers=[
            logging.StreamHandler(file_stream),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger = _get_logger()
    logger.info(f"日志文件: {log_file}")

    # ── 输入验证 ──
    logger.info("=" * 56)
    logger.info("输入验证")
    logger.info("=" * 56)

    for label, path in [("视频", VIDEO), ("YOLO 检测模型", KP_MODEL),
                         ("YOLO 分割模型", SEG_MODEL), ("颜色统计", COLOR_STATS)]:
        p = Path(path)
        ok = p.exists()
        logger.info(f"  {label}: {path}  {'✓' if ok else '✗ 缺失!'}")
        if not ok:
            raise FileNotFoundError(f"找不到: {path}")

    cap_probe = cv2.VideoCapture(VIDEO)
    reported_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap_probe.get(cv2.CAP_PROP_FPS)

    # 探测真实可读末帧
    lo, hi = 0, reported_frames - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cap_probe.set(cv2.CAP_PROP_POS_FRAMES, mid)
        if cap_probe.read()[0]:
            lo = mid
        else:
            hi = mid - 1
    cap_probe.release()
    total_frames = lo + 1  # lo 是最后一个可读帧, 帧数 = lo+1

    logger.info(
        f"  视频: {w}x{h}, {reported_frames} 报告帧 / {total_frames} 可读帧, "
        f"{fps:.1f}fps"
    )
    if reported_frames != total_frames:
        logger.info(f"  尾部 {reported_frames - total_frames} 帧不可读 "
                     f"(f{total_frames}-f{reported_frames - 1}), 已排除")
    logger.info(f"  配置: BATCH_SIZE={BATCH_SIZE}, MAX_GAP={MAX_GAP}, "
                f"workers={_MAX_WORKERS}")
    logger.info(f"  输出目录: {OUT_DIR}")
    logger.info(f"  K 矩阵: fx={K[0,0]:.0f} fy={K[1,1]:.0f} "
                f"cx={K[0,2]:.0f} cy={K[1,2]:.0f}")

    # ── 加载模型 ──
    logger.info("")
    logger.info("=" * 56)
    logger.info("加载 YOLO 模型...")
    logger.info("=" * 56)
    t_m = time.perf_counter()
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    logger.info(f"模型就绪 ({time.perf_counter() - t_m:.1f}s)")

    # ── 调度器 ──
    sampler = AdaptiveBatchSampler(total_frames - 1, MAX_GAP, BATCH_SIZE)
    all_reliable: List[int] = []
    total_ab_fail = 0
    total_cd_success = 0
    total_cached = 0
    batch_idx = 0
    phase_stats: Dict[str, int] = {"coarse": 0, "gap_filling": 0}

    batch_ids = set(sampler.get_next_batch())
    if not batch_ids:
        logger.warning("调度器首轮返回空, 退出")
        return

    logger.info("")
    logger.info("=" * 56)
    logger.info("开始批量处理 (顺序解码)")
    logger.info("=" * 56)

    cap = cv2.VideoCapture(VIDEO)

    while batch_ids:
        batch_idx += 1
        phase = sampler.phase
        phase_stats[phase] += 1
        n_batch = len(batch_ids)

        logger.info("")
        sorted_batch = sorted(batch_ids)
        logger.info(f"── Batch #{batch_idx} [{phase}] "
                     f"f{min(batch_ids)}-f{max(batch_ids)} "
                     f"({n_batch} 帧) ──")
        logger.info(f"  帧列表: {sorted_batch}")

        # ── I/O: seek 到 batch 起点, 顺序解码遍历 ──
        t0 = time.perf_counter()
        frames = _read_batch_sequential(cap, batch_ids)
        t_io = time.perf_counter() - t0
        logger.info(f"  I/O: {len(frames)}/{n_batch} 帧 ({t_io:.1f}s)")

        if not frames:
            logger.warning("  I/O 返回空, 退出循环")
            break

        # ── A+B: 批量 YOLO ──
        obs_list = []
        for fid in sorted(frames.keys()):
            img_bgr = frames[fid]
            obs = FrameObservation(frame_id=fid, image_bgr=img_bgr,
                                   image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
            obs_list.append(obs)

        t0 = time.perf_counter()
        detector.process_batch(obs_list)
        t_det = time.perf_counter() - t0
        logger.info(f"  YOLO detect: {t_det:.1f}s ({len(obs_list)} 帧, "
                     f"{t_det/len(obs_list):.2f}s/帧)")

        t0 = time.perf_counter()
        segmenter.process_batch(obs_list)
        t_seg = time.perf_counter() - t0
        logger.info(f"  YOLO seg:    {t_seg:.1f}s ({len(obs_list)} 帧, "
                     f"{t_seg/len(obs_list):.2f}s/帧)")

        # ── 过滤 + refine mask ──
        cd_tasks: List[_FrameAB] = []
        ab_details: List[str] = []
        for obs in obs_list:
            fid = obs.frame_id
            if obs.cube_bbox is None:
                total_ab_fail += 1
                ab_details.append(f"f{fid}(no_bbox)")
                continue
            xb, yb, wb, hb = obs.cube_bbox
            if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
                total_ab_fail += 1
                ab_details.append(f"f{fid}(tiny_bbox)")
                continue
            if obs.cube_mask is None:
                mask = np.zeros(obs.image_bgr.shape[:2], dtype=np.uint8)
                mask[yb:yb + hb, xb:xb + wb] = 255
                obs.cube_mask = mask
            # obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
            #                                  corners_2d=obs.corners_2d)
            cd_tasks.append(_FrameAB(
                fid=fid,
                img_bgr=obs.image_bgr,
                cube_bbox=obs.cube_bbox,
                cube_mask=obs.cube_mask,
                centers_2d=obs.centers_2d,
                corners_2d=obs.corners_2d,
            ))

        n_ab_ok = len(cd_tasks)
        n_ab_fail = len(obs_list) - n_ab_ok
        logger.info(f"  A/B 过滤: {n_ab_ok} 通过 / {n_ab_fail} 淘汰"
                     + (f"  ({', '.join(ab_details)})" if ab_details else ""))

        # ── C+D: 检查缓存 → 多进程并行 ──
        pending_cd = []
        n_cached = 0
        for t in cd_tasks:
            pkl_path = OUT_DIR / f"f{t.fid}_data.pkl"
            if pkl_path.exists():
                try:
                    with open(pkl_path, 'rb') as f:
                        saved = pickle.load(f)
                    if 'axis' in saved and 'colors_array' in saved:
                        all_reliable.append(t.fid)
                        sampler.attempted_frames.add(t.fid)
                        sampler.reliable_frames.append(t.fid)
                        n_cached += 1
                        continue
                except Exception:
                    pass
            pending_cd.append(t)

        if n_cached > 0:
            total_cached += n_cached
            logger.info(f"  缓存命中: {n_cached} 帧跳过 C+D")

        # ── 收集 C+D 结果, 统一更新调度器 ──
        batch_reliable: Dict[int, bool] = {}
        for fid in batch_ids - set(frames.keys()):
            batch_reliable[fid] = False
        for t in cd_tasks:
            if t.fid not in {p.fid for p in pending_cd}:
                batch_reliable[t.fid] = True

        if pending_cd:
            task_args = [
                (t.fid, t.img_bgr, t.centers_2d, t.corners_2d,
                 t.cube_bbox, t.cube_mask,
                 K, str(COLOR_STATS), 80)
                for t in pending_cd
            ]
            t0 = time.perf_counter()
            n_success = 0
            n_fail = 0
            cd_ok: List[int] = []
            cd_fail: List[int] = []
            with ProcessPoolExecutor(max_workers=_MAX_WORKERS) as pool:
                futures = {pool.submit(_process_cd_star, ta): ta[0] for ta in task_args}
                for fut in as_completed(futures):
                    fid, is_reliable = fut.result()
                    batch_reliable[fid] = is_reliable
                    if is_reliable:
                        n_success += 1
                        all_reliable.append(fid)
                        cd_ok.append(fid)
                    else:
                        n_fail += 1
                        cd_fail.append(fid)
            total_cd_success += n_success
            t_cd = time.perf_counter() - t0
            logger.info(f"  C+D: {n_success} 成功 / {n_fail} 失败 "
                         f"({t_cd:.1f}s, avg {t_cd/len(pending_cd):.2f}s/帧)")
            if cd_ok:
                logger.info(f"    C+D 成功帧: {sorted(cd_ok)}")
            if cd_fail:
                logger.info(f"    C+D 失败帧: {sorted(cd_fail)}")

            # 未读到帧
            io_missed = batch_ids - set(frames.keys())
            if io_missed:
                logger.warning(f"  I/O 缺失帧: {sorted(io_missed)}")
        else:
            logger.info(f"  C+D: 无待处理帧")

        sampler.update_results(list(batch_reliable.keys()), list(batch_reliable.values()))
        logger.info(f"  累计可靠: {len(set(all_reliable))}, "
                     f"累计 A/B 失败: {total_ab_fail}")

        batch_ids = set(sampler.get_next_batch())
        if not batch_ids:
            break
        logger.info(f"  下一批: Phase={sampler.phase}, "
                     f"候选={len(batch_ids)} 帧")

    cap.release()

    # ── 终止原因 ──
    exhausted = sampler.exhausted_gaps
    if exhausted:
        logger.warning("")
        logger.warning("=" * 56)
        logger.warning(f"异常终止: {len(exhausted)} 个断层已耗尽但 gap > {MAX_GAP}")
        logger.warning("=" * 56)
        for left, right in exhausted:
            logger.warning(f"  [{left}, {right}] gap={right-left} — 无剩余未尝试帧")

    # ── 写 frame_index.txt ──
    reliable_sorted = sorted(set(all_reliable))
    index_path = OUT_DIR / 'frame_index.txt'
    with open(index_path, 'w') as f:
        f.write(','.join(str(x) for x in reliable_sorted))

    total_elapsed = time.perf_counter() - t_start

    logger.info("")
    logger.info("=" * 56)
    logger.info("完成")
    logger.info("=" * 56)
    logger.info(f"  终止状态: {'异常 — 有耗尽断层' if exhausted else '正常 — 所有 gap <= MAX_GAP'}")
    logger.info(f"  可靠帧: {len(reliable_sorted)}  "
                 f"(样本: {reliable_sorted[:10]}{'...' if len(reliable_sorted) > 10 else ''})")
    logger.info(f"  A/B 失败: {total_ab_fail}")
    logger.info(f"  C+D 成功: {total_cd_success}")
    logger.info(f"  缓存命中: {total_cached}")
    logger.info(f"  Phase 统计: coarse={phase_stats['coarse']} batches, "
                 f"gap_filling={phase_stats['gap_filling']} batches")
    logger.info(f"  总耗时: {total_elapsed:.1f}s "
                 f"({total_elapsed/len(reliable_sorted):.1f}s/帧)" if reliable_sorted else
                 f"  总耗时: {total_elapsed:.1f}s")
    logger.info(f"  索引文件: {index_path}")
    logger.info(f"  日志文件: {log_file}")

    # 关闭文件流
    file_stream.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        lg = _get_logger()
        if lg and lg.handlers:
            lg.exception("批量预处理异常终止")
        else:
            import traceback
            traceback.print_exc()
        raise
