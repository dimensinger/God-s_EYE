"""主管线逐帧A→B→C→D运行与可靠帧落盘，不包含束搜索。"""
import json
import logging
import pickle
import time
import contextlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .observation import FrameObservation
from .diagnostics import FrameDiagnostic, serializable
from core.module_c_pose.top16_solver import Top16GeometrySolver
from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer, find_correct_rotation_from_colors
from core.shared.cube_model import get_dynamic_corners


def corner_rms(obs, K):
    """独立像素残差检查；一对一匹配完整动态角点，超额观测不强行复用。"""
    if obs.corners_2d is None or not len(obs.corners_2d):
        return None
    xyz = get_dynamic_corners(obs.axis, obs.theta1_deg, obs.theta2_deg)
    xy = cv2.projectPoints(xyz, obs.rvec, obs.tvec, K, None)[0].reshape(-1, 2)
    points = np.asarray(obs.corners_2d)
    if len(points) > len(xy): return float('inf')
    distances = np.linalg.norm(points[:, None]-xy[None], axis=2)
    i, j = linear_sum_assignment(distances**2)
    return float(np.sqrt(np.mean(distances[i, j]**2)))


def process_observation(context, solver, synthesizer, K, out_dir, diagnostics_dir=None):
    """C可靠性先筛，再运行原D；颜色不再反向重算姿态。"""
    obs = context.obs
    timing = context.timings

    def reject(reason, **details):
        context.status, context.reason = 'rejected', reason
        context.record(context.stage, 'rejected', reason, **details)
        return False

    context.enter('C', diagnostics_dir)
    started = time.perf_counter()
    try: solver.process(obs)
    finally: timing['pose'] = time.perf_counter()-started
    context.record('C', 'measured', reliability=obs.pose_reliability)
    context.checkpoint(diagnostics_dir)
    if obs.rvec is None or obs.tvec is None:
        return reject((obs.pose_reliability or {}).get('reason') or 'no_pose_candidates')
    if obs.pose_reliability is not None and not obs.pose_reliability['reliable']:
        return reject(obs.pose_reliability['reason'])
    context.record('C', 'completed')
    return finish_observation(context, synthesizer, K, out_dir, diagnostics_dir)


def finish_observation(context, synthesizer, K, out_dir, diagnostics_dir=None):
    """只运行D、质量检查及保存，可直接消费已验证的几何缓存。"""
    obs, timing = context.obs, context.timings
    def reject(reason, **details):
        context.status, context.reason = 'rejected', reason
        context.record(context.stage, 'rejected', reason, **details)
        return False
    context.enter('D', diagnostics_dir)
    started = time.perf_counter()
    try:
        with (Path(out_dir)/'color_stage.log').open('a') as log, contextlib.redirect_stdout(log):
            synthesizer.process(obs)
    finally: timing['bitboard'] = time.perf_counter()-started
    if obs.colors_array is None:
        return reject('no_colors_output')
    context.record('D', 'completed')
    context.enter('quality', diagnostics_dir)
    known_centers = sum(obs.colors_array[i] != 7 for i in [4, 13, 22, 31, 40, 49])
    if known_centers < 2:
        return reject('insufficient_known_centers', known_centers=known_centers)
    # 允许匿名body-frame与物理颜色布局不同，但中心颜色须支持合法的24旋转布局。
    if find_correct_rotation_from_colors(obs.colors_array) is None:
        return reject('center_color_layout_invalid', known_centers=known_centers)
    rms = corner_rms(obs, K)
    context.record('quality', 'measured', corner_rms=rms, threshold=25., known_centers=known_centers)
    if rms is not None and rms >= 25.:
        return reject('corner_rms_too_large', corner_rms=rms, threshold=25.)
    context.enter('save', diagnostics_dir)
    started = time.perf_counter()
    fields = ['frame_id', 'source_frame_id', 'source_timestamp_s', 'colors_array',
              'rvec', 'tvec', 'centers_2d', 'corners_2d', 'axis', 'theta1_deg', 'theta2_deg',
              'cube_state', 'sigma', 'pose_reliability', 'pose_candidates']
    data = {name: getattr(obs, name) for name in fields}
    with (Path(out_dir)/f'f{obs.frame_id}_data.pkl').open('wb') as f:
        pickle.dump(data, f)
    timing['pkl_write'] = time.perf_counter()-started
    context.status, context.reason = 'passed', ''
    context.record('save', 'completed')
    return True


def process_video(video_path, out_dir, seg_model, color_stats, K, *, device='mps',
                  diagnostics=False, max_frames=0, start_seconds=0., pose_python=None,
                  reader_factory=None, detector_backend=None, segmenter=None,
                  geometry_only=False, color_mode='legacy', color_calibration_frames=40,
                  color_seed=42, color_cube_angle_tol=5., reuse_geometry=None, color_model=None):
    """逐帧实际推理；新视觉模型与姿态工作进程常驻，模型资源只加载一次。"""
    if color_mode not in ('legacy','video-pool','cnn'): raise ValueError('unknown color mode')
    if not geometry_only and (color_mode == 'video-pool' or reuse_geometry is not None):
        from .pooled_preprocess import process_pooled_video
        return process_pooled_video(video_path,out_dir,seg_model,color_stats,K,
            color_mode=color_mode,color_calibration_frames=color_calibration_frames,
            color_seed=color_seed,color_cube_angle_tol=color_cube_angle_tol,reuse_geometry=reuse_geometry,color_model=color_model,
            device=device,diagnostics=diagnostics,max_frames=max_frames,start_seconds=start_seconds,
            pose_python=pose_python,reader_factory=reader_factory,detector_backend=detector_backend,segmenter=segmenter)
    from core.shared.inference_backend import InferenceBackend
    from core.module_a_detection import KeypointDetector
    from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
    from core.shared.video_reader import VideoReader
    if max_frames < 0 or start_seconds < 0:
        raise ValueError('max_frames/start_seconds cannot be negative')
    out_dir = Path(out_dir)
    if any(out_dir.glob('f*_data.pkl')) or (out_dir/'frame_timings.jsonl').exists():
        raise FileExistsError('请使用新的输出目录，或--skip-preprocess复用已有结果')
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = out_dir/'diagnostics' if diagnostics else None
    logger = logging.getLogger('run.preprocess')
    cache_writer = None
    if geometry_only:
        from .geometry_cache import GeometryWriter
        cache_writer = GeometryWriter(out_dir/'geometry', video_path, K, start_seconds, max_frames)
    started = time.perf_counter(); details = []; reliable = []; frames = []
    reader = (reader_factory or VideoReader)(video_path)
    reported = int(reader.get(cv2.CAP_PROP_FRAME_COUNT)); fps = reader.get(cv2.CAP_PROP_FPS)
    source_start = int(round(start_seconds*fps))
    if source_start:
        if geometry_only:
            # 缓存帧号用实际顺序计数，避免VFR视频按PTS估计seek导致帧号漂移。
            for _ in range(source_start):
                ok, _image = reader.read()
                if not ok: break
        else:
            reader.set(cv2.CAP_PROP_POS_FRAMES, source_start)
    initialization_errors = {}
    class Unavailable:
        last_record = last_frame_id = None
        def __init__(self, error): self.error = error
        def process(self, obs): raise self.error
        def detect(self, obs): raise self.error
        def request(self, *args, **kwargs): raise self.error
        def close(self): pass
    try:
        backend = detector_backend or InferenceBackend(python_executable=pose_python)
    except Exception as error:
        initialization_errors['A/C'] = str(error)
        backend = Unavailable(error)
    detector = KeypointDetector(backend=backend)
    solver = Top16GeometrySolver(K, backend=backend)
    try:
        try:
            segmenter = segmenter or YOLOCubeSegmenter(seg_model, conf_threshold=.1, device=device)
        except Exception as error:
            initialization_errors['B'] = str(error); segmenter = Unavailable(error)
        try:
            if geometry_only:
                synthesizer = None
            elif color_mode == 'cnn':
                from core.module_d_state.cnn_synthesizer import CNNSynthesizer
                synthesizer = CNNSynthesizer(K, color_model)
            else:
                synthesizer = BitboardSynthesizer(K, color_stats_path=color_stats)
        except Exception as error:
            initialization_errors['D'] = str(error); synthesizer = Unavailable(error)
        (out_dir/'camera.json').write_text(json.dumps(dict(K=np.asarray(K).tolist(), distortion_coefficients=[0.]*5),indent=2))
        with (out_dir/'pose_results.jsonl').open('w') as poses:
            fid = 0
            while not max_frames or fid < max_frames:
                frame_started = time.perf_counter()
                try:
                    ok, image = reader.read()
                except Exception as error:
                    placeholder = np.zeros((360,640,3),np.uint8)
                    context = FrameDiagnostic(FrameObservation(fid,placeholder,placeholder[:,:,0]),stage='input')
                    context.record('input','error','decode_exception',placeholder=True)
                    context.exception(error);context.emit(K,diag_dir)
                    details.append(dict(frame_id=fid,is_reliable=False,pose_reliable=False,
                                        status='error',stop_stage='input',failure_reason='decode_exception',
                                        **context.timings))
                    break
                decode_time = time.perf_counter()-frame_started
                if not ok: break
                obs = FrameObservation(fid, image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                       source_frame_id=source_start+fid,
                                       source_timestamp_s=getattr(reader, 'last_timestamp_s', None))
                context = FrameDiagnostic(obs); context.timings['decode'] = decode_time
                context.record('input', 'completed', source_frame_id=obs.source_frame_id,
                               source_timestamp_s=obs.source_timestamp_s)
                accepted = False
                real_mask = False
                try:
                    context.enter('A', diag_dir)
                    t = time.perf_counter(); detector.process(obs); context.timings['detector'] = time.perf_counter()-t
                    if obs.cube_bbox is None or min(obs.cube_bbox[2:]) < 10:
                        context.status, context.reason = 'rejected', ('no_cube_bbox' if obs.cube_bbox is None else 'cube_bbox_too_small')
                        context.record('A','rejected',context.reason)
                    else:
                        context.record('A', 'completed'); context.enter('B', diag_dir)
                        t = time.perf_counter(); segmenter.process(obs); context.timings['segmenter'] = time.perf_counter()-t
                        real_mask = obs.cube_mask is not None
                        if obs.cube_mask is None:
                            x,y,w,h=obs.cube_bbox;obs.cube_mask=np.zeros(image.shape[:2],np.uint8)
                            obs.cube_mask[max(0,y):max(0,y+h),max(0,x):max(0,x+w)]=255
                            context.record('B','fallback','segmentation_missing; using bbox mask')
                        context.record('B', 'completed')
                        if geometry_only:
                            context.enter('C', diag_dir)
                            t = time.perf_counter()
                            try: solver.process(obs)
                            finally: context.timings['pose'] = time.perf_counter()-t
                            accepted = bool(obs.rvec is not None and obs.tvec is not None and
                                            (obs.pose_reliability or {}).get('reliable'))
                            context.status = 'passed' if accepted else 'rejected'
                            context.reason = '' if accepted else (obs.pose_reliability or {}).get('reason', 'no_pose')
                            context.record('C', context.status, context.reason)
                        else:
                            accepted = process_observation(context, solver, synthesizer, K, out_dir, diag_dir)
                except Exception as error:
                    context.exception(error); logger.exception('f%s pipeline error', fid)
                finally:
                    context.emit(K, diag_dir)
                    if cache_writer is not None: cache_writer.append(context, real_mask)
                if accepted: reliable.append(fid)
                frames.append(dict(frame=fid,source_frame=obs.source_frame_id,
                                   source_timestamp_s=obs.source_timestamp_s,
                                   source_pts=getattr(reader,'last_pts',None)))
                q=obs.pose_reliability or {}
                details.append(dict(frame_id=fid,is_reliable=accepted,status=context.status,
                                    stop_stage=context.stage,failure_reason=context.reason,
                                    pose_reliable=q.get('reliable',False),top1_cost=q.get('top1_cost'),
                                    confusion=q.get('confusion'),**context.timings,
                                    frame_total=time.perf_counter()-frame_started))
                poses.write(json.dumps(serializable(dict(frame=fid,record=backend.last_record if getattr(backend, 'last_frame_id', None) == fid else None,
                                                         prediction=solver.last_result['prediction'] if obs.pose_candidates is not None else None,
                                                         reliability=obs.pose_reliability)))+'\n');poses.flush()
                fid += 1
                if fid%20==0:logger.info('已处理%s帧，保存%s帧',fid,len(reliable))
    finally:
        reader.release()
        if detector_backend is None: backend.close()
    if cache_writer is not None: cache_writer.finish()
    (out_dir/'frame_index.txt').write_text(','.join(map(str,reliable)))
    (out_dir/'frame_index.json').write_text(json.dumps(frames,indent=2))
    with (out_dir/'frame_timings.jsonl').open('w') as f:
        for row in details:f.write(json.dumps(serializable(row))+'\n')
    failures=Counter(r['failure_reason'] for r in details if r['failure_reason'])
    elapsed=time.perf_counter()-started
    summary=dict(requested_color_mode=color_mode,effective_color_mode=color_mode,color_model=getattr(synthesizer,'model_info',None) if color_mode=='cnn' else None,color_fallback_reason='',video=str(Path(video_path).resolve()),reported_frames=reported,
                 processed_frames=len(details),reliable_frames=len(reliable),
                 pose_reliable_frames=sum(r['pose_reliable'] for r in details),
                 source_start_frame=source_start,start_seconds=start_seconds,
                 beam_search=False,pose_solver='video_top16',sampling='sequential_all_frames',
                 camera_matrix=np.asarray(K).tolist(),failure_counts=dict(failures),
                 initialization_errors=initialization_errors,
                 preprocess_total_seconds=elapsed,
                 wall_seconds_per_processed_frame=elapsed/len(details) if details else None,
                 diagnostic_images=sum((diag_dir/f'f{r["frame_id"]}_diag.jpg').exists() for r in details) if diag_dir else 0)
    (out_dir/'timing_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    logger.info('主管线完成：%s',summary)
    return bool(reliable)
