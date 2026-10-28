"""视频颜色三阶段编排和几何缓存复用。"""
import json
import logging
import time
from collections import Counter
from pathlib import Path
import numpy as np
from .geometry_cache import GeometryCache, write_json
from .diagnostics import FrameDiagnostic
from .preprocess import process_video, finish_observation
from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
from core.module_d_state.pooled_synthesizer import PooledSynthesizer
from core.module_d_state.video_pool import build_pool
from core.module_d_state.video_palette import calibrate


def replay_colors(cache,video,reader_factory,synthesizer,K,out_dir,diagnostics=False,selected=None):
    """保留所有帧的预测与拒绝原因，供独立评估，不限于最终通过帧。"""
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    diag_dir=out_dir/'diagnostics' if diagnostics else None
    details=[];accepted=[];frames=[]
    with (out_dir/'color_predictions.jsonl').open('w') as stream:
        for obs,record in cache.decode(video,reader_factory,selected):
            context=FrameDiagnostic(obs)
            started=time.perf_counter();ok=False
            q=obs.pose_reliability or {}
            if record['status']!='passed' or not q.get('reliable') or obs.rvec is None or obs.tvec is None:
                context.stage='C';context.status='rejected';context.reason=record.get('reason') or 'unreliable_pose'
            else:
                try:ok=finish_observation(context,synthesizer,K,out_dir,diag_dir)
                except Exception as error:context.exception(error)
            context.emit(K,diag_dir)
            elapsed=time.perf_counter()-started
            if ok:accepted.append(obs.frame_id)
            prediction=dict(frame_id=obs.frame_id,status=context.status,reason=context.reason,
                            colors=obs.colors_array,seconds=elapsed)
            stream.write(json.dumps(prediction)+'\n')
            details.append(dict(frame_id=obs.frame_id,is_reliable=ok,pose_reliable=q.get('reliable',False),
                                status=context.status,stop_stage=context.stage,failure_reason=context.reason,
                                frame_total=elapsed,**context.timings))
            frames.append(dict(frame=obs.frame_id,source_frame=obs.source_frame_id,
                               source_timestamp_s=obs.source_timestamp_s))
    (out_dir/'frame_index.txt').write_text(','.join(map(str,accepted)))
    write_json(out_dir/'frame_index.json',frames)
    with (out_dir/'frame_timings.jsonl').open('w') as stream:
        for row in details:stream.write(json.dumps(row)+'\n')
    return dict(processed_frames=len(details),reliable_frames=len(accepted),
                pose_reliable_frames=sum(r['pose_reliable'] for r in details),
                failure_counts=dict(Counter(r['failure_reason'] for r in details if r['failure_reason'])),
                color_seconds=sum(r['frame_total'] for r in details))


def process_pooled_video(video_path,out_dir,seg_model,color_stats,K,*,color_mode='video-pool',
                         color_calibration_frames=40,color_seed=42,color_cube_angle_tol=5.,
                         reuse_geometry=None,reader_factory=None,color_model=None,**kwargs):
    from core.shared.video_reader import VideoReader
    reader_factory=reader_factory or VideoReader
    started=time.perf_counter();out_dir=Path(out_dir)
    logger=logging.getLogger('run.color_pool')
    if color_calibration_frames<=0 or not 0<=color_cube_angle_tol<45:
        raise ValueError('invalid color calibration configuration')
    if any(out_dir.glob('f*_data.pkl')) or (out_dir/'frame_timings.jsonl').exists():
        raise FileExistsError('请使用新的输出目录')
    out_dir.mkdir(parents=True,exist_ok=True)
    if reuse_geometry:
        logger.info('复用几何缓存，跳过A/B/C')
        cache_path=Path(reuse_geometry)
        if not (cache_path/'manifest.json').exists():cache_path=cache_path/'geometry'
        cache=GeometryCache(cache_path,video_path,K)
        if cache.manifest['start_seconds']!=kwargs.get('start_seconds',0.) or cache.manifest['max_frames']!=kwargs.get('max_frames',0):
            raise ValueError('geometry cache frame range mismatch; use original start/max settings')
    else:
        logger.info('阶段1/3：全视频几何处理与缓存')
        process_video(video_path,out_dir/'geometry_stage',seg_model,color_stats,K,
                      reader_factory=reader_factory,geometry_only=True,**kwargs)
        cache=GeometryCache(out_dir/'geometry_stage'/'geometry',video_path,K)
    write_json(out_dir/'camera.json',dict(K=np.asarray(K).tolist(),distortion_coefficients=[0.]*5))
    effective=color_mode;reason='';model=None
    if color_mode=='video-pool':
        logger.info('阶段2/3：抽取标定帧并学习六色色板')
        pool_dir=out_dir/'color_pool'
        samples,selection=build_pool(cache,video_path,reader_factory,pool_dir,
                                     count=color_calibration_frames,seed=color_seed,angle_tol=color_cube_angle_tol)
        model,reason=calibrate(samples,pool_dir,color_seed)
        if model is None:
            effective='legacy'
            logger.warning('视频色板标定失败，整次回退旧D：%s',reason)
        else:
            logger.info('视频色板标定成功：%s帧，%s个贴纸样本',selection.get('actual'),len(samples))
    if color_mode == 'cnn':
        from core.module_d_state.cnn_synthesizer import CNNSynthesizer
        synthesizer = CNNSynthesizer(K, color_model)
    else:
        synthesizer=PooledSynthesizer(K,model) if model is not None else BitboardSynthesizer(K,color_stats_path=color_stats)
    logger.info('阶段3/3：运行颜色模式 %s',effective)
    result=replay_colors(cache,video_path,reader_factory,synthesizer,K,out_dir,kwargs.get('diagnostics',False))
    result.update(video=str(Path(video_path).resolve()),requested_color_mode=color_mode,effective_color_mode=effective,
                  color_fallback_reason=reason,color_model=getattr(synthesizer,'model_info',None) if color_mode=='cnn' else None,geometry_cache=str(cache.directory.resolve()),
                  geometry_reused=bool(reuse_geometry),camera_matrix=np.asarray(K).tolist(),
                  preprocess_total_seconds=time.perf_counter()-started,beam_search=False)
    write_json(out_dir/'timing_summary.json',result)
    return result['reliable_frames']>0
