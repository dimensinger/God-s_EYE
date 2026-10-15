"""Local HTTP adapter for the cloned development/current video pipeline."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from flask import Flask, jsonify, request
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
RUNTIME = ROOT / '.backend-runtime' / 'video-recognition'
CONFIG_PATH = ROOT / '.backend-runtime' / 'video-recognition-config.json'
MODEL_FILES = (
    'video_top16/weights/locator/detector.xml',
    'video_top16/weights/locator/detector.bin',
    'video_top16/weights/keypoints/neck_mild_fp32.xml',
    'video_top16/weights/keypoints/neck_mild_fp32.bin',
    'video_top16/library/core.npy', 'video_top16/library/xy.npy',
    'video_top16/library/mask.npy', 'video_top16/library/manifest.json',
    'video_top16/adjuster/best.pt',
    'video_top16/native/cube_polish.dll' if os.name == 'nt' else 'video_top16/native/cube_polish.so',
    'segmentation/seg_best_edition3.pt', 'color/small_color_cnn.onnx',
    'bfs_tables/bfs_states.npy', 'bfs_tables/bfs_parents.npy', 'bfs_tables/bfs_depth.npy',
    'bfs_tables/bfs_c3_states.npy', 'bfs_tables/bfs_c3_parents.npy', 'bfs_tables/bfs_c3_depth.npy',
)


class VideoPipeline:
    def __init__(self, repo=REPO, runtime=RUNTIME, config_path=CONFIG_PATH):
        self.repo, self.runtime, self.config_path = Path(repo), Path(runtime), Path(config_path)

    def config(self):
        overrides = json.loads(self.config_path.read_text(encoding='utf-8-sig')) if self.config_path.exists() else {}
        defaults = dict(camera_json=None, device='cpu', beam_width=512, max_depth=3,
                        steps_per_move=5, action_cost=1, outlier_budget=2, s0_frame=0,
                        start_seconds=0, max_frames=0, timeout_seconds=3600)
        return defaults | overrides

    def readiness(self):
        missing = [str(self.repo / 'models' / path) for path in MODEL_FILES
                   if not (self.repo / 'models' / path).is_file()]
        worker = self.repo / '.venv-video' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not worker.is_file():
            missing.append(str(worker))
        if not (self.repo / 'run.py').is_file():
            missing.append(str(self.repo / 'run.py'))
        deps = [name for name in ('av', 'colour', 'onnxruntime', 'ultralytics', 'numpy', 'cv2', 'scipy')
                if importlib.util.find_spec(name) is None]
        try:
            camera = self.config().get('camera_json')
            if camera and not Path(camera).is_file():
                missing.append(str(camera))
        except (ValueError, OSError) as error:
            return dict(ready=False, missing_resources=missing, missing_dependencies=deps,
                        message=f'运行配置无法读取：{error}')
        return dict(ready=not missing and not deps, missing_resources=missing,
                    missing_dependencies=deps,
                    message='资源齐全，可上传视频验证' if not missing and not deps else '服务已启动，等待模型资源')

    def run_command(self, command, log_path, on_lines=None):
        env = os.environ.copy()
        env.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='2')
        # Subprocess argv is passed directly; filenames/formulas never enter a shell.
        timeout = float(self.config()['timeout_seconds'])
        with log_path.open('w', encoding='utf-8') as log, subprocess.Popen(
                command, cwd=self.repo, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            deadline = time.monotonic() + timeout
            with log_path.open(encoding='utf-8', errors='replace') as reader:
                pending = ''
                try:
                    while True:
                        try:
                            code = process.wait(timeout=max(.01, min(1, deadline - time.monotonic())))
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                raise subprocess.TimeoutExpired(command, timeout)
                            code = None
                        pending += reader.read()
                        lines = pending.split('\n')
                        pending = lines.pop()
                        if code is not None and pending:
                            lines.append(pending)
                            pending = ''
                        if on_lines and lines:
                            on_lines(lines)
                        if code is not None:
                            if code:
                                raise subprocess.CalledProcessError(code, command)
                            return
                except BaseException:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    raise

    def recognize(self, video, scramble, directory, update):
        config = self.config()
        observations, search = directory / 'observations', directory / 'search'
        worker = self.repo / '.venv-video' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        update(message='正在读取视频、准备识别模型…', progress=0.1,
               stage='preparing', stage_progress=None, processed_frames=0, total_frames=0)
        import av
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            fps = float(stream.guessed_rate)
            reported = int(stream.frames or (float(stream.duration * stream.time_base) * fps
                           if stream.duration is not None else 0))
        total = max(0, reported - int(round(config['start_seconds'] * fps)))
        if config['max_frames']:
            total = min(total, config['max_frames']) if total else config['max_frames']
        processed = 0

        def visual_progress(lines):
            nonlocal processed
            for line in lines:
                match = re.search(r'已处理(\d+)帧，保存\d+帧', line)
                if match and int(match[1]) > processed:
                    processed = int(match[1])
                    ratio = min(.99, processed / total) if total else None
                    update(message='正在逐帧识别视频…', stage='recognition',
                           stage_progress=ratio, processed_frames=processed, total_frames=total,
                           total_frames_estimated=True,
                           progress=.1 + .6 * ratio if ratio is not None else .1)
        preprocess = [sys.executable, str(self.repo / 'run.py'), str(video),
                      '--output-dir', str(observations), '--device', config['device'],
                      '--color-mode', 'cnn', '--pose-python', str(worker),
                      '--scramble', scramble, '--s0-frame', str(config['s0_frame']),
                      '--start-seconds', str(config['start_seconds']), '--max-frames', str(config['max_frames']),
                      '--no-review', '--skip-beam-search', '--skip-visualize', '--diagnostics']
        if config['camera_json']:
            preprocess += ['--camera-json', str(config['camera_json'])]
        self.run_command(preprocess, directory / 'preprocess.log', visual_progress)
        summary = json.loads((observations / 'timing_summary.json').read_text(encoding='utf-8'))
        failures = summary.get('failure_counts', {})
        resource_error = any('MemoryError' in reason or 'ModuleNotFoundError' in reason
                             for reason in failures)
        if summary.get('initialization_errors') or failures.get('decode_exception') or resource_error:
            raise RuntimeError('视频预处理未完整完成（解码、内存或模型初始化失败），请查看 preprocess.log 后重试')
        update(message='逐帧识别完成，正在准备动作推断…', progress=0.7,
               stage='search', stage_progress=None, processed_frames=0, total_frames=0,
               total_frames_estimated=False)
        search_total = searched = 0

        def search_progress(lines):
            nonlocal search_total, searched
            changed = False
            for line in lines:
                match = re.search(r'Cached observations: (\d+) frames', line)
                if match:
                    search_total = int(match[1])
                    changed = True
                if re.match(r'^frame=\d+ ', line):
                    searched += 1
                    changed = True
            if changed:
                ratio = min(.99, searched / search_total) if search_total else None
                update(message='正在推断动作公式…', stage='search', stage_progress=ratio,
                       processed_frames=searched, total_frames=search_total,
                       progress=.7 + .29 * ratio if ratio is not None else .7)
        command = [sys.executable, str(self.repo / 'scripts/search_video_observations.py'),
                   '--pkl-dir', str(observations), '--table-dir', str(self.repo / 'models/bfs_tables'),
                   '--scramble', scramble, '--s0-frame', str(config['s0_frame']), '--output', str(search),
                   '--fps', str(fps)]
        for flag in ('beam_width', 'max_depth', 'steps_per_move', 'action_cost', 'outlier_budget'):
            command += ['--' + flag.replace('_', '-'), str(config[flag])]
        self.run_command(command, directory / 'search.log', search_progress)
        result = json.loads((search / 'result.json').read_text(encoding='utf-8'))
        candidate = result['candidates'][0]
        formula = ' '.join(candidate['path'])
        if not formula:
            raise ValueError('识别结束，但首选候选没有动作公式；请检查视频和初始帧')
        return dict(formula=formula, initial_scramble=scramble,
                    candidates=[dict(path=candidate['path'], trace=candidate.get('trace', []))],
                    camera_mode='calibrated' if config['camera_json'] else 'upstream_default_estimate')


def create_app(pipeline=None):
    pipeline = pipeline or VideoPipeline()
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024
    CORS(app, resources={r'/*': {'origins': '*'}}, supports_credentials=False)
    jobs, lock = {}, threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-recognition')
    app.extensions['video_pipeline'] = pipeline
    app.extensions['video_executor'] = executor

    @app.get('/health')
    def health():
        state = pipeline.readiness()
        return jsonify(service='godseye-video-recognition', repo=str(pipeline.repo), **state)

    @app.post('/api/video-recognition')
    def upload():
        readiness = pipeline.readiness()
        if not readiness['ready']:
            return jsonify(readiness | dict(status='error',
                           message=readiness['message'] + '，请查看 /health 的缺失清单')), 503
        file = request.files.get('video')
        if file is None or not file.filename:
            return jsonify(status='error', message='缺少 video 视频文件'), 400
        scramble = re.sub(r'[’‘´`]', "'", request.form.get('scramble', '').strip())
        tokens = scramble.split()
        if not tokens or any(not re.fullmatch(r"[URFDLB](?:2'?|'2?)?", token) for token in tokens):
            return jsonify(status='error', message='请填写初始打乱公式（U/R/F/D/L/B 基本面转动）'), 400
        suffix = Path(file.filename).suffix.lower()
        if suffix not in ('.mp4', '.mov', '.m4v', '.mkv', '.avi', '.webm', '.3gp'):
            return jsonify(status='error', message='不支持该视频文件扩展名'), 400
        with lock:
            if any(job['status'] in ('queued', 'running') for job in jobs.values()):
                return jsonify(status='error', message='已有识别任务运行中，请等待完成后再上传'), 409
            job_id = uuid.uuid4().hex
            directory = pipeline.runtime / job_id
            directory.mkdir(parents=True)
            video = directory / ('input' + suffix)
            file.save(video)
            if video.stat().st_size == 0:
                return jsonify(status='error', message='视频文件为空'), 400
            jobs[job_id] = dict(job_id=job_id, status='queued', progress=0, message='视频已接收',
                                stage='queued', stage_progress=None, updated_at=time.time())

        def update(**values):
            with lock:
                jobs[job_id].update(values, updated_at=time.time())
                (directory / 'job.json').write_text(json.dumps(jobs[job_id], ensure_ascii=False), encoding='utf-8')

        def work():
            try:
                update(status='running', started_at=time.time())
                result = pipeline.recognize(video, ' '.join(tokens), directory, update)
                update(status='done', progress=1, stage='done', stage_progress=1,
                       message='动作公式识别完成', result=result)
            except Exception as error:
                app.logger.exception('Video recognition failed: %s', job_id)
                update(status='error', stage='error', stage_progress=None,
                       message=f'识别失败：{error}；详情见该任务的日志文件')

        executor.submit(work)
        return jsonify(job_id=job_id, status='queued', status_url=f'/api/jobs/{job_id}'), 202

    @app.get('/api/jobs/<job_id>')
    def job_status(job_id):
        if not re.fullmatch(r'[a-f0-9]{32}', job_id):
            return jsonify(status='error', message='任务不存在'), 404
        with lock:
            job = jobs.get(job_id)
            if job is not None:
                return jsonify(job.copy())
        saved = pipeline.runtime / job_id / 'job.json'
        if saved.exists():
            job = json.loads(saved.read_text(encoding='utf-8'))
            if job['status'] in ('queued', 'running'):
                job.update(status='error', message='服务已重启，原任务已中断，请重新上传')
            return jsonify(job)
        return jsonify(status='error', message='任务不存在'), 404

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(status='error', message='视频超过 1 GB 上传限制'), 413

    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    create_app().run(host=args.host, port=args.port, threaded=True, use_reloader=False)
