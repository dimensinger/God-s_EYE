import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import subprocess
import sys

from video_recognition_backend.web_app import create_app, VideoPipeline


class FixturePipeline(VideoPipeline):
    """Exercise the HTTP/job boundary without claiming to run unprovided models."""
    ready = True
    failure = False

    def readiness(self):
        return dict(ready=self.ready, message='ready' if self.ready else '等待模型',
                    missing_resources=[] if self.ready else ['model.onnx'], missing_dependencies=[])

    def recognize(self, video, scramble, directory, update):
        if self.failure:
            raise RuntimeError('模型加载错误')
        assert video.read_bytes() == b'video-data'
        update(progress=0.7, message='search')
        return dict(formula='R U', initial_scramble=scramble)


class VideoApiTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.pipeline = FixturePipeline(repo=self.temp.name, runtime=Path(self.temp.name) / 'jobs')
        self.app = create_app(self.pipeline)
        self.client = self.app.test_client()

    def tearDown(self):
        self.app.extensions['video_executor'].shutdown(wait=True)
        self.temp.cleanup()

    def upload(self, **values):
        return self.client.post('/api/video-recognition', data={
            'video': (io.BytesIO(b'video-data'), '../../录像.mov'), 'scramble': 'F R', **values,
        })

    def test_upload_job_and_persisted_result(self):
        response = self.upload()
        self.assertEqual(response.status_code, 202)
        payload = response.get_json()
        self.app.extensions['video_executor'].shutdown(wait=True)
        result = self.client.get(payload['status_url']).get_json()
        self.assertEqual(result['status'], 'done')
        self.assertEqual(result['stage_progress'], 1)
        self.assertGreaterEqual(result['updated_at'], result['started_at'])
        self.assertEqual(result['result'], {'formula': 'R U', 'initial_scramble': 'F R'})
        directory = self.pipeline.runtime / payload['job_id']
        self.assertTrue((directory / 'input.mov').is_file())
        self.assertTrue((directory / 'job.json').is_file())
        # Completed results remain queryable after a service restart.
        restarted = create_app(self.pipeline)
        try:
            self.assertEqual(restarted.test_client().get(payload['status_url']).get_json()['result'], result['result'])
        finally:
            restarted.extensions['video_executor'].shutdown(wait=True)

    def test_missing_models_is_503_with_health_details(self):
        self.pipeline.ready = False
        health = self.client.get('/health').get_json()
        self.assertFalse(health['ready'])
        self.assertEqual(health['missing_resources'], ['model.onnx'])
        response = self.upload()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()['status'], 'error')

    def test_input_validation(self):
        self.assertEqual(self.client.post('/api/video-recognition').status_code, 400)
        self.assertEqual(self.upload(scramble='').status_code, 400)
        self.assertEqual(self.upload(scramble='R; shutdown').status_code, 400)
        self.assertEqual(self.client.get('/api/jobs/not-a-job').status_code, 404)

    def test_worker_failure_is_reported(self):
        self.pipeline.failure = True
        response = self.upload()
        self.app.extensions['video_executor'].shutdown(wait=True)
        result = self.client.get(response.get_json()['status_url']).get_json()
        self.assertEqual(result['status'], 'error')
        self.assertIn('模型加载错误', result['message'])

    def test_real_clone_readiness_identifies_absent_assets(self):
        pipeline = VideoPipeline(repo=Path(self.temp.name) / 'repo')
        state = pipeline.readiness()
        self.assertFalse(state['ready'])
        self.assertTrue(any(path.endswith('small_color_cnn.onnx') for path in state['missing_resources']))
        self.assertTrue(any(path.endswith('run.py') for path in state['missing_resources']))

    def test_real_logs_report_frame_counts_for_each_stage(self):
        directory = Path(self.temp.name) / 'progress'
        directory.mkdir()
        pipeline = VideoPipeline(repo=self.temp.name)
        updates = []
        stream = SimpleNamespace(guessed_rate=30, frames=100)
        def command(argv, log, on_lines):
            if log.name == 'preprocess.log':
                (directory / 'observations').mkdir()
                (directory / 'observations/timing_summary.json').write_text('{}')
                on_lines(['[INFO] 已处理20帧，保存7帧', '[INFO] 已处理40帧，保存11帧'])
            else:
                on_lines(['Cached observations: 3 frames [0, 9]; beam=512', 'frame=0 known=21/54'])
                on_lines(['frame=3 known=21/54'])
                (directory / 'search').mkdir()
                (directory / 'search/result.json').write_text(json.dumps(dict(candidates=[dict(path=['R'])])))
        with patch('av.open') as opened, patch.object(pipeline, 'run_command', side_effect=command):
            opened.return_value.__enter__.return_value.streams.video = [stream]
            result = pipeline.recognize('video.mov', 'F R', directory, lambda **x: updates.append(x))
        visual = next(x for x in updates if x.get('stage') == 'recognition')
        self.assertEqual((visual['processed_frames'], visual['total_frames'], visual['stage_progress']), (20, 100, .2))
        self.assertEqual(updates[-1]['stage_progress'], 2 / 3)
        self.assertEqual(result['formula'], 'R')

    def test_incomplete_preprocessing_never_enters_formula_search(self):
        for summary in [dict(failure_counts=dict(decode_exception=1)),
                        dict(initialization_errors=dict(pose='missing model')),
                        dict(failure_counts={'RuntimeError: MemoryError': 1})]:
            with self.subTest(summary=summary), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                pipeline = VideoPipeline(repo=temp)
                def command(argv, log, on_lines):
                    self.assertEqual(log.name, 'preprocess.log')
                    (directory / 'observations').mkdir()
                    (directory / 'observations/timing_summary.json').write_text(json.dumps(summary))
                with patch('av.open') as opened, patch.object(pipeline, 'run_command', side_effect=command) as run:
                    opened.return_value.__enter__.return_value.streams.video = [SimpleNamespace(guessed_rate=30, frames=100)]
                    with self.assertRaisesRegex(RuntimeError, '视频预处理未完整完成'):
                        pipeline.recognize('video.mov', 'R', directory, lambda **x: None)
                    self.assertEqual(run.call_count, 1)

    def test_log_progress_arrives_before_worker_exits_and_timeout_is_preserved(self):
        pipeline = VideoPipeline(repo=self.temp.name, config_path=Path(self.temp.name) / 'config.json')
        marker = Path(self.temp.name) / 'finished'
        observations = []
        script = "import time,pathlib; print('已处理20帧，保存7帧',flush=True); time.sleep(2); pathlib.Path('finished').touch(); print('已处理40帧，保存11帧',flush=True)"
        pipeline.run_command([sys.executable, '-c', script], Path(self.temp.name) / 'live.log',
            lambda lines: observations.append((lines, marker.exists())))
        self.assertIn('已处理20帧，保存7帧', observations[0][0])
        self.assertFalse(observations[0][1])
        pipeline.config_path.write_text('{"timeout_seconds":0.05}')
        with self.assertRaises(subprocess.TimeoutExpired):
            pipeline.run_command([sys.executable, '-c', 'import time; time.sleep(10)'], Path(self.temp.name) / 'timeout.log')


if __name__ == '__main__':
    unittest.main()
