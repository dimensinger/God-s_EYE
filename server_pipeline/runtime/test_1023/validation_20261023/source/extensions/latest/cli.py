"""显式资源检查与启动；缺少资源时停止，不切换到旧实现。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
COLOR_MODEL = REPO_ROOT.parent / 'GodsEye_B_seed42/best.pt'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_assets(root):
    manifest = json.loads((HERE / 'asset_manifest.json').read_text())
    missing = [item['path'] for item in manifest['files'] if not (root / item['path']).is_file()]
    if missing:
        raise FileNotFoundError('Latest pipeline assets missing under ' + str(root) + ':\n' + '\n'.join(missing) + '\nSee extensions/latest/README.md. No baseline fallback was run.')
    for item in manifest['files']:
        path = root / item['path']
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError('Latest pipeline asset differs from accepted version: ' + item['path'])
    for item in manifest.get('repository_files', []):
        path = REPO_ROOT / item['path']
        if not path.is_file() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError('Repository model differs from accepted version: ' + item['path'])
    for item in manifest.get('source_files', []):
        path = HERE / item['path']
        if not path.is_file() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError('Frozen runtime source differs from accepted version: '+item['path'])
    return manifest


def default_pose_python():
    """优先显式解释器，再选择当前平台的隔离姿态环境。"""
    configured = os.environ.get('GODSEYE_POSE_PYTHON')
    if configured:
        return Path(configured)
    name = '.venv-latest-mac-pose' if sys.platform == 'darwin' else '.venv-latest-pose'
    local = REPO_ROOT / name / 'bin/python'
    return local if local.is_file() else Path(sys.executable)


def main(argv=None):
    p = argparse.ArgumentParser(description='统一入口 / Accepted Linux CPU latest pipeline: L192, full family pose, full5, deferred seg1280, CNN and beam512/depth3. Requires portrait 1080x1920 video.')
    p.add_argument('video', type=Path, nargs='?')
    p.add_argument('--assets', type=Path, default=Path(os.environ.get('GODSEYE_LATEST_ASSETS', HERE/'assets')))
    p.add_argument('--output', '--output-dir', dest='output', type=Path)
    p.add_argument('--scramble', help='Initial cube scramble; required for video processing')
    p.add_argument('--s0-frame', type=int, default=0)
    p.add_argument('--pose-python', type=Path, default=default_pose_python())
    p.add_argument('--focal-mm', type=float, default=14.0)
    p.add_argument('--sensor-h-mm', type=float, default=24.0)
    p.add_argument('--frame-manifest', type=Path, help='Optional exact frame/PTS manifest for reproducibility')
    p.add_argument('--check-assets', action='store_true', help='Verify complete asset bytes and exit, without loading models')
    p.add_argument('--check-only', action='store_true', help='Validate host dependencies and inputs; does not prove model inference')
    p.add_argument('--execution', choices=['serial','pipeline'], default='serial')
    p.add_argument('--queue-capacity', type=int, choices=[4,8], default=8)
    p.add_argument('--threads', type=int, choices=[1,2,4], default=4)
    p.add_argument('--color-conversion',choices=['reference','lut'],default='reference')
    p.add_argument('--experimental-color',choices=['hsv-ro','blue-guard-ro'],help='Experimental color and multi-orientation observation pipeline')
    p.add_argument('--experimental-action-cost',type=float,default=1.,help='Only applied with --experimental-color')
    p.add_argument('--locator-recovery', action='store_true')
    a = p.parse_args(argv)
    mac = sys.platform == 'darwin' and __import__('platform').machine() == 'arm64'
    if not mac and (sys.platform != 'linux' or __import__('platform').machine() not in ('x86_64', 'AMD64')): p.error('Supported hosts: Linux x86_64 or macOS ARM64; no automatic fallback')
    if not a.check_assets:
        if a.video is None or a.output is None or a.scramble is None:
            p.error('video, --output and --scramble are required')
        if not a.video.is_file(): p.error('Video does not exist: '+str(a.video))
        if a.output.exists(): p.error('Output must be a fresh directory')
        if a.focal_mm <= 0 or a.sensor_h_mm <= 0 or a.s0_frame < 0: p.error('Invalid camera calibration or initial frame')
        if not a.pose_python.is_file(): p.error('Pose Python interpreter does not exist')
    assets = a.assets.resolve()
    manifest = validate_assets(assets)
    if a.check_assets:
        print(json.dumps({'status':'PASS','files':len(manifest['files']),'assets':str(assets)})); return 0
    output = a.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=output.name+'.runtime-', dir=output.parent))
    native = {}
    if mac:
        from extensions.latest.macos import build_native
        native = build_native(HERE, work, manifest)
    merged = work/'frozen_runtime'
    shutil.copytree(HERE/'frozen_runtime', merged, ignore=shutil.ignore_patterns('__pycache__'))
    for item in manifest['files']:
        path = Path(item['path'])
        if path.parts[0] != 'frozen_runtime': continue
        destination = merged / Path(*path.parts[1:])
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists(): raise ValueError('Asset would overwrite source: '+str(path))
        destination.symlink_to(native.get(str(path), assets/path))
    families = merged/'plans/family_seed_recovery_20261014'
    config = dict(locator_recovery=a.locator_recovery,experimental_color=a.experimental_color,experimental_action_cost=a.experimental_action_cost,color_conversion=a.color_conversion,execution=a.execution,queue_capacity=a.queue_capacity,threads=a.threads,runtime_platform='macos_arm64_native' if mac else 'linux_original_native',source_root=str(merged),prior_runtime=str(merged),
        packed=str(families/'compact_reference_asset_20261014/assets_v1'),
        angular=str(families/'angular_grid_v2_union_20261014'),
        shared=str(families/'scanline_interval_disk_v1_20261014'),
        native_scanline=str(merged/'plans/baseline_top1_recall_gap_20261014/family_fusedprep_batchlift706_clean1024_20261014/query_scanline.so'),
        dependency_patch=str(HERE/'tools/defer_hull_postings.py'),
        asset_scope='complete_frozen_original',joint_seed_selection=False,query_policy='confidence50',budget_audit='fast',
        confidence_selection_stage='detect_once_then_same_effective_record_for_pose_and_all_quality',raw_complete_observation_audit=True,
        angle_grid_contract=True,layer_mode='unwrapped',segmentation_imgsz=1280,segmentation_deferred=True,
        mask_coordinate_policy='unletterbox_centered_nearest',generated_output=str(output/'generated'),
        video=str(a.video.resolve()),top16_assets=str(assets/'models/video_top16'),
        seg_model=str(assets/'models/segmentation/seg_best_edition3.pt'),color_model=str(COLOR_MODEL),
        table_dir=str(assets/'models/bfs_tables'),cube_polish=str(native.get('models/video_top16/native/cube_polish.so', assets/'models/video_top16/native/cube_polish.so')),
        locator=str(assets/'models/locator/locator_fp32.xml'),keypoints=str(assets/'models/video_top16/weights/keypoints/neck_mild_fp32.xml'),
        search_config=str(HERE/'search_defaults.json'),pose_python=str(a.pose_python.absolute()),scramble=a.scramble,s0_frame=a.s0_frame,
        focal_mm=a.focal_mm,sensor_h_mm=a.sensor_h_mm,cache_dir=str(work/'cache'),
        frame_manifest=str(a.frame_manifest.resolve()) if a.frame_manifest else None)
    cfg = work/'config.json'; cfg.write_text(json.dumps(config,indent=2))
    (work/'cache').mkdir()
    for name in ('yolo', 'matplotlib', 'numba'):
        (work/'cache'/name).mkdir()
    os.environ.update(ORT_DISABLE_TELEMETRY='1',YYF_LAYER_MODE='unwrapped',YYF_OFFLINE_ENFORCE='1',
        YYF_OFFLINE_LOG=str(work/'offline_events.jsonl'),GODSEYE_OFFLINE_BOOTSTRAP=str(HERE/'offline/bootstrap.py'),
        YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',PYTHONDONTWRITEBYTECODE='1',
        YOLO_CONFIG_DIR=str(work/'cache/yolo'),MPLCONFIGDIR=str(work/'cache/matplotlib'))
    args=[sys.executable,'-u','-S',str(HERE/'offline/bootstrap.py'),str(HERE/'tools/run_video_formal.py'),
          '--new-paths',str(cfg),'--output',str(output),'--cpu',str(0 if mac else min(os.sched_getaffinity(0))),'--seg-imgsz','1280']
    if a.check_only: args.append('--check-only')
    os.execv(sys.executable,args)
