"""把已验收的逐帧结果渲染为中文介绍视频；不重跑推理、不修改解算轨迹。"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.shared.video_reader import VideoReader
from core.temporal.engine.cube_state import CubeStateEngine
from experiments.red_orange_ambiguity.run import orientations
from scripts.export_cached_frame_diagnostics import projection
from scripts.benchmark_latest_macos import normalized

BG = '#0d1522'
CARD = '#162234'
INK = '#edf3fa'
MUTED = '#9eb0c7'
ACCENT = '#61e2c0'
COLORS = ['#eef2f5', '#efd440', '#36bc79', '#397adf', '#ed595e', '#ef963c', '#526071', '#526071']
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'
FONTS = {s: ImageFont.truetype(FONT, s) for s in [16, 18, 20, 22, 24, 28, 32, 38, 44, 58, 88]}


def text(draw, xy, value, size=22, fill=INK):
    draw.text(xy, str(value), font=FONTS[size], fill=fill)


def fit(canvas, bgr, rect):
    x, y, w, h = rect
    scale = min(w / bgr.shape[1], h / bgr.shape[0])
    image = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (round(bgr.shape[1] * scale), round(bgr.shape[0] * scale))), cv2.COLOR_BGR2RGB))
    canvas.paste(image, (x + (w - image.width) // 2, y + (h - image.height) // 2))


def net(draw, colors, x, y, size=26):
    layout = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (3, 1)]
    for face, ((col, row), name) in enumerate(zip(layout, ['U', 'R', 'F', 'D', 'L', 'B'])):
        ox, oy = x + col * (3 * size + 7), y + row * (3 * size + 17)
        text(draw, (ox + size, oy - 18), name, 16, MUTED)
        for k in range(9):
            xx, yy = ox + (k % 3) * size, oy + (k // 3) * size
            draw.rounded_rectangle((xx, yy, xx + size - 2, yy + size - 2), radius=3, fill=COLORS[int(colors[face * 9 + k])])


def card(title, sub, lines, final=False):
    im = Image.new('RGB', (1600, 900), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((90, 100, 98, 760), fill=ACCENT)
    text(d, (145, 100), 'GOD’S EYE  /  魔方视觉解算', 28, ACCENT)
    text(d, (140, 190), title, 58)
    text(d, (145, 285), sub, 28, MUTED)
    for i, line in enumerate(lines):
        text(d, (145, 405 + i * 65), line, 28)
    text(d, (145, 795), '离线完整视频输入 → 姿态与颜色观测 → 时序搜索 → 动作序列重放', 22, MUTED)
    if final:
        text(d, (1160, 390), '54/54', 88, ACCENT)
        text(d, (1180, 510), '独立重放归位', 24, MUTED)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = json.loads(args.input.read_text())
    expected_sha = source['video_sha256']
    assert hashlib.sha256(Path(args.video).read_bytes()).hexdigest() == expected_sha
    run = args.run
    timings = [json.loads(s) for s in (run / 'frame_timings.jsonl').read_text().splitlines()]
    poses = [json.loads(s) for s in (run / 'pose_results.jsonl').read_text().splitlines()]
    candidate = json.loads((run / 'search_result.json').read_text())['candidates'][0]
    traces = {t['frame']: t for t in candidate['trace']}
    assert [m for t in candidate['trace'] for m in t['moves']] == candidate['path']
    K = np.asarray(json.loads((run / 'camera.json').read_text())['K'])
    engine = CubeStateEngine.solved()
    for m in source['scramble'].split():
        engine.apply_move(m)
    solved = CubeStateEngine.solved().get_all_facelets()
    reader = VideoReader(args.video, color_conversion='lut')
    fps, intro, outro = 30, 90, 150
    destination = args.output / f'{args.name}_解算介绍.mp4'
    log = (args.output / 'encode.log').open('w')
    proc = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-n',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1600x900', '-r', str(fps), '-i', '-',
        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(destination)], stdin=subprocess.PIPE, stderr=log)
    written = 0
    def write(im, count=1):
        nonlocal written
        data = im.tobytes()
        for _ in range(count):
            proc.stdin.write(data)
            written += 1
    title = card(args.name + ' · 从画面到动作', '完整视频解算介绍 / 全部帧约半速回放', [
        '左：原始画面   中：姿态投影与色块识别   右：魔方展开图',
        '底部：随观测推进的原始动作序列',
        '使用已验收的最终搜索轨迹，非实时推理演示'])
    title.save(args.output / 'cover.jpg')
    all_moves = candidate['path']
    completed, accepted = 0, 0
    last_event = None
    audit = []
    try:
        write(title, intro)
        for index, (t, pr) in enumerate(zip(timings, poses)):
            fid = t['frame_id']
            assert fid == pr['frame_id'] == index
            ok, bgr = reader.read()
            assert ok and reader.last_pts == t['pts']
            assert hashlib.sha256(bgr.tobytes()).hexdigest() == t['bgr_sha256']
            trace = traces.get(fid)
            start = completed
            if trace:
                for m in trace['moves']:
                    engine.apply_move(m)
                    completed += 1
                if trace['moves']:
                    last_event = (t['timestamp_s'], ' '.join(trace['moves']))
            accepted += int(t['accepted'])
            colors = t.get('color_array_snapshot')
            observed = [7] * 54
            if trace and colors is not None:
                observed = orientations(colors)[trace['orientation_candidate']]
            im = Image.new('RGB', (1600, 900), BG)
            d = ImageDraw.Draw(im)
            text(d, (35, 22), 'GOD’S EYE', 28, ACCENT)
            text(d, (245, 22), args.name + '  /  离线视觉解算回放', 28)
            text(d, (1180, 28), f'{t["timestamp_s"]:05.2f}s  |  帧 {fid:03d}/{len(timings)-1}', 22, MUTED)
            text(d, (35, 76), '打乱  ' + source['scramble'], 20, MUTED)
            for rect in [(25, 125, 365, 725), (385, 125, 1055, 725), (1075, 125, 1575, 725)]:
                d.rounded_rectangle(rect, radius=15, fill=CARD)
            text(d, (45, 137), '01  原始画面', 22)
            fit(im, bgr, (40, 175, 310, 545))
            text(d, (405, 137), '02  姿态投影 + 颜色识别', 22)
            record = pr.get('effective_record') or {}
            box = record.get('roi_xyxy') or record.get('locator_box_xyxy') or [0, 0, bgr.shape[1], bgr.shape[0]]
            x1, y1, x2, y2 = map(int, box)
            margin = int(max(x2 - x1, y2 - y1) * .18) + 15
            box = [max(0, x1-margin), max(0, y1-margin), min(bgr.shape[1], x2+margin), min(bgr.shape[0], y2+margin)]
            overlay = bgr
            saved = run / f'f{fid}_data.pkl'
            if saved.exists():
                with saved.open('rb') as handle:
                    data = pickle.load(handle)
                pose = {k: data[k] for k in ['rvec', 'tvec', 'axis', 'theta1_deg', 'theta2_deg']}
                contract = pr.get('angle_grid_contract')
                if contract:
                    pose['theta1_deg'], pose['theta2_deg'] = contract['raw_theta_deg']
                    overlay = projection(bgr, pose, contract['raw_colors_array'], K, colored=True)
            x1, y1, x2, y2 = box
            fit(im, overlay[y1:y2, x1:x2], (400, 180, 640, 365))
            d = ImageDraw.Draw(im)
            status = '观测接纳' if t['accepted'] else '本帧未接纳 · 轨迹保持上一状态'
            text(d, (410, 560), status, 22, ACCENT if t['accepted'] else MUTED)
            known = int(np.count_nonzero(np.asarray(observed) != 7))
            text(d, (410, 596), f'已接纳 {accepted} 帧  /  当前可用颜色 {known}/54', 20, MUTED)
            current = '—' if last_event is None else last_event[1]
            text(d, (410, 640), '最近识别动作', 20, MUTED)
            text(d, (605, 625), current, 44, ACCENT)
            text(d, (410, 689), f'已重建 {completed}/{len(all_moves)} 个动作  ·  蓝色保护 / 红橙歧义处理', 18, MUTED)
            text(d, (1100, 137), '03  当前观测（按轨迹对齐）', 22)
            net(d, observed, 1140, 188, 23)
            text(d, (1100, 444), '04  搜索重建状态', 22)
            net(d, engine.get_all_facelets(), 1140, 485, 22)
            text(d, (35, 738), '识别步骤', 22)
            text(d, (190, 741), '已完成为青色；当前区间新增动作高亮；灰色为尚未到达的步骤', 18, MUTED)
            for j, move in enumerate(all_moves):
                xx, yy = 35 + (j % 27) * 56, 775 + (j // 27) * 32
                if start <= j < completed:
                    d.rounded_rectangle((xx-3, yy, xx+48, yy+30), radius=5, fill='#285c59')
                text(d, (xx, yy), move, 22, ACCENT if j < completed else '#506077')
            d.rectangle((35, 878, 1565, 881), fill='#28374b')
            d.rectangle((35, 878, 35 + round(1530*(index+1)/len(timings)), 881), fill=ACCENT)
            write(im)
            audit.append(dict(frame_id=fid, pts=t['pts'], source_seconds=t['timestamp_s'], output_frame=intro+index,
                              completed_moves=completed, accepted=bool(t['accepted']), hash_verified=True))
            if index in [len(timings)//2, len(timings)-1]:
                im.save(args.output / f'preview_{index:04d}.jpg', quality=92)
            if (index+1) % 100 == 0:
                print(f'{args.name}: {index+1}/{len(timings)}', flush=True)
        assert len(timings) == len(poses) and not reader.read()[0]
        assert completed == len(all_moves)
        assert engine.get_all_facelets() == candidate['colors'] == solved
        reference = bool(source.get('reference_lines'))
        if reference:
            assert normalized(all_moves) == normalized(' '.join(source['reference_lines']).split())
        ending = card('从给定打乱出发，重放归位', args.name + ' / 完整视频验收通过', [
            f'{len(timings)} 帧完整处理   ·   {accepted} 帧接纳   ·   {completed} 个原始动作',
            '规范化步骤与人工复盘一致' if reference else '输出轨迹重放通过；尚无人工逐动作真值',
            '动作按观测区间末帧显示，区间内时刻未逐一标注',
            '灰色表示未知观测；重建状态为离线搜索结果'], final=True)
        write(ending, outro)
        ending.save(args.output / 'summary.jpg')
    finally:
        reader.release()
        proc.stdin.close()
        code = proc.wait()
        log.close()
    assert code == 0
    report = dict(video=str(destination.resolve()), source_video=args.video, source_sha256=expected_sha,
                  run=str(run.resolve()), source_frames=len(timings), encoded_frames=written, fps=fps,
                  duration_seconds=written/fps, accepted_frames=accepted, moves=completed, solved_facelets=54,
                  all_source_pts_bgr_hashes_verified=True, mode='offline final-rank0 replay, one output frame per source frame',
                  intro_frames=intro, outro_frames=outro, frame_timeline=audit)
    (args.output / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (args.output / 'moves.txt').write_text(' '.join(all_moves)+'\n')
    print('DONE', destination, flush=True)


if __name__ == '__main__':
    main()
