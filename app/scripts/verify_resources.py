"""Verify the exact runtime assets and the source of the Windows native DLL."""
import hashlib
import json
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[1]
REPO = APP.parent
sys.path.insert(0, str(APP))
from video_recognition_backend.web_app import MODEL_FILES

def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()

def verify():
    shipped = json.loads((REPO / 'models/APP_RUNTIME_MANIFEST.json').read_text(encoding='utf-8'))
    for entry in shipped['files']:
        path = REPO / entry['path']
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('Shipped resource checksum mismatch: ' + entry['path'])
    manifest = json.loads((REPO / 'models/YYF_ASSET_MANIFEST.json').read_text(encoding='utf-8'))
    entries = {item['path']: item for item in manifest['files']}
    count = 0
    for relative in MODEL_FILES:
        if '/native/' in relative:
            continue
        entry = entries['models/' + relative]
        path = REPO / 'models' / relative
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('Resource checksum mismatch: ' + relative)
        count += 1
    native = REPO / 'models/video_top16/native'
    build = json.loads((native / 'cube_polish.build.json').read_text(encoding='utf-8'))
    source = REPO / 'extensions/video_top16/frozen/handoff_20260910/rubiks-cube-perception/test/positionSolve/native'
    for name, key in [('cube_polish.c', 'source_sha256'), ('cube_polish.h', 'header_sha256')]:
        if digest(source / name) != build[key]:
            raise ValueError('Native source mismatch: ' + name)
    if digest(native / 'cube_polish.dll') != build['library_sha256']:
        raise ValueError('Native library checksum mismatch')
    print(json.dumps(dict(verified_assets=count, native_verified=True, models_dir=str(REPO / 'models'))))

if __name__ == '__main__':
    verify()
