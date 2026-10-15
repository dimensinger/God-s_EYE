"""Import only expected model assets from a directory, ZIP or TAR archive."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from video_recognition_backend.web_app import MODEL_FILES, VideoPipeline


def install(source):
    models = ROOT.parent / 'models'
    installed = []
    with contextlib.ExitStack() as stack:
        if source.is_dir():
            paths = [path for path in source.rglob('*') if path.is_file()]
            names = {str(path.relative_to(source)).replace('\\', '/'): path for path in paths}
            def open_member(name):
                return names[name].open('rb')
        elif zipfile.is_zipfile(source):
            archive = stack.enter_context(zipfile.ZipFile(source))
            names = {name.replace('\\', '/'): name for name in archive.namelist() if not name.endswith('/')}
            def open_member(name):
                return archive.open(names[name])
        else:
            archive = stack.enter_context(tarfile.open(source))
            names = {item.name.replace('\\', '/'): item for item in archive.getmembers() if item.isfile()}
            def open_member(name):
                return archive.extractfile(names[name])
        for relative in MODEL_FILES:
            matches = [name for name in names if '__MACOSX' not in name.split('/')
                       and (name == relative or name.endswith('/' + relative))]
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError(f'模型文件有多个候选，无法确定来源：{relative}')
            target = (models / relative).resolve()
            if not target.is_relative_to(models.resolve()):
                raise ValueError('模型目标路径超出 models 目录')
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.tmp')
            try:
                with open_member(matches[0]) as handle, temporary.open('wb') as output:
                    shutil.copyfileobj(handle, output)
                if temporary.stat().st_size == 0:
                    raise ValueError(f'模型文件为空：{relative}')
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            installed.append(relative)
    return dict(installed=installed, **VideoPipeline().readiness())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    print(json.dumps(install(args.source.resolve()), ensure_ascii=False, indent=2))
