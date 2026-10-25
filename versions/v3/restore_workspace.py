"""Restore the recorded layout into a NEW Linux directory; never run inference."""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OLD = '/mnt/d/Projects/other/GodsEye'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--assets-workspace', type=Path)
    a = p.parse_args()
    if sys.platform != 'linux':
        p.error('Restore using Linux / WSL; native assets require Linux.')
    destination = a.destination.resolve()
    if destination.exists():
        p.error('Destination must not exist; refusing to overwrite.')
    links = ['test_1023/run_20261023', 'test_1023/test_videos',
             'test_1023/diagnosis_20261023/locator_recovery.runtime-f647y65_/frozen_runtime']
    if a.assets_workspace:
        assets = a.assets_workspace.resolve()
        missing = [str(assets / rel) for rel in links if not (assets / rel).exists()]
        if missing:
            p.error('Missing external resources: ' + ', '.join(missing))
    shutil.copytree(HERE / 'workspace', destination)
    source = destination / 'test_1023/validation_20261023/source'
    source.mkdir(parents=True)
    for name in ['core', 'extensions']:
        shutil.copytree(REPO / name, source / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for f in (HERE / 'source_overlay').rglob('*'):
        if f.is_file():
            out = source / f.relative_to(HERE / 'source_overlay')
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
    remapped = 0
    for f in destination.rglob('*'):
        if f.is_file() and f.suffix in ('.py', '.json', '.md', '.txt'):
            value = f.read_text(encoding='utf-8-sig')
            if OLD in value:
                f.write_text(value.replace(OLD, str(destination)), encoding='utf-8')
                remapped += 1
    if a.assets_workspace:
        for rel in links:
            link = destination / rel
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(assets / rel, target_is_directory=True)
    command = [str(destination / 'test_1023/run_20261023/main/bin/python'),
               str(destination / 'test_1023/v3_20261024_13p24/launch_workflow.py')]
    print(json.dumps(dict(destination=str(destination), remapped_text_files=remapped,
                         assets_linked=bool(a.assets_workspace), launch_argv=command,
                         inference_started=False,
                         note='Verify performance-core affinity before launching. Default case is 13p24.'), indent=2))

if __name__ == '__main__':
    main()
