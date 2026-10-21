"""macOS ARM64 原生构建；原始发布资源先校验，构建产物另存。"""
import ctypes
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys


def build_native(here, work, manifest):
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        raise RuntimeError('Mac native build requires darwin arm64')
    root = here.parents[1]
    outputs, receipts = {}, []
    compiler = subprocess.check_output(['xcrun', '--find', 'clang++'], text=True).strip()
    version = subprocess.check_output([compiler, '--version'], text=True)
    sdk = subprocess.check_output(['xcrun', '--show-sdk-path'], text=True).strip()
    for row in manifest['files']:
        rel = Path(row['path'])
        if rel.suffix != '.so':
            continue
        if rel.name == 'cube_polish.so':
            source = root/'extensions/video_top16/frozen/handoff_20260910/rubiks-cube-perception/test/positionSolve/native/cube_polish.c'
            language = ['-x', 'c', '-std=c99']
        else:
            source = here/rel.with_suffix('.cpp')
            if rel.name == 'fused_prepare_kernel.so':
                source = source.with_name('fused_prepare.cpp')
            language = ['-std=c++17']
        output = work/'macos_native'/rel
        output.parent.mkdir(parents=True, exist_ok=True)
        flags = language + ['-isysroot', sdk, '-O3', '-fno-fast-math', '-ffp-contract=off', '-dynamiclib', '-fPIC']
        subprocess.run([compiler, *flags, str(source), '-o', str(output)], check=True)
        ctypes.CDLL(str(output))
        receipts.append(dict(path=str(rel), source=str(source.relative_to(root)),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            library_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), flags=flags))
        outputs[str(rel)] = output
    (work/'macos_build.json').write_text(json.dumps(dict(platform=platform.platform(),
        compiler=version, libraries=receipts, numerical_parity='requires video validation'), indent=2))
    return outputs
