"""Build the C99 Newton kernel without downloading tools or enabling fast-math.

Windows / Zig (PowerShell):
  python test/module_c_pose/development/solver_lab/native/build_cube_polish.py --cc D:/path/to/zig.exe
GCC or Clang:
  python test/module_c_pose/development/solver_lab/native/build_cube_polish.py --cc /usr/bin/clang

The --cc argument names one compiler executable, not a shell command. Zig's
``cc`` subcommand is inserted automatically. Outputs are checked in a fresh
Python process for the host architecture and required symbol before publishing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import uuid


DIRECTORY = Path(__file__).resolve().parent
SOURCE = DIRECTORY / "cube_polish.c"
HEADER = DIRECTORY / "cube_polish.h"
DEFAULT_OUTPUT = DIRECTORY / (
    "cube_polish.dll" if os.name == "nt" else "cube_polish_native.so"
)


def resolve_compiler(requested):
    if requested:
        found = shutil.which(requested)
        if found is None and Path(requested).is_file():
            found = str(Path(requested).resolve())
        if found is None:
            raise FileNotFoundError(f"Compiler not found: {requested}")
        return Path(found).resolve()
    for name in ("zig", "clang", "gcc", "cc"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    raise FileNotFoundError("No C compiler found. Specify --cc with a Zig, GCC, or Clang executable.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cc", help="Zig, GCC, or Clang executable path (not a shell command)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / ".build-cache",
                        help="Writable Zig cache directory; used only for Zig")
    args = parser.parse_args()
    compiler = resolve_compiler(args.cc)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    is_zig = compiler.stem.lower() == "zig"
    command = [str(compiler)] + (["cc"] if is_zig else [])
    flags = ["-std=c99", "-O3", "-fno-fast-math", "-ffp-contract=off",
             "-Wall", "-Wextra", "-Werror", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    if platform.machine().lower() in ("amd64", "x86_64", "x86", "i386", "i686"):
        flags.append("-m64" if struct.calcsize("P") == 8 else "-m32")
    # Build into a unique sibling and publish only a successfully loadable DLL.
    temporary = output.with_name(output.stem + ".building-" + uuid.uuid4().hex + output.suffix)
    build_command = command + flags + [str(SOURCE), "-o", str(temporary), "-lm"]
    environment = os.environ.copy()
    if is_zig:
        cache = args.cache_dir.resolve()
        environment["ZIG_GLOBAL_CACHE_DIR"] = str(cache / "global")
        environment["ZIG_LOCAL_CACHE_DIR"] = str(cache / "local")
    print(json.dumps({"compiler": str(compiler), "command": build_command,
                      "output": str(output)}, indent=2), flush=True)
    try:
        subprocess.run(build_command, check=True, env=environment)
        subprocess.run([sys.executable, "-c",
                        "import ctypes,sys; library=ctypes.CDLL(sys.argv[1]); library.cube_polish",
                        str(temporary)], check=True)
        os.replace(temporary, output)
    finally:
        # The only cleanup target is this exact, newly created temporary file.
        if temporary.is_file():
            temporary.unlink()
    version_command = [str(compiler), "version" if is_zig else "--version"]
    version = subprocess.run(version_command, check=True, capture_output=True,
                             text=True, env=environment).stdout.strip()
    record = dict(compiler=str(compiler), compiler_version=version,
                  flags=flags, source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  header_sha256=hashlib.sha256(HEADER.read_bytes()).hexdigest(),
                  library_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                  platform=platform.platform(), python_bits=8*struct.calcsize("P"))
    metadata = output.with_suffix(".build.json")
    metadata.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"built": str(output), "metadata": str(metadata),
                      "sha256": record["library_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
