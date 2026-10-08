"""检查本机动态库可加载且导出 cube_polish 符号。"""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path


def main() -> None:
    default = Path(__file__).with_name(
        "cube_polish.dll" if os.name == "nt" else "cube_polish_native.so"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=default)
    args = parser.parse_args()
    path = args.library.resolve()
    library = ctypes.CDLL(str(path))
    getattr(library, "cube_polish")
    print(f"OK: loaded cube_polish from {path}")


if __name__ == "__main__":
    main()
