"""剔除间距 < min_gap 的相邻帧, 保留第一个."""

import sys
from pathlib import Path

def filter_close(input_path: Path, min_gap: int = 5) -> list:
    fids = [int(x) for x in input_path.read_text().strip().split(',')]
    filtered = [fids[0]]
    for f in fids[1:]:
        if f - filtered[-1] >= min_gap:
            filtered.append(f)
    return filtered

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"用法: python {sys.argv[0]} <frame_index.txt> [min_gap=5]")
        sys.exit(1)
    path = Path(sys.argv[1])
    gap = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    result = filter_close(path, gap)
    print(f"原始: {len(open(path).read().strip().split(','))} → 剔除后: {len(result)} (min_gap={gap})")
    path.write_text(','.join(str(x) for x in result))
    print(f"已写回: {path}")
