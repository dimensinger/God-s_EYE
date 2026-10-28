"""合并相邻相同动作: L L → L2, U' U' → U2.

用法:
    python scripts/compress_moves.py "L L F' D' F' U U ..."
    echo "L L F' D' F'" | python scripts/compress_moves.py
"""

import sys

def compress_moves(seq: str) -> tuple[str, int, int]:
    tokens = seq.strip().split()
    if not tokens:
        return seq, 0, 0
    result = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i] == tokens[i + 1]:
            base = tokens[i].rstrip("'")
            result.append(f"{base}2")
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return ' '.join(result), len(tokens), len(result)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        seq = ' '.join(sys.argv[1:])
    else:
        seq = sys.stdin.read().strip()
    compressed, n_in, n_out = compress_moves(seq)
    print(f"精简前: {n_in} 步")
    print(f"精简后: {n_out} 步")
    print()
    print(compressed)
