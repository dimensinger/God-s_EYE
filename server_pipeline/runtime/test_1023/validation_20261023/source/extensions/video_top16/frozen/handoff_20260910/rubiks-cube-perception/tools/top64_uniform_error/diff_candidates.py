"""Golden-regression diff: compare two predictions.jsonl candidate sets.

用于 Step B 结果保持闸门：把 L0 改后重算的 predictions 与基线（旧代码）逐帧
比对候选的 candidate_id。口径分三档：

  - ordered:   全部 candidate_id 的排名顺序也逐位一致（最强保证）
  - set:       集合一致（允许排序漂移）
  - set_pct:   交叠比例（>0 才可能进下一步评估）

两边的候选个数必须相同，长度不同按不匹配报告（自 2026-09-17 起每帧槽位数由
配置 ``final_limit`` 给出，合法候选不足时该帧会少于槽位数，长度比对因此更
重要，不能静默跳过）。

用法（从仓库根目录）：
    python -m tools.top64_uniform_error.diff_candidates \
        --baseline artifacts/.../run_first/predictions.jsonl \
        --current  artifacts/.../run_first_L0smoke/predictions.jsonl
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def _ids(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[row["frame_key"]] = [c["candidate_id"] for c in row.get("candidates", [])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--current", type=Path, required=True)
    args = ap.parse_args()

    base = _ids(args.baseline)
    curr = _ids(args.current)

    missing = sorted(set(base) - set(curr))
    extra = sorted(set(curr) - set(base))
    common = sorted(set(base) & set(curr))

    ordered = 0
    set_match = 0
    set_pct_sum = 0.0
    n = 0
    for fk in common:
        b, c = base[fk], curr[fk]
        if len(b) != len(c):
            print(f"{fk}: LENGTH MISMATCH base={len(b)} curr={len(c)}")
            continue
        n += 1
        if b == c:
            ordered += 1
            set_match += 1
        elif set(b) == set(c):
            set_match += 1
        inter = len(set(b) & set(c))
        set_pct_sum += inter / len(b) if b else 0.0
        if b != c:
            diffs = [i for i in range(len(b)) if b[i] != c[i]]
            print(f"{fk}: {len(diffs)}/{len(b)} positions differ "
                  f"(set_intersection={inter}) first_diffs={diffs[:5]}")

    print(f"\n=== summary ===")
    print(f"baseline frames: {len(base)}  current frames: {len(curr)}")
    print(f"common: {len(common)}  missing: {len(missing)}  extra: {len(extra)}")
    print(f"ordered-identical: {ordered}/{n}")
    print(f"set-identical:     {set_match}/{n}")
    print(f"mean set overlap:  {set_pct_sum / n:.4f}" if n else "n/a")
    if missing:
        print("missing frames:", missing)
    if extra:
        print("extra frames:", extra)


if __name__ == "__main__":
    main()
