from __future__ import annotations

import argparse
import json
import sys

from cfop_solver import analyze_formula


def format_point(point: dict | None) -> str:
    if point is None:
        return "未完成"
    return f"第 {point['turn_index']} 个层转 / token {point['token_index']} ({point['token']})"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="CFOP solve analyzer prototype")
    parser.add_argument("formula", nargs="?", default="", help="完整复原公式，使用空格分隔")
    parser.add_argument(
        "--base",
        default="auto",
        help="auto/white/yellow/green/blue/red/orange，也支持中文颜色",
    )
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    args = parser.parse_args()

    result = analyze_formula(args.formula, base=args.base)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    selected = result["selected"]
    print("CFOP 魔方求解运算器 - 原型分析")
    print("=" * 42)
    print(f"输入公式: {result['formula'] or '(空公式 / 已复原态)'}")
    print(f"逆推打乱: {result['inverse_scramble'] or '(无)'}")
    print(
        "操作统计: "
        f"{result['state_turn_count']} 个层转 / "
        f"{result.get('basis_turn_count', 0)} 个整体转体 / "
        f"{result['token_count']} 个 token"
    )
    print(f"最终复原校验: {'通过' if result['final_solved'] else '失败'}")
    print(f"分析底色: {selected['base_color_zh']} ({selected['base_color']})")
    print("分析坐标:", ", ".join(f"{k}={v}" for k, v in selected["basis"].items()))
    print()

    print("阶段完成点")
    for stage in ("C", "F", "O", "P"):
        print(f"  {stage}: {format_point(selected['milestones'][stage])}")
    print()

    print("阶段步数")
    for stage in ("C", "F", "O", "P"):
        turns = selected["stage_turns"][stage]
        print(f"  {stage}: {'未完成' if turns is None else str(turns) + ' 步'}")
    print()

    print("Cross 子目标")
    for slot, goal in selected["cross_goals"].items():
        print(f"  {goal['label']} ({slot}): {format_point(goal['completed_at'])}")
    print()

    print("F2L 子目标")
    for slot, goal in selected["f2l_goals"].items():
        print(f"  {goal['label']} ({slot}): {format_point(goal['completed_at'])}")


if __name__ == "__main__":
    main()
