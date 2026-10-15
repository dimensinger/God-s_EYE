from __future__ import annotations

import argparse
import json

from absolute_cfop import analyze_formula


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("formula", nargs="?", default="")
    parser.add_argument("--base", default="white")
    args = parser.parse_args()

    print(json.dumps(analyze_formula(args.formula, args.base), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
