"""Use the existing simulator in the pose environment without its optional plot."""
import argparse
import json
import sys
import types
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--geometry-seed", type=int, required=True)
    parser.add_argument("--error-seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if "matplotlib" not in sys.modules:
        package = types.ModuleType("matplotlib")
        package.__path__ = []
        sys.modules["matplotlib"] = package
        sys.modules["matplotlib.pyplot"] = types.ModuleType("matplotlib.pyplot")
    from tools.pose_joint_error import generate_realistic_joint_error_500 as source
    from tools.pose_mixed_joint.perspective_generator import corrected_generator_visibility
    source.make_figure = lambda *_args, **_kwargs: None
    sys.argv = [source.__file__, "--count", str(args.count),
                "--geometry-seed", str(args.geometry_seed),
                "--error-seed", str(args.error_seed), "--out", args.out]
    with corrected_generator_visibility():
        source.main()
    output = Path(args.out)
    report = output / "REPORT.md"
    text = report.read_text(encoding="utf-8")
    text = text.replace("位置分布对照见 `real_vs_generated_spatial_heatmaps.png`；完整数值见 `comparison.json`。",
                        "训练用数据未生成可选的位置分布图；完整数值见 `comparison.json`。")
    report.write_text(text, encoding="utf-8")
    config_path = output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["v03_generator_wrapper"] = dict(corrected_visibility=True,
                                           optional_matplotlib_figure_omitted=True)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
