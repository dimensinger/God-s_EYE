"""Correct optional-figure metadata in already generated v0.3 datasets."""
import json
from .phase00 import ROOT


def main():
    base = ROOT / "artifacts/pose_speedup_v03/20260925_run001"
    for path in (base / "phase00/recovered_development500",
                 base / "phase04/L0/train1024",
                 base / "phase04/L0/validation256"):
        report = path / "REPORT.md"
        content = report.read_text(encoding="utf-8")
        content = content.replace(
            "位置分布对照见 `real_vs_generated_spatial_heatmaps.png`；完整数值见 `comparison.json`。",
            "本轮未生成可选的位置分布图；完整数值见 `comparison.json`。")
        report.write_text(content, encoding="utf-8")
        config_path = path / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["v03_generator_wrapper"] = dict(corrected_visibility=True,
                                                optional_matplotlib_figure_omitted=True)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
