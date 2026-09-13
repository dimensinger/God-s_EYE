"""颜色标注分析与可视化.

从 color_annotations.json 训练 Mahalanobis 中心 + 可靠半径,
生成交互式 3D 散点图(可拖动)和距离分布直方图.

运行:
    conda activate cube_visualization
    python test/analyze_color_annotations.py \
        test/label_color.color_annotations.json \
        --out-dir test/module_d_state/development/color_analysis
"""
import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


COLOR_NAMES = {
    0: "White", 1: "Yellow", 2: "Green",
    3: "Blue",  4: "Red",   5: "Orange",
}
COLOR_ABBR = {0: "W", 1: "Y", 2: "G", 3: "B", 4: "R", 5: "O"}
# Plotly 用的颜色 (近似 sRGB)
COLOR_RGB = {
    0: (220, 220, 220), 1: (255, 215, 0), 2: (0, 180, 0),
    3: (0, 100, 200),   4: (200, 0, 0),   5: (255, 140, 0),
}


def _to_plotly_color(cid: int, alpha: float = 1.0) -> str:
    r, g, b = COLOR_RGB[cid]
    return f"rgba({r},{g},{b},{alpha})"


def compute_stats(annotations: list) -> dict:
    """计算每色的 Mahalanobis 中心、协方差、可靠半径."""
    per_color = {cid: [] for cid in COLOR_NAMES}
    for ann in annotations:
        per_color[ann["color_id"]].append(ann["lab"])

    stats = {}
    for cid, labs in per_color.items():
        arr = np.array(labs, dtype=np.float64)
        mu = np.median(arr, axis=0)
        cov = np.cov(arr, rowvar=False)
        # 正则化协方差 (防止奇异)
        cov += np.eye(3) * 1e-6
        inv_cov = np.linalg.inv(cov)

        # Mahalanobis 距离
        diffs = arr - mu
        dists = np.sqrt(np.sum(diffs @ inv_cov * diffs, axis=1))

        radius_90 = float(np.percentile(dists, 90))
        radius_95 = float(np.percentile(dists, 95))

        stats[cid] = {
            "color_name": COLOR_NAMES[cid],
            "count": int(len(arr)),
            "center_lab": mu.tolist(),
            "cov_lab": cov.tolist(),
            "inv_cov": inv_cov.tolist(),
            "radius_90": radius_90,
            "radius_95": radius_95,
            "distances": dists.tolist(),
            "samples": arr.tolist(),
        }
    return stats


def ellipsoid_mesh(mu: np.ndarray, cov: np.ndarray, radius: float, n_points: int = 30):
    """生成 Mahalanobis 距离 = radius 的椭球 mesh."""
    # 协方差矩阵的 Cholesky: cov = L @ L.T
    L = np.linalg.cholesky(cov)

    # 单位球参数
    u = np.linspace(0, 2 * np.pi, n_points)
    v = np.linspace(-np.pi / 2, np.pi / 2, n_points)
    U, V = np.meshgrid(u, v)

    # 单位球上的点
    x = np.cos(V) * np.cos(U)
    y = np.cos(V) * np.sin(U)
    z = np.sin(V)

    # 映射到椭球: p = mu + radius * L @ [x,y,z]
    sphere = np.stack([x, y, z], axis=-1)  # (n, n, 3)
    ell = mu + radius * (sphere @ L.T)

    return ell[..., 0], ell[..., 1], ell[..., 2]


def build_3d_plot(stats: dict) -> go.Figure:
    """交互式 3D Lab 散点 + 椭球."""
    fig = go.Figure()

    for cid, st in stats.items():
        arr = np.array(st["samples"])
        mu = np.array(st["center_lab"])

        # 散点
        fig.add_trace(go.Scatter3d(
            x=arr[:, 1], y=arr[:, 2], z=arr[:, 0],
            mode="markers",
            marker=dict(size=3, color=_to_plotly_color(cid, 0.8)),
            name=f"{COLOR_ABBR[cid]} {st['color_name']} (n={st['count']})",
            hovertemplate=(
                f"L=%{{z:.1f}}<br>a=%{{x:.1f}}<br>b=%{{y:.1f}}<br>"
                f"color={st['color_name']}<extra></extra>"
            ),
        ))

        # 中心点 (大)
        fig.add_trace(go.Scatter3d(
            x=[mu[1]], y=[mu[2]], z=[mu[0]],
            mode="markers",
            marker=dict(size=8, color=_to_plotly_color(cid, 1.0),
                        symbol="diamond", line=dict(color="black", width=1)),
            name=f"{COLOR_ABBR[cid]} center",
            showlegend=False,
            hovertemplate=(
                f"CENTER {st['color_name']}<br>L={mu[0]:.1f}<br>"
                f"a={mu[1]:.1f}<br>b={mu[2]:.1f}<extra></extra>"
            ),
        ))

        # 90% 椭球 (半透明 surface)
        cov = np.array(st["cov_lab"])
        r90 = st["radius_90"]
        ex, ey, ez = ellipsoid_mesh(mu, cov, r90)
        fig.add_trace(go.Surface(
            x=ey, y=ez, z=ex,
            colorscale=[[0, _to_plotly_color(cid, 0.15)],
                        [1, _to_plotly_color(cid, 0.15)]],
            showscale=False,
            name=f"{COLOR_ABBR[cid]} 90% ellipsoid",
            showlegend=False,
            hoverinfo="skip",
        ))

    fig.update_layout(
        title="Lab 3D 颜色分布 (拖动旋转, 滚轮缩放)",
        scene=dict(
            xaxis_title="a",
            yaxis_title="b",
            zaxis_title="L",
            aspectmode="cube",
        ),
        width=900,
        height=700,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig


def build_histogram(stats: dict) -> go.Figure:
    """每色 Mahalanobis 距离分布直方图 (2x3 子图)."""
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[f"{COLOR_ABBR[cid]} {st['color_name']}"
                        for cid, st in sorted(stats.items())],
    )

    positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
    for (cid, st), (r, c) in zip(sorted(stats.items()), positions):
        dists = np.array(st["distances"])
        r90 = st["radius_90"]
        r95 = st["radius_95"]

        fig.add_trace(go.Histogram(
            x=dists,
            nbinsx=15,
            marker_color=_to_plotly_color(cid, 0.7),
            name=f"{COLOR_ABBR[cid]}",
            showlegend=False,
        ), row=r, col=c)

        # 90% 虚线
        fig.add_vline(x=r90, line=dict(dash="dash", color="red", width=2),
                      row=r, col=c)
        # 95% 点线
        fig.add_vline(x=r95, line=dict(dash="dot", color="orange", width=2),
                      row=r, col=c)

        fig.update_xaxes(title_text="Mahalanobis distance", row=r, col=c)
        fig.update_yaxes(title_text="count", row=r, col=c)

    fig.update_layout(
        title="每色 Mahalanobis 距离分布 (红线=90%半径, 橙线=95%半径)",
        height=600,
        width=1000,
    )
    return fig


def print_stats_table(stats: dict) -> None:
    print("=" * 70)
    print("颜色 Mahalanobis 统计")
    print("=" * 70)
    print(f"{'Color':>8}  {'n':>4}  {'L':>7}  {'a':>7}  {'b':>7}  {'r90':>6}  {'r95':>6}")
    print("-" * 70)
    for cid, st in sorted(stats.items()):
        L, a, b = st["center_lab"]
        print(f"{st['color_name']:>8}  {st['count']:4d}  {L:7.1f}  {a:7.1f}  {b:7.1f}  {st['radius_90']:6.2f}  {st['radius_95']:6.2f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json", help="标注 JSON 文件路径")
    parser.add_argument("--out-dir", default="test/module_d_state/development/color_analysis", help="输出目录")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.json, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = compute_stats(data["annotations"])
    print_stats_table(stats)

    # 保存统计 JSON
    stats_path = out_dir / "color_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        # 去掉大数组 samples/distances 再存, 只存关键参数
        slim = {}
        for cid, st in stats.items():
            slim[cid] = {
                "color_name": st["color_name"],
                "count": st["count"],
                "center_lab": st["center_lab"],
                "radius_90": st["radius_90"],
                "radius_95": st["radius_95"],
            }
        json.dump(slim, f, ensure_ascii=False, indent=2)
    print(f"\nSaved stats to {stats_path}")

    # 保存完整 Mahalanobis 参数 (供 BitboardSynthesizer 加载)
    mahal_path = out_dir / "mahal_params.json"
    with open(mahal_path, "w", encoding="utf-8") as f:
        mahal = {}
        for cid, st in stats.items():
            mahal[cid] = {
                "color_name": st["color_name"],
                "center_lab": st["center_lab"],
                "inv_cov": st["inv_cov"],
                "radius_90": st["radius_90"],
                "radius_95": st["radius_95"],
            }
        json.dump(mahal, f, ensure_ascii=False, indent=2)
    print(f"Saved Mahalanobis params to {mahal_path}")

    # 3D 交互图
    fig3d = build_3d_plot(stats)
    html3d = out_dir / "lab_3d_scatter.html"
    fig3d.write_html(str(html3d))
    print(f"Saved interactive 3D plot to {html3d}")

    # 直方图
    fighist = build_histogram(stats)
    htmlhist = out_dir / "distance_histograms.html"
    fighist.write_html(str(htmlhist))
    print(f"Saved histograms to {htmlhist}")

    # 静态 PNG (备用)
    png3d = out_dir / "lab_3d_scatter.png"
    fig3d.write_image(str(png3d), scale=2)
    print(f"Saved 3D PNG to {png3d}")

    pnghist = out_dir / "distance_histograms.png"
    fighist.write_image(str(pnghist), scale=2)
    print(f"Saved histogram PNG to {pnghist}")


if __name__ == "__main__":
    main()
