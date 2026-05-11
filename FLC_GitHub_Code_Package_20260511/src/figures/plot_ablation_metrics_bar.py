from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(r"E:\Interpolation\结果\eg_ablation_real")
METRICS = ROOT / "real_case_flc_ablation_metrics.csv"
OUT_PNG = ROOT / "figure_ablation_metrics_bar.png"
OUT_TIF = ROOT / "figure_ablation_metrics_bar.tif"

MODELS = [
    ("Z1 baseline", "Z1"),
    ("FLC full", "FLC-full"),
    ("FLC no-decay", "FLC-no-decay"),
    ("FLC symmetric", "FLC-symmetric"),
]

COLORS = ["#9E9E9E", "#4C78A8", "#59A14F", "#E15759"]


def main():
    df = pd.read_csv(METRICS)
    order = [m[0] for m in MODELS]
    df = df[df["model"].isin(order)].copy()
    df["model"] = pd.Categorical(df["model"], order, ordered=True)
    df = df.sort_values("model")

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(3.65, 2.55), dpi=600)
    x = np.arange(len(MODELS))
    width = 0.34
    rmse = df["RMSE"].to_numpy()
    mae = df["MAE"].to_numpy()

    ax.bar(x - width / 2, rmse, width, color=COLORS, alpha=0.9, label="RMSE")
    ax.bar(x + width / 2, mae, width, color=COLORS, alpha=0.38, label="MAE")

    for i, (r, m) in enumerate(zip(rmse, mae)):
        ax.text(i - width / 2, r + 0.7, f"{r:.1f}", ha="center", va="bottom", fontsize=6.5)
        ax.text(i + width / 2, m + 0.7, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in MODELS], rotation=25, ha="right")
    ax.set_ylabel("Error metric (m)")
    ax.set_ylim(0, max(rmse) * 1.20)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
    fig.savefig(OUT_TIF, dpi=600, bbox_inches="tight")
    print(OUT_PNG)
    print(OUT_TIF)


if __name__ == "__main__":
    main()
