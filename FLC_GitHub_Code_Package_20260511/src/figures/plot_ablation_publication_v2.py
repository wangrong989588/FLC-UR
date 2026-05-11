from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(r"E:\Interpolation\结果\eg_ablation_real")
METRICS = ROOT / "real_case_flc_ablation_metrics.csv"
PRED = ROOT / "real_case_flc_ablation_validation_predictions.csv"
OUT_PNG = ROOT / "figure_ablation_publication_v2.png"
OUT_TIF = ROOT / "figure_ablation_publication_v2.tif"


MODELS = [
    ("Z1 baseline", r"$Z_1$"),
    ("FLC full", "Full"),
    ("FLC no-decay", "No-decay"),
    ("FLC symmetric", "Symmetric"),
]

COLORS = {
    "Z1 baseline": "#9E9E9E",
    "FLC full": "#4C78A8",
    "FLC no-decay": "#59A14F",
    "FLC symmetric": "#E15759",
}


def main():
    metrics = pd.read_csv(METRICS)
    pred = pd.read_csv(PRED)

    metrics = metrics[metrics["model"].isin([m[0] for m in MODELS])].copy()
    metrics["model"] = pd.Categorical(metrics["model"], [m[0] for m in MODELS], ordered=True)
    metrics = metrics.sort_values("model")

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.1, 2.65), dpi=600,
        gridspec_kw={"width_ratios": [1.05, 1.25]}
    )

    # Panel a: RMSE and MAE bars
    x = np.arange(len(MODELS))
    width = 0.34
    rmse = metrics["RMSE"].to_numpy()
    mae = metrics["MAE"].to_numpy()
    model_names = [m[0] for m in MODELS]
    tick_labels = [m[1] for m in MODELS]
    ax1.bar(x - width / 2, rmse, width, color="#595959", alpha=0.92)
    ax1.bar(x + width / 2, mae, width, color="#c9c9c9", alpha=0.95)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tick_labels, rotation=0, ha="center")
    ax1.set_ylabel("Error metric (m)")
    ax1.set_ylim(0, max(rmse) * 1.18)
    ax1.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    ax1.set_axisbelow(True)
    legend_handles = [
        Patch(facecolor="#595959", edgecolor="none", label="RMSE"),
        Patch(facecolor="#c9c9c9", edgecolor="none", label="MAE"),
    ]
    ax1.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        fontsize=7,
        handlelength=1.2,
        columnspacing=1.0,
    )
    ax1.text(-0.12, 1.03, "(a)", transform=ax1.transAxes, fontweight="bold", va="bottom")

    for i, (r, m) in enumerate(zip(rmse, mae)):
        ax1.text(i - width / 2, r + 0.8, f"{r:.1f}", ha="center", va="bottom", fontsize=6.5)
        ax1.text(i + width / 2, m + 0.8, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5, color="#333333")

    # Panel b: residual distribution, clean boxplot
    residuals = []
    for model, _ in MODELS:
        residuals.append(pd.to_numeric(pred[f"{model}_error"], errors="coerce").dropna().to_numpy(dtype=float))

    bp = ax2.boxplot(
        residuals,
        widths=0.52,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markersize=3.6, markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=0.7),
        medianprops=dict(color="#111111", linewidth=1.2),
        whiskerprops=dict(color="#4d4d4d", linewidth=0.8),
        capprops=dict(color="#4d4d4d", linewidth=0.8),
        flierprops=dict(marker="o", markersize=2.3, markerfacecolor="none", markeredgecolor="#7f7f7f", markeredgewidth=0.5, alpha=0.75),
    )
    for patch, model in zip(bp["boxes"], model_names):
        patch.set_facecolor(COLORS[model])
        patch.set_alpha(0.28)
        patch.set_edgecolor(COLORS[model])
        patch.set_linewidth(0.9)

    ax2.axhline(0, color="#333333", linewidth=0.8, linestyle="--", dashes=(4, 3))
    ax2.set_xticks(np.arange(1, len(MODELS) + 1))
    ax2.set_xticklabels(tick_labels, rotation=0, ha="center")
    ax2.set_ylabel("Prediction error (m)")
    ax2.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.text(-0.10, 1.03, "(b)", transform=ax2.transAxes, fontweight="bold", va="bottom")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.5, pad=0.35)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
    fig.savefig(OUT_TIF, dpi=600, bbox_inches="tight")
    print(OUT_PNG)
    print(OUT_TIF)


if __name__ == "__main__":
    main()
