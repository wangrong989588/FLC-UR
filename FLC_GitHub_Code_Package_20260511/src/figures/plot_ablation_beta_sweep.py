from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(r"E:\Interpolation\结果\eg_ablation_real")
OUT_PNG = ROOT / "figure_s1_beta_sweep.png"
OUT_TIF = ROOT / "figure_s1_beta_sweep.tif"

FILES = [
    ("FLC full", ROOT / "flc_full_beta_sweep.csv", "#4C78A8"),
    ("FLC no-decay", ROOT / "flc_no-decay_beta_sweep.csv", "#59A14F"),
    ("FLC symmetric", ROOT / "flc_symmetric_beta_sweep.csv", "#E15759"),
]


def main():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(4.2, 2.7), dpi=600)

    for label, path, color in FILES:
        df = pd.read_csv(path)
        ax.plot(df["beta"], df["RMSE"], color=color, linewidth=1.6, label=label)
        best = df.loc[df["RMSE"].idxmin()]
        ax.scatter(best["beta"], best["RMSE"], s=24, color=color, edgecolor="white", linewidth=0.5, zorder=4)
        ax.text(best["beta"], best["RMSE"] + 0.45, f"β={best['beta']:.2f}", color=color, fontsize=7, ha="center")

    ax.set_xlabel("Correction intensity parameter β")
    ax.set_ylabel("Calibration RMSE (m)")
    ax.grid(axis="both", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
    fig.savefig(OUT_TIF, dpi=600, bbox_inches="tight")
    print(OUT_PNG)
    print(OUT_TIF)


if __name__ == "__main__":
    main()
