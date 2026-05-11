from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA = Path(r"E:\Interpolation\结果\validation_analysis\结果.xls")
OUT = Path(r"E:\Interpolation\code\word")

METHODS = [
    {
        "name": r"$Z_1$",
        "pred": "z1",
        "color": "#4C78A8",
        "marker": "o",
    },
    {
        "name": r"$Z_{\mathrm{FLC}}$",
        "pred": "flcr",
        "color": "#2F855A",
        "marker": "s",
    },
    {
        "name": r"$Z_{\mathrm{UR+}}$",
        "pred": "UR1",
        "color": "#D98C24",
        "marker": "^",
    },
    {
        "name": r"$Z_{\mathrm{UR}}$",
        "pred": "UR",
        "color": "#8E63B0",
        "marker": "D",
    },
]


def metric_summary(df):
    rows = []
    true = df["Z"].to_numpy(dtype=float)
    for method in METHODS:
        pred = df[method["pred"]].to_numpy(dtype=float)
        err = pred - true
        rows.append(
            {
                "method": method["name"],
                "rmse": float(np.sqrt(np.mean(err**2))),
                "mae": float(np.mean(np.abs(err))),
                "bias": float(np.mean(err)),
            }
        )
    return rows


def main():
    df = pd.read_excel(DATA)
    df = df.rename(columns=lambda x: str(x).strip())
    required = ["Z"] + [method["pred"] for method in METHODS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=required).copy()
    true = df["Z"].to_numpy(dtype=float)

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.75,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.3,
            "savefig.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.25, 3.28),
        gridspec_kw={"width_ratios": [1.02, 0.98], "wspace": 0.12},
    )
    ax_scatter, ax_error = axes

    all_pred = np.concatenate([df[method["pred"]].to_numpy(dtype=float) for method in METHODS])
    lo = np.floor(min(true.min(), all_pred.min()) / 20) * 20 - 10
    hi = np.ceil(max(true.max(), all_pred.max()) / 20) * 20 + 10

    for method in METHODS:
        pred = df[method["pred"]].to_numpy(dtype=float)
        ax_scatter.scatter(
            true,
            pred,
            s=11,
            marker=method["marker"],
            facecolor=method["color"],
            edgecolor="white",
            linewidth=0.32,
            alpha=0.82,
            label=method["name"],
        )

    ax_scatter.plot([lo, hi], [lo, hi], color="0.18", linewidth=1.0, linestyle="--", zorder=0)
    ax_scatter.set_xlim(lo, hi)
    ax_scatter.set_ylim(lo, hi)
    ax_scatter.set_aspect("equal", adjustable="box")
    ax_scatter.set_xlabel("Observed elevation (m)")
    ax_scatter.set_ylabel("Predicted elevation (m)")
    ax_scatter.grid(True, color="0.88", linewidth=0.52)
    ax_scatter.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.88),
        frameon=True,
        framealpha=0.94,
        borderpad=0.32,
        handletextpad=0.28,
        labelspacing=0.25,
    )
    ax_scatter.text(0.02, 0.98, "(a)", transform=ax_scatter.transAxes, va="top", ha="left", fontweight="bold")

    rng = np.random.default_rng(20260509)
    positions = np.arange(len(METHODS))[::-1]
    for pos, method in zip(positions, METHODS):
        err = df[method["pred"]].to_numpy(dtype=float) - true
        jitter = rng.normal(0, 0.04, size=len(err))
        ax_error.scatter(
            err,
            np.full_like(err, pos, dtype=float) + jitter,
            s=11,
            color=method["color"],
            alpha=0.52,
            edgecolor="white",
            linewidth=0.25,
            zorder=3,
        )
        bp = ax_error.boxplot(
            err,
            positions=[pos],
            vert=False,
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "0.12", "linewidth": 1.0},
            boxprops={
                "facecolor": method["color"],
                "edgecolor": method["color"],
                "alpha": 0.22,
                "linewidth": 0.95,
            },
            whiskerprops={"color": method["color"], "linewidth": 0.9},
            capprops={"color": method["color"], "linewidth": 0.9},
        )
        for box in bp["boxes"]:
            box.set_zorder(2)

    ax_error.axvline(0, color="0.15", linewidth=1.0, linestyle="--")
    ax_error.set_yticks(positions)
    ax_error.set_yticklabels([method["name"] for method in METHODS])
    ax_error.set_xlabel("Prediction error (m)")
    ax_error.grid(True, axis="x", color="0.88", linewidth=0.52)
    ax_error.set_axisbelow(True)
    ax_error.text(0.02, 0.98, "(b)", transform=ax_error.transAxes, va="top", ha="left", fontweight="bold")

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_color("0.25")
            spine.set_linewidth(0.75)

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.16, top=0.965, wspace=0.12)

    for ext, dpi in [("png", 600), ("tif", 600), ("pdf", 600)]:
        fig.savefig(OUT / f"figure5_real_case_validation.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    for row in metric_summary(df):
        print(f"{row['method']}: RMSE={row['rmse']:.3f}, MAE={row['mae']:.3f}, Bias={row['bias']:.3f}")


if __name__ == "__main__":
    main()
