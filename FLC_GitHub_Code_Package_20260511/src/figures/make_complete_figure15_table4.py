from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ABLATION_DIR = Path(r"E:\Interpolation\结果\eg_ablation_real")
REG_DIR = Path(r"E:\Interpolation\code\word\eg_ablation_regularization")
OUT_DIR = Path(r"E:\Interpolation\code\word\figure15_table4_complete")

METRICS_CSV = ABLATION_DIR / "real_case_flc_ablation_metrics.csv"
PRED_CSV = ABLATION_DIR / "real_case_flc_ablation_validation_predictions.csv"
BOUNDARY_CSV = REG_DIR / "flc_boundary_jump_samples.csv"

NEAR_BOUNDARY_U = 0.95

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


def load_inputs():
    metrics = pd.read_csv(METRICS_CSV)
    pred = pd.read_csv(PRED_CSV)
    jumps = pd.read_csv(BOUNDARY_CSV)
    metrics = metrics[metrics["model"].isin([m[0] for m in MODELS])].copy()
    metrics["model"] = pd.Categorical(metrics["model"], [m[0] for m in MODELS], ordered=True)
    return metrics.sort_values("model"), pred, jumps


def style():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.5,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_complete_figure15(metrics, pred, jumps):
    style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.25), dpi=600)
    ax1, ax2, ax3, ax4 = axes.ravel()

    model_names = [m[0] for m in MODELS]
    tick_labels = [m[1] for m in MODELS]
    x = np.arange(len(MODELS))
    width = 0.34

    rmse = metrics["RMSE"].to_numpy(float)
    mae = metrics["MAE"].to_numpy(float)
    ax1.bar(x - width / 2, rmse, width, color="#595959", alpha=0.95, label="RMSE")
    ax1.bar(x + width / 2, mae, width, color="#c9c9c9", alpha=0.95, label="MAE")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tick_labels)
    ax1.set_ylabel("Validation error (m)")
    ax1.set_ylim(0, max(rmse) * 1.20)
    ax1.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper right", fontsize=7)
    for i, (r, m) in enumerate(zip(rmse, mae)):
        ax1.text(i - width / 2, r + 0.8, f"{r:.1f}", ha="center", va="bottom", fontsize=6.5)
        ax1.text(i + width / 2, m + 0.8, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax1.text(-0.12, 1.03, "(a)", transform=ax1.transAxes, fontweight="bold")

    residuals = []
    for model in model_names:
        col = f"{model}_error"
        residuals.append(pd.to_numeric(pred[col], errors="coerce").dropna().to_numpy(float))
    bp = ax2.boxplot(
        residuals,
        widths=0.52,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markersize=3.2, markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=0.7),
        medianprops=dict(color="#111111", linewidth=1.1),
        whiskerprops=dict(color="#4d4d4d", linewidth=0.8),
        capprops=dict(color="#4d4d4d", linewidth=0.8),
        flierprops=dict(marker="o", markersize=2.0, markerfacecolor="none", markeredgecolor="#777777", markeredgewidth=0.5, alpha=0.65),
    )
    for patch, model in zip(bp["boxes"], model_names):
        patch.set_facecolor(COLORS[model])
        patch.set_alpha(0.28)
        patch.set_edgecolor(COLORS[model])
        patch.set_linewidth(0.9)
    ax2.axhline(0, color="#333333", linewidth=0.8, linestyle="--", dashes=(4, 3))
    ax2.set_xticks(np.arange(1, len(MODELS) + 1))
    ax2.set_xticklabels(tick_labels)
    ax2.set_ylabel("Prediction error (m)")
    ax2.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.text(-0.12, 1.03, "(b)", transform=ax2.transAxes, fontweight="bold")

    u = np.linspace(0, 1.2, 241)
    full_w = np.where(u <= 1.0, 1.0 - u, 0.0)
    nodecay_w = np.where(u <= 1.0, 1.0, 0.0)
    ax3.plot(u, full_w, color=COLORS["FLC full"], linewidth=1.8)
    ax3.plot(u, nodecay_w, color=COLORS["FLC no-decay"], linewidth=1.8)
    ax3.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax3.set_xlabel("Normalized distance to fault, d/R")
    ax3.set_ylabel("Correction weight")
    ax3.set_xlim(0, 1.2)
    ax3.set_ylim(-0.05, 1.08)
    ax3.grid(color="#e7e7e7", linewidth=0.6)
    ax3.text(0.78, 0.96, "No-decay", color=COLORS["FLC no-decay"], fontsize=7, ha="right", va="top")
    ax3.text(0.70, 0.30, "Full", color=COLORS["FLC full"], fontsize=7, ha="center", va="center")
    ax3.text(-0.12, 1.03, "(c)", transform=ax3.transAxes, fontweight="bold")

    boundary_data = [
        np.abs(jumps["full_near_boundary_correction_m"].to_numpy(float)),
        np.abs(jumps["nodecay_near_boundary_correction_m"].to_numpy(float)),
    ]
    bp2 = ax4.boxplot(
        boundary_data,
        widths=0.52,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markersize=3.2, markerfacecolor="white", markeredgecolor="#333333"),
        medianprops=dict(color="#111111", linewidth=1.1),
        whiskerprops=dict(color="#4d4d4d", linewidth=0.8),
        capprops=dict(color="#4d4d4d", linewidth=0.8),
        flierprops=dict(marker="o", markersize=1.8, markerfacecolor="none", markeredgecolor="#777777", alpha=0.65),
    )
    for patch, color in zip(bp2["boxes"], [COLORS["FLC full"], COLORS["FLC no-decay"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.30)
        patch.set_edgecolor(color)
    ax4.set_xticks([1, 2])
    ax4.set_xticklabels(["Full", "No-decay"])
    ax4.set_ylabel(f"Boundary |correction| (m)\n(d/R = {NEAR_BOUNDARY_U:.2f})")
    ax4.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    ax4.set_axisbelow(True)
    ax4.text(-0.12, 1.03, "(d)", transform=ax4.transAxes, fontweight="bold")

    for ax in (ax1, ax2, ax3, ax4):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.3, h_pad=1.35, pad=0.35)
    fig.savefig(OUT_DIR / "figure15_complete.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure15_complete.tif", dpi=600, bbox_inches="tight")
    plt.close(fig)


def boundary_stats(jumps):
    return {
        "FLC full": {
            "median": np.median(np.abs(jumps["full_near_boundary_correction_m"].to_numpy(float))),
            "p90": np.percentile(np.abs(jumps["full_near_boundary_correction_m"].to_numpy(float)), 90),
        },
        "FLC no-decay": {
            "median": np.median(np.abs(jumps["nodecay_near_boundary_correction_m"].to_numpy(float))),
            "p90": np.percentile(np.abs(jumps["nodecay_near_boundary_correction_m"].to_numpy(float)), 90),
        },
    }


def save_complete_table4(metrics, jumps):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = boundary_stats(jumps)
    rows = []
    labels = {
        "Z1 baseline": r"$Z_1$ baseline",
        "FLC full": "FLC full",
        "FLC no-decay": "FLC no-decay",
        "FLC symmetric": "FLC symmetric",
    }
    for model, _ in MODELS:
        row = metrics[metrics["model"].eq(model)].iloc[0]
        rows.append(
            {
                "Method": labels[model],
                r"$\lambda$": "-" if pd.isna(row["lambda_dn"]) else f"{row['lambda_dn']:.2f}",
                "Distance\ndecay": "-" if pd.isna(row["use_decay"]) else ("Yes" if bool(row["use_decay"]) else "No"),
                r"$\beta$": "-" if pd.isna(row["beta"]) else f"{row['beta']:.2f}",
                "RMSE\n(m)": f"{row['RMSE']:.2f}",
                "MAE\n(m)": f"{row['MAE']:.2f}",
                "ME\n(m)": f"{row['ME']:.2f}",
                r"$R^2$": f"{row['R2']:.3f}",
                "Median boundary\n|correction| (m)": "-" if model not in stats else f"{stats[model]['median']:.2f}",
                "P90 boundary\n|correction| (m)": "-" if model not in stats else f"{stats[model]['p90']:.2f}",
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "table4_complete.csv", index=False, encoding="utf-8-sig")

    style()
    fig, ax = plt.subplots(figsize=(7.1, 1.75), dpi=600)
    ax.axis("off")
    tbl = ax.table(
        cellText=table.values,
        colLabels=table.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
        colWidths=[0.14, 0.07, 0.10, 0.07, 0.08, 0.08, 0.08, 0.07, 0.16, 0.15],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.2)
    tbl.scale(1.0, 1.45)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_linewidth(0.45)
        if r == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(weight="bold")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
    fig.savefig(OUT_DIR / "table4_complete.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_DIR / "table4_complete.tif", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    metrics, pred, jumps = load_inputs()
    save_complete_figure15(metrics, pred, jumps)
    save_complete_table4(metrics, jumps)
    print(f"Wrote complete Figure 15 and Table 4 to: {OUT_DIR}")


if __name__ == "__main__":
    main()
