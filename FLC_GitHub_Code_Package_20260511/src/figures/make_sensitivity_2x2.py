from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(r"E:\Interpolation\code\word\flc_sensitivity_outputs")
SUMMARY = ROOT / "flc_fault_attribute_sensitivity_summary.csv"


def main():
    summary = pd.read_csv(SUMMARY)
    rec = summary[summary["mode"].eq("recalibrated_beta")].copy()
    fixed = summary[summary["mode"].eq("fixed_beta_0.37")].copy()

    h_only = rec[rec["group"].isin(["reference", "H_only"])].sort_values("h_scale")
    r_only = rec[rec["group"].isin(["reference", "R_only"])].sort_values("r_scale")
    grid = rec[rec["group"].eq("H_R_grid")].copy()
    ref = rec[rec["group"].eq("reference")].iloc[0]

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 7.5,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.0), dpi=600)
    ax1, ax2, ax3, ax4 = axes.ravel()

    ax1.plot(h_only["h_scale"], h_only["RMSE"], marker="o", color="#4C78A8", label="RMSE")
    ax1.plot(h_only["h_scale"], h_only["MAE"], marker="s", color="#9E9E9E", label="MAE")
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax1.set_xlabel("Fault displacement scale")
    ax1.set_ylabel("Validation error (m)")
    ax1.grid(color="#e6e6e6", linewidth=0.6)
    ax1.legend(frameon=False, fontsize=7)
    ax1.text(-0.13, 1.04, "(a)", transform=ax1.transAxes, fontweight="bold")

    ax2.plot(r_only["r_scale"], r_only["RMSE"], marker="o", color="#4C78A8", label="RMSE")
    ax2.plot(r_only["r_scale"], r_only["MAE"], marker="s", color="#9E9E9E", label="MAE")
    ax2.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Correction-zone width scale")
    ax2.set_ylabel("Validation error (m)")
    ax2.grid(color="#e6e6e6", linewidth=0.6)
    ax2.text(-0.13, 1.04, "(b)", transform=ax2.transAxes, fontweight="bold")

    heat = grid.pivot_table(index="r_scale", columns="h_scale", values="RMSE", aggfunc="mean")
    heat = heat.sort_index(ascending=True).sort_index(axis=1, ascending=True)
    heat.loc[float(ref["r_scale"]), float(ref["h_scale"])] = float(ref["RMSE"])
    heat = heat.sort_index(ascending=True).sort_index(axis=1, ascending=True)
    im = ax3.imshow(
        heat.to_numpy(),
        origin="lower",
        aspect="auto",
        cmap="viridis_r",
        extent=[float(heat.columns.min()), float(heat.columns.max()), float(heat.index.min()), float(heat.index.max())],
    )
    ax3.set_xlabel("H scale")
    ax3.set_ylabel("R scale")
    ax3.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2])
    ax3.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2])
    ax3.add_patch(Rectangle((0.96, 0.96), 0.08, 0.08, fill=False, edgecolor="black", linewidth=0.8))
    ax3.text(1.0, 1.0, "Ref.", ha="center", va="center", fontsize=6.2, color="black")
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cb.set_label("Validation RMSE (m)")
    ax3.text(-0.13, 1.04, "(c)", transform=ax3.transAxes, fontweight="bold")

    for group, marker, xcol, label in [
        ("H_only", "o", "h_scale", "H scale"),
        ("R_only", "s", "r_scale", "R scale"),
    ]:
        f = fixed[fixed["group"].isin(["reference", group])].sort_values(xcol)
        r = rec[rec["group"].isin(["reference", group])].sort_values(xcol)
        ax4.plot(f[xcol], f["RMSE"], marker=marker, linestyle="--", linewidth=1.3, label=f"{label}, fixed beta")
        ax4.plot(r[xcol], r["RMSE"], marker=marker, linestyle="-", linewidth=1.3, label=f"{label}, recalibrated beta")
    ax4.axvline(1.0, color="#333333", linestyle=":", linewidth=0.8)
    ax4.set_xlabel("Attribute scale")
    ax4.set_ylabel("Validation RMSE (m)")
    ax4.grid(color="#e6e6e6", linewidth=0.6)
    ax4.legend(frameon=False, fontsize=6.3)
    ax4.text(-0.13, 1.04, "(d)", transform=ax4.transAxes, fontweight="bold")

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.3, h_pad=1.25, pad=0.35)
    fig.savefig(ROOT / "flc_fault_attribute_sensitivity_2x2.png", dpi=600, bbox_inches="tight")
    fig.savefig(ROOT / "flc_fault_attribute_sensitivity_2x2.tif", dpi=600, bbox_inches="tight")
    print(ROOT / "flc_fault_attribute_sensitivity_2x2.png")


if __name__ == "__main__":
    main()
