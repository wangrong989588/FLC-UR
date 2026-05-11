from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


XLSX = Path(r"E:\Interpolation\code\word\upper_data.xlsx")
OUT_DIR = Path(r"E:\Interpolation\code\word\figure4_lambda_beta")


def read_matrix(sheet):
    raw = pd.read_excel(XLSX, sheet_name=sheet, header=None)
    x = raw.iloc[0, 1:].astype(float).to_numpy()
    y = raw.iloc[1:, 0].astype(float).to_numpy()
    z = raw.iloc[1:, 1:].astype(float).to_numpy()
    return x, y, z


def min_info(x, y, z):
    r, c = np.unravel_index(np.nanargmin(z), z.shape)
    return {"x": float(x[c]), "y": float(y[r]), "z": float(z[r, c]), "r": int(r), "c": int(c)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    beta, lam, rmse = read_matrix("RMSE")
    beta2, lam2, mae = read_matrix("MAE")
    if not (np.allclose(beta, beta2) and np.allclose(lam, lam2)):
        raise ValueError("RMSE and MAE sheets use different beta/lambda grids.")

    rmse_min = min_info(beta, lam, rmse)
    mae_min = min_info(beta, lam, mae)

    # Selected profiles through the RMSE-optimal point.
    opt_lam_idx = rmse_min["r"]
    opt_beta_idx = rmse_min["c"]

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

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.75), dpi=600, constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    extent = [float(beta.min()), float(beta.max()), float(lam.min()), float(lam.max())]

    im1 = ax1.imshow(rmse, origin="lower", aspect="auto", extent=extent, cmap="viridis_r")
    cs1 = ax1.contour(beta, lam, rmse, levels=8, colors="white", linewidths=0.45, alpha=0.75)
    ax1.clabel(cs1, inline=True, fontsize=5.5, fmt="%.1f")
    ax1.scatter([rmse_min["x"]], [rmse_min["y"]], marker="*", s=55, color="#E15759", edgecolor="black", linewidth=0.35, zorder=5)
    ax1.set_xlabel(r"Correction intensity, $\beta$")
    ax1.set_ylabel(r"Displacement partitioning, $\lambda$")
    ax1.set_title("RMSE response surface", pad=4)
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
    cb1.set_label("RMSE (m)")
    ax1.text(0.015, 0.97, "(a)", transform=ax1.transAxes, fontweight="bold", va="top")

    im2 = ax2.imshow(mae, origin="lower", aspect="auto", extent=extent, cmap="magma_r")
    cs2 = ax2.contour(beta, lam, mae, levels=8, colors="white", linewidths=0.45, alpha=0.75)
    ax2.clabel(cs2, inline=True, fontsize=5.5, fmt="%.1f")
    ax2.scatter([mae_min["x"]], [mae_min["y"]], marker="*", s=55, color="#4C78A8", edgecolor="black", linewidth=0.35, zorder=5)
    ax2.set_xlabel(r"Correction intensity, $\beta$")
    ax2.set_ylabel(r"Displacement partitioning, $\lambda$")
    ax2.set_title("MAE response surface", pad=4)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
    cb2.set_label("MAE (m)")
    ax2.text(0.015, 0.97, "(b)", transform=ax2.transAxes, fontweight="bold", va="top")

    ax3.plot(beta, rmse[opt_lam_idx, :], color="#4C78A8", linewidth=1.6, label="RMSE")
    ax3.plot(beta, mae[opt_lam_idx, :], color="#9E9E9E", linewidth=1.6, label="MAE")
    ax3.axvline(rmse_min["x"], color="#E15759", linestyle="--", linewidth=0.8)
    ax3.set_xlabel(r"Correction intensity, $\beta$")
    ax3.set_ylabel("Error metric (m)")
    ax3.set_title(rf"Profile at $\lambda$ = {rmse_min['y']:.2f}", pad=4)
    ax3.grid(color="#e6e6e6", linewidth=0.6)
    ax3.legend(frameon=False, fontsize=7)
    ax3.text(0.015, 0.97, "(c)", transform=ax3.transAxes, fontweight="bold", va="top")

    ax4.plot(lam, rmse[:, opt_beta_idx], color="#4C78A8", linewidth=1.6, label="RMSE")
    ax4.plot(lam, mae[:, opt_beta_idx], color="#9E9E9E", linewidth=1.6, label="MAE")
    ax4.axvline(rmse_min["y"], color="#E15759", linestyle="--", linewidth=0.8)
    ax4.set_xlabel(r"Displacement partitioning, $\lambda$")
    ax4.set_ylabel("Error metric (m)")
    ax4.set_title(rf"Profile at $\beta$ = {rmse_min['x']:.2f}", pad=4)
    ax4.grid(color="#e6e6e6", linewidth=0.6)
    ax4.legend(frameon=False, fontsize=7)
    ax4.text(0.015, 0.97, "(d)", transform=ax4.transAxes, fontweight="bold", va="top")

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "figure4_lambda_beta_sensitivity.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure4_lambda_beta_sensitivity.tif", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure4_lambda_beta_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = pd.DataFrame(
        [
            {
                "metric": "RMSE",
                "best_lambda": rmse_min["y"],
                "best_beta": rmse_min["x"],
                "best_value_m": rmse_min["z"],
            },
            {
                "metric": "MAE",
                "best_lambda": mae_min["y"],
                "best_beta": mae_min["x"],
                "best_value_m": mae_min["z"],
            },
        ]
    )
    summary.to_csv(OUT_DIR / "figure4_lambda_beta_optima.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(OUT_DIR)


if __name__ == "__main__":
    main()
