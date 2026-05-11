# -*- coding: utf-8 -*-
"""Point-based fault-attribute sensitivity analysis for the Banji FLC case.

The script perturbs two fault attributes by +/-10% and +/-20%:
  1. fault displacement H
  2. local correction-zone width R_up/R_dn

It reuses the point-based FLC implementation in
E:/Interpolation/code/word/real_flc_ablation_points.py, so it does not rerun
the raster workflow. Outputs are written next to this script, under
flc_sensitivity_outputs/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


WORD_CODE_DIR = Path(r"E:\Interpolation\code\word")
if str(WORD_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(WORD_CODE_DIR))

import real_flc_ablation_points as flc  # noqa: E402


OUT_DIR = Path(__file__).resolve().parent / "flc_sensitivity_outputs"
REFERENCE_LAMBDA_DN = 1.0
REFERENCE_BETA = 0.37
H_SCALE_LIST = [0.80, 0.90, 1.00, 1.10, 1.20]
R_SCALE_LIST = [0.80, 0.90, 1.00, 1.10, 1.20]


def make_scenarios():
    rows = [{"group": "reference", "scenario": "H100_R100", "h_scale": 1.0, "r_scale": 1.0}]
    for h in H_SCALE_LIST:
        if h != 1.0:
            rows.append({"group": "H_only", "scenario": f"H{round(h * 100):03d}_R100", "h_scale": h, "r_scale": 1.0})
    for r in R_SCALE_LIST:
        if r != 1.0:
            rows.append({"group": "R_only", "scenario": f"H100_R{round(r * 100):03d}", "h_scale": 1.0, "r_scale": r})
    for h in H_SCALE_LIST:
        for r in R_SCALE_LIST:
            if h == 1.0 and r == 1.0:
                continue
            rows.append({"group": "H_R_grid", "scenario": f"H{round(h * 100):03d}_R{round(r * 100):03d}", "h_scale": h, "r_scale": r})
    return rows


def save_fault_arrays(faults):
    return [(fm, fm.H.copy(), fm.Rup.copy(), fm.Rdn.copy()) for fm in faults]


def apply_fault_scaling(saved, h_scale, r_scale):
    for fm, h0, rup0, rdn0 in saved:
        fm.H = h0 * float(h_scale)
        fm.Rup = rup0 * float(r_scale)
        fm.Rdn = rdn0 * float(r_scale)


def restore_fault_arrays(saved):
    for fm, h0, rup0, rdn0 in saved:
        fm.H = h0
        fm.Rup = rup0
        fm.Rdn = rdn0


def evaluate_scenario(cal, val, faults, saved, scenario):
    h_scale = float(scenario["h_scale"])
    r_scale = float(scenario["r_scale"])
    apply_fault_scaling(saved, h_scale, r_scale)

    uz_cal, _, _, _ = flc.compute_uz_for_points(cal, faults, lambda_dn=REFERENCE_LAMBDA_DN, use_decay=True)
    uz_val, band_val, strength_val, _ = flc.compute_uz_for_points(val, faults, lambda_dn=REFERENCE_LAMBDA_DN, use_decay=True)
    beta_best, _ = flc.calibrate_beta(cal, uz_cal)

    rows = []
    pred_rows = []
    for mode, beta in [("recalibrated_beta", float(beta_best["beta"])), (f"fixed_beta_{REFERENCE_BETA:.2f}", REFERENCE_BETA)]:
        z_pred = val["Z1"].to_numpy(float) + float(beta) * uz_val
        row = {
            "group": scenario["group"],
            "scenario": scenario["scenario"],
            "mode": mode,
            "h_scale": h_scale,
            "r_scale": r_scale,
            "lambda_dn": REFERENCE_LAMBDA_DN,
            "beta": float(beta),
            "calibration_best_beta": float(beta_best["beta"]),
            "calibration_RMSE_at_best_beta": float(beta_best["RMSE"]),
            "calibration_MAE_at_best_beta": float(beta_best["MAE"]),
            "validation_in_band_points": int(np.sum(band_val)),
            "validation_mean_selection_strength": float(np.mean(strength_val)),
        }
        row.update(flc.metrics(val["Z"].to_numpy(float), z_pred))
        rows.append(row)

        for i, err in enumerate(z_pred - val["Z"].to_numpy(float)):
            pred_rows.append({
                "scenario": scenario["scenario"],
                "mode": mode,
                "point_index": i,
                "X": float(val.loc[i, "X"]),
                "Y": float(val.loc[i, "Y"]),
                "observed_Z": float(val.loc[i, "Z"]),
                "predicted_Z": float(z_pred[i]),
                "error": float(err),
                "in_band": int(band_val[i]),
                "selection_strength": float(strength_val[i]),
            })
    return rows, pred_rows


def draw_figures(summary):
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    rec = summary[summary["mode"].eq("recalibrated_beta")].copy()
    ref_rmse = float(rec.loc[rec["scenario"].eq("H100_R100"), "RMSE"].iloc[0])
    h_only = rec[rec["group"].isin(["reference", "H_only"])].sort_values("h_scale")
    r_only = rec[rec["group"].isin(["reference", "R_only"])].sort_values("r_scale")
    grid = rec[rec["group"].eq("H_R_grid")].copy()

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), dpi=600)
    ax1, ax2, ax3 = axes

    ax1.plot(h_only["h_scale"], h_only["RMSE"], marker="o", color="#4C78A8", label="RMSE")
    ax1.plot(h_only["h_scale"], h_only["MAE"], marker="s", color="#9E9E9E", label="MAE")
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax1.set_xlabel("Fault displacement scale")
    ax1.set_ylabel("Validation error (m)")
    ax1.grid(color="#e6e6e6", linewidth=0.6)
    ax1.legend(frameon=False, fontsize=7)
    ax1.text(-0.16, 1.04, "(a)", transform=ax1.transAxes, fontweight="bold")

    ax2.plot(r_only["r_scale"], r_only["RMSE"], marker="o", color="#4C78A8")
    ax2.plot(r_only["r_scale"], r_only["MAE"], marker="s", color="#9E9E9E")
    ax2.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Correction-zone width scale")
    ax2.set_ylabel("Validation error (m)")
    ax2.grid(color="#e6e6e6", linewidth=0.6)
    ax2.text(-0.16, 1.04, "(b)", transform=ax2.transAxes, fontweight="bold")

    heat = grid.pivot_table(index="r_scale", columns="h_scale", values="RMSE", aggfunc="mean")
    heat = heat.sort_index(ascending=True).sort_index(axis=1, ascending=True)
    im = ax3.imshow(
        heat.to_numpy() - ref_rmse,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        extent=[float(heat.columns.min()), float(heat.columns.max()), float(heat.index.min()), float(heat.index.max())],
    )
    ax3.scatter([1.0], [1.0], marker="x", color="black", s=20, linewidths=1.0)
    ax3.set_xlabel("H scale")
    ax3.set_ylabel("R scale")
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cb.set_label("RMSE change (m)")
    ax3.text(-0.16, 1.04, "(c)", transform=ax3.transAxes, fontweight="bold")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=1.0, pad=0.35)
    fig.savefig(OUT_DIR / "flc_fault_attribute_sensitivity.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / "flc_fault_attribute_sensitivity.tif", dpi=600, bbox_inches="tight")
    plt.close(fig)

    fixed = summary[summary["mode"].eq(f"fixed_beta_{REFERENCE_BETA:.2f}")].copy()
    fig, ax = plt.subplots(figsize=(3.55, 2.25), dpi=600)
    for group, marker, xcol, label in [
        ("H_only", "o", "h_scale", "H scale"),
        ("R_only", "s", "r_scale", "R scale"),
    ]:
        f = fixed[fixed["group"].isin(["reference", group])].sort_values(xcol)
        r = rec[rec["group"].isin(["reference", group])].sort_values(xcol)
        ax.plot(f[xcol], f["RMSE"], marker=marker, linestyle="--", label=f"{label}, fixed beta")
        ax.plot(r[xcol], r["RMSE"], marker=marker, linestyle="-", label=f"{label}, recalibrated beta")
    ax.axvline(1.0, color="#333333", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Attribute scale")
    ax.set_ylabel("Validation RMSE (m)")
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.legend(frameon=False, fontsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "flc_sensitivity_fixed_vs_recalibrated.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / "flc_sensitivity_fixed_vs_recalibrated.tif", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # Cleaner manuscript version: panel (c) uses absolute RMSE values instead
    # of RMSE change, avoiding the near-zero white cells in a diverging map.
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), dpi=600)
    ax1, ax2, ax3 = axes

    ax1.plot(h_only["h_scale"], h_only["RMSE"], marker="o", color="#4C78A8", label="RMSE")
    ax1.plot(h_only["h_scale"], h_only["MAE"], marker="s", color="#9E9E9E", label="MAE")
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax1.set_xlabel("Fault displacement scale")
    ax1.set_ylabel("Validation error (m)")
    ax1.grid(color="#e6e6e6", linewidth=0.6)
    ax1.legend(frameon=False, fontsize=7)
    ax1.text(-0.16, 1.04, "(a)", transform=ax1.transAxes, fontweight="bold")

    ax2.plot(r_only["r_scale"], r_only["RMSE"], marker="o", color="#4C78A8")
    ax2.plot(r_only["r_scale"], r_only["MAE"], marker="s", color="#9E9E9E")
    ax2.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Correction-zone width scale")
    ax2.set_ylabel("Validation error (m)")
    ax2.grid(color="#e6e6e6", linewidth=0.6)
    ax2.text(-0.16, 1.04, "(b)", transform=ax2.transAxes, fontweight="bold")

    heat_abs = grid.pivot_table(index="r_scale", columns="h_scale", values="RMSE", aggfunc="mean")
    heat_abs = heat_abs.sort_index(ascending=True).sort_index(axis=1, ascending=True)
    arr = heat_abs.to_numpy()
    im = ax3.imshow(
        arr,
        origin="lower",
        aspect="auto",
        cmap="YlGnBu_r",
        extent=[float(heat_abs.columns.min()), float(heat_abs.columns.max()), float(heat_abs.index.min()), float(heat_abs.index.max())],
    )
    ax3.set_xlabel("H scale")
    ax3.set_ylabel("R scale")
    ax3.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2])
    ax3.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2])
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cb.set_label("Validation RMSE (m)")
    ax3.text(-0.16, 1.04, "(c)", transform=ax3.transAxes, fontweight="bold")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=1.0, pad=0.35)
    fig.savefig(OUT_DIR / "flc_fault_attribute_sensitivity_clean.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / "flc_fault_attribute_sensitivity_clean.tif", dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_text(summary):
    rec = summary[summary["mode"].eq("recalibrated_beta")].copy()
    ref = rec[rec["scenario"].eq("H100_R100")].iloc[0]
    h = rec[rec["group"].isin(["reference", "H_only"])]
    r = rec[rec["group"].isin(["reference", "R_only"])]
    grid = rec[rec["group"].eq("H_R_grid")]
    text = f"""Suggested manuscript text:

A fault-attribute sensitivity analysis was conducted by perturbing the fault displacement H and the local correction-zone width R_up/R_dn by +/-10% and +/-20%. For each perturbed scenario, beta was recalibrated using the same calibration points and the model was evaluated using the same independent validation points.

The reference setting gave a validation RMSE of {ref['RMSE']:.2f} m and an MAE of {ref['MAE']:.2f} m with beta = {ref['beta']:.2f}. Under displacement-only perturbation, the validation RMSE ranged from {h['RMSE'].min():.2f} to {h['RMSE'].max():.2f} m. Under correction-width-only perturbation, the validation RMSE ranged from {r['RMSE'].min():.2f} to {r['RMSE'].max():.2f} m. Across the combined H-R perturbation grid, the validation RMSE ranged from {grid['RMSE'].min():.2f} to {grid['RMSE'].max():.2f} m.

These results indicate that FLC is not controlled by a single finely tuned fault-attribute value, although the final accuracy remains sensitive to the quality of fault displacement and correction-zone estimates.
"""
    (OUT_DIR / "flc_fault_attribute_sensitivity_text.txt").write_text(text, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = flc.read_calibration_points(flc.CALIBRATION_CSV)
    val = flc.read_validation_points(flc.VALIDATION_CSV)
    faults = flc.load_faults(flc.STEP_A_DIR)
    saved = save_fault_arrays(faults)

    rows = []
    pred_rows = []
    try:
        for scenario in make_scenarios():
            scenario_rows, scenario_preds = evaluate_scenario(cal, val, faults, saved, scenario)
            rows.extend(scenario_rows)
            pred_rows.extend(scenario_preds)
    finally:
        restore_fault_arrays(saved)

    summary = pd.DataFrame(rows)
    predictions = pd.DataFrame(pred_rows)
    summary.to_csv(OUT_DIR / "flc_fault_attribute_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUT_DIR / "flc_fault_attribute_sensitivity_predictions.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "step_a_dir": flc.STEP_A_DIR,
        "calibration_csv": flc.CALIBRATION_CSV,
        "validation_csv": flc.VALIDATION_CSV,
        "reference_lambda_dn": REFERENCE_LAMBDA_DN,
        "reference_beta": REFERENCE_BETA,
        "h_scale_list": H_SCALE_LIST,
        "r_scale_list": R_SCALE_LIST,
        "n_calibration_points": int(len(cal)),
        "n_validation_points": int(len(val)),
        "n_faults": int(len(faults)),
        "combine_mode": "max selection strength",
    }
    (OUT_DIR / "flc_fault_attribute_sensitivity_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    draw_figures(summary)
    write_text(summary)

    cols = ["group", "scenario", "mode", "h_scale", "r_scale", "beta", "n", "RMSE", "MAE", "ME", "R2"]
    print("Wrote outputs to:", OUT_DIR)
    print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()
