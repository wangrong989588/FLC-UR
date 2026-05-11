"""Regularization diagnostics for the real-case FLC ablation.

This script adds a compact follow-up experiment for the manuscript:
it quantifies why the full FLC model may be preferred over the no-decay
variant even when the no-decay variant gives the lowest point-validation
error.

Outputs are written to:
    E:/Interpolation/code/word/eg_ablation_regularization

Main outputs:
    - flc_regularization_summary.csv
    - flc_table4_regularization_columns.csv
    - flc_boundary_jump_samples.csv
    - flc_regularization_diagnostics.png
    - flc_regularization_diagnostics.tif
    - flc_regularization_fig15_extension.png
    - flc_regularization_fig15_extension.tif
    - flc_regularization_text.txt

The calculation uses the existing real-case ablation outputs and the
Step-A fault along-strike attributes. It does not modify any manuscript file.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(r"E:\Interpolation\结果\eg_ablation_real")
STEP_A_DIR = Path(r"E:\Interpolation\结果\stepAmu")
OUT_DIR = Path(r"E:\Interpolation\code\word\eg_ablation_regularization")

METRICS_CSV = ROOT / "real_case_flc_ablation_metrics.csv"
PRED_CSV = ROOT / "real_case_flc_ablation_validation_predictions.csv"

FULL_LABEL = "FLC full"
NODECAY_LABEL = "FLC no-decay"

# Distance just inside the local correction-zone boundary.
# u = distance / side-dependent correction width.
NEAR_BOUNDARY_U = 0.95


def safe_read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb2312", "cp936", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return pd.read_csv(path)


def metrics_from_errors(errors: np.ndarray) -> dict[str, float]:
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    return {
        "n": int(errors.size),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "MAE": float(np.mean(np.abs(errors))),
        "ME": float(np.mean(errors)),
        "P90_abs_error": float(np.percentile(np.abs(errors), 90)),
    }


def get_model_row(metrics: pd.DataFrame, model: str) -> pd.Series:
    row = metrics.loc[metrics["model"].eq(model)]
    if row.empty:
        raise ValueError(f"Missing model in metrics table: {model}")
    return row.iloc[0]


def collect_fault_displacements(step_a_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(step_a_dir.glob("*_alongstrike.csv")):
        fault_id = path.name.replace("_alongstrike.csv", "")
        df = safe_read_csv(path)
        required = {"H", "R_up", "R_dn"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{path} missing required columns: {sorted(missing)}")
        for i, row in df.iterrows():
            h = pd.to_numeric(row["H"], errors="coerce")
            rup = pd.to_numeric(row["R_up"], errors="coerce")
            rdn = pd.to_numeric(row["R_dn"], errors="coerce")
            if np.isfinite(h) and np.isfinite(rup) and np.isfinite(rdn):
                rows.append(
                    {
                        "fault_id": fault_id,
                        "sample_id": int(i),
                        "H": float(h),
                        "R_up": float(rup),
                        "R_dn": float(rdn),
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError(f"No along-strike fault samples found in {step_a_dir}")
    return out


def build_boundary_jump_table(faults: pd.DataFrame, beta_full: float, beta_nodecay: float) -> pd.DataFrame:
    """Quantify correction magnitude close to the correction-zone boundary.

    The real-case optimum is lambda_dn = 1.0, so the active correction is on
    the downthrown-side contribution. The comparison is therefore made for the
    active side using the local fault displacement H.
    """
    out = faults.copy()
    h = out["H"].to_numpy(dtype=float)

    full_boundary = beta_full * h * np.maximum(1.0 - NEAR_BOUNDARY_U, 0.0)
    nodecay_boundary = beta_nodecay * h
    full_trace = beta_full * h
    nodecay_trace = beta_nodecay * h

    out["near_boundary_u"] = NEAR_BOUNDARY_U
    out["full_near_boundary_correction_m"] = full_boundary
    out["nodecay_near_boundary_correction_m"] = nodecay_boundary
    out["full_trace_correction_m"] = full_trace
    out["nodecay_trace_correction_m"] = nodecay_trace
    out["nodecay_to_full_near_boundary_ratio"] = np.divide(
        np.abs(nodecay_boundary),
        np.maximum(np.abs(full_boundary), 1e-9),
    )
    out["nodecay_extra_near_boundary_m"] = np.abs(nodecay_boundary) - np.abs(full_boundary)
    return out


def summarize_boundary_jumps(jumps: pd.DataFrame) -> dict[str, float]:
    full = np.abs(jumps["full_near_boundary_correction_m"].to_numpy(dtype=float))
    nodecay = np.abs(jumps["nodecay_near_boundary_correction_m"].to_numpy(dtype=float))
    extra = jumps["nodecay_extra_near_boundary_m"].to_numpy(dtype=float)
    ratio = jumps["nodecay_to_full_near_boundary_ratio"].to_numpy(dtype=float)
    return {
        "n_fault_samples": int(len(jumps)),
        "near_boundary_u": float(NEAR_BOUNDARY_U),
        "full_median_near_boundary_correction_m": float(np.median(full)),
        "nodecay_median_near_boundary_correction_m": float(np.median(nodecay)),
        "full_p90_near_boundary_correction_m": float(np.percentile(full, 90)),
        "nodecay_p90_near_boundary_correction_m": float(np.percentile(nodecay, 90)),
        "median_nodecay_extra_near_boundary_m": float(np.median(extra)),
        "p90_nodecay_extra_near_boundary_m": float(np.percentile(extra, 90)),
        "median_nodecay_to_full_near_boundary_ratio": float(np.median(ratio)),
    }


def draw_figure(metrics: pd.DataFrame, jumps: pd.DataFrame, out_png: Path, out_tif: Path) -> None:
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

    full = get_model_row(metrics, FULL_LABEL)
    nodecay = get_model_row(metrics, NODECAY_LABEL)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), dpi=600)
    ax1, ax2, ax3 = axes

    # Panel a: point-validation accuracy.
    x = np.arange(2)
    width = 0.34
    rmse = [full["RMSE"], nodecay["RMSE"]]
    mae = [full["MAE"], nodecay["MAE"]]
    ax1.bar(x - width / 2, rmse, width, color="#595959", label="RMSE")
    ax1.bar(x + width / 2, mae, width, color="#c9c9c9", label="MAE")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Full", "No-decay"])
    ax1.set_ylabel("Validation error (m)")
    ax1.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, fontsize=7, loc="upper right")
    for i, (r, m) in enumerate(zip(rmse, mae)):
        ax1.text(i - width / 2, r + 0.8, f"{r:.1f}", ha="center", va="bottom", fontsize=6.5)
        ax1.text(i + width / 2, m + 0.8, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax1.text(-0.16, 1.04, "(a)", transform=ax1.transAxes, fontweight="bold")

    # Panel b: normalized correction profile across the active side.
    u = np.linspace(0, 1.2, 241)
    full_w = np.where(u <= 1.0, 1.0 - u, 0.0)
    nodecay_w = np.where(u <= 1.0, 1.0, 0.0)
    ax2.plot(u, full_w, color="#4C78A8", linewidth=1.8)
    ax2.plot(u, nodecay_w, color="#59A14F", linewidth=1.8)
    ax2.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Normalized distance to fault, d/R")
    ax2.set_ylabel("Correction weight")
    ax2.set_xlim(0, 1.2)
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(color="#e6e6e6", linewidth=0.6)
    ax2.text(0.78, 0.96, "No-decay", color="#59A14F", fontsize=7, ha="right", va="top")
    ax2.text(0.70, 0.30, "Full", color="#4C78A8", fontsize=7, ha="center", va="center")
    ax2.text(-0.16, 1.04, "(b)", transform=ax2.transAxes, fontweight="bold")

    # Panel c: boundary correction magnitude distribution.
    data = [
        np.abs(jumps["full_near_boundary_correction_m"].to_numpy(dtype=float)),
        np.abs(jumps["nodecay_near_boundary_correction_m"].to_numpy(dtype=float)),
    ]
    bp = ax3.boxplot(
        data,
        widths=0.52,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markersize=3.2, markerfacecolor="white", markeredgecolor="#333333"),
        medianprops=dict(color="#111111", linewidth=1.1),
        whiskerprops=dict(color="#4d4d4d", linewidth=0.8),
        capprops=dict(color="#4d4d4d", linewidth=0.8),
        flierprops=dict(marker="o", markersize=2.0, markerfacecolor="none", markeredgecolor="#777777", alpha=0.7),
    )
    for patch, color in zip(bp["boxes"], ["#4C78A8", "#59A14F"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.30)
        patch.set_edgecolor(color)
    ax3.set_xticks([1, 2])
    ax3.set_xticklabels(["Full", "No-decay"])
    ax3.set_ylabel(f"Boundary |correction| (m)\n(d/R = {NEAR_BOUNDARY_U:.2f})")
    ax3.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax3.set_axisbelow(True)
    ax3.text(-0.16, 1.04, "(c)", transform=ax3.transAxes, fontweight="bold")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.1, pad=0.35)
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_tif, dpi=600, bbox_inches="tight")
    plt.close(fig)


def draw_fig15_extension(jumps: pd.DataFrame, out_png: Path, out_tif: Path) -> None:
    """Two compact panels designed to be appended to the existing Figure 15."""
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.9, 2.35), dpi=600)

    u = np.linspace(0, 1.2, 241)
    full_w = np.where(u <= 1.0, 1.0 - u, 0.0)
    nodecay_w = np.where(u <= 1.0, 1.0, 0.0)
    ax1.plot(u, full_w, color="#4C78A8", linewidth=1.8)
    ax1.plot(u, nodecay_w, color="#59A14F", linewidth=1.8)
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax1.set_xlabel("Normalized distance to fault, d/R")
    ax1.set_ylabel("Correction weight")
    ax1.set_xlim(0, 1.2)
    ax1.set_ylim(-0.05, 1.08)
    ax1.grid(color="#e6e6e6", linewidth=0.6)
    ax1.text(0.78, 0.96, "No-decay", color="#59A14F", fontsize=7, ha="right", va="top")
    ax1.text(0.70, 0.30, "Full", color="#4C78A8", fontsize=7, ha="center", va="center")
    ax1.text(-0.14, 1.04, "(c)", transform=ax1.transAxes, fontweight="bold")

    data = [
        np.abs(jumps["full_near_boundary_correction_m"].to_numpy(dtype=float)),
        np.abs(jumps["nodecay_near_boundary_correction_m"].to_numpy(dtype=float)),
    ]
    bp = ax2.boxplot(
        data,
        widths=0.52,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markersize=3.0, markerfacecolor="white", markeredgecolor="#333333"),
        medianprops=dict(color="#111111", linewidth=1.1),
        whiskerprops=dict(color="#4d4d4d", linewidth=0.8),
        capprops=dict(color="#4d4d4d", linewidth=0.8),
        flierprops=dict(marker="o", markersize=1.8, markerfacecolor="none", markeredgecolor="#777777", alpha=0.65),
    )
    for patch, color in zip(bp["boxes"], ["#4C78A8", "#59A14F"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.30)
        patch.set_edgecolor(color)
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(["Full", "No-decay"])
    ax2.set_ylabel(f"Boundary |correction| (m)\n(d/R = {NEAR_BOUNDARY_U:.2f})")
    ax2.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.text(-0.14, 1.04, "(d)", transform=ax2.transAxes, fontweight="bold")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=1.4, pad=0.35)
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_tif, dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_table4_regularization_columns(jumps: pd.DataFrame, metrics: pd.DataFrame, out_csv: Path) -> None:
    rows = []
    for model, prefix in [(FULL_LABEL, "full"), (NODECAY_LABEL, "nodecay")]:
        m = get_model_row(metrics, model)
        boundary_vals = np.abs(jumps[f"{prefix}_near_boundary_correction_m"].to_numpy(dtype=float))
        trace_vals = np.abs(jumps[f"{prefix}_trace_correction_m"].to_numpy(dtype=float))
        rows.append(
            {
                "Method": model,
                "beta": float(m["beta"]),
                "RMSE": float(m["RMSE"]),
                "MAE": float(m["MAE"]),
                "Median_boundary_abs_correction_m_at_dR_0p95": float(np.median(boundary_vals)),
                "P90_boundary_abs_correction_m_at_dR_0p95": float(np.percentile(boundary_vals, 90)),
                "Median_trace_abs_correction_m": float(np.median(trace_vals)),
                "Boundary_to_trace_ratio_median": float(np.median(boundary_vals) / max(float(np.median(trace_vals)), 1e-9)),
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def write_text(summary: dict[str, float], metrics: pd.DataFrame, path: Path) -> None:
    full = get_model_row(metrics, FULL_LABEL)
    nodecay = get_model_row(metrics, NODECAY_LABEL)
    lines = [
        "Suggested manuscript text:",
        "",
        (
            "Although the no-decay variant produced the lowest point-based validation "
            f"error (RMSE = {nodecay['RMSE']:.2f} m; MAE = {nodecay['MAE']:.2f} m), "
            f"the full FLC model retained comparable accuracy (RMSE = {full['RMSE']:.2f} m; "
            f"MAE = {full['MAE']:.2f} m) while strongly reducing correction magnitude near "
            "the local correction-zone boundary."
        ),
        (
            f"At d/R = {summary['near_boundary_u']:.2f}, the median boundary-side correction "
            f"was {summary['full_median_near_boundary_correction_m']:.2f} m for the full FLC "
            f"model and {summary['nodecay_median_near_boundary_correction_m']:.2f} m for the "
            "no-decay variant."
        ),
        (
            "This indicates that distance-decay weighting functions mainly as a spatial "
            "regularization term: it suppresses abrupt correction at the boundary of the "
            "local correction zone, even though a uniform in-zone correction can fit sparse "
            "validation points more strongly."
        ),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = safe_read_csv(METRICS_CSV)
    pred = safe_read_csv(PRED_CSV)
    faults = collect_fault_displacements(STEP_A_DIR)

    full = get_model_row(metrics, FULL_LABEL)
    nodecay = get_model_row(metrics, NODECAY_LABEL)
    jumps = build_boundary_jump_table(
        faults=faults,
        beta_full=float(full["beta"]),
        beta_nodecay=float(nodecay["beta"]),
    )

    # Recompute simple point metrics from the prediction table as a consistency check.
    point_rows = []
    for label in [FULL_LABEL, NODECAY_LABEL]:
        err_col = label + "_error"
        if err_col in pred.columns:
            row = {"diagnostic": "validation_points", "model": label}
            row.update(metrics_from_errors(pd.to_numeric(pred[err_col], errors="coerce").to_numpy()))
            point_rows.append(row)

    boundary_summary = summarize_boundary_jumps(jumps)
    summary_rows = point_rows + [
        {"diagnostic": "near_boundary_regularization", "model": "Full vs no-decay", **boundary_summary}
    ]
    summary = pd.DataFrame(summary_rows)

    jumps.to_csv(OUT_DIR / "flc_boundary_jump_samples.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_DIR / "flc_regularization_summary.csv", index=False, encoding="utf-8-sig")
    write_table4_regularization_columns(jumps, metrics, OUT_DIR / "flc_table4_regularization_columns.csv")
    draw_figure(
        metrics,
        jumps,
        OUT_DIR / "flc_regularization_diagnostics.png",
        OUT_DIR / "flc_regularization_diagnostics.tif",
    )
    draw_fig15_extension(
        jumps,
        OUT_DIR / "flc_regularization_fig15_extension.png",
        OUT_DIR / "flc_regularization_fig15_extension.tif",
    )
    write_text(boundary_summary, metrics, OUT_DIR / "flc_regularization_text.txt")

    print("Wrote:", OUT_DIR)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
