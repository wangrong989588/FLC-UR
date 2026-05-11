# -*- coding: utf-8 -*-
"""
Point-based FLC ablation for the Banji real case.

The script recomputes the fault displacement term only at calibration and
independent validation points, then compares:
  - Z1 baseline
  - FLC full: lambda=1.0 with distance-decay
  - FLC no-decay: lambda=1.0 without distance-decay inside the correction zone
  - FLC symmetric: lambda=0.5 with distance-decay

For fairness, beta is calibrated separately for every FLC variant on the 131
calibration points, and final metrics are reported on the 40 independent
validation points.
"""

import glob
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


STEP_A_DIR = r"E:\Interpolation\结果\stepAmu"
CALIBRATION_CSV = r"E:\Interpolation\数据\研究区数据\QTHERYZH.csv"
VALIDATION_CSV = r"E:\Interpolation\code\word\validation_points.csv"
OUT_DIR = r"E:\Interpolation\结果\eg_ablation_real"

BETA_GRID = np.round(np.arange(0.00, 1.501, 0.01), 3)
DEG2RAD = np.pi / 180.0


def safe_read_csv(path):
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb2312", "cp936", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return pd.read_csv(path)


def find_col(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def read_calibration_points(path):
    df = safe_read_csv(path)
    xcol = find_col(df, ["X", "x"])
    ycol = find_col(df, ["Y", "y"])
    zcol = find_col(df, ["Z", "z"])
    z1col = find_col(df, ["Z1", "z1"])
    if not all([xcol, ycol, zcol, z1col]):
        raise ValueError("Calibration CSV must contain X, Y, Z, and Z1 columns. Columns: %s" % list(df.columns))
    out = pd.DataFrame({
        "X": pd.to_numeric(df[xcol], errors="coerce"),
        "Y": pd.to_numeric(df[ycol], errors="coerce"),
        "Z": pd.to_numeric(df[zcol], errors="coerce"),
        "Z1": pd.to_numeric(df[z1col], errors="coerce"),
    })
    return out.dropna(subset=["X", "Y", "Z", "Z1"]).reset_index(drop=True)


def read_validation_points(path):
    df = safe_read_csv(path)
    xcol = find_col(df, ["X", "x"])
    ycol = find_col(df, ["Y", "y"])
    zcol = find_col(df, ["z_true", "Z", "z"])
    z1col = find_col(df, ["z1", "Z1"])
    if not all([xcol, ycol, zcol, z1col]):
        raise ValueError("Validation CSV must contain X, Y, z_true/Z, and z1/Z1. Columns: %s" % list(df.columns))
    out = pd.DataFrame({
        "X": pd.to_numeric(df[xcol], errors="coerce"),
        "Y": pd.to_numeric(df[ycol], errors="coerce"),
        "Z": pd.to_numeric(df[zcol], errors="coerce"),
        "Z1": pd.to_numeric(df[z1col], errors="coerce"),
    })
    return out.dropna(subset=["X", "Y", "Z", "Z1"]).reset_index(drop=True)


def azimuth_to_unitvec(dipdir_deg):
    a = np.asarray(dipdir_deg, float) * DEG2RAD
    return np.sin(a), np.cos(a)


def compute_normal_for_sample(tx, ty, dipdir_deg):
    dip_dx, dip_dy = azimuth_to_unitvec(dipdir_deg)
    n_lx = -ty
    n_ly = tx
    dot = n_lx * dip_dx + n_ly * dip_dy
    flip = dot < 0
    nx = np.where(flip, -n_lx, n_lx)
    ny = np.where(flip, -n_ly, n_ly)
    nn = np.hypot(nx, ny)
    nn = np.where(nn > 0, nn, 1.0)
    return nx / nn, ny / nn


def build_end_tangent(xs, ys):
    if len(xs) < 2:
        return (1.0, 0.0), (1.0, 0.0)
    vx0 = xs[1] - xs[0]
    vy0 = ys[1] - ys[0]
    n0 = math.hypot(vx0, vy0) or 1.0
    vx1 = xs[-1] - xs[-2]
    vy1 = ys[-1] - ys[-2]
    n1 = math.hypot(vx1, vy1) or 1.0
    return (vx0 / n0, vy0 / n0), (vx1 / n1, vy1 / n1)


def linear_strength(distance, radius):
    radius = np.maximum(radius, 1e-6)
    return np.clip(1.0 - distance / radius, 0.0, 1.0)


class FaultModel(object):
    def __init__(self, fault_id, along_csv, points_csv):
        self.fault_id = fault_id
        along = safe_read_csv(along_csv)
        pts = safe_read_csv(points_csv)
        for col in ["x_s", "y_s", "H", "R_up", "R_dn", "dipdir"]:
            if col not in along.columns:
                raise ValueError("%s missing %s in %s" % (fault_id, col, along_csv))
        for col in ["X", "Y", "updown"]:
            if col not in pts.columns:
                raise ValueError("%s missing %s in %s" % (fault_id, col, points_csv))

        self.along = along
        self.pts = pts
        self.xs = along["x_s"].astype(float).to_numpy()
        self.ys = along["y_s"].astype(float).to_numpy()
        self.H = along["H"].astype(float).to_numpy()
        self.Rup = along["R_up"].astype(float).to_numpy()
        self.Rdn = along["R_dn"].astype(float).to_numpy()
        self.dipdir = along["dipdir"].astype(float).to_numpy()

        tx = np.gradient(self.xs)
        ty = np.gradient(self.ys)
        tn = np.hypot(tx, ty)
        tn = np.where(tn > 0, tn, 1.0)
        self.tx = tx / tn
        self.ty = ty / tn
        self.nx, self.ny = compute_normal_for_sample(self.tx, self.ty, self.dipdir)
        self.kdt = cKDTree(np.c_[self.xs, self.ys])
        self.t_start, self.t_end = build_end_tangent(self.xs, self.ys)
        self.p_start = (self.xs[0], self.ys[0])
        self.p_end = (self.xs[-1], self.ys[-1])
        self.dip_side_is_up, self.agree_rate = self._calibrate_with_updown()

    def _query_samples(self, x, y):
        _, idx = self.kdt.query(np.c_[x, y], k=1)
        return idx.astype(int)

    def _signed_distance(self, x, y, idx):
        dx = x - self.xs[idx]
        dy = y - self.ys[idx]
        return dx * self.nx[idx] + dy * self.ny[idx]

    def _endcap_distance(self, x, y, sd):
        d = np.abs(sd)
        tx0, ty0 = self.t_start
        x0, y0 = self.p_start
        ax0 = (x - x0) * tx0 + (y - y0) * ty0
        m0 = ax0 < 0
        if np.any(m0):
            d[m0] = np.hypot(x[m0] - x0, y[m0] - y0)

        tx1, ty1 = self.t_end
        x1, y1 = self.p_end
        ax1 = (x - x1) * tx1 + (y - y1) * ty1
        m1 = ax1 > 0
        if np.any(m1):
            d[m1] = np.hypot(x[m1] - x1, y[m1] - y1)
        return d

    def _calibrate_with_updown(self):
        pts = self.pts
        x = pts["X"].astype(float).to_numpy()
        y = pts["Y"].astype(float).to_numpy()
        up = pd.to_numeric(pts["updown"], errors="coerce").to_numpy()
        m = np.isfinite(x) & np.isfinite(y) & np.isfinite(up)
        x, y, up = x[m], y[m], up[m].astype(int)
        if len(up) < 5 or np.sum(up == 1) == 0:
            return True, 0.0
        idx = self._query_samples(x, y)
        sd = self._signed_distance(x, y, idx)
        dip_side = (sd >= 0).astype(int)
        p = (dip_side[up == 1] == 1).mean()
        dip_side_is_up = p >= 0.5
        up_pred = dip_side if dip_side_is_up else (1 - dip_side)
        return dip_side_is_up, float((up_pred == up).mean())

    def eval_points(self, x, y, lambda_dn, use_decay):
        idx = self._query_samples(x, y)
        sd = self._signed_distance(x, y, idx)
        d = self._endcap_distance(x, y, sd)
        dip_side = sd >= 0
        up_side = dip_side if self.dip_side_is_up else ~dip_side
        dn_side = ~up_side
        radius = np.where(up_side, self.Rup[idx], self.Rdn[idx])
        band = d <= radius
        sel_strength = linear_strength(d, radius)
        corr_weight = sel_strength if use_decay else np.where(band, 1.0, 0.0)
        signed_h = np.where(dn_side, lambda_dn * self.H[idx], -(1.0 - lambda_dn) * self.H[idx])
        uz = np.where(band, signed_h * corr_weight, 0.0)
        return band, sel_strength, uz


def load_faults(step_a_dir):
    faults = []
    for along_csv in sorted(glob.glob(os.path.join(step_a_dir, "*_alongstrike.csv"))):
        fault_id = os.path.basename(along_csv).replace("_alongstrike.csv", "")
        points_csv = os.path.join(step_a_dir, fault_id + "_points_sided.csv")
        if os.path.exists(points_csv):
            faults.append(FaultModel(fault_id, along_csv, points_csv))
    if not faults:
        raise RuntimeError("No faults loaded from %s" % step_a_dir)
    return faults


def compute_uz_for_points(points, faults, lambda_dn, use_decay):
    x = points["X"].to_numpy(dtype=float)
    y = points["Y"].to_numpy(dtype=float)
    uz_all = np.zeros(len(points), dtype=float)
    best_strength = np.zeros(len(points), dtype=float)
    band_any = np.zeros(len(points), dtype=bool)
    best_fault = np.array([""] * len(points), dtype=object)
    for fm in faults:
        band, strength, uz = fm.eval_points(x, y, lambda_dn=lambda_dn, use_decay=use_decay)
        band_any |= band
        better = strength > best_strength
        uz_all = np.where(better, uz, uz_all)
        best_fault[better] = fm.fault_id
        best_strength = np.where(better, strength, best_strength)
    return uz_all, band_any, best_strength, best_fault


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    err = y_pred[m] - y_true[m]
    ss_res = np.sum((y_true[m] - y_pred[m]) ** 2)
    ss_tot = np.sum((y_true[m] - np.mean(y_true[m])) ** 2)
    return {
        "n": int(np.sum(m)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "ME": float(np.mean(err)),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot else np.nan,
        "P25_error": float(np.percentile(err, 25)),
        "Median_error": float(np.percentile(err, 50)),
        "P75_error": float(np.percentile(err, 75)),
    }


def calibrate_beta(cal_points, uz):
    z_true = cal_points["Z"].to_numpy(dtype=float)
    z1 = cal_points["Z1"].to_numpy(dtype=float)
    rows = []
    best = None
    for beta in BETA_GRID:
        pred = z1 + float(beta) * uz
        row = {"beta": float(beta)}
        row.update(metrics(z_true, pred))
        rows.append(row)
        if best is None or row["RMSE"] < best["RMSE"]:
            best = row
    return best, pd.DataFrame(rows)


def write_svg_boxplot(pred_df, model_labels, path):
    series = []
    for label in model_labels:
        vals = pd.to_numeric(pred_df[label + "_error"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals):
            series.append((label, vals))
    if not series:
        return
    all_vals = np.concatenate([v for _, v in series])
    ymin, ymax = float(np.min(all_vals)), float(np.max(all_vals))
    pad = max(1.0, (ymax - ymin) * 0.15)
    ymin -= pad
    ymax += pad
    width = 160 + 130 * len(series)
    height = 520
    left, right, top, bottom = 80, 40, 40, 95
    plot_w = width - left - right
    plot_h = height - top - bottom

    def ys(v):
        return top + (ymax - v) / (ymax - ymin) * plot_h

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d">' % (width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:13px}.axis{stroke:#333}.box{fill:#dceef8;stroke:#155d7a;stroke-width:1.4}.med{stroke:#c0392b;stroke-width:2}.wh{stroke:#155d7a;stroke-width:1.4}</style>',
        '<line class="axis" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (left, top, left, top + plot_h),
        '<line class="axis" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (left, top + plot_h, left + plot_w, top + plot_h),
    ]
    if ymin <= 0 <= ymax:
        y0 = ys(0)
        lines.append('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="#999" stroke-dasharray="4 4"/>' % (left, y0, left + plot_w, y0))
    for tick in np.linspace(ymin, ymax, 6):
        y = ys(float(tick))
        lines.append('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="#e6e6e6"/>' % (left, y, left + plot_w, y))
        lines.append('<text x="%s" y="%s" text-anchor="end">%.1f</text>' % (left - 8, y + 4, tick))
    step = plot_w / len(series)
    box_w = min(56, step * 0.45)
    for idx, (label, vals) in enumerate(series):
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        lo = np.min(vals[vals >= q1 - 1.5 * iqr]) if iqr else np.min(vals)
        hi = np.max(vals[vals <= q3 + 1.5 * iqr]) if iqr else np.max(vals)
        cx = left + step * (idx + 0.5)
        lines.append('<line class="wh" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (cx, ys(lo), cx, ys(hi)))
        lines.append('<line class="wh" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (cx - box_w / 3, ys(lo), cx + box_w / 3, ys(lo)))
        lines.append('<line class="wh" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (cx - box_w / 3, ys(hi), cx + box_w / 3, ys(hi)))
        lines.append('<rect class="box" x="%s" y="%s" width="%s" height="%s"/>' % (cx - box_w / 2, ys(q3), box_w, ys(q1) - ys(q3)))
        lines.append('<line class="med" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (cx - box_w / 2, ys(med), cx + box_w / 2, ys(med)))
        for j, text in enumerate(label.replace(" ", "\n").split("\n")[:3]):
            lines.append('<text x="%s" y="%s" text-anchor="middle">%s</text>' % (cx, height - 58 + j * 15, text))
    lines.append('<text x="%s" y="24" text-anchor="middle">Independent validation errors (prediction - observed)</text>' % (width / 2))
    lines.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cal = read_calibration_points(CALIBRATION_CSV)
    val = read_validation_points(VALIDATION_CSV)
    faults = load_faults(STEP_A_DIR)

    fault_stats = pd.DataFrame([{
        "fault_id": fm.fault_id,
        "agree_rate": fm.agree_rate,
        "n_along": len(fm.along),
        "n_points": len(fm.pts),
    } for fm in faults])
    fault_stats.to_csv(os.path.join(OUT_DIR, "fault_side_calibration_stats.csv"), index=False, encoding="utf-8-sig")

    variants = [
        {"label": "FLC full", "lambda_dn": 1.0, "use_decay": True},
        {"label": "FLC no-decay", "lambda_dn": 1.0, "use_decay": False},
        {"label": "FLC symmetric", "lambda_dn": 0.5, "use_decay": True},
        {"label": "FLC symmetric no-decay", "lambda_dn": 0.5, "use_decay": False},
    ]

    summary_rows = []
    pred = val[["X", "Y", "Z", "Z1"]].copy()
    baseline = {"model": "Z1 baseline", "beta": np.nan, "lambda_dn": np.nan, "use_decay": np.nan}
    baseline.update(metrics(val["Z"].to_numpy(), val["Z1"].to_numpy()))
    summary_rows.append(baseline)
    pred["Z1 baseline_pred"] = pred["Z1"]
    pred["Z1 baseline_error"] = pred["Z1"] - pred["Z"]

    for variant in variants:
        label = variant["label"]
        uz_cal, _, _, _ = compute_uz_for_points(cal, faults, lambda_dn=variant["lambda_dn"], use_decay=variant["use_decay"])
        uz_val, band_val, strength_val, fault_val = compute_uz_for_points(val, faults, lambda_dn=variant["lambda_dn"], use_decay=variant["use_decay"])
        beta_best, sweep = calibrate_beta(cal, uz_cal)
        sweep.to_csv(os.path.join(OUT_DIR, label.replace(" ", "_").lower() + "_beta_sweep.csv"), index=False, encoding="utf-8-sig")

        z_pred = val["Z1"].to_numpy(dtype=float) + beta_best["beta"] * uz_val
        row = {
            "model": label,
            "beta": beta_best["beta"],
            "lambda_dn": variant["lambda_dn"],
            "use_decay": variant["use_decay"],
            "calibration_RMSE": beta_best["RMSE"],
            "calibration_MAE": beta_best["MAE"],
            "validation_in_band_points": int(np.sum(band_val)),
            "validation_mean_selection_strength": float(np.mean(strength_val)),
        }
        row.update(metrics(val["Z"].to_numpy(dtype=float), z_pred))
        summary_rows.append(row)

        pred[label + "_pred"] = z_pred
        pred[label + "_error"] = z_pred - pred["Z"]
        pred[label + "_Uz"] = uz_val
        pred[label + "_in_band"] = band_val.astype(int)
        pred[label + "_controlling_fault"] = fault_val

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(OUT_DIR, "real_case_flc_ablation_metrics.csv"), index=False, encoding="utf-8-sig")
    pred.to_csv(os.path.join(OUT_DIR, "real_case_flc_ablation_validation_predictions.csv"), index=False, encoding="utf-8-sig")
    write_svg_boxplot(pred, [r["model"] for r in summary_rows], os.path.join(OUT_DIR, "real_case_flc_ablation_error_boxplot.svg"))

    metadata = {
        "step_a_dir": STEP_A_DIR,
        "calibration_csv": CALIBRATION_CSV,
        "validation_csv": VALIDATION_CSV,
        "beta_grid_start": float(BETA_GRID[0]),
        "beta_grid_end": float(BETA_GRID[-1]),
        "beta_grid_step": 0.01,
        "n_calibration_points": int(len(cal)),
        "n_validation_points": int(len(val)),
        "n_faults": int(len(faults)),
        "combine_mode": "max selection strength",
        "selection_strength": "linear 1 - distance/radius; used to select controlling fault",
        "no_decay_definition": "correction weight is 1 inside the local correction zone and 0 outside; selection strength is still used only to choose the controlling fault",
    }
    with open(os.path.join(OUT_DIR, "real_case_flc_ablation_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("Wrote outputs to", OUT_DIR)
    print(summary[["model", "beta", "n", "RMSE", "MAE", "ME", "R2"]].to_string(index=False))


if __name__ == "__main__":
    main()
