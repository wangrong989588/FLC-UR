# -*- coding: utf-8 -*-
"""
StepNaive: Naive-add baseline for paper
Z_naive = Z1 + alpha * Uz * band

Outputs:
- Z_naive_alpha1p0.tif
- Z_naive_alpha0p3.tif
- summary_naive.csv   (Z1 vs naive1 vs naive0.3 RMSE/MAE)
- validation_compare_naive.csv (per-well predictions)

Assumptions:
- Z1, Uz, band_mask are on the SAME grid (same shape/transform)
- Validation CSV has columns X, Y, Z (Z is true)
"""

import os
import numpy as np
import pandas as pd
import rasterio

# ============ Paths (unchanged, write-safe) ============
Z1_TIF   = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"
UZ_TIF   = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib\Uz.tif"
BAND_TIF = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib\band_mask.tif"
VALID_CSV= r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"

OUT_DIR  = r"C:\Users\wangrong\Desktop\Interpolation\结果\naive_add"
os.makedirs(OUT_DIR, exist_ok=True)

ALPHAS = [1.0, 0.3]
# =======================================================

def write_tif(path, prof, data):
    p = prof.copy()
    p.update(dtype="float32", count=1, compress="lzw")
    with rasterio.open(path, "w", **p) as ds:
        ds.write(data.astype(np.float32), 1)

def sample_raster(tif_path, xs, ys):
    with rasterio.open(tif_path) as ds:
        return np.array([v[0] for v in ds.sample(zip(xs, ys))], dtype=float)

def metrics(y_true, y_pred):
    r = y_pred - y_true
    rmse = float(np.sqrt(np.mean(r*r)))
    mae  = float(np.mean(np.abs(r)))
    return rmse, mae

def main():
    # ---- read rasters ----
    with rasterio.open(Z1_TIF) as ds:
        Z1 = ds.read(1).astype(np.float32)
        prof = ds.profile.copy()
        tr = ds.transform
        H, W = Z1.shape

    def read_same(path, name):
        with rasterio.open(path) as d:
            a = d.read(1).astype(np.float32)
            if a.shape != (H, W):
                raise ValueError(f"{name} shape {a.shape} != Z1 shape {(H,W)}. Ensure same grid.")
            if d.transform != tr:
                # not fatal, but usually means grid mismatch
                raise ValueError(f"{name} transform != Z1 transform. Ensure same grid.")
        return a

    Uz = read_same(UZ_TIF, "Uz")
    band = read_same(BAND_TIF, "band_mask")
    band01 = (band > 0.5).astype(np.float32)

    # ---- build naive rasters & write ----
    out_tifs = {}
    for a in ALPHAS:
        Znaive = (Z1 + (a * Uz * band01)).astype(np.float32)
        tag = f"alpha{str(a).replace('.','p')}"
        out_path = os.path.join(OUT_DIR, f"Z_naive_{tag}.tif")
        write_tif(out_path, prof, Znaive)
        out_tifs[a] = out_path

    # ---- validation metrics ----
    df = pd.read_csv(VALID_CSV, encoding="gbk")
    for col in ["X", "Y", "Z"]:
        if col not in df.columns:
            raise ValueError(f"VALID_CSV missing column {col}. Need X/Y/Z.")
    xs = df["X"].astype(float).to_numpy()
    ys = df["Y"].astype(float).to_numpy()
    zt = df["Z"].astype(float).to_numpy()

    z1_pred = sample_raster(Z1_TIF, xs, ys)
    rmse_z1, mae_z1 = metrics(zt, z1_pred)

    rows = [{
        "tag": "Z1",
        "n": len(df),
        "RMSE": rmse_z1,
        "MAE": mae_z1
    }]

    # per-well compare output
    out_compare = df.copy()
    out_compare["Z_true"] = zt
    out_compare["Z1_pred"] = z1_pred
    out_compare["res_Z1"] = out_compare["Z1_pred"] - out_compare["Z_true"]

    for a in ALPHAS:
        z_pred = sample_raster(out_tifs[a], xs, ys)
        rmse, mae = metrics(zt, z_pred)
        rows.append({
            "tag": f"naive_alpha={a}",
            "n": len(df),
            "RMSE": rmse,
            "MAE": mae,
            "RMSE_vs_Z1": rmse - rmse_z1,
            "MAE_vs_Z1": mae - mae_z1
        })
        colname = f"naive_{str(a).replace('.','p')}_pred"
        out_compare[colname] = z_pred
        out_compare[f"res_{colname}"] = z_pred - zt
        out_compare[f"absImprove_{colname}"] = np.abs(out_compare["res_Z1"]) - np.abs(out_compare[f"res_{colname}"])

    summary = pd.DataFrame(rows)
    summary_path = os.path.join(OUT_DIR, "summary_naive.csv")
    compare_path = os.path.join(OUT_DIR, "validation_compare_naive.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    out_compare.to_csv(compare_path, index=False, encoding="utf-8-sig")

    print("[OK] OUT_DIR:", OUT_DIR)
    for a, p in out_tifs.items():
        print(f"[OK] naive alpha={a} tif:", p)
    print("[OK] summary:", summary_path)
    print("[OK] compare:", compare_path)
    print(summary)

if __name__ == "__main__":
    main()
