# -*- coding: utf-8 -*-
"""
summary_all_metrics.py
汇总 Z1 / FLC / UR / Naive(1.0) / Naive(0.3) 的评价指标：
- RMSE, MAE
- ME (bias)
- MedianAE
- P90AE
- improve_ratio (|误差|下降占比，相对Z1)
- improve_abs q10/q50/q90 (相对Z1)

输出：
- summary_all_metrics.csv
- validation_compare_<tag>.csv （逐井：true/pred/res/absImprove）
"""

import os
import numpy as np
import pandas as pd
import rasterio

# ============ 路径（按你当前默认写死） ============
VALID_CSV = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"
Z1_TIF    = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"

# FLC 主结果（如果你文件名不同，改这里）
FLC_TIF   = r"C:\Users\wangrong\Desktop\Interpolation\结果\paper_pack\Z_final_best_RMSE.tif"

# UR 结果（改成你UR输出目录）
UR_TIF    = r"C:\Users\wangrong\Desktop\Interpolation\结果unfold\stepUR_unfold_refold_v2\Z_final_unfoldrefold.tif"

# Naive 输出（你刚跑出来的）
NAIVE_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果\naive_add"
NAIVE1_TIF= os.path.join(NAIVE_DIR, "Z_naive_alpha1p0.tif")
NAIVE03_TIF= os.path.join(NAIVE_DIR, "Z_naive_alpha0p3.tif")

OUT_DIR   = r"C:\Users\wangrong\Desktop\Interpolation\结果\summary_pack"
os.makedirs(OUT_DIR, exist_ok=True)
# =================================================

def sample_raster(tif_path, xs, ys):
    with rasterio.open(tif_path) as ds:
        return np.array([v[0] for v in ds.sample(zip(xs, ys))], dtype=float)

def basic_stats(y_true, y_pred):
    r = y_pred - y_true
    ae = np.abs(r)
    rmse = float(np.sqrt(np.mean(r*r)))
    mae  = float(np.mean(ae))
    me   = float(np.mean(r))                 # bias
    medae= float(np.median(ae))
    p90ae= float(np.percentile(ae, 90))
    return rmse, mae, me, medae, p90ae, r, ae

def improve_stats(abs_base, abs_pred):
    improve_abs = abs_base - abs_pred
    improve_ratio = float((improve_abs > 0).mean())
    q10 = float(np.percentile(improve_abs, 10))
    q50 = float(np.percentile(improve_abs, 50))
    q90 = float(np.percentile(improve_abs, 90))
    return improve_ratio, q10, q50, q90, improve_abs

def main():
    df = pd.read_csv(VALID_CSV, encoding="gbk")
    for col in ["X","Y","Z"]:
        if col not in df.columns:
            raise ValueError("VALID_CSV needs X/Y/Z columns.")
    xs = df["X"].astype(float).to_numpy()
    ys = df["Y"].astype(float).to_numpy()
    zt = df["Z"].astype(float).to_numpy()
    n = len(df)

    # baseline Z1
    z1 = sample_raster(Z1_TIF, xs, ys)
    rmse1, mae1, me1, medae1, p90ae1, r1, ae1 = basic_stats(zt, z1)

    methods = [
        ("Z1", Z1_TIF, z1),
        ("FLC", FLC_TIF, None),
        ("UR", UR_TIF, None),
        ("Naive_1.0", NAIVE1_TIF, None),
        ("Naive_0.3", NAIVE03_TIF, None),
    ]

    summary_rows = []
    # save baseline compare too
    base_cmp = df.copy()
    base_cmp["Z_true"] = zt
    base_cmp["Z_pred"] = z1
    base_cmp["res"] = r1
    base_cmp["abs_err"] = ae1
    base_cmp.to_csv(os.path.join(OUT_DIR, "validation_compare_Z1.csv"),
                    index=False, encoding="utf-8-sig")

    for tag, tif, pre in methods:
        if tag == "Z1":
            rmse, mae, me, medae, p90ae, r, ae = rmse1, mae1, me1, medae1, p90ae1, r1, ae1
            improve_ratio, q10, q50, q90 = 0.0, 0.0, 0.0, 0.0
            improve_abs = np.zeros_like(ae1)
            zpred = z1
        else:
            zpred = sample_raster(tif, xs, ys)
            rmse, mae, me, medae, p90ae, r, ae = basic_stats(zt, zpred)
            improve_ratio, q10, q50, q90, improve_abs = improve_stats(ae1, ae)

        summary_rows.append({
            "tag": tag,
            "n": n,
            "RMSE": rmse,
            "MAE": mae,
            "ME_bias": me,
            "MedianAE": medae,
            "P90AE": p90ae,
            "RMSE_vs_Z1": rmse - rmse1,
            "MAE_vs_Z1": mae - mae1,
            "improve_ratio": improve_ratio,
            "improve_abs_q10": q10,
            "improve_abs_q50": q50,
            "improve_abs_q90": q90
        })

        cmp = df.copy()
        cmp["Z_true"] = zt
        cmp["Z_pred"] = zpred
        cmp["res"] = r
        cmp["abs_err"] = ae
        cmp["absImprove_vs_Z1"] = improve_abs
        cmp.to_csv(os.path.join(OUT_DIR, f"validation_compare_{tag}.csv"),
                   index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(summary_rows)
    out_path = os.path.join(OUT_DIR, "summary_all_metrics.csv")
    summary.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("[OK] OUT_DIR:", OUT_DIR)
    print("[OK] summary:", out_path)
    print(summary)

if __name__ == "__main__":
    main()
