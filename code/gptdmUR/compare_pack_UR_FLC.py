# -*- coding: utf-8 -*-
"""
compare_pack_UR_FLC.py
把三者(Z1/FLC/UR)在验证井上的表现做成论文可用输出：
- RMSE/MAE
- improve_ratio（|误差|下降占比）
- improve_abs 的分位数（更稳健）
- Top20 improve / Top20 worse（用于讨论）
- 可选：按距离分箱（需要验证井里有 DistFault 字段，或提供 dist_raster）

你只要改下面的路径即可。
"""

import os
import numpy as np
import pandas as pd
import rasterio

# ===================== 路径（按你实际改） =====================
VALID_CSV = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"
Z1_TIF    = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"

# FLC 主结果（你 paper_pack 里那张）
FLC_TIF   = r"C:\Users\wangrong\Desktop\Interpolation\结果\paper_pack\Z_final_best_RMSE.tif"

# UR 最终图（你 stepUR 输出那张）
UR_TIF    = r"C:\Users\wangrong\Desktop\Interpolation\结果unfold\stepUR_unfold_refold_v2\Z_final_unfoldrefold.tif"

OUT_DIR   = r"C:\Users\wangrong\Desktop\Interpolation\结果unflod\compare_UR_FLC"
os.makedirs(OUT_DIR, exist_ok=True)

# 可选：如果你验证井里有“到最近断层距离”字段名（单位m），写这里；没有就留空
DIST_COL_CANDIDATES = ["DistFault", "dist_fault", "D_fault", "dist", "DIST"]

# 可选B：如果你有“井到断层距离栅格”（每个像元存距离m），填上；没有就留空
DIST_RASTER = ""  # 例如 r"C:\...\dist_to_fault.tif"

# 分箱边界（m），与你 StepA 最大影响带 ~120m一致
BINS = [0, 30, 60, 120]
# =============================================================


def sample_raster(tif, xs, ys):
    with rasterio.open(tif) as ds:
        return np.array([v[0] for v in ds.sample(zip(xs, ys))], dtype=float)

def metrics(y_true, y_pred):
    r = y_pred - y_true
    rmse = float(np.sqrt(np.mean(r*r)))
    mae  = float(np.mean(np.abs(r)))
    return rmse, mae

def find_col(df, cands):
    for c in cands:
        if c in df.columns:
            return c
    return None

def summarize_compare(tag, df, z_true, z_base, z_pred):
    res_base = z_base - z_true
    res_pred = z_pred - z_true
    abs_base = np.abs(res_base)
    abs_pred = np.abs(res_pred)
    improve_abs = abs_base - abs_pred  # >0 变好

    rmse_b, mae_b = metrics(z_true, z_base)
    rmse_p, mae_p = metrics(z_true, z_pred)

    out = df.copy()
    out["Z_true"] = z_true
    out["Z_base"] = z_base
    out["Z_pred"] = z_pred
    out["res_base"] = res_base
    out["res_pred"] = res_pred
    out["abs_base"] = abs_base
    out["abs_pred"] = abs_pred
    out["improve_abs"] = improve_abs

    improve_ratio = float((improve_abs > 0).mean())
    q10, q50, q90 = (float(np.percentile(improve_abs, 10)),
                    float(np.percentile(improve_abs, 50)),
                    float(np.percentile(improve_abs, 90)))

    summary = {
        "tag": tag,
        "n": len(df),
        "RMSE": rmse_p,
        "MAE": mae_p,
        "RMSE_vs_Z1": rmse_p - rmse_b,
        "MAE_vs_Z1": mae_p - mae_b,
        "improve_ratio": improve_ratio,
        "improve_abs_q10": q10,
        "improve_abs_q50": q50,
        "improve_abs_q90": q90,
    }
    return out, summary

def bin_stats(df_cmp, dist_values, label):
    # dist_values: numpy array same length as df_cmp
    rows = []
    for i in range(len(BINS)-1):
        a, b = BINS[i], BINS[i+1]
        m = (dist_values >= a) & (dist_values < b)
        if m.sum() == 0:
            continue
        zt = df_cmp.loc[m, "Z_true"].to_numpy()
        zb = df_cmp.loc[m, "Z_base"].to_numpy()
        zp = df_cmp.loc[m, "Z_pred"].to_numpy()
        rmse_b, mae_b = metrics(zt, zb)
        rmse_p, mae_p = metrics(zt, zp)
        improve_ratio = float((df_cmp.loc[m, "improve_abs"] > 0).mean())
        rows.append({
            "label": label,
            "bin_m": f"[{a},{b})",
            "n": int(m.sum()),
            "RMSE_base": rmse_b,
            "RMSE_pred": rmse_p,
            "RMSE_improve": rmse_b - rmse_p,
            "MAE_base": mae_b,
            "MAE_pred": mae_p,
            "MAE_improve": mae_b - mae_p,
            "improve_ratio": improve_ratio,
        })
    return pd.DataFrame(rows)

def main():
    df = pd.read_csv(VALID_CSV, encoding="gbk")
    xc = find_col(df, ["X","x"])
    yc = find_col(df, ["Y","y"])
    zc = find_col(df, ["Z","z"])
    if xc is None or yc is None or zc is None:
        raise SystemExit("验证井CSV需要 X/Y/Z 列")

    xs = df[xc].astype(float).to_numpy()
    ys = df[yc].astype(float).to_numpy()
    z_true = df[zc].astype(float).to_numpy()

    z1  = sample_raster(Z1_TIF, xs, ys)
    zflc= sample_raster(FLC_TIF, xs, ys)
    zur = sample_raster(UR_TIF, xs, ys)

    # 三套对比：基准Z1、FLC、UR
    df_Z1 = df.copy()
    df_Z1["Z_true"] = z_true
    df_Z1["Z_base"] = z1
    df_Z1["Z_pred"] = z1
    df_Z1["res_base"] = z1 - z_true
    df_Z1["res_pred"] = z1 - z_true
    df_Z1["improve_abs"] = 0.0

    cmp_flc, sum_flc = summarize_compare("FLC", df, z_true, z1, zflc)
    cmp_ur,  sum_ur  = summarize_compare("UR",  df, z_true, z1, zur)

    # 输出 summary 表
    summary = pd.DataFrame([{
        "tag":"Z1",
        "n":len(df),
        "RMSE": metrics(z_true, z1)[0],
        "MAE":  metrics(z_true, z1)[1],
        "RMSE_vs_Z1": 0.0,
        "MAE_vs_Z1": 0.0,
        "improve_ratio": 0.0,
        "improve_abs_q10": 0.0,
        "improve_abs_q50": 0.0,
        "improve_abs_q90": 0.0,
    }, sum_flc, sum_ur])
    summary_path = os.path.join(OUT_DIR, "summary_UR_FLC.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    # 输出逐井对比
    cmp_flc.to_csv(os.path.join(OUT_DIR, "validation_compare_FLC.csv"), index=False, encoding="utf-8-sig")
    cmp_ur.to_csv(os.path.join(OUT_DIR, "validation_compare_UR.csv"), index=False, encoding="utf-8-sig")

    # Top20 改善/变差
    cmp_flc.sort_values("improve_abs", ascending=False).head(20).to_csv(
        os.path.join(OUT_DIR, "Top20_improve_FLC.csv"), index=False, encoding="utf-8-sig"
    )
    cmp_flc.sort_values("improve_abs", ascending=True).head(20).to_csv(
        os.path.join(OUT_DIR, "Top20_worse_FLC.csv"), index=False, encoding="utf-8-sig"
    )
    cmp_ur.sort_values("improve_abs", ascending=False).head(20).to_csv(
        os.path.join(OUT_DIR, "Top20_improve_UR.csv"), index=False, encoding="utf-8-sig"
    )
    cmp_ur.sort_values("improve_abs", ascending=True).head(20).to_csv(
        os.path.join(OUT_DIR, "Top20_worse_UR.csv"), index=False, encoding="utf-8-sig"
    )

    # 可选：按距断层距离分箱
    dist_col = find_col(df, DIST_COL_CANDIDATES)
    dist_vals = None
    if dist_col is not None:
        dist_vals = df[dist_col].astype(float).to_numpy()
    elif isinstance(DIST_RASTER, str) and len(DIST_RASTER) > 0 and os.path.exists(DIST_RASTER):
        dist_vals = sample_raster(DIST_RASTER, xs, ys)

    if dist_vals is not None:
        b1 = bin_stats(cmp_flc, dist_vals, "FLC")
        b2 = bin_stats(cmp_ur,  dist_vals, "UR")
        bins_out = pd.concat([b1, b2], axis=0)
        bins_out.to_csv(os.path.join(OUT_DIR, "bins_by_distance.csv"), index=False, encoding="utf-8-sig")

    print("[OK] OUT_DIR:", OUT_DIR)
    print("[OK] summary :", summary_path)
    print(summary)

if __name__ == "__main__":
    main()
