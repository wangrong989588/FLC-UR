# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import rasterio

Z1_TIF   = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"
STEPB_DIR= r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib"
UZ_TIF   = os.path.join(STEPB_DIR, "Uz.tif")
OUT_DIR  = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepC_beta_fine"
VALID_CSV= r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"  # 你的验证井实际值 Z 在这里

os.makedirs(OUT_DIR, exist_ok=True)

BETAS = np.round(np.arange(0.00, 0.301, 0.01), 3)

def read_csv_safe(filepath):
    """尝试多种编码读取 CSV 文件"""
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb2312", "cp936", "latin1"]
    for enc in encodings:
        try:
            return pd.read_csv(filepath, encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"无法读取文件 {filepath}，尝试的编码都失败: {encodings}")

def find_col(df, cand):
    for c in cand:
        if c in df.columns:
            return c
    return None

def sample_raster(ds, xs, ys):
    return np.array([v[0] for v in ds.sample(zip(xs, ys))], dtype=float)

def metrics(y_true, y_pred):
    r = y_pred - y_true
    return float(np.sqrt(np.mean(r*r))), float(np.mean(np.abs(r)))

def main():
    with rasterio.open(Z1_TIF) as z1:
        prof = z1.profile.copy()
        Z1 = z1.read(1).astype("float32")

    with rasterio.open(UZ_TIF) as uz:
        UZ = uz.read(1).astype("float32")

    dfv = read_csv_safe(VALID_CSV)
    xc = find_col(dfv, ["X","x"])
    yc = find_col(dfv, ["Y","y"])
    zc = find_col(dfv, ["Z","z"])
    if xc is None or yc is None or zc is None:
        raise SystemExit(f"验证井文件缺少 X/Y/Z 列：{dfv.columns.tolist()}")

    xs = dfv[xc].astype(float).to_numpy()
    ys = dfv[yc].astype(float).to_numpy()
    z_true = dfv[zc].astype(float).to_numpy()

    # base
    with rasterio.open(Z1_TIF) as z1:
        z_base = sample_raster(z1, xs, ys)
    rmse_base, mae_base = metrics(z_true, z_base)

    rows=[]
    best=None

    prof2 = prof.copy()
    prof2.update(dtype="float32", count=1, compress="lzw")

    for beta in BETAS:
        Zf = (Z1 + beta*UZ).astype("float32")
        out_tif = os.path.join(OUT_DIR, f"Z_final_beta_{beta:+.3f}.tif")
        with rasterio.open(out_tif, "w", **prof2) as ds:
            ds.write(Zf, 1)
        with rasterio.open(out_tif) as ds:
            z_pred = sample_raster(ds, xs, ys)

        rmse, mae = metrics(z_true, z_pred)
        rows.append({"beta": float(beta), "RMSE": rmse, "MAE": mae})
        if best is None or rmse < best["RMSE"]:
            best = {"beta": float(beta), "RMSE": rmse, "MAE": mae, "path": out_tif, "z_pred": z_pred}

    df = pd.DataFrame(rows).sort_values("RMSE")
    sweep_csv = os.path.join(OUT_DIR, "beta_sweep.csv")
    df.to_csv(sweep_csv, index=False, encoding="utf-8-sig")

    best_tif = os.path.join(OUT_DIR, "Z_final_betaBest.tif")
    os.replace(best["path"], best_tif)

    out_cmp = dfv.copy()
    out_cmp["Z_base"] = z_base
    out_cmp["Z_pred_best"] = best["z_pred"]
    out_cmp["res_base"] = z_base - z_true
    out_cmp["res_best"] = best["z_pred"] - z_true
    cmp_csv = os.path.join(OUT_DIR, "validation_compare_betaBest.csv")
    out_cmp.to_csv(cmp_csv, index=False, encoding="utf-8-sig")

    met_path = os.path.join(OUT_DIR, "metrics.txt")
    with open(met_path, "w", encoding="utf-8") as f:
        f.write(f"[BASE] RMSE={rmse_base:.6f} MAE={mae_base:.6f}\n")
        f.write(f"[BEST] beta={best['beta']:+.3f} RMSE={best['RMSE']:.6f} MAE={best['MAE']:.6f}\n")

    print("[OK] beta_sweep:", sweep_csv)
    print("[OK] best tif  :", best_tif)
    print("[OK] compare   :", cmp_csv)
    print("[OK] metrics   :", met_path)
    print(f"[BASE] RMSE={rmse_base:.6f} MAE={mae_base:.6f}")
    print(f"[BEST] beta={best['beta']:+.3f} RMSE={best['RMSE']:.6f} MAE={best['MAE']:.6f}")

if __name__ == "__main__":
    main()
