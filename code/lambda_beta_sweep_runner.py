# -*- coding: utf-8 -*-
"""
FINAL: FLC (lambda fixed=1) + optional boundary feather
- No StepA
- No UR
- No extra distance decay (avoid double attenuation)
- Sweep beta and feather_pix
- Output every spatial result tif (you asked: 每一个都要空间结果图)
- Evaluate RMSE/MAE on validation points only (QTHERYZH)
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.ndimage import distance_transform_edt

# ===================== 需要你确认/修改的路径 =====================
Z1_TIF    = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"

# 检查可能的路径
STEPB_DIR_CANDIDATES = [
    r"C:\Users\wangrong\Desktop\Interpolation\结果\lambda_beta_sweep3\stepB_lambda_1p00",
    r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_lambda_1p00",
]

STEPB_DIR = None
for cand in STEPB_DIR_CANDIDATES:
    if os.path.exists(cand) and os.path.exists(os.path.join(cand, "Uz.tif")):
        STEPB_DIR = cand
        break

if STEPB_DIR is None:
    print("[错误] 找不到 StepB 输出目录，请检查以下路径：")
    for cand in STEPB_DIR_CANDIDATES:
        exists = os.path.exists(cand)
        print(f"  {cand}: {'存在' if exists else '不存在'}")
        if exists:
            try:
                files = os.listdir(cand)
                print(f"    目录中的文件: {files[:10]}")
            except:
                pass
    raise FileNotFoundError("找不到 StepB 输出目录，请检查路径配置")

UZ_TIF    = os.path.join(STEPB_DIR, "Uz.tif")
BAND_TIF  = os.path.join(STEPB_DIR, "band_mask.tif")

print(f"[INFO] 使用 StepB 目录: {STEPB_DIR}")

VAL_CSV   = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"

OUT_DIR   = r"C:\Users\wangrong\Desktop\Interpolation\结果\FLC_final_beta_feather"
os.makedirs(OUT_DIR, exist_ok=True)

# ===================== 扫描参数 =====================
BETA_LIST = np.round(np.arange(0.00, 1.51, 0.01), 3)  # 0~1.5 step 0.01
FEATHER_PIX_LIST = [0, 6, 12, 18, 24, 36]             # 0=硬边界，其余=羽化宽度(像元)

# ===================== 工具函数 =====================
def safe_read_csv(path):
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb2312", "cp936", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return pd.read_csv(path)

def read_xyz(df):
    cols = {c.lower(): c for c in df.columns}
    x = df[cols["x"]].astype(float).values
    y = df[cols["y"]].astype(float).values
    z = df[cols["z"]].astype(float).values
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return x[m], y[m], z[m]

def rmse_mae(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if np.sum(m) == 0:
        return np.nan, np.nan
    r = y_pred[m] - y_true[m]
    return float(np.sqrt(np.mean(r*r))), float(np.mean(np.abs(r)))

def sample_raster(arr, transform, xs, ys):
    H, W = arr.shape
    out = np.full(len(xs), np.nan, dtype=np.float32)
    for i, (x, y) in enumerate(zip(xs, ys)):
        try:
            r, c = rowcol(transform, float(x), float(y))
            r = int(np.asarray(r).ravel()[0])
            c = int(np.asarray(c).ravel()[0])
            if 0 <= r < H and 0 <= c < W:
                out[i] = arr[r, c]
        except Exception:
            pass
    return out

def band_to_bool(band_raw):
    m = np.isfinite(band_raw)
    u = np.unique(band_raw[m])
    if u.size == 2:
        vmin, vmax = float(u[0]), float(u[1])
        if (vmin, vmax) == (0.0, 1.0):
            return band_raw > 0.5
        if (vmin, vmax) == (0.0, 255.0):
            return band_raw > 127
        thr = (vmin + vmax) / 2.0
        return band_raw > thr
    # 多值：>0
    if np.any(u == 0):
        return band_raw > 0
    return band_raw > np.nanmedian(band_raw)

def build_feather_weight(band_bool, feather_pix):
    if feather_pix <= 0:
        w = np.zeros_like(band_bool, dtype=np.float32)
        w[band_bool] = 1.0
        return w
    dist_in = distance_transform_edt(band_bool).astype(np.float32)
    w = np.clip(dist_in / float(feather_pix), 0.0, 1.0)
    w[~band_bool] = 0.0
    return w

# ===================== 主程序 =====================
def main():
    # 检查必需文件是否存在
    required_files = {
        "Z1": Z1_TIF,
        "Uz": UZ_TIF,
        "band_mask": BAND_TIF,
        "VAL": VAL_CSV
    }
    
    missing = []
    for name, path in required_files.items():
        if not os.path.exists(path):
            missing.append(f"  {name}: {path}")
    
    if missing:
        print("[错误] 以下必需文件不存在：")
        for m in missing:
            print(m)
        print(f"\n请检查路径配置，特别是 STEPB_DIR = {STEPB_DIR}")
        if os.path.exists(STEPB_DIR):
            print(f"\nSTEPB_DIR 目录存在，但缺少以下文件：")
            try:
                files_in_dir = os.listdir(STEPB_DIR)
                print(f"  目录中的文件: {files_in_dir}")
            except:
                pass
        raise FileNotFoundError(f"缺少 {len(missing)} 个必需文件")
    
    with rasterio.open(Z1_TIF) as ds:
        Z1 = ds.read(1).astype(np.float32)
        prof = ds.profile.copy()
        transform = ds.transform
        H, W = Z1.shape

    with rasterio.open(UZ_TIF) as ds:
        Uz = ds.read(1).astype(np.float32)
    with rasterio.open(BAND_TIF) as ds:
        band_raw = ds.read(1).astype(np.float32)

    if Uz.shape != Z1.shape or band_raw.shape != Z1.shape:
        raise ValueError("Z1 / Uz / band_mask 尺寸不一致，请检查 StepB 输出是否与 Z1 同网格。")

    band = band_to_bool(band_raw)

    dfv = safe_read_csv(VAL_CSV)
    vx, vy, vz = read_xyz(dfv)

    # baseline
    pred_z1 = sample_raster(Z1, transform, vx, vy)
    base_rmse, base_mae = rmse_mae(vz, pred_z1)
    print(f"[BASE] Z1 RMSE={base_rmse:.6f}, MAE={base_mae:.6f}")

    records = []
    best = None

    prof2 = prof.copy()
    prof2.update(dtype="float32", count=1, compress="lzw")

    for feather_pix in FEATHER_PIX_LIST:
        w = build_feather_weight(band, feather_pix)

        for beta in BETA_LIST:
            Zp = Z1 + float(beta) * w * Uz

            pred = sample_raster(Zp, transform, vx, vy)
            rm, ma = rmse_mae(vz, pred)

            records.append({"feather_pix": feather_pix, "beta": beta,
                            "rmse": rm, "mae": ma,
                            "base_rmse": base_rmse, "base_mae": base_mae})

            if np.isfinite(rm) and (best is None or rm < best["rmse"]):
                best = {"feather_pix": feather_pix, "beta": beta, "rmse": rm, "mae": ma, "Z": Zp.copy()}

            # 每一个都输出空间结果图（tif）
            out_tif = os.path.join(OUT_DIR, f"Z_feather{feather_pix:02d}_beta{beta:+.3f}.tif")
            with rasterio.open(out_tif, "w", **prof2) as ds:
                ds.write(Zp.astype(np.float32), 1)

        print(f"[DONE] feather_pix={feather_pix} finished")

    pd.DataFrame(records).to_csv(os.path.join(OUT_DIR, "sweep.csv"), index=False, encoding="utf-8-sig")

    if best is not None:
        best_tif = os.path.join(OUT_DIR, "best_Z_FLC_feather.tif")
        with rasterio.open(best_tif, "w", **prof2) as ds:
            ds.write(best["Z"].astype(np.float32), 1)

        print("\n=== GLOBAL BEST ===")
        print(f"feather_pix={best['feather_pix']}, beta={best['beta']:+.3f}")
        print(f"RMSE={best['rmse']:.6f}, MAE={best['mae']:.6f}")
        print(f"best tif: {best_tif}")

if __name__ == "__main__":
    main()
