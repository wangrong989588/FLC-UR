# -*- coding: utf-8 -*-
"""
UR-Plus FINAL:
- cosine taper (C1 smooth at boundary)
- optional core-based decay (preferred, more fault-physical)
- refold result is finally feather-blended with FLC surface to remove seam artifacts
- outputs delta maps to visualize relative block movement

Inputs:
  Z1.tif
  StepB outputs: Ux.tif, Uy.tif, Uz.tif, band_mask.tif
  Optional: core_mask.tif (if exists in STEPB_DIR) -> better decay to fault core
  FLC surface: Z_beta_BEST.tif (provided)
  OBS points for residual-IDW in unfolded domain (optional but recommended): QTHERYZH.csv

Outputs:
  Z_final_URplus.tif
  Delta_final_vs_Z1.tif
  Delta_final_vs_FLC.tif
  W_taper.tif
  Residual_unfold_IDW.tif (if enabled)
  QC_eval.txt (RMSE/MAE on your full validation set; band-in/out counts)
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt

# -------------------- 路径（按你实际情况改） --------------------
Z1_TIF   = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"

# 你的 FLC 面（已给）
FLC_TIF  = r"C:\Users\wangrong\Desktop\Interpolation\结果\lambda_beta_sweep3\stepC_lambda_1p00\Z_beta_BEST.tif"

# StepB 输出目录（要有 Ux/Uy/Uz/band_mask）
STEPB_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果\lambda_beta_sweep3\stepB_lambda_1p00"
UX_TIF   = os.path.join(STEPB_DIR, "Ux.tif")
UY_TIF   = os.path.join(STEPB_DIR, "Uy.tif")
UZ_TIF   = os.path.join(STEPB_DIR, "Uz.tif")
BAND_TIF = os.path.join(STEPB_DIR, "band_mask.tif")

# 如果有 core_mask.tif，会自动使用（更符合“核部-损伤带”）
CORE_TIF = os.path.join(STEPB_DIR, "core_mask.tif")  # 可不存在

# 观测点：你说验证集全用来验证（这里也可用于残差重构；若你不想用于构建，把 USE_RESIDUAL_IDW=False）
# 建模点：用于构建残差场（IDW），不能用验证集
TRAIN_CSV = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERSHY.csv"

# 验证点：只用于评估 RMSE/MAE
VAL_CSV   = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"

OUT_DIR  = r"C:\Users\wangrong\Desktop\Interpolation\结果\URplus_final_lambda1p00"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------- 参数 --------------------
# 这里 BETA 不必须等于 FLC_TIF 的 beta，因为我们最终会与 FLC 融合；但建议一致
BETA = 0.37

UXY_UNIT = "meter"  # StepB 的Ux/Uy如果是像素单位填 "pixel"，是米填 "meter"

# taper 宽度（像素）：越大越不割裂（推荐 12~25）
FEATHER_PIX = 18

# refold 后最终融合到 FLC：用更宽的 feather 更稳
FINAL_BLEND_FEATHER = 2 * FEATHER_PIX

# unfold/refold chunk
CHUNK_ROWS = 512
FILL_NAN_WITH_NEAREST = True
FILL_ITERS = 40

# 是否在 unfolded 域做“残差重构”（UR真正区别于FLC的关键之一）
USE_RESIDUAL_IDW = True
RES_SCALE = 1.0

IDW_K = 12
IDW_POWER = 2.0
IDW_EPS = 1e-6

# -------------------- 工具函数 --------------------
def write_tif(path, prof, data):
    p = prof.copy()
    p.update(dtype="float32", count=1, compress="lzw")
    with rasterio.open(path, "w", **p) as ds:
        ds.write(data.astype(np.float32), 1)

def bilinear_sample(arr, x, y, transform):
    inv = ~transform
    c, r = inv * (x, y)

    c0 = np.floor(c).astype(np.int64)
    r0 = np.floor(r).astype(np.int64)
    c1 = c0 + 1
    r1 = r0 + 1

    H, W = arr.shape
    valid = (c0 >= 0) & (r0 >= 0) & (c1 < W) & (r1 < H)

    out = np.full_like(c, np.nan, dtype=np.float32)
    if not np.any(valid):
        return out, valid

    cv = c[valid]; rv = r[valid]
    c0v, c1v = c0[valid], c1[valid]
    r0v, r1v = r0[valid], r1[valid]

    Ia = arr[r0v, c0v]
    Ib = arr[r0v, c1v]
    Ic = arr[r1v, c0v]
    Id = arr[r1v, c1v]

    wa = (c1v - cv) * (r1v - rv)
    wb = (cv - c0v) * (r1v - rv)
    wc = (c1v - cv) * (rv - r0v)
    wd = (cv - c0v) * (rv - r0v)

    out[valid] = (wa*Ia + wb*Ib + wc*Ic + wd*Id).astype(np.float32)
    return out, valid

def nearest_fill(arr, iters=40):
    out = arr.copy()
    nan = ~np.isfinite(out)
    for _ in range(iters):
        if not np.any(nan):
            break
        up = np.roll(out, 1, axis=0)
        dn = np.roll(out, -1, axis=0)
        lf = np.roll(out, 1, axis=1)
        rt = np.roll(out, -1, axis=1)
        cand = np.stack([up, dn, lf, rt], axis=0)
        fill = np.nanmedian(cand, axis=0)
        can = nan & np.isfinite(fill)
        out[can] = fill[can]
        nan = ~np.isfinite(out)
    return out

def cosine_taper_from_distance(d, feather_pix):
    # d>=0
    t = np.clip(d / float(feather_pix), 0.0, 1.0)
    # 0 -> 1，边界导数为0
    return (0.5 - 0.5*np.cos(np.pi * t)).astype(np.float32)

def build_w_taper(band01, feather_pix, core01=None):
    """
    更符合断层：优先用到 core 的距离衰减（核部强、外侧弱）
    没有 core 就退化为 band 内到 band 边界的距离（也能消除割裂）
    """
    if feather_pix <= 0:
        return band01.astype(np.float32)

    if core01 is not None and np.any(core01):
        # 到 core 的距离：core 越近 d 越小，权重越大 -> 用 (1 - taper(d))
        d = distance_transform_edt(~core01)  # core为True，则到core距离=0
        w = 1.0 - cosine_taper_from_distance(d, feather_pix)
        w = np.clip(w, 0.0, 1.0) * band01.astype(np.float32)
        return w.astype(np.float32)
    else:
        # band 内到 band 外距离：越靠边越小
        d = distance_transform_edt(band01)
        w = cosine_taper_from_distance(d, feather_pix) * band01.astype(np.float32)
        return w.astype(np.float32)

def read_obs_points(csv_path):
    """读取观测点CSV，支持多种编码"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"观测点文件不存在: {csv_path}")
    
    # 尝试多种编码格式
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb2312", "cp936", "latin1"]:
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    else:
        raise ValueError(f"无法读取CSV文件（所有编码都失败）: {csv_path}")
    
    cols = {c.lower(): c for c in df.columns}
    xcol = cols.get("x"); ycol = cols.get("y"); zcol = cols.get("z")
    if xcol is None or ycol is None or zcol is None:
        raise ValueError(f"{csv_path} 需要列 X,Y,Z（大小写不敏感）")
    x = df[xcol].astype(float).values
    y = df[ycol].astype(float).values
    z = df[zcol].astype(float).values
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return x[m], y[m], z[m]

def idw_grid(tree, values, X, Y, k=12, power=2.0):
    pts = np.c_[X.ravel(), Y.ravel()]
    dist, idx = tree.query(pts, k=k, workers=-1)
    dist = np.maximum(dist, IDW_EPS)
    w = 1.0 / (dist ** power)
    v = values[idx]
    out = (np.sum(w * v, axis=1) / np.sum(w, axis=1)).reshape(X.shape).astype(np.float32)
    return out

def rmse_mae(e):
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return np.nan, np.nan
    return float(np.sqrt(np.mean(e**2))), float(np.mean(np.abs(e)))

# -------------------- 主流程 --------------------
def main():
    # read rasters
    with rasterio.open(Z1_TIF) as ds:
        Z1 = ds.read(1).astype(np.float32)
        prof = ds.profile.copy()
        transform = ds.transform
        H, W = Z1.shape
        px = abs(float(transform.a))
        py = abs(float(transform.e))

    def read_same(path, name):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} 文件不存在: {path}\n请检查路径配置：STEPB_DIR = {STEPB_DIR}")
        with rasterio.open(path) as d:
            a = d.read(1).astype(np.float32)
            if a.shape != (H, W):
                raise ValueError(f"{name} shape {a.shape} != Z1 shape {(H,W)}。请确保同网格。")
        return a

    # 检查必需文件是否存在
    required_files = {
        "Z1": Z1_TIF,
        "FLC": FLC_TIF,
        "Ux": UX_TIF,
        "Uy": UY_TIF,
        "Uz": UZ_TIF,
        "band_mask": BAND_TIF,
        "VAL": VAL_CSV
    }
    
    # TRAIN_CSV 只在 USE_RESIDUAL_IDW=True 时才需要
    if USE_RESIDUAL_IDW:
        required_files["TRAIN"] = TRAIN_CSV
    
    missing = []
    for name, path in required_files.items():
        if not os.path.exists(path):
            missing.append(f"  {name}: {path}")
    
    if missing:
        print("[错误] 以下必需文件不存在：")
        for m in missing:
            print(m)
        print(f"\n请检查路径配置，特别是 STEPB_DIR = {STEPB_DIR}")
        raise FileNotFoundError(f"缺少 {len(missing)} 个必需文件")

    Ux = read_same(UX_TIF, "Ux")
    Uy = read_same(UY_TIF, "Uy")
    Uz = read_same(UZ_TIF, "Uz")
    band = read_same(BAND_TIF, "band_mask")
    band01 = (band > 0.5)

    core01 = None
    if os.path.exists(CORE_TIF):
        core = read_same(CORE_TIF, "core_mask")
        core01 = (core > 0.5) & band01

    with rasterio.open(FLC_TIF) as ds:
        Zflc = ds.read(1).astype(np.float32)
        if Zflc.shape != (H, W):
            raise ValueError("FLC_TIF 与 Z1 网格不一致")

    # convert Ux/Uy to meters if needed
    if UXY_UNIT.lower() == "pixel":
        Ux_map = Ux * px
        Uy_map = Uy * py
    else:
        Ux_map = Ux
        Uy_map = Uy

    # build taper weight
    W_taper = build_w_taper(band01, FEATHER_PIX, core01=core01)
    W2 = build_w_taper(band01, FINAL_BLEND_FEATHER, core01=core01)

    # build world coords of pixel centers
    cols = (np.arange(W, dtype=np.float32) + 0.5)
    rows = (np.arange(H, dtype=np.float32) + 0.5)

    # UNFOLD: sample Zflc and Uz at (x+Ux, y+Uy)
    Z_unfold = np.full((H, W), np.nan, dtype=np.float32)
    Uz_unfold = np.full((H, W), np.nan, dtype=np.float32)

    for r0 in range(0, H, CHUNK_ROWS):
        r1 = min(H, r0 + CHUNK_ROWS)
        rr = rows[r0:r1]
        CC, RR = np.meshgrid(cols, rr)
        X, Y = transform * (CC, RR)

        Xu = X + Ux_map[r0:r1, :]
        Yu = Y + Uy_map[r0:r1, :]

        z_u, _ = bilinear_sample(Zflc, Xu, Yu, transform)
        uz_u, _ = bilinear_sample(Uz, Xu, Yu, transform)

        Z_unfold[r0:r1, :] = z_u.reshape(r1-r0, W)
        Uz_unfold[r0:r1, :] = uz_u.reshape(r1-r0, W)

    if FILL_NAN_WITH_NEAREST:
        Z_unfold = nearest_fill(Z_unfold, iters=FILL_ITERS)
        Uz_unfold = nearest_fill(Uz_unfold, iters=FILL_ITERS)

    # residual IDW in unfolded domain (optional)
    R_idw = np.zeros((H, W), dtype=np.float32)
    if USE_RESIDUAL_IDW:
        ox, oy, oz = read_obs_points(TRAIN_CSV)

        # unfolded coords for points
        Ux_p, v1 = bilinear_sample(Ux_map, ox, oy, transform)
        Uy_p, v2 = bilinear_sample(Uy_map, ox, oy, transform)
        ok = v1 & v2
        ox = ox[ok]; oy = oy[ok]; oz = oz[ok]
        Ux_p = Ux_p[ok]; Uy_p = Uy_p[ok]

        x_unf = ox + Ux_p
        y_unf = oy + Uy_p

        # sample base unfolded surface
        z_unf_p, v3 = bilinear_sample(Z_unfold, x_unf, y_unf, transform)
        ok2 = v3 & np.isfinite(z_unf_p) & np.isfinite(oz)
        x_unf = x_unf[ok2]; y_unf = y_unf[ok2]
        oz = oz[ok2]; z_unf_p = z_unf_p[ok2]

        resid = (oz - z_unf_p).astype(np.float32)

        # grid coords
        CC, RR = np.meshgrid(cols, rows)
        Xg, Yg = transform * (CC, RR)

        tree = cKDTree(np.c_[x_unf, y_unf])
        R_idw = idw_grid(tree, resid, Xg.astype(np.float32), Yg.astype(np.float32),
                         k=IDW_K, power=IDW_POWER)

        write_tif(os.path.join(OUT_DIR, "Residual_unfold_IDW.tif"), prof, R_idw)

    # unfolded correction: distance-decay + residual reconstruction
    corr = (W_taper * (BETA * Uz_unfold)).astype(np.float32)
    if USE_RESIDUAL_IDW:
        corr = corr + (W_taper * (RES_SCALE * R_idw)).astype(np.float32)

    Z_unfold_corr = Z_unfold.copy()
    Z_unfold_corr[band01] = (Z_unfold_corr[band01] + corr[band01]).astype(np.float32)

    # REFOLD back
    Z_refold = np.full((H, W), np.nan, dtype=np.float32)
    for r0 in range(0, H, CHUNK_ROWS):
        r1 = min(H, r0 + CHUNK_ROWS)
        rr = rows[r0:r1]
        CC, RR = np.meshgrid(cols, rr)
        X, Y = transform * (CC, RR)

        Xr = X - Ux_map[r0:r1, :]
        Yr = Y - Uy_map[r0:r1, :]

        zf, _ = bilinear_sample(Z_unfold_corr, Xr, Yr, transform)
        Z_refold[r0:r1, :] = zf.reshape(r1-r0, W)

    if FILL_NAN_WITH_NEAREST:
        Z_refold = nearest_fill(Z_refold, iters=FILL_ITERS)

    # FINAL BLEND to FLC (remove seams from refold resampling)
    Z_final = (Zflc * (1 - W2) + Z_refold * W2).astype(np.float32)

    # outputs
    write_tif(os.path.join(OUT_DIR, "W_taper.tif"), prof, W_taper)
    write_tif(os.path.join(OUT_DIR, "Z_final_URplus.tif"), prof, Z_final)

    d_z1  = (Z_final - Z1).astype(np.float32)
    d_flc = (Z_final - Zflc).astype(np.float32)
    write_tif(os.path.join(OUT_DIR, "Delta_final_vs_Z1.tif"), prof, d_z1)
    write_tif(os.path.join(OUT_DIR, "Delta_final_vs_FLC.tif"), prof, d_flc)

    # ---- 精度评估（用你全部验证集点；同时打印 band-in/out 点数）----
    vx, vy, vz = read_obs_points(VAL_CSV)
    e_z1_in=[]; e_z1_out=[]
    e_flc_in=[]; e_flc_out=[]
    e_ur_in=[]; e_ur_out=[]
    n_in=0; n_out=0

    for x, y, zobs in zip(vx, vy, vz):
        r, c = rowcol(transform, x, y)
        if not (0 <= r < H and 0 <= c < W):
            continue
        inband = bool(band01[r, c])
        if inband: n_in += 1
        else: n_out += 1

        z1v = Z1[r, c]
        zfv = Zflc[r, c]
        zuv = Z_final[r, c]

        if inband:
            e_z1_in.append(z1v - zobs)
            e_flc_in.append(zfv - zobs)
            e_ur_in.append(zuv - zobs)
        else:
            e_z1_out.append(z1v - zobs)
            e_flc_out.append(zfv - zobs)
            e_ur_out.append(zuv - zobs)

    rm1i, ma1i = rmse_mae(e_z1_in)
    rmfi, mafi = rmse_mae(e_flc_in)
    rmui, maui = rmse_mae(e_ur_in)
    rm1o, ma1o = rmse_mae(e_z1_out)
    rmfo, mafo = rmse_mae(e_flc_out)
    rmuo, mauo = rmse_mae(e_ur_out)

    txt = []
    txt.append(f"VAL points: band-in={n_in}, band-out={n_out}\n")
    txt.append("BAND-IN RMSE/MAE\n")
    txt.append(f"  Z1   : ({rm1i:.6f}, {ma1i:.6f})\n")
    txt.append(f"  FLC  : ({rmfi:.6f}, {mafi:.6f})\n")
    txt.append(f"  UR+  : ({rmui:.6f}, {maui:.6f})\n\n")
    txt.append("BAND-OUT RMSE/MAE\n")
    txt.append(f"  Z1   : ({rm1o:.6f}, {ma1o:.6f})\n")
    txt.append(f"  FLC  : ({rmfo:.6f}, {mafo:.6f})\n")
    txt.append(f"  UR+  : ({rmuo:.6f}, {mauo:.6f})\n\n")
    txt.append(f"Params: BETA={BETA}, FEATHER_PIX={FEATHER_PIX}, FINAL_BLEND_FEATHER={FINAL_BLEND_FEATHER}, ")
    txt.append(f"USE_RESIDUAL_IDW={USE_RESIDUAL_IDW}, RES_SCALE={RES_SCALE}, IDW_K={IDW_K}, IDW_POWER={IDW_POWER}\n")

    qc_path = os.path.join(OUT_DIR, "QC_eval.txt")
    with open(qc_path, "w", encoding="utf-8") as f:
        f.writelines(txt)

    print("[OK] UR-Plus FINAL done:", OUT_DIR)
    print("".join(txt))

if __name__ == "__main__":
    main()

