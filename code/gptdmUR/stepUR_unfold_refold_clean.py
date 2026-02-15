# -*- coding: utf-8 -*-
"""
StepUR: Unfold/Refold clean rerun (NO-CRS friendly, grid-aligned)

输入：
- Z1.tif
- StepB 输出目录中的 Ux.tif, Uy.tif, Uz.tif, band_mask.tif （必须与Z1同网格同尺寸）
输出（OUT_DIR）：
- Z_unfold.tif
- Z_refold_identity.tif          # unfold后再refold回来的“保真检查”
- Z_final_unfoldrefold.tif       # 在unfolded空间只对band做修正再折回
- Delta_identity.tif             # Z_refold_identity - Z1
- Delta_final_vs_Z1.tif          # Z_final_unfoldrefold - Z1
- QC.txt                         # 全域 & band内 & 去边界统计

关键参数：
- BETA：修正强度（建议用你主方法最优的 0.38 或 0.34）
- UXY_UNIT：Ux/Uy 的单位
    * "map"   : 与坐标同单位（米/坐标单位），默认
    * "pixel" : Ux/Uy 是像元单位（列/行方向的像素数），会自动换算到坐标单位
- EDGE_BUFFER_PIX：边界缓冲（像元），用于统计时剔除边界（强烈建议>=5）
"""

import os
import numpy as np
import rasterio

# ================== 写死路径（按你的实际改） ==================
Z1_TIF = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"

STEPB_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib"
UX_TIF = os.path.join(STEPB_DIR, "Ux.tif")
UY_TIF = os.path.join(STEPB_DIR, "Uy.tif")
UZ_TIF = os.path.join(STEPB_DIR, "Uz.tif")
BAND_TIF = os.path.join(STEPB_DIR, "band_mask.tif")

OUT_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果unfold\stepUR_unfold_refold_v2"
os.makedirs(OUT_DIR, exist_ok=True)

# ================== 你最关心的参数 ==================
BETA = 0.38

# Ux/Uy 的单位： "map" or "pixel"
UXY_UNIT = "map"

# 统计时剔除边界（像元）
EDGE_BUFFER_PIX = 8

# 分块处理行数（大图用，防止内存爆）
CHUNK_ROWS = 256

# unfold/refold采样越界产生NaN时的处理：
# True：用近邻扩散填补（更连续，但边界可能引入伪影）
# False：保留NaN（更“诚实”，但图上有空洞）
FILL_NAN_WITH_NEAREST = True

# 近邻填补最多迭代次数
FILL_ITERS = 30

# ======================================================

def write_tif(path, prof, data):
    p = prof.copy()
    p.update(dtype="float32", count=1, compress="lzw")
    with rasterio.open(path, "w", **p) as ds:
        ds.write(data.astype(np.float32), 1)

def bilinear_sample(arr, x, y, transform):
    """在 arr 上用地理坐标(x,y)做双线性采样；返回 (out, validmask)"""
    inv = ~transform
    c, r = inv * (x, y)

    c0 = np.floor(c).astype(np.int64)
    r0 = np.floor(r).astype(np.int64)
    c1 = c0 + 1
    r1 = r0 + 1

    h, w = arr.shape
    valid = (c0 >= 0) & (c1 < w) & (r0 >= 0) & (r1 < h)

    out = np.full(c.shape, np.nan, dtype=np.float32)
    if not np.any(valid):
        return out, valid

    dc = (c - c0).astype(np.float32)
    dr = (r - r0).astype(np.float32)

    a00 = arr[r0[valid], c0[valid]]
    a10 = arr[r0[valid], c1[valid]]
    a01 = arr[r1[valid], c0[valid]]
    a11 = arr[r1[valid], c1[valid]]

    w00 = (1 - dc[valid]) * (1 - dr[valid])
    w10 = (dc[valid]) * (1 - dr[valid])
    w01 = (1 - dc[valid]) * (dr[valid])
    w11 = (dc[valid]) * (dr[valid])

    out_valid = a00*w00 + a10*w10 + a01*w01 + a11*w11
    out[valid] = out_valid.astype(np.float32)
    return out, valid

def nearest_fill(arr, iters=30):
    """对NaN做简单的四邻域扩散填补（避免无穷循环）"""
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
        can_fill = nan & np.isfinite(fill)
        out[can_fill] = fill[can_fill]
        nan = ~np.isfinite(out)
    return out

def make_edge_mask(h, w, buffer_pix):
    if buffer_pix <= 0:
        return np.ones((h, w), dtype=bool)
    m = np.zeros((h, w), dtype=bool)
    m[buffer_pix:h-buffer_pix, buffer_pix:w-buffer_pix] = True
    return m

def stat(arr, mask):
    v = arr[mask]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(v)), float(np.std(v)), float(np.max(np.abs(v)))

def main():
    # ---- read Z1 ----
    with rasterio.open(Z1_TIF) as ds:
        Z1 = ds.read(1).astype(np.float32)
        prof = ds.profile.copy()
        transform = ds.transform
        H, W = Z1.shape

        # 像元尺寸（用于像素单位Ux/Uy转换）
        px = float(transform.a)
        py = float(transform.e)  # 通常为负值
        px_abs = abs(px)
        py_abs = abs(py)

    def read_same(path, name):
        with rasterio.open(path) as d:
            a = d.read(1).astype(np.float32)
            if a.shape != (H, W):
                raise ValueError(f"{name} shape {a.shape} != Z1 shape {(H,W)}。请确保StepB输出与Z1同网格。")
        return a

    Ux = read_same(UX_TIF, "Ux")
    Uy = read_same(UY_TIF, "Uy")
    Uz = read_same(UZ_TIF, "Uz")
    band = read_same(BAND_TIF, "band_mask")
    band01 = (band > 0.5)

    # ---- unit convert (if Ux/Uy are pixel units) ----
    if UXY_UNIT.lower() == "pixel":
        # Ux: columns * pixel_width, Uy: rows * pixel_height
        Ux_map = Ux * px_abs
        Uy_map = Uy * py_abs
    else:
        Ux_map = Ux
        Uy_map = Uy

    # ---- build pixel-center world coords chunkwise ----
    cols = (np.arange(W, dtype=np.float32) + 0.5)
    rows = (np.arange(H, dtype=np.float32) + 0.5)

    Z_unfold = np.full((H, W), np.nan, dtype=np.float32)
    Uz_unfold = np.full((H, W), np.nan, dtype=np.float32)
    Z_refold_id = np.full((H, W), np.nan, dtype=np.float32)
    Z_final = np.full((H, W), np.nan, dtype=np.float32)

    total_pixels = H * W
    fold_pixels = 0  # refold时越界像元数

    # ---- UNFOLD: sample Z1 and Uz at (x+Ux, y+Uy) ----
    for r0 in range(0, H, CHUNK_ROWS):
        r1 = min(H, r0 + CHUNK_ROWS)
        rr = rows[r0:r1]
        cc = cols
        CC, RR = np.meshgrid(cc, rr)
        X, Y = transform * (CC, RR)

        Xu = X + Ux_map[r0:r1, :]
        Yu = Y + Uy_map[r0:r1, :]

        z_s, _ = bilinear_sample(Z1, Xu, Yu, transform)
        uz_s, _ = bilinear_sample(Uz, Xu, Yu, transform)

        Z_unfold[r0:r1, :] = z_s.reshape(r1-r0, W)
        Uz_unfold[r0:r1, :] = uz_s.reshape(r1-r0, W)

    if FILL_NAN_WITH_NEAREST:
        Z_unfold = nearest_fill(Z_unfold, iters=FILL_ITERS)
        Uz_unfold = nearest_fill(Uz_unfold, iters=FILL_ITERS)

    # ---- REFOLD identity: sample Z_unfold at (x-Ux, y-Uy) ----
    for r0 in range(0, H, CHUNK_ROWS):
        r1 = min(H, r0 + CHUNK_ROWS)
        rr = rows[r0:r1]
        cc = cols
        CC, RR = np.meshgrid(cc, rr)
        X, Y = transform * (CC, RR)

        Xr = X - Ux_map[r0:r1, :]
        Yr = Y - Uy_map[r0:r1, :]

        z_id, valid = bilinear_sample(Z_unfold, Xr, Yr, transform)
        Z_refold_id[r0:r1, :] = z_id.reshape(r1-r0, W)
        fold_pixels += int(np.sum(~valid))

    if FILL_NAN_WITH_NEAREST:
        Z_refold_id = nearest_fill(Z_refold_id, iters=FILL_ITERS)

    # ---- Correction in UNFOLDED space (only band) ----
    # 说明：严格说 band 也应 unfold，但为了“公平对照/简单稳定”，使用原band作为掩膜（只在影响带内修正）
    Z_unfold_corr = Z_unfold.copy()
    Z_unfold_corr[band01] = (Z_unfold_corr[band01] + BETA * Uz_unfold[band01]).astype(np.float32)

    # ---- REFOLD final: sample corrected unfolded field back ----
    for r0 in range(0, H, CHUNK_ROWS):
        r1 = min(H, r0 + CHUNK_ROWS)
        rr = rows[r0:r1]
        cc = cols
        CC, RR = np.meshgrid(cc, rr)
        X, Y = transform * (CC, RR)

        Xr = X - Ux_map[r0:r1, :]
        Yr = Y - Uy_map[r0:r1, :]

        zf, _ = bilinear_sample(Z_unfold_corr, Xr, Yr, transform)
        Z_final[r0:r1, :] = zf.reshape(r1-r0, W)

    if FILL_NAN_WITH_NEAREST:
        Z_final = nearest_fill(Z_final, iters=FILL_ITERS)

    # ---- outputs ----
    out_unfold = os.path.join(OUT_DIR, "Z_unfold.tif")
    out_id = os.path.join(OUT_DIR, "Z_refold_identity.tif")
    out_final = os.path.join(OUT_DIR, "Z_final_unfoldrefold.tif")
    write_tif(out_unfold, prof, Z_unfold)
    write_tif(out_id, prof, Z_refold_id)
    write_tif(out_final, prof, Z_final)

    delta_id = (Z_refold_id - Z1).astype(np.float32)
    delta_final = (Z_final - Z1).astype(np.float32)
    out_delta_id = os.path.join(OUT_DIR, "Delta_identity.tif")
    out_delta_final = os.path.join(OUT_DIR, "Delta_final_vs_Z1.tif")
    write_tif(out_delta_id, prof, delta_id)
    write_tif(out_delta_final, prof, delta_final)

    # ---- QC stats ----
    edge_mask = make_edge_mask(H, W, EDGE_BUFFER_PIX)
    mask_all = edge_mask
    mask_band = edge_mask & band01

    mi_all, si_all, ai_all = stat(delta_id, mask_all)
    mf_all, sf_all, af_all = stat(delta_final, mask_all)

    mi_b, si_b, ai_b = stat(delta_id, mask_band)
    mf_b, sf_b, af_b = stat(delta_final, mask_band)

    fold_ratio = fold_pixels / max(1, total_pixels)

    qc_path = os.path.join(OUT_DIR, "QC.txt")
    with open(qc_path, "w", encoding="utf-8") as f:
        f.write(f"[INFO] OUT_DIR={OUT_DIR}\n")
        f.write(f"[INFO] Z1_TIF={Z1_TIF}\n")
        f.write(f"[INFO] STEPB_DIR={STEPB_DIR}\n")
        f.write(f"[INFO] BETA={BETA}\n")
        f.write(f"[INFO] UXY_UNIT={UXY_UNIT} (px={px_abs:.6f}, py={py_abs:.6f})\n")
        f.write(f"[INFO] EDGE_BUFFER_PIX={EDGE_BUFFER_PIX}\n")
        f.write(f"[QC] fold_pixels={fold_pixels} / {total_pixels}  fold_ratio={fold_ratio:.6f}\n")
        f.write(f"[QC-ALL(noedge)] Delta_identity mean={mi_all:.6f} std={si_all:.6f} maxabs={ai_all:.6f}\n")
        f.write(f"[QC-ALL(noedge)] Delta_final_vs_Z1 mean={mf_all:.6f} std={sf_all:.6f} maxabs={af_all:.6f}\n")
        f.write(f"[QC-BAND(noedge)] Delta_identity mean={mi_b:.6f} std={si_b:.6f} maxabs={ai_b:.6f}\n")
        f.write(f"[QC-BAND(noedge)] Delta_final_vs_Z1 mean={mf_b:.6f} std={sf_b:.6f} maxabs={af_b:.6f}\n")

    print("[OK] unfold      :", out_unfold)
    print("[OK] refold_id   :", out_id)
    print("[OK] final       :", out_final)
    print("[OK] Delta_id    :", out_delta_id)
    print("[OK] Delta_final :", out_delta_final)
    print("[OK] QC          :", qc_path)
    print(f"[QC] fold_pixels={fold_pixels}/{total_pixels} fold_ratio={fold_ratio:.6f}")
    print(f"[QC-BAND(noedge)] identity std={si_b:.6f} maxabs={ai_b:.6f}")

if __name__ == "__main__":
    main()
