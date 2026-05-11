# -*- coding: utf-8 -*-
"""
Generate side_mask.tif correctly (dn=1, up=0)
- use calibrated side logic
- restrict to band_mask
- assign by nearest fault segment
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from scipy.spatial import cKDTree

# ---------- PATHS ----------
Z1_TIF = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"
STEPA_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepAmu"
BAND_TIF = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib\band_mask.tif"
OUT_TIF  = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib\side_mask.tif"

# --------------------------
def safe_read_csv(p):
    for e in ["utf-8-sig","utf-8","gbk","gb2312","latin1"]:
        try:
            return pd.read_csv(p, encoding=e)
        except Exception:
            pass
    return pd.read_csv(p)

# ---------- GRID ----------
with rasterio.open(Z1_TIF) as ds:
    prof = ds.profile.copy()
    H, W = ds.height, ds.width
    tr = ds.transform

cols = np.arange(W)
rows = np.arange(H)
xs,_ = xy(tr, np.zeros_like(cols), cols, offset="center")
_,ys = xy(tr, rows, np.zeros_like(rows), offset="center")
X,Y = np.meshgrid(xs,ys)
px,py = X.ravel(), Y.ravel()
N = px.size

# ---------- BAND ----------
with rasterio.open(BAND_TIF) as ds:
    band = ds.read(1).astype(bool).ravel()

# ---------- INIT ----------
side = np.zeros(N, dtype=np.uint8)     # dn=1, up=0
best_d = np.full(N, np.inf)             # 记录最近断层距离

# ---------- LOOP FAULTS ----------
files = [os.path.join(STEPA_DIR,f) for f in os.listdir(STEPA_DIR)
         if f.endswith("_alongstrike.csv")]

print(f"[INFO] faults = {len(files)}")

for f in files:
    df = safe_read_csv(f)
    if len(df) < 2:
        continue

    ax = df["x_s"].values[:-1]
    ay = df["y_s"].values[:-1]
    bx = df["x_s"].values[1:]
    by = df["y_s"].values[1:]

    # segment midpoints
    mx = 0.5 * (ax + bx)
    my = 0.5 * (ay + by)

    tree = cKDTree(np.c_[mx, my])
    d, idx = tree.query(np.c_[px, py], k=1)

    # 只在 band 内、且更近时才更新
    take = (band) & (d < best_d)
    if not np.any(take):
        continue

    # segment tangent
    tx = bx[idx] - ax[idx]
    ty = by[idx] - ay[idx]
    L = np.sqrt(tx*tx + ty*ty)
    L[L == 0] = 1.0
    tx /= L; ty /= L

    # 统一切向方向（你验证过这一条是对的）
    if np.nanmean(tx[take]) < 0:
        tx = -tx; ty = -ty

    # foot of perpendicular (approx by midpoint is enough for side)
    nx = mx[idx]
    ny = my[idx]

    cross = tx*(py - ny) - ty*(px - nx)
    dn = cross < 0

    side[take] = dn[take].astype(np.uint8)
    best_d[take] = d[take]

# ---------- SAVE ----------
side2 = side.reshape(H, W)
prof.update(dtype="uint8", nodata=255, compress="lzw")

with rasterio.open(OUT_TIF, "w", **prof) as ds:
    ds.write(side2, 1)

print("[OK] side_mask written:", OUT_TIF)
print("unique values:", np.unique(side2))
