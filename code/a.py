import os
from pathlib import Path

import fiona
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import LineString
from shapely.ops import linemerge

# =========================
# 1. 路径配置（按需改）
# =========================
shp_path = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\pm\New_Shapefile.shp"

z1_path = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\结果图\z1"
zflc_path = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\结果图\flcr"
band_path = r"C:\Users\wangrong\Desktop\Interpolation\结果\lambda_beta_sweep3\stepB_lambda_1p00\band_mask.tif"

out_dir = Path(r"C:\Users\wangrong\Desktop\Interpolation\结果\profiles_xz")
out_dir.mkdir(parents=True, exist_ok=True)

# 采样间距（米，建议=栅格分辨率）
SAMPLE_STEP = 10.0

# =========================
# 2. 读取数据
# =========================
# 检查所有输入文件是否存在
required_files = {
    "shapefile": shp_path,
    "Z1": z1_path,
    "ZFLC": zflc_path,
    "band_mask": band_path
}

missing_files = []
for name, path in required_files.items():
    if not os.path.exists(path):
        missing_files.append(f"  {name}: {path}")

if missing_files:
    print("[错误] 以下文件不存在：")
    for m in missing_files:
        print(m)
    print("\n请检查文件路径是否正确。")
    raise FileNotFoundError(f"缺少 {len(missing_files)} 个必需文件")

# 使用 fiona 直接读取，避免版本兼容性问题
try:
    gdf = gpd.read_file(shp_path)
except AttributeError as e:
    if "fiona" in str(e) and "path" in str(e):
        # 兼容性修复：使用 fiona.open 直接读取
        with fiona.open(shp_path, 'r') as src:
            gdf = gpd.GeoDataFrame.from_features(src, crs=src.crs)
    else:
        raise

print(f"[INFO] Shapefile: {len(gdf)} 条线, CRS={gdf.crs}")

# 读取第一个栅格以获取目标坐标系
with rasterio.open(z1_path) as ds_temp:
    target_crs = ds_temp.crs

# 如果shapefile的坐标系与栅格不一致，进行转换
if gdf.crs != target_crs:
    print(f"[WARN] Shapefile CRS ({gdf.crs}) 与栅格 CRS ({target_crs}) 不一致，正在转换...")
    gdf = gdf.to_crs(target_crs)
    print(f"[INFO] 已转换到目标 CRS: {gdf.crs}")

with rasterio.open(z1_path) as ds_z1:
    z1 = ds_z1.read(1)
    tf_z1 = ds_z1.transform
    crs_z1 = ds_z1.crs
    nodata_z1 = ds_z1.nodata
    print(f"[INFO] Z1: shape={z1.shape}, transform={tf_z1}, CRS={crs_z1}")

with rasterio.open(zflc_path) as ds_zf:
    zflc = ds_zf.read(1)
    tf_zf = ds_zf.transform
    crs_zf = ds_zf.crs
    print(f"[INFO] ZFLC: shape={zflc.shape}, transform={tf_zf}, CRS={crs_zf}")
    if tf_zf != tf_z1:
        print(f"[WARN] ZFLC 的 transform 与 Z1 不一致！")
    if crs_zf != crs_z1:
        print(f"[WARN] ZFLC 的 CRS 与 Z1 不一致！")

with rasterio.open(band_path) as ds_band:
    band = ds_band.read(1)
    tf_band = ds_band.transform
    crs_band = ds_band.crs
    print(f"[INFO] band_mask: shape={band.shape}, transform={tf_band}, CRS={crs_band}")
    if tf_band != tf_z1:
        print(f"[WARN] band_mask 的 transform 与 Z1 不一致！")
    if crs_band != crs_z1:
        print(f"[WARN] band_mask 的 CRS 与 Z1 不一致！")

# =========================
# 3. 工具函数
# =========================
def sample_raster(arr, transform, xs, ys, nodata=None):
    """按世界坐标采样栅格"""
    rows, cols = rasterio.transform.rowcol(transform, xs, ys)
    vals = []
    for r, c in zip(rows, cols):
        if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
            val = arr[r, c]
            # 如果是nodata值，转换为NaN
            if nodata is not None and (np.isnan(val) or val == nodata):
                vals.append(np.nan)
            else:
                vals.append(val)
        else:
            vals.append(np.nan)
    return np.array(vals)

def sample_profile(line: LineString, step=SAMPLE_STEP):
    """沿线等距采样"""
    length = line.length
    dists = np.arange(0, length + step, step)
    points = [line.interpolate(d) for d in dists]
    xs = np.array([p.x for p in points])
    ys = np.array([p.y for p in points])
    return dists, xs, ys

# =========================
# 4. 主循环：5 条剖面线
# =========================
for idx, geom in enumerate(gdf.geometry, start=1):
    # 防止多段线
    if geom.geom_type == "MultiLineString":
        geom = linemerge(geom)

    dists, xs, ys = sample_profile(geom)

    # 使用各自的 transform 进行采样
    z1_vals = sample_raster(z1, tf_z1, xs, ys, nodata=nodata_z1)
    zf_vals = sample_raster(zflc, tf_zf, xs, ys)
    band_vals = sample_raster(band, tf_band, xs, ys)
    
    # 调试信息：显示前几个采样点的值
    print(f"\n[DEBUG] 剖面 {idx} 前5个采样点:")
    print(f"  距离(m): {dists[:5]}")
    print(f"  Z1: {z1_vals[:5]}")
    print(f"  Z_FLC: {zf_vals[:5]}")
    print(f"  band: {band_vals[:5]}")

    df = pd.DataFrame({
        "dist_m": dists,
        "Z1": z1_vals,
        "Z_FLC": zf_vals,
        "band": band_vals
    })

    out_xlsx = out_dir / f"profile_{idx}.xlsx"
    df.to_excel(out_xlsx, index=False)

    print(f"[OK] 输出剖面 {idx}: {out_xlsx}")

print("=== 全部剖面完成 ===")
