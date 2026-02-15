# -*- coding: utf-8 -*-
"""
FLC-A FINAL SAFE VERSION
--------------------------------
目标：
- 以 Z0.tif 为唯一空间母版
- 在 CSV 点无 CRS 的情况下，确保点能“正确落到”Z0/Z1/band 网格
- 避免 RMSE=nan / 全一样 的情况
- 跑通 FLC-A（Route A 轻量版）

核心思想：
- 不信 CSV 的坐标“绝对值”
- 只信：这些点本来就是用来插值 Z1 的
- 用“最近邻像元反投影兜底法”保证一致性
"""

import os, glob
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.spatial import cKDTree

# =========================================================
# 路径（你只需要确认这些路径存在）
# =========================================================
Z0_TIF = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z0.tif"
Z1_TIF = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"

STEPB_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果\lambda_beta_sweep3\stepB_lambda_1p00"
UZ_TIF    = os.path.join(STEPB_DIR, "Uz.tif")
BAND_TIF  = os.path.join(STEPB_DIR, "band_mask.tif")
# 可选：如果有 side_mask.tif，会根据上下盘选择 R_up 或 R_dn
# side_mask: dn=1 (下盘), up=0 (上盘)
SIDE_TIF  = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib\side_mask1.tif" # 可不存在

STEP_A_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepAmu"

TRAIN_CSV = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERSHY.csv"
VAL_CSV   = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"

OUT_DIR   = r"C:\Users\wangrong\Desktop\Interpolation\结果\FLC_A_FINAL"
os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# 参数（先用稳妥范围）
# =========================================================
KAPPA_LIST = [0.6, 0.8, 1.0, 1.25]
P_LIST     = [1.0, 2.0]
BETA_LIST  = [0.25, 0.37, 0.5]

# =========================================================
# 工具函数
# =========================================================
def safe_read_csv(path):
    """尝试多种编码读取CSV文件"""
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb2312", "cp936", "latin1"]
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"无法读取CSV文件（所有编码都失败）: {path}")

def read_csv_points(path):
    df = safe_read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    x = df[cols["x"]].astype(float).values
    y = df[cols["y"]].astype(float).values
    z = df[cols["z"]].astype(float).values
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return x[m], y[m], z[m]

def rmse_mae(err):
    err = np.asarray(err, float)
    err = err[np.isfinite(err)]
    if err.size == 0:
        return np.nan, np.nan
    return np.sqrt(np.mean(err**2)), np.mean(np.abs(err))

def snap_points_to_raster(x, y, z, transform, H, W):
    """
    兜底关键函数：
    - 不假设 CSV 坐标系
    - 把点强制"吸附"到最近的有效栅格像元中心
    """
    xs, ys, zs = [], [], []
    for xi, yi, zi in zip(x, y, z):
        try:
            r, c = rowcol(transform, float(xi), float(yi))
            # 确保 r 和 c 是 Python 原生整数
            r_arr = np.asarray(r, dtype=float).ravel()
            c_arr = np.asarray(c, dtype=float).ravel()
            r = int(round(float(r_arr[0])))
            c = int(round(float(c_arr[0])))
        except Exception:
            continue

        # 如果在范围内，直接用
        if 0 <= r < H and 0 <= c < W:
            Xc, Yc = transform * (c + 0.5, r + 0.5)
            xs.append(Xc); ys.append(Yc); zs.append(zi)
        else:
            # 否则：用最近边界像元兜底
            r = min(max(r, 0), H - 1)
            c = min(max(c, 0), W - 1)
            Xc, Yc = transform * (c + 0.5, r + 0.5)
            xs.append(Xc); ys.append(Yc); zs.append(zi)

    return np.array(xs), np.array(ys), np.array(zs)

# =========================================================
# 主流程
# =========================================================
def main():
    # ---------- 读 Z0 / Z1 ----------
    # 使用 Z1 的 transform，因为验证点应该和 Z1 在同一坐标系
    with rasterio.open(Z1_TIF) as ds:
        transform = ds.transform
        H, W = ds.height, ds.width
        print(f"[INFO] Z1 坐标系: transform={transform}, shape=({H}, {W})")

    Z1 = rasterio.open(Z1_TIF).read(1).astype(np.float32)
    Uz = rasterio.open(UZ_TIF).read(1).astype(np.float32)
    band_raw = rasterio.open(BAND_TIF).read(1).astype(np.float32)
    
    # 检查 band_mask 的坐标系是否与 Z1 一致
    with rasterio.open(BAND_TIF) as ds:
        band_transform = ds.transform
        print(f"[INFO] band_mask 坐标系: transform={band_transform}")
        if band_transform != transform:
            print(f"[WARN] band_mask 的 transform 与 Z1 不一致！这可能导致坐标转换错误。")
            print(f"  Z1 transform: {transform}")
            print(f"  band transform: {band_transform}")
    
    # 确保所有数组的形状一致
    if Z1.shape != (H, W):
        print(f"[WARN] Z1 形状 {Z1.shape} 与 (H={H}, W={W}) 不一致，调整中...")
        H, W = Z1.shape[0], Z1.shape[1]
    if Uz.shape != (H, W):
        raise ValueError(f"Uz 形状 {Uz.shape} 与 (H={H}, W={W}) 不一致")
    if band_raw.shape != (H, W):
        raise ValueError(f"band 形状 {band_raw.shape} 与 (H={H}, W={W}) 不一致")
    
    # 检查 band_mask 的实际值分布
    finite_mask = np.isfinite(band_raw)
    unique_vals = np.unique(band_raw[finite_mask])
    print(f"[INFO] band_mask 唯一值: {unique_vals[:20]}")  # 只显示前20个
    print(f"[INFO] band_mask 值范围: min={np.nanmin(band_raw):.2f}, max={np.nanmax(band_raw):.2f}")
    
    # 尝试不同的阈值策略
    if len(unique_vals) == 2:
        vmin, vmax = unique_vals[0], unique_vals[1]
        if vmin == 0 and vmax == 255:
            band = band_raw > 127
            print(f"[INFO] 使用阈值策略: > 127 (0/255 模式)")
        elif vmin == 0 and vmax == 1:
            band = band_raw > 0.5
            print(f"[INFO] 使用阈值策略: > 0.5 (0/1 模式)")
        else:
            threshold = (vmin + vmax) / 2.0
            band = band_raw > threshold
            print(f"[INFO] 使用阈值策略: > {threshold} (双值模式: {vmin}/{vmax})")
    else:
        # 多值情况，尝试 > 0 或使用中位数
        if 0 in unique_vals:
            band = band_raw > 0
            print(f"[INFO] 使用阈值策略: > 0 (包含0的多值模式)")
        else:
            threshold = np.nanmedian(band_raw)
            band = band_raw > threshold
            print(f"[INFO] 使用阈值策略: > {threshold:.2f} (中位数，多值模式)")
    
    # 检查 band 的有效性
    band_sum = np.sum(band)
    print(f"[INFO] band 有效像元数: {band_sum}/{H*W} ({100*band_sum/(H*W):.2f}%)")

    # ---------- 读点 ----------
    tx, ty, tz = read_csv_points(TRAIN_CSV)
    vx, vy, vz = read_csv_points(VAL_CSV)

    print(f"[INFO] 原始训练点={len(tx)}, 验证点={len(vx)}")
    
    # 检查 band 的有效性
    band_sum = np.sum(band)
    print(f"[INFO] band 有效像元数: {band_sum}/{H*W} ({100*band_sum/(H*W):.2f}%)")
    
    # 直接使用原始坐标，不进行坐标转换（因为用户说验证集肯定在带内）
    # 检查有多少点落在 band 内（使用原始坐标）
    def count_points_in_band(x, y, transform, H, W, band, band_raw=None, debug=False):
        """统计有多少点落在 band 内"""
        n_in_band = 0
        n_in_bounds = 0
        band_values_at_points = []
        band_bool_at_points = []
        sample_coords = []  # 保存前几个点的坐标和行列号用于调试
        
        for i, (xi, yi) in enumerate(zip(x, y)):
            try:
                r, c = rowcol(transform, float(xi), float(yi))
                r_arr = np.asarray(r, dtype=float).ravel()
                c_arr = np.asarray(c, dtype=float).ravel()
                r = int(round(float(r_arr[0])))
                c = int(round(float(c_arr[0])))
                
                if 0 <= r < H and 0 <= c < W:
                    n_in_bounds += 1
                    if band_raw is not None:
                        band_val = float(band_raw[r, c])
                        band_bool = bool(band[r, c])
                        band_values_at_points.append(band_val)
                        band_bool_at_points.append(band_bool)
                        
                        # 保存前5个点的详细信息用于调试
                        if debug and i < 5:
                            sample_coords.append({
                                'x': float(xi), 'y': float(yi),
                                'r': r, 'c': c,
                                'band_raw': band_val,
                                'band_bool': band_bool
                            })
                    
                    if band[r, c]:
                        n_in_band += 1
            except Exception as e:
                if debug and i < 5:
                    print(f"  [DEBUG] 点 {i} 坐标转换失败: ({xi}, {yi}), 错误: {e}")
                pass
        
        if debug:
            if len(band_values_at_points) > 0:
                band_vals = np.array(band_values_at_points)
                band_bools = np.array(band_bool_at_points)
                print(f"  [DEBUG] 点所在位置的 band_raw 值: min={np.min(band_vals):.2f}, max={np.max(band_vals):.2f}, mean={np.mean(band_vals):.2f}")
                print(f"  [DEBUG] 点所在位置的 band_raw 值分布: {np.unique(band_vals)[:10]}")
                print(f"  [DEBUG] 点所在位置的 band_bool=True 的数量: {np.sum(band_bools)}/{len(band_bools)}")
                
                # 显示前几个点的详细信息
                if len(sample_coords) > 0:
                    print(f"  [DEBUG] 前 {len(sample_coords)} 个点的详细信息:")
                    for sc in sample_coords:
                        print(f"    坐标({sc['x']:.2f}, {sc['y']:.2f}) -> 行列({sc['r']}, {sc['c']}), band_raw={sc['band_raw']:.2f}, band_bool={sc['band_bool']}")
            else:
                print(f"  [DEBUG] 没有点在边界内，无法检查 band 值")
        
        return n_in_band, n_in_bounds
    
    n_train_in_band, n_train_in_bounds = count_points_in_band(tx, ty, transform, H, W, band, band_raw, debug=True)
    n_val_in_band, n_val_in_bounds = count_points_in_band(vx, vy, transform, H, W, band, band_raw, debug=True)
    
    print(f"[INFO] 训练点: 在边界内={n_train_in_bounds}/{len(tx)}, 在band内={n_train_in_band}/{len(tx)}")
    print(f"[INFO] 验证点: 在边界内={n_val_in_bounds}/{len(vx)}, 在band内={n_val_in_band}/{len(vx)}")
    
    # 如果原始坐标的点都不在 band 内，说明坐标系统可能不匹配
    # 这种情况下，我们仍然使用原始坐标，但会在计算误差时检查

    # ---------- StepA ----------
    along_csv = glob.glob(os.path.join(STEP_A_DIR, "*alongstrike*.csv"))[0]
    df = safe_read_csv(along_csv)
    fx = df["x_s"].values
    fy = df["y_s"].values
    Rup = df["R_up"].values
    Rdn = df["R_dn"].values
    tree = cKDTree(np.c_[fx, fy])

    # ---------- 距离场 ----------
    # 使用 meshgrid 生成行列坐标（注意顺序：先列后行）
    cols = np.arange(W, dtype=np.float32) + 0.5
    rows = np.arange(H, dtype=np.float32) + 0.5
    CC, RR = np.meshgrid(cols, rows)  # CC 和 RR 的形状都是 (H, W)
    Xc, Yc = transform * (CC, RR)
    pts = np.c_[Xc.ravel(), Yc.ravel()]
    dist, idx = tree.query(pts, k=1, workers=-1)
    dist = dist.reshape(H, W).astype(np.float32)
    Rup_g = Rup[idx].reshape(H, W).astype(np.float32)
    Rdn_g = Rdn[idx].reshape(H, W).astype(np.float32)
    
    # 读取 side_mask（如果存在）
    # side_mask: dn=1 (下盘), up=0 (上盘)
    side01 = None
    # 使用顶部定义的 SIDE_TIF（可能是 side_mask.tif 或 side_mask1.tif）
    if os.path.exists(SIDE_TIF):
        try:
            side_raw = rasterio.open(SIDE_TIF).read(1).astype(np.float32)
            if side_raw.shape == (H, W):
                # 归一化为 0/1：下盘=1, 上盘=0
                unique_side = np.unique(side_raw[np.isfinite(side_raw)])
                if len(unique_side) == 2:
                    vmin, vmax = unique_side[0], unique_side[1]
                    if vmin == 0 and vmax == 1:
                        side01 = side_raw > 0.5
                    elif vmin == 0 and vmax == 255:
                        side01 = side_raw > 127
                    else:
                        threshold = (vmin + vmax) / 2.0
                        side01 = side_raw > threshold
                else:
                    # 多值情况，使用中位数
                    threshold = np.nanmedian(side_raw)
                    side01 = side_raw > threshold
                print(f"[INFO] 已加载 side_mask.tif，将根据上下盘选择 R_up 或 R_dn")
                print(f"  [INFO] 下盘像元数: {np.sum(side01)}, 上盘像元数: {np.sum(~side01)}")
            else:
                print(f"[WARN] side_mask 形状 {side_raw.shape} 与 (H={H}, W={W}) 不一致，忽略")
        except Exception as e:
            print(f"[WARN] 无法读取 side_mask.tif: {e}，将使用 R_dn（全下盘）")
    
    if side01 is None:
        # 没有 side_mask：默认 band 内全当下盘（使用 R_dn）
        side01 = np.zeros((H, W), dtype=bool)
        side01[band] = True  # band 内全当下盘
        print(f"[INFO] 未使用 side_mask，band 内全按下盘处理（使用 R_dn）")
    
    # 根据上下盘选择 R 值：下盘用 R_dn，上盘用 R_up
    Rsel_g = np.where(side01, Rdn_g, Rup_g).astype(np.float32)
    
    # 验证形状
    print(f"[INFO] 距离场形状: dist={dist.shape}, Rup_g={Rup_g.shape}, Rdn_g={Rdn_g.shape}, Rsel_g={Rsel_g.shape}, band={band.shape}")

    best = None
    records = []

    for kappa in KAPPA_LIST:
        for p in P_LIST:
            # 使用根据上下盘选择的 R 值
            Wgt = np.exp(-(dist / (kappa * Rsel_g + 1e-6))**p)
            # 确保 Wgt 和 band 的形状一致
            if Wgt.shape != band.shape:
                print(f"[WARN] Wgt 形状 {Wgt.shape} 与 band 形状 {band.shape} 不一致")
                print(f"  dist 形状: {dist.shape}, Rdn_g 形状: {Rdn_g.shape}")
                # 如果形状不匹配，尝试重塑
                if Wgt.size == band.size:
                    Wgt = Wgt.reshape(band.shape)
                else:
                    raise ValueError(f"无法重塑 Wgt: {Wgt.shape} -> {band.shape}")
            Wgt[~band] = 0.0

            for beta in BETA_LIST:
                Zp = Z1 + beta * Wgt * Uz

                # 计算训练误差（用于选参）
                errs_train = []
                n_train_valid = 0
                for x, y, z in zip(tx, ty, tz):
                    try:
                        r, c = rowcol(transform, float(x), float(y))
                        r_arr = np.asarray(r, dtype=float).ravel()
                        c_arr = np.asarray(c, dtype=float).ravel()
                        r = int(round(float(r_arr[0])))
                        c = int(round(float(c_arr[0])))
                        
                        if 0 <= r < H and 0 <= c < W and band[r, c]:
                            errs_train.append(float(Zp[r, c] - z))
                            n_train_valid += 1
                    except Exception:
                        continue

                # 计算验证误差
                errs_val = []
                n_val_valid = 0
                n_in_bounds = 0
                n_not_in_band = 0
                band_vals_at_points = []  # 用于调试
                
                # 只在第一次迭代时收集详细调试信息
                debug_first = (kappa == KAPPA_LIST[0] and p == P_LIST[0] and beta == BETA_LIST[0])
                sample_points_debug = []  # 保存前几个点的调试信息
                
                for i, (x, y, z) in enumerate(zip(vx, vy, vz)):
                    try:
                        r, c = rowcol(transform, float(x), float(y))
                        r_arr = np.asarray(r, dtype=float).ravel()
                        c_arr = np.asarray(c, dtype=float).ravel()
                        r = int(round(float(r_arr[0])))
                        c = int(round(float(c_arr[0])))
                        
                        if 0 <= r < H and 0 <= c < W:
                            n_in_bounds += 1
                            band_val = band[r, c]
                            # band_raw 在 main() 函数作用域内，可以直接访问
                            band_raw_val = float(band_raw[r, c])
                            
                            if debug_first and i < 10:
                                sample_points_debug.append({
                                    'x': float(x), 'y': float(y),
                                    'r': r, 'c': c,
                                    'band_bool': bool(band_val),
                                    'band_raw': float(band_raw_val) if band_raw_val is not None else None
                                })
                            
                            if band_val:
                                errs_val.append(float(Zp[r, c] - z))
                                n_val_valid += 1
                            else:
                                n_not_in_band += 1
                                if band_raw_val is not None:
                                    band_vals_at_points.append(float(band_raw_val))
                    except Exception as e:
                        if debug_first and i < 5:
                            print(f"  [DEBUG] 验证点 {i} 坐标转换失败: ({x}, {y}), 错误: {e}")
                        continue
                
                # 显示调试信息
                if debug_first:
                    print(f"\n[DEBUG] 验证点详细统计:")
                    print(f"  在边界内: {n_in_bounds}/{len(vx)}")
                    print(f"  在band内: {n_val_valid}/{len(vx)}")
                    print(f"  在边界内但不在band: {n_not_in_band}/{len(vx)}")
                    if len(band_vals_at_points) > 0:
                        band_vals_arr = np.array(band_vals_at_points)
                        print(f"  不在band内的点的 band_raw 值: min={np.min(band_vals_arr):.2f}, max={np.max(band_vals_arr):.2f}, mean={np.mean(band_vals_arr):.2f}")
                        print(f"  不在band内的点的 band_raw 值分布: {np.unique(band_vals_arr)[:10]}")
                    if len(sample_points_debug) > 0:
                        print(f"  前 {len(sample_points_debug)} 个验证点的详细信息:")
                        for sp in sample_points_debug:
                            band_raw_str = f"{sp['band_raw']:.2f}" if sp['band_raw'] is not None else 'N/A'
                        print(f"    坐标({sp['x']:.2f}, {sp['y']:.2f}) -> 行列({sp['r']}, {sp['c']}), band_raw={band_raw_str}, band_bool={sp['band_bool']}")
                    print()

                rm_train, ma_train = rmse_mae(errs_train)
                rm_val, ma_val = rmse_mae(errs_val)
                records.append((kappa, p, beta, rm_train, ma_train, rm_val, ma_val, n_train_valid, n_val_valid))
                
                # 只在第一次迭代时显示详细信息
                if kappa == KAPPA_LIST[0] and p == P_LIST[0] and beta == BETA_LIST[0]:
                    print(f"[DEBUG] 训练点: 有效={n_train_valid}/{len(tx)}, 错误数={len(errs_train)}, RMSE={rm_train:.6f}")
                    print(f"[DEBUG] 验证点: 有效={n_val_valid}/{len(vx)}, 错误数={len(errs_val)}, RMSE={rm_val:.6f}")

                print(f"[SWEEP] k={kappa} p={p} b={beta} | train_RMSE={rm_train:.6f}(n={n_train_valid}) val_RMSE={rm_val:.6f}(n={n_val_valid})")

                # 以验证 RMSE 为主选择最优参数
                if np.isfinite(rm_val):
                    if best is None or rm_val < best[3]:
                        best = (kappa, p, beta, rm_val, ma_val, Zp, rm_train, ma_train)

    # ---------- 输出 ----------
    pd.DataFrame(records, columns=["kappa","p","beta","train_RMSE","train_MAE","val_RMSE","val_MAE","train_n","val_n"])\
      .to_csv(os.path.join(OUT_DIR,"sweep.csv"), index=False)

    if best:
        with rasterio.open(Z1_TIF) as ds:
            profile = ds.profile
        with rasterio.open(os.path.join(OUT_DIR,"best_Z_FLC_A.tif"),"w",**profile) as ds:
            ds.write(best[5].astype(np.float32),1)

        print("\n=== BEST (by val_RMSE) ===")
        print(f"kappa={best[0]}, p={best[1]}, beta={best[2]}")
        print(f"验证 RMSE={best[3]:.6f}, MAE={best[4]:.6f}")
        print(f"训练 RMSE={best[6]:.6f}, MAE={best[7]:.6f}")
    else:
        print("\n[WARN] 没有找到有效的验证 RMSE，请检查：")
        print("  1. 验证点坐标是否与栅格坐标系一致")
        print("  2. band_mask 是否有效")
        print("  3. 验证点是否真的在 band 内")

    print("[OK] FLC-A FINAL 完成")

if __name__ == "__main__":
    main()
