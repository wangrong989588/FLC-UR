# -*- coding: utf-8 -*-
r"""
误差空间分布分析脚本 (3.3.2 节补充)

分析误差的空间分布规律：
- 误差在断层不同部位（尖端 vs 中段）的分布特征
- 钻孔数据分布与误差的关系
- 误差产生的主要原因分析
- 针对性改进措施建议

数据路径：
- 断层中心线：E:\Interpolation\数据\研究区数据\断层中心线.shp
- 验证点：E:\Interpolation\数据\研究区数据\YZHJ.shp（属性表含 Z 真实值、FLCR 计算值）
- 输出图中标签统一显示为 FLC

Usage:
    python analyze_error_spatial.py [--validation 实验集.shp] [--fault 断层中心线.shp] [--pred FLCR] [-o output_dir]
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path

# 尝试导入 geopandas
try:
    import geopandas as gpd
    from shapely.geometry import Point, LineString, MultiLineString
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.sans-serif'] = ['Times New Roman', 'SimHei', 'Microsoft YaHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 14

# ============ 默认路径 ============
BASE_DIR = Path(r"E:\Interpolation")
DEFAULT_FAULT_SHP = BASE_DIR / "数据" / "研究区数据" / "断层中心线.shp"
DEFAULT_VALID_SHP = BASE_DIR / "数据" / "修正" / "新验证集.shp"
DEFAULT_OUT_DIR = BASE_DIR / "结果" / "error_spatial_analysis1"


def ensure_linestring(geom):
    """将 MultiLineString 转为 LineString"""
    if isinstance(geom, LineString):
        return geom
    if isinstance(geom, MultiLineString):
        pts = []
        for ln in geom.geoms:
            pts.extend(list(ln.coords))
        return LineString(pts)
    return None


def read_shapefile_safe(filepath):
    """安全读取 shapefile"""
    try:
        return gpd.read_file(str(filepath))
    except Exception as e:
        try:
            import fiona
            from shapely.geometry import shape
            features = []
            with fiona.open(str(filepath)) as src:
                for f in src:
                    features.append({"geometry": shape(f["geometry"]), **f["properties"]})
            if not features:
                return gpd.GeoDataFrame()
            gdf = gpd.GeoDataFrame(features)
            with fiona.open(str(filepath)) as src:
                if src.crs:
                    gdf.crs = src.crs
            return gdf
        except Exception as fe:
            raise RuntimeError(f"读取 shapefile 失败: {e}, 回退: {fe}")


def find_col(gdf, candidates):
    """在 GeoDataFrame 中查找列名（不区分大小写）"""
    cols = [str(c) for c in gdf.columns]
    for cand in candidates:
        for c in cols:
            if c.upper() == str(cand).upper():
                return c
    return None


def get_fault_lines(gdf_fault):
    """提取所有断层线（支持多条断层）"""
    geoms = []
    for g in gdf_fault.geometry:
        ln = ensure_linestring(g)
        if ln is not None and not ln.is_empty:
            geoms.append(ln)
    return geoms


def assign_point_to_nearest_fault(pts_xy, fault_lines):
    """
    为每个点分配最近的断层，并计算沿该断层的归一化位置与沿走向距离。
    返回: (dist_to_fault, along_strike, along_strike_norm, fault_idx)
    """
    n_pts = pts_xy.shape[0]
    dist_to_fault = np.full(n_pts, np.nan)
    along_strike = np.full(n_pts, np.nan)
    along_strike_norm = np.full(n_pts, np.nan)
    fault_idx = np.full(n_pts, -1, dtype=int)

    for i in range(n_pts):
        p = Point(float(pts_xy[i, 0]), float(pts_xy[i, 1]))
        best_d = np.inf
        best_s = np.nan
        best_s_norm = np.nan
        best_j = -1
        for j, line in enumerate(fault_lines):
            d = float(line.distance(p))
            if d < best_d:
                best_d = d
                s = float(line.project(p))
                L = line.length
                best_s = s
                best_s_norm = s / L if L > 0 else 0.5
                best_j = j
        dist_to_fault[i] = best_d
        along_strike[i] = best_s
        along_strike_norm[i] = best_s_norm
        fault_idx[i] = best_j

    return dist_to_fault, along_strike, along_strike_norm, fault_idx


def classify_fault_position(along_strike_norm, tip_frac=0.2):
    """
    将沿走向位置分为：尖端(0-20%)、中段(20-80%)、另一端尖端(80-100%)
    """
    zones = np.full(len(along_strike_norm), "中段", dtype=object)
    zones[along_strike_norm < tip_frac] = "断层尖端"
    zones[along_strike_norm > (1 - tip_frac)] = "断层尖端"
    return zones


def main():
    parser = argparse.ArgumentParser(description="误差空间分布分析")
    parser.add_argument("--validation", "-v", default=None, help="验证点 shapefile 路径")
    parser.add_argument("--fault", "-f", default=None, help="断层中心线 shapefile 路径")
    parser.add_argument("--pred", "-p", default=None, help="预测值列名（默认自动查找 FLCR/flcr/FLC/UK/SR 等）")
    parser.add_argument("-o", "--output", default=None, help="输出目录")
    args = parser.parse_args()

    fault_shp = Path(args.fault) if args.fault else DEFAULT_FAULT_SHP
    valid_shp = Path(args.validation) if args.validation else DEFAULT_VALID_SHP
    out_dir = Path(args.output) if args.output else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if not HAS_GEOPANDAS:
        print("[ERROR] 需要安装 geopandas: pip install geopandas")
        return 1

    if not fault_shp.exists():
        print(f"[ERROR] 断层文件不存在: {fault_shp}")
        return 1
    if not valid_shp.exists():
        print(f"[ERROR] 验证点文件不存在: {valid_shp}")
        return 1

    print("=" * 60)
    print("误差空间分布分析 (3.3.2 节)")
    print("=" * 60)

    # 1. 读取数据
    gdf_fault = read_shapefile_safe(fault_shp)
    gdf_valid = read_shapefile_safe(valid_shp)

    z_col = find_col(gdf_valid, ["Z", "z"])
    pred_candidates = ["FLCR", "flcr", "FLC", "flc", "UK", "uk", "SR", "sr", "Z_pred", "Z_predicted"]
    if args.pred:
        pred_candidates = [args.pred] + pred_candidates
    flcr_col = find_col(gdf_valid, pred_candidates)
    if z_col is None:
        print(f"[ERROR] 验证点需包含 Z/z 列，当前列: {gdf_valid.columns.tolist()}")
        return 1
    if flcr_col is None:
        print(f"[ERROR] 验证点需包含预测值列 (FLCR/UK/SR 等)，当前列: {gdf_valid.columns.tolist()}")
        return 1
    print(f"[INFO] 使用列: Z={z_col}, 预测值={flcr_col}")

    # 提取坐标
    xs = np.array([g.x for g in gdf_valid.geometry])
    ys = np.array([g.y for g in gdf_valid.geometry])
    pts_xy = np.column_stack([xs, ys])

    z_true = gdf_valid[z_col].astype(float).values
    flcr_pred = gdf_valid[flcr_col].astype(float).values
    errors = flcr_pred - z_true
    abs_errors = np.abs(errors)

    valid_mask = np.isfinite(z_true) & np.isfinite(flcr_pred)
    if not np.all(valid_mask):
        n_invalid = np.sum(~valid_mask)
        print(f"[WARN] 剔除 {n_invalid} 个无效点")
        pts_xy = pts_xy[valid_mask]
        xs, ys = xs[valid_mask], ys[valid_mask]
        z_true = z_true[valid_mask]
        flcr_pred = flcr_pred[valid_mask]
        errors = errors[valid_mask]
        abs_errors = abs_errors[valid_mask]
        gdf_valid = gdf_valid.loc[valid_mask].reset_index(drop=True)

    n_pts = len(pts_xy)
    print(f"\n[INFO] 验证点数: {n_pts}")
    print(f"[INFO] RMSE: {np.sqrt(np.mean(errors**2)):.6f}")
    print(f"[INFO] MAE: {np.mean(abs_errors):.6f}")

    # 2. 解析断层并计算空间属性
    fault_lines = get_fault_lines(gdf_fault)
    if not fault_lines:
        print("[ERROR] 无法解析断层线")
        return 1
    print(f"[INFO] 断层数量: {len(fault_lines)}")

    dist_to_fault, along_strike, along_strike_norm, fault_idx = assign_point_to_nearest_fault(pts_xy, fault_lines)
    fault_zone = classify_fault_position(along_strike_norm, tip_frac=0.2)

    # 用于绘图的断层线（绘制所有断层）
    fault_line = max(fault_lines, key=lambda g: g.length)

    # 3. 构建分析 DataFrame
    df = pd.DataFrame({
        "X": xs, "Y": ys,
        "Z": z_true, "FLCR": flcr_pred,
        "error": errors, "abs_error": abs_errors,
        "dist_to_fault": dist_to_fault,
        "along_strike": along_strike,
        "along_strike_norm": along_strike_norm,
        "fault_zone": fault_zone,
    })

    # 4. 按断层部位统计误差
    print("\n" + "=" * 60)
    print("误差空间分布规律")
    print("=" * 60)

    zone_stats = []
    for zone in ["断层尖端", "中段"]:
        mask = df["fault_zone"] == zone
        n = mask.sum()
        if n == 0:
            continue
        rmse = np.sqrt(np.mean(df.loc[mask, "error"] ** 2))
        mae = np.mean(df.loc[mask, "abs_error"])
        zone_stats.append({
            "部位": zone,
            "点数": n,
            "RMSE": rmse,
            "MAE": mae,
            "平均误差": df.loc[mask, "error"].mean(),
        })
        print(f"\n{zone} (n={n}):")
        print(f"  RMSE: {rmse:.6f}, MAE: {mae:.6f}")
        print(f"  平均误差(偏差): {df.loc[mask, 'error'].mean():.6f}")

    zone_df = pd.DataFrame(zone_stats)

    # 5. 钻孔密度分析（按沿走向分段统计）
    n_bins = 10
    df["along_bin"] = pd.cut(df["along_strike_norm"], bins=n_bins, labels=False)
    density_by_bin = df.groupby("along_bin").size()
    error_by_bin = df.groupby("along_bin").agg({
        "abs_error": ["mean", "std", "count"],
        "error": "mean",
    }).round(6)

    print("\n沿断层走向分段统计（0=一端尖端, 1=另一端尖端）:")
    for i in range(n_bins):
        sub = df[df["along_bin"] == i]
        if len(sub) == 0:
            continue
        label = "尖端" if i < 2 or i >= n_bins - 2 else "中段"
        print(f"  段{i} ({label}): n={len(sub)}, MAE={sub['abs_error'].mean():.4f}, 平均误差={sub['error'].mean():.4f}")

    # 6. 误差与到断层距离的关系
    dist_bins = [0, 30, 60, 120, 500]
    df["dist_bin"] = pd.cut(df["dist_to_fault"], bins=dist_bins, labels=["0-30m", "30-60m", "60-120m", ">120m"])
    dist_stats = df.groupby("dist_bin", observed=True).agg({
        "abs_error": ["mean", "count"],
        "error": "mean",
    }).round(6)
    print("\n按到断层距离分组的误差:")
    print(dist_stats)

    # 7. 绘图
    fig = plt.figure(figsize=(16, 12))

    def plot_faults(ax):
        for fl in fault_lines:
            coords = np.array(fl.coords)
            ax.plot(coords[:, 0], coords[:, 1], "k-", lw=2)
        ax.plot([], [], "k-", lw=2, label="Fault centerline")

    # 7.1 误差空间分布图（散点，颜色表示误差大小）
    ax1 = plt.subplot(2, 2, 1)
    plot_faults(ax1)
    vmin, vmax = np.percentile(errors, [5, 95])
    vmax_abs = max(abs(vmin), abs(vmax), 1e-6)
    norm = TwoSlopeNorm(vmin=-vmax_abs, vcenter=0, vmax=vmax_abs)
    sc = ax1.scatter(xs, ys, c=errors, cmap="RdBu_r", norm=norm, s=40, alpha=0.8, edgecolors="gray")
    plt.colorbar(sc, ax=ax1, label="Error (FLC - Z)")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_title("a")
    ax1.legend()
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)

    # 7.2 绝对误差空间分布
    ax2 = plt.subplot(2, 2, 2)
    plot_faults(ax2)
    sc2 = ax2.scatter(xs, ys, c=abs_errors, cmap="YlOrRd", s=40, alpha=0.8, edgecolors="gray")
    plt.colorbar(sc2, ax=ax2, label="Absolute error |FLC - Z|")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_title("b")
    ax2.legend()
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.3)

    # 7.3 沿走向位置 vs 误差
    ax3 = plt.subplot(2, 2, 3)
    colors_zone = {"断层尖端": "coral", "中段": "steelblue"}
    zone_label_en = {"断层尖端": "Fault tip", "中段": "Mid-segment"}
    for zone in ["断层尖端", "中段"]:
        mask = df["fault_zone"] == zone
        ax3.scatter(
            df.loc[mask, "along_strike_norm"],
            df.loc[mask, "error"],
            c=colors_zone.get(zone, "gray"),
            label=f"{zone_label_en[zone]} (n={mask.sum()})",
            alpha=0.7,
            s=30,
        )
    ax3.axhline(0, color="k", ls="--", lw=1)
    ax3.set_xlabel("Along-strike position (0=tip, 1=other tip)")
    ax3.set_ylabel("Error (FLC - Z)")
    ax3.set_title("c")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 7.4 钻孔密度与平均误差沿走向
    ax4 = plt.subplot(2, 2, 4)
    bin_centers = np.arange(n_bins) / n_bins + 0.5 / n_bins
    bin_mae = [df[df["along_bin"] == i]["abs_error"].mean() if (df["along_bin"] == i).any() else np.nan for i in range(n_bins)]
    bin_count = [np.sum(df["along_bin"] == i) for i in range(n_bins)]
    ax4_twin = ax4.twinx()
    bars = ax4.bar(bin_centers - 0.03, bin_mae, width=0.06, color="steelblue", alpha=0.7, label="Mean absolute error (MAE)")
    line = ax4_twin.plot(bin_centers, bin_count, "ro-", label="Borehole count", markersize=6)
    ax4.set_xlabel("Along-strike position (0=tip, 1=other tip)")
    ax4.set_ylabel("Mean absolute error (MAE)", color="steelblue")
    ax4_twin.set_ylabel("Borehole count", color="red")
    ax4.set_title("d")
    ax4.legend(loc="upper left")
    ax4_twin.legend(loc="upper right")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / "error_spatial_distribution.png", dpi=300, bbox_inches="tight")
    print(f"\n[INFO] 空间分布图已保存: {out_dir / 'error_spatial_distribution.png'}")
    plt.close()

    # 8. 断层尖端 vs 中段 箱线图
    fig2, axes = plt.subplots(1, 2, figsize=(10, 5))
    zone_order = ["断层尖端", "中段"]
    zone_label_en = {"断层尖端": "Fault tip", "中段": "Mid-segment"}
    data_zones = [df[df["fault_zone"] == z]["error"].values for z in zone_order if (df["fault_zone"] == z).any()]
    labels_zones = [zone_label_en[z] for z in zone_order if (df["fault_zone"] == z).any()]
    if data_zones:
        bp = axes[0].boxplot(data_zones, tick_labels=labels_zones, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("lightblue")
        axes[0].axhline(0, color="red", ls="--")
        axes[0].set_ylabel("Error (FLC - Z)")
        axes[0].set_title("a")

    data_abs = [df[df["fault_zone"] == z]["abs_error"].values for z in zone_order if (df["fault_zone"] == z).any()]
    if data_abs:
        bp2 = axes[1].boxplot(data_abs, tick_labels=labels_zones, patch_artist=True)
        for patch in bp2["boxes"]:
            patch.set_facecolor("lightgreen")
        axes[1].set_ylabel("Absolute error")
        axes[1].set_title("b")

    plt.tight_layout()
    fig2.savefig(out_dir / "error_by_fault_zone.png", dpi=300, bbox_inches="tight")
    print(f"[INFO] 断层部位误差对比图已保存: {out_dir / 'error_by_fault_zone.png'}")
    plt.close()

    # 9. 保存数据与报告
    df.to_csv(out_dir / "error_spatial_attributes.csv", index=False, encoding="utf-8-sig")
    zone_df.to_csv(out_dir / "error_by_fault_zone.csv", index=False, encoding="utf-8-sig")

    # 10. 生成分析报告
    tip_mask = df["fault_zone"] == "断层尖端"
    mid_mask = df["fault_zone"] == "中段"
    n_tip = tip_mask.sum()
    n_mid = mid_mask.sum()
    mae_tip = df.loc[tip_mask, "abs_error"].mean() if n_tip > 0 else np.nan
    mae_mid = df.loc[mid_mask, "abs_error"].mean() if n_mid > 0 else np.nan
    rmse_tip = np.sqrt(np.mean(df.loc[tip_mask, "error"] ** 2)) if n_tip > 0 else np.nan
    rmse_mid = np.sqrt(np.mean(df.loc[mid_mask, "error"] ** 2)) if n_mid > 0 else np.nan

    # 判断尖端是否更稀疏
    tip_density = n_tip / 0.4 if (n_tip + n_mid) > 0 else 0  # 尖端占20%*2=40%长度
    mid_density = n_mid / 0.6 if (n_tip + n_mid) > 0 else 0
    tip_sparse = tip_density < mid_density * 0.7

    report = f"""# 误差空间分布分析报告 (3.3.2 节补充)

## 一、分析概述

本分析基于验证点 shapefile（实验集）与断层中心线，探究 FLCR 插值误差的空间分布规律，
并结合钻孔分布特征分析误差产生原因，提出针对性改进措施。

- **验证点数量**: {n_pts}
- **整体 RMSE**: {np.sqrt(np.mean(errors**2)):.6f}
- **整体 MAE**: {np.mean(abs_errors):.6f}

## 二、误差空间分布规律

### 2.1 按断层部位统计

| 部位 | 点数 | RMSE | MAE | 平均误差(偏差) |
|------|------|------|-----|----------------|
"""
    for _, row in zone_df.iterrows():
        report += f"| {row['部位']} | {int(row['点数'])} | {row['RMSE']:.6f} | {row['MAE']:.6f} | {row['平均误差']:.6f} |\n"

    report += f"""
### 2.2 主要发现

- **断层尖端** (沿走向 0-20% 与 80-100%): n={n_tip}, MAE={f"{mae_tip:.6f}" if np.isfinite(mae_tip) else "N/A"}, RMSE={f"{rmse_tip:.6f}" if np.isfinite(rmse_tip) else "N/A"}
- **断层中段** (沿走向 20-80%): n={n_mid}, MAE={f"{mae_mid:.6f}" if np.isfinite(mae_mid) else "N/A"}, RMSE={f"{rmse_mid:.6f}" if np.isfinite(rmse_mid) else "N/A"}

"""
    if n_tip > 0 and n_mid > 0 and np.isfinite(mae_tip) and np.isfinite(mae_mid):
        if mae_tip > mae_mid * 1.1:
            report += "**结论**: 断层尖端误差明显大于中段，可能与尖端钻孔稀疏、地质复杂性增加有关。\n\n"
        elif mae_tip < mae_mid * 0.9:
            report += "**结论**: 断层中段误差略大于尖端，可能与中段构造复杂或参数标定有关。\n\n"
        else:
            report += "**结论**: 尖端与中段误差差异不显著。\n\n"

    report += f"""
## 三、钻孔分布特征

- 断层尖端区域钻孔密度: 约 {n_tip} 个点 (占沿走向两端各20%)
- 断层中段钻孔密度: 约 {n_mid} 个点 (占沿走向60%)
- 尖端相对稀疏: {'是' if tip_sparse else '否'} (尖端单位长度钻孔数 {'<' if tip_sparse else '>='} 中段70%)

当断层尖端钻孔稀疏时，插值在尖端附近缺乏约束，容易产生较大误差。

## 四、误差产生原因分析

1. **数据稀疏性**: 断层尖端往往钻孔较少，插值算法在缺乏局部约束时易产生偏差。
2. **参数标定**: FLC 方法中的 β、λ 等参数可能未针对不同断层部位进行差异化标定。
3. **地质复杂性**: 断层尖端应力集中、变形复杂，地层起伏变化剧烈，插值模型难以准确刻画。
4. **影响带边界**: 尖端处影响带形态与中段不同，固定半宽或形态假设可能不适用。

## 五、针对性改进措施

1. **在断层尖端增加勘查点**
   - 在沿走向 0-20% 和 80-100% 区域加密钻孔或物探测线
   - 优先在误差较大的验证点附近布设新点

2. **引入地质先验约束**
   - 利用断层生长模型、位移梯度衰减等先验，约束尖端处插值
   - 在钻孔稀疏区采用更保守的插值策略（如增大平滑权重）

3. **分区参数标定**
   - 对断层尖端与中段分别标定 β、λ 等参数
   - 尖端可采用更小的影响带半宽或不同的衰减函数

4. **不确定性量化**
   - 在钻孔稀疏区输出插值不确定性（如标准差、置信区间）
   - 为后续勘查部署提供依据

## 六、输出文件

- `error_spatial_distribution.png`: 误差空间分布图（含断层线）
- `error_by_fault_zone.png`: 按断层部位分组的误差箱线图
- `error_spatial_attributes.csv`: 各验证点的空间属性与误差
- `error_by_fault_zone.csv`: 按部位汇总统计
- `error_spatial_report.md`: 本报告

---
生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

    report_path = out_dir / "error_spatial_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[INFO] 分析报告已保存: {report_path}")

    print("\n" + "=" * 60)
    print("分析完成!")
    print("=" * 60)
    print(f"输出目录: {out_dir}")
    return 0


if __name__ == "__main__":
    exit(main())
