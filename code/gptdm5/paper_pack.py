# -*- coding: utf-8 -*-
"""
paper_pack.py
把你已经跑通的 (lambda, beta) 网格搜索结果，整理成论文可用的产物：
1) 从 lambda_beta_grid.csv 里找：
   - RMSE 最优方案
   - MAE 最优方案
   - 折中方案（J = 0.7*RMSE + 0.3*MAE，可改权重）
2) 对每个方案：
   - 输出最终 tif 复制件（Z_final_best_RMSE.tif / Z_final_best_MAE.tif / Z_final_best_tradeoff.tif）
   - 计算 ΔZ = Z_final - Z1 -> DeltaZ_*.tif
   - 井点对比表：Z_true, Z_base, Z_pred, res_base, res_pred, improve_abs
   - Top20 改善 / Top20 变差
   - bootstrap(默认200次) 的 RMSE 改善分布（看是否稳定为正）

依赖：rasterio, numpy, pandas
"""

import os, shutil
import numpy as np
import pandas as pd
import rasterio

# ==========================
# 你只需要确认/修改这 3 个路径
# ==========================
Z1_TIF = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"
GRID_CSV = r"C:\Users\wangrong\Desktop\Interpolation\结果\lambda_beta_sweep1\lambda_beta_grid.csv"
VALID_CSV = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"

# 输出目录
OUT_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果\paper_pack"
os.makedirs(OUT_DIR, exist_ok=True)

# 折中指标权重：J = w*RMSE + (1-w)*MAE
W_RMSE = 0.7

# bootstrap 次数（200足够做稳健性展示）
N_BOOT = 200
RNG_SEED = 20251222

# ==========================
# 工具函数
# ==========================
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

def sample_raster(path_tif, xs, ys):
    with rasterio.open(path_tif) as ds:
        return np.array([v[0] for v in ds.sample(zip(xs, ys))], dtype=float)

def metrics(y_true, y_pred):
    r = y_pred - y_true
    rmse = float(np.sqrt(np.mean(r*r)))
    mae  = float(np.mean(np.abs(r)))
    return rmse, mae

def write_delta(z1_path, zf_path, out_path):
    with rasterio.open(z1_path) as z1, rasterio.open(zf_path) as zf:
        prof = z1.profile.copy()
        a = z1.read(1).astype("float32")
        b = zf.read(1).astype("float32")
        d = (b - a).astype("float32")
        prof.update(dtype="float32", count=1, compress="lzw")
    with rasterio.open(out_path, "w", **prof) as ds:
        ds.write(d, 1)

def bootstrap_improve_rmse(z_true, z_base, z_pred, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    n = len(z_true)
    out = []
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)  # 有放回抽样
        rmse_b, _ = metrics(z_true[idx], z_base[idx])
        rmse_p, _ = metrics(z_true[idx], z_pred[idx])
        out.append({"boot": k, "rmse_base": rmse_b, "rmse_pred": rmse_p, "rmse_improve": rmse_b - rmse_p})
    return pd.DataFrame(out)

# ==========================
# 主流程
# ==========================
def main():
    # 1) 读 grid
    g = read_csv_safe(GRID_CSV)

    # 兼容列名（你之前脚本输出是 rmse_best/mae_best/best_tif）
    need = ["rmse_best", "mae_best", "best_tif"]
    for c in need:
        if c not in g.columns:
            raise SystemExit(f"grid 缺少列 {c}，当前列：{g.columns.tolist()}")

    # 2) 找三个方案
    g = g.copy()
    g["J"] = W_RMSE*g["rmse_best"] + (1.0 - W_RMSE)*g["mae_best"]

    row_rmse = g.sort_values("rmse_best").iloc[0]
    row_mae  = g.sort_values("mae_best").iloc[0]
    row_J    = g.sort_values("J").iloc[0]

    picks = [
        ("best_RMSE", row_rmse),
        ("best_MAE", row_mae),
        ("best_tradeoff", row_J),
    ]

    # 3) 读验证井
    dfv = read_csv_safe(VALID_CSV)
    xc = find_col(dfv, ["X","x"])
    yc = find_col(dfv, ["Y","y"])
    zc = find_col(dfv, ["Z","z"])
    if xc is None or yc is None or zc is None:
        raise SystemExit(f"验证井缺少 X/Y/Z 列。现有列：{dfv.columns.tolist()}")

    xs = dfv[xc].astype(float).to_numpy()
    ys = dfv[yc].astype(float).to_numpy()
    z_true = dfv[zc].astype(float).to_numpy()

    # 基准采样（Z1）
    z_base = sample_raster(Z1_TIF, xs, ys)
    rmse_base, mae_base = metrics(z_true, z_base)

    # 输出一份基准指标
    with open(os.path.join(OUT_DIR, "BASE_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"[BASE] RMSE={rmse_base:.6f} MAE={mae_base:.6f}\n")

    summary_rows = []

    # 4) 对每个方案输出论文产物
    for tag, row in picks:
        best_tif = str(row["best_tif"])
        if not os.path.exists(best_tif):
            raise SystemExit(f"{tag}: 找不到 best_tif：{best_tif}")

        # 复制最终 tif（固定命名，便于论文引用）
        out_tif = os.path.join(OUT_DIR, f"Z_final_{tag}.tif")
        shutil.copyfile(best_tif, out_tif)

        # ΔZ
        delta_tif = os.path.join(OUT_DIR, f"DeltaZ_{tag}.tif")
        write_delta(Z1_TIF, out_tif, delta_tif)

        # 井点采样 & 指标
        z_pred = sample_raster(out_tif, xs, ys)
        rmse_pred, mae_pred = metrics(z_true, z_pred)

        # 井点对比表
        out = dfv.copy()
        out["Z_true"] = z_true
        out["Z_base"] = z_base
        out["Z_pred"] = z_pred
        out["res_base"] = z_base - z_true
        out["res_pred"] = z_pred - z_true
        out["abs_base"] = np.abs(out["res_base"])
        out["abs_pred"] = np.abs(out["res_pred"])
        out["improve_abs"] = out["abs_base"] - out["abs_pred"]  # >0 变好
        out["improve_signed"] = out["res_base"] - out["res_pred"]  # 误差向0收敛的方向

        cmp_csv = os.path.join(OUT_DIR, f"validation_compare_{tag}.csv")
        out.to_csv(cmp_csv, index=False, encoding="utf-8-sig")

        # Top20 改善/变差
        top_good = out.sort_values("improve_abs", ascending=False).head(20)
        top_bad  = out.sort_values("improve_abs", ascending=True).head(20)
        top_good.to_csv(os.path.join(OUT_DIR, f"Top20_improve_{tag}.csv"), index=False, encoding="utf-8-sig")
        top_bad.to_csv(os.path.join(OUT_DIR, f"Top20_worse_{tag}.csv"), index=False, encoding="utf-8-sig")

        # 改善比例
        improve_ratio = float((out["improve_abs"] > 0).mean())
        mean_improve = float(out["improve_abs"].mean())

        # bootstrap 稳健性
        boot = bootstrap_improve_rmse(z_true, z_base, z_pred, n_boot=N_BOOT, seed=RNG_SEED)
        boot_csv = os.path.join(OUT_DIR, f"bootstrap_rmse_{tag}.csv")
        boot.to_csv(boot_csv, index=False, encoding="utf-8-sig")
        # bootstrap 统计：改善为正的比例
        boot_pos = float((boot["rmse_improve"] > 0).mean())
        boot_med = float(np.median(boot["rmse_improve"]))
        boot_p10 = float(np.percentile(boot["rmse_improve"], 10))
        boot_p90 = float(np.percentile(boot["rmse_improve"], 90))

        # 记录 summary
        summary_rows.append({
            "tag": tag,
            "lambda_dn": float(row["lambda_dn"]) if "lambda_dn" in row.index else np.nan,
            "beta_best": float(row["beta_best"]) if "beta_best" in row.index else np.nan,
            "rmse_base": rmse_base,
            "mae_base": mae_base,
            "rmse_pred": rmse_pred,
            "mae_pred": mae_pred,
            "rmse_improve": rmse_base - rmse_pred,
            "mae_improve": mae_base - mae_pred,
            "improve_ratio": improve_ratio,
            "mean_improve_abs": mean_improve,
            "boot_pos_ratio": boot_pos,
            "boot_median_improve": boot_med,
            "boot_p10": boot_p10,
            "boot_p90": boot_p90,
            "Z_final_tif": out_tif,
            "DeltaZ_tif": delta_tif,
            "compare_csv": cmp_csv,
            "bootstrap_csv": boot_csv,
        })

        # 写一个简短指标文件
        with open(os.path.join(OUT_DIR, f"metrics_{tag}.txt"), "w", encoding="utf-8") as f:
            f.write(f"[BASE] RMSE={rmse_base:.6f} MAE={mae_base:.6f}\n")
            f.write(f"[PRED] RMSE={rmse_pred:.6f} MAE={mae_pred:.6f}\n")
            f.write(f"[IMPR] RMSE={rmse_base-rmse_pred:.6f}  MAE={mae_base-mae_pred:.6f}\n")
            f.write(f"[IMPR] improve_ratio(|e|下降)={improve_ratio:.3f}, mean_improve_abs={mean_improve:.6f}\n")
            f.write(f"[BOOT] n={N_BOOT}, P(improve>0)={boot_pos:.3f}, median={boot_med:.6f}, p10={boot_p10:.6f}, p90={boot_p90:.6f}\n")

    # 5) 总结表
    summary = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(OUT_DIR, "paper_pack_summary.csv")
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print("[OK] OUT_DIR:", OUT_DIR)
    print("[OK] summary:", summary_csv)
    print(summary[["tag","lambda_dn","beta_best","rmse_base","rmse_pred","rmse_improve","mae_base","mae_pred","mae_improve","improve_ratio","boot_pos_ratio"]])

if __name__ == "__main__":
    main()
