# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import rasterio

Z_TRUE_CSV = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"
Z1_TIF     = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"

# 你的主方法最终tif（从 paper_pack 输出里挑你要作为主结果的那张）
Z_FLC_TIF  = r"C:\Users\wangrong\Desktop\Interpolation\结果\paper_pack\Z_final_best_RMSE.tif"

# 你这次 unfold/refold 的最终tif
Z_UR_TIF   = r"C:\Users\wangrong\Desktop\Interpolation\结果unfold\stepUR_unfold_refold_v2\Z_final_unfoldrefold.tif"

def sample(tif, xs, ys):
    with rasterio.open(tif) as ds:
        return np.array([v[0] for v in ds.sample(zip(xs, ys))], dtype=float)

def metrics(y, yhat):
    r = yhat - y
    rmse = float(np.sqrt(np.mean(r*r)))
    mae  = float(np.mean(np.abs(r)))
    return rmse, mae

def main():
    df = pd.read_csv(Z_TRUE_CSV, encoding="gbk")
    xs = df["X"].astype(float).to_numpy()
    ys = df["Y"].astype(float).to_numpy()
    zt = df["Z"].astype(float).to_numpy()

    z1  = sample(Z1_TIF, xs, ys)
    zflc= sample(Z_FLC_TIF, xs, ys)
    zur = sample(Z_UR_TIF, xs, ys)

    rmse1, mae1   = metrics(zt, z1)
    rmsef, maef   = metrics(zt, zflc)
    rmseu, maeu   = metrics(zt, zur)

    print("n_valid =", len(df))
    print("[Z1 ] RMSE=%.6f  MAE=%.6f" % (rmse1, mae1))
    print("[FLC] RMSE=%.6f  MAE=%.6f" % (rmsef, maef))
    print("[UR ] RMSE=%.6f  MAE=%.6f" % (rmseu, maeu))

if __name__ == "__main__":
    main()
