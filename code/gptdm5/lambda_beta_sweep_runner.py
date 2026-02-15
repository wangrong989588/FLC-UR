# -*- coding: utf-8 -*-
import os, re, subprocess, shutil
import numpy as np
import pandas as pd

PYEXE = r"C:\ProgramData\Anaconda3\envs\gmawr\python.exe"

# 你当前的 StepB 校准脚本（作为模板）
STEPB_TEMPLATE = r"C:\Users\wangrong\Desktop\Interpolation\code\gptdm5\StepB_fix_align_calibrated.py"

# 数据
Z1_TIF    = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"
STEP_A_DIR= r"C:\Users\wangrong\Desktop\Interpolation\结果\stepAmu"
VALID_CSV = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\QTHERYZH.csv"

# sweep 输出根目录
ROOT_OUT  = r"C:\Users\wangrong\Desktop\Interpolation\结果\lambda_beta_sweep3"
os.makedirs(ROOT_OUT, exist_ok=True)

# 要扫的 λ（下盘承担比例）
LAMBDAS = [0.1,0.2,0.3,0.4,0.5,0.6,0.7, 0.8, 0.9,0.95,1]

# beta 精扫范围
BETA_MIN, BETA_MAX, BETA_STEP = 0.00, 0.80, 0.01

def read_csv_safe(filepath):
    """尝试多种编码读取 CSV 文件"""
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb2312", "cp936", "latin1"]
    for enc in encodings:
        try:
            return pd.read_csv(filepath, encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"无法读取文件 {filepath}，尝试的编码都失败: {encodings}")

def run_cmd(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if p.returncode != 0:
        print("CMD FAILED:", cmd)
        print(p.stdout)
        print(p.stderr)
        raise SystemExit(p.returncode)
    return p.stdout + "\n" + p.stderr

def write_stepb_for_lambda(lmbd, out_dir, tmp_path):
    txt = open(STEPB_TEMPLATE, "r", encoding="utf-8", errors="ignore").read()

    # 强制写死三大路径（转义反斜杠以避免 regex 错误）
    z1_escaped = Z1_TIF.replace("\\", "\\\\")
    stepa_escaped = STEP_A_DIR.replace("\\", "\\\\")
    out_escaped = out_dir.replace("\\", "\\\\")
    
    txt = re.sub(r'REF_TIF\s*=\s*r".*?"', f'REF_TIF    = r"{z1_escaped}"', txt)
    txt = re.sub(r'STEP_A_DIR\s*=\s*r".*?"', f'STEP_A_DIR = r"{stepa_escaped}"', txt)
    txt = re.sub(r'OUT_DIR\s*=\s*r".*?"', f'OUT_DIR    = r"{out_escaped}"', txt)

    # 设置 combine mode & lambda
    txt = re.sub(r'COMBINE_MODE\s*=\s*".*?"', 'COMBINE_MODE = "maxstrength"', txt)
    txt = re.sub(r'LAMBDA_DN\s*=\s*[-0-9.]+', f"LAMBDA_DN = {lmbd:.3f}", txt)

    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(txt)

def run_stepc_beta_fine(stepb_dir, out_dir):
    # 复用你前面那套 StepC 逻辑：用 Z1 + beta*Uz
    import rasterio, numpy as np, pandas as pd

    os.makedirs(out_dir, exist_ok=True)
    UZ_TIF = os.path.join(stepb_dir, "Uz.tif")
    if not os.path.exists(UZ_TIF):
        raise FileNotFoundError(UZ_TIF)

    BETAS = np.round(np.arange(BETA_MIN, BETA_MAX + 1e-9, BETA_STEP), 3)

    def find_col(df, cand):
        for c in cand:
            if c in df.columns: return c
        return None

    def sample_raster(ds, xs, ys):
        return np.array([v[0] for v in ds.sample(zip(xs, ys))], dtype=float)

    def metrics(y_true, y_pred):
        r = y_pred - y_true
        return float(np.sqrt(np.mean(r*r))), float(np.mean(np.abs(r)))

    with rasterio.open(Z1_TIF) as z1:
        prof = z1.profile.copy()
        Z1 = z1.read(1).astype("float32")

    with rasterio.open(UZ_TIF) as uz:
        UZ = uz.read(1).astype("float32")

    dfv = read_csv_safe(VALID_CSV)
    xc = find_col(dfv, ["X","x"]); yc = find_col(dfv, ["Y","y"]); zc = find_col(dfv, ["Z","z"])
    xs = dfv[xc].astype(float).to_numpy()
    ys = dfv[yc].astype(float).to_numpy()
    z_true = dfv[zc].astype(float).to_numpy()

    with rasterio.open(Z1_TIF) as z1:
        z_base = sample_raster(z1, xs, ys)
    rmse_base, mae_base = metrics(z_true, z_base)

    rows=[]
    best=None

    prof2 = prof.copy()
    prof2.update(dtype="float32", count=1, compress="lzw")

    for beta in BETAS:
        Zf = (Z1 + beta*UZ).astype("float32")
        out_tif = os.path.join(out_dir, f"Z_final_beta_{beta:+.3f}.tif")
        with rasterio.open(out_tif, "w", **prof2) as ds:
            ds.write(Zf, 1)
        with rasterio.open(out_tif) as ds:
            z_pred = sample_raster(ds, xs, ys)

        rmse, mae = metrics(z_true, z_pred)
        rows.append({"beta": float(beta), "RMSE": rmse, "MAE": mae})
        if best is None or rmse < best["RMSE"]:
            best = {"beta": float(beta), "RMSE": rmse, "MAE": mae, "path": out_tif}

    df = pd.DataFrame(rows).sort_values("RMSE")
    df.to_csv(os.path.join(out_dir, "beta_sweep.csv"), index=False, encoding="utf-8-sig")

    met_path = os.path.join(out_dir, "metrics.txt")
    with open(met_path, "w", encoding="utf-8") as f:
        f.write(f"[BASE] RMSE={rmse_base:.6f} MAE={mae_base:.6f}\n")
        f.write(f"[BEST] beta={best['beta']:+.3f} RMSE={best['RMSE']:.6f} MAE={best['MAE']:.6f}\n")

    # 统一保存 best
    best_tif = os.path.join(out_dir, "Z_final_betaBest.tif")
    os.replace(best["path"], best_tif)

    return rmse_base, mae_base, best["beta"], best["RMSE"], best["MAE"], best_tif

def main():
    results=[]
    global_best=None

    for lmbd in LAMBDAS:
        tag = f"lambda_{lmbd:.2f}".replace(".","p")
        stepb_out = os.path.join(ROOT_OUT, f"stepB_{tag}")
        stepc_out = os.path.join(ROOT_OUT, f"stepC_{tag}")

        os.makedirs(stepb_out, exist_ok=True)
        os.makedirs(stepc_out, exist_ok=True)

        tmp_stepb = os.path.join(ROOT_OUT, f"_tmp_stepB_{tag}.py")
        write_stepb_for_lambda(lmbd, stepb_out, tmp_stepb)

        print("\n==============================")
        print("[RUN] StepB for lambda =", lmbd, "->", stepb_out)
        run_cmd([PYEXE, tmp_stepb])

        print("[RUN] StepC beta fine for lambda =", lmbd, "->", stepc_out)
        rmse_base, mae_base, beta_best, rmse_best, mae_best, best_tif = run_stepc_beta_fine(stepb_out, stepc_out)

        row = {
            "lambda_dn": lmbd,
            "rmse_base": rmse_base,
            "mae_base": mae_base,
            "beta_best": beta_best,
            "rmse_best": rmse_best,
            "mae_best": mae_best,
            "stepb_dir": stepb_out,
            "stepc_dir": stepc_out,
            "best_tif": best_tif
        }
        results.append(row)

        if global_best is None or rmse_best < global_best["rmse_best"]:
            global_best = row

    df = pd.DataFrame(results).sort_values("rmse_best")
    grid = os.path.join(ROOT_OUT, "lambda_beta_grid.csv")
    df.to_csv(grid, index=False, encoding="utf-8-sig")

    print("\n[OK] grid:", grid)
    print("[BEST] lambda_dn={:.2f} beta={:+.3f} RMSE={:.6f} MAE={:.6f}".format(
        global_best["lambda_dn"], global_best["beta_best"], global_best["rmse_best"], global_best["mae_best"]
    ))
    print("[BEST] tif:", global_best["best_tif"])

if __name__ == "__main__":
    main()
