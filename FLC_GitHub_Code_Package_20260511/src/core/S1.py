import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pykrige.uk import UniversalKriging

# =========================
# 输出目录（按需修改）
# =========================
OUT = str(Path(__file__).resolve().parents[2] / "results" / "synthetic_S1")
os.makedirs(OUT, exist_ok=True)

# =========================
# 画图参数
# =========================
CMAP_FIELD = "RdYlBu"   # 红-黄-蓝
CMAP_ERROR = "RdYlBu"
DPI = 300

# =========================
# ✅ 连续性指标窗口（±100 m）
# =========================
EDGE_WIN_M = 100.0

# =========================
# 合成网格参数
# =========================
nx, ny = 600, 600
dx = dy = 10.0
x0, y0 = 0.0, 0.0
xs = x0 + np.arange(nx) * dx
ys = y0 + np.arange(ny) * dy
X, Y = np.meshgrid(xs, ys)

# =========================
# 合成断层 & band/side
# =========================
x_f = xs[nx // 2]          # 断层位置：竖直线 x=x_f
s = X - x_f                # 到断层的法向坐标
side_base = (s > 0).astype(int)   # 右侧(1)=下盘, 左侧(0)=上盘（示例设定）

Rup = 250.0
gamma = 1.0
Rdn = gamma * Rup
Rsel_base = np.where(side_base == 1, Rdn, Rup)
band_base = (np.abs(s) <= Rsel_base).astype(int)

# =========================
# 位移场参数（示例）
# =========================
H = 40.0
lam = 1.0           # lam=1：上盘位移=0，下盘正位移
kappa = 1.0
p = 2.0
beta = 0.37
feather = 120.0     # 羽化宽度（米）

# =========================
# 合成背景面 + 真值面
# =========================
Zbg = (
    0.002 * X - 0.0015 * Y
    + 20 * np.sin(2 * np.pi * X / (nx * dx))
    + 10 * np.cos(2 * np.pi * Y / (ny * dy))
)

def build_W(band, Rsel, kappa, p):
    return np.exp(- (np.abs(s) / (kappa * Rsel + 1e-9))**p) * band

W_true = build_W(band_base, Rsel_base, kappa, p)
dZ_true = np.where(side_base == 1, +lam * H * W_true, -(1 - lam) * H * W_true)
Z_true = Zbg + dZ_true

rng = np.random.default_rng(42)

def sample_points(n, bias_to_band=False, band=None):
    pts = []
    while len(pts) < n:
        ix = rng.integers(0, nx)
        iy = rng.integers(0, ny)
        if bias_to_band and band is not None:
            if band[iy, ix] == 0 and rng.random() < 0.85:
                continue
        pts.append((xs[ix], ys[iy], ix, iy))
    return pts

def extract_z(pts, sigma):
    rows = []
    for x, y, ix, iy in pts:
        z = Z_true[iy, ix] + rng.normal(0, sigma)
        rows.append((x, y, z, ix, iy))
    return pd.DataFrame(rows, columns=["x", "y", "z", "ix", "iy"])

# 建模点（钻孔）+ 验证点（CAD）
n_bore = 70
n_cad = 250
bore = sample_points(n_bore, bias_to_band=False, band=band_base)
cad  = sample_points(n_cad,  bias_to_band=True,  band=band_base)

bore_df = extract_z(bore, sigma=1.5)
cad_df  = extract_z(cad,  sigma=4.0)

bore_df.to_csv(os.path.join(OUT, "bore_points.csv"), index=False)
cad_df.to_csv(os.path.join(OUT, "cad_points.csv"), index=False)

bx = bore_df["x"].values
by = bore_df["y"].values
bz = bore_df["z"].values

# =========================
# UK（泛克里金）构建 Z1
# =========================
def uk_grid(px, py, pz, grid_x, grid_y):
    """Universal Kriging 插值到网格"""
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    pz = np.asarray(pz, dtype=np.float64)
    grid_x = np.asarray(grid_x, dtype=np.float64)
    grid_y = np.asarray(grid_y, dtype=np.float64)

    sill = np.var(pz)
    pts = np.column_stack((px, py))
    dist_matrix = np.sqrt(((pts[:, np.newaxis, :] - pts[np.newaxis, :, :]) ** 2).sum(axis=2))
    valid_dist = dist_matrix[~np.eye(dist_matrix.shape[0], dtype=bool)]
    range_ = float(np.percentile(valid_dist, 75)) if len(valid_dist) > 0 else 100.0
    nugget = 0.0

    uk = UniversalKriging(
        px, py, pz,
        variogram_model='spherical',
        variogram_parameters={'sill': sill, 'range': range_, 'nugget': nugget},
        drift_terms=['regional_linear'],
        verbose=False,
        enable_plotting=False
    )
    z_grid, _ = uk.execute('grid', grid_x, grid_y)
    return z_grid

print("[INFO] building Z1 by UK (Universal Kriging) ...")
Z1 = uk_grid(bx, by, bz, xs, ys)

# =========================
# FLC + UR+（示例）
# =========================
def run_FLC_URp(band, side, Rup, gamma, lam, H, kappa, p, beta, feather, Z1, no_decay=False, no_feather=False):
    Rdn = gamma * Rup
    Rsel = np.where(side == 1, Rdn, Rup)

    W = build_W(band, Rsel, kappa, p)
    if no_decay:
        W = band.astype(float)

    Uz = np.where(side == 1, +lam * H * W, -(1 - lam) * H * W)
    Z_FLC = Z1 + beta * Uz

    if no_feather:
        w_b = band.astype(float)
    else:
        # band 内到边界的“剩余距离” -> 连续羽化权重
        dist_to_edge = np.clip(Rsel - np.abs(s), 0, None) * band
        w_b = np.clip(dist_to_edge / (feather + 1e-9), 0, 1)

    Z_URp = (1 - w_b) * Z1 + w_b * Z_FLC
    return Z_FLC, Z_URp

# =========================
# 评价指标
# =========================
def rmse(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x**2))) if len(x) else np.nan

def mae(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(np.abs(x))) if len(x) else np.nan

def eval_on_points(Zpred, df, band):
    ix = df["ix"].values
    iy = df["iy"].values
    zt = Z_true[iy, ix]
    zp = Zpred[iy, ix]
    e = zp - zt
    m_in = band[iy, ix] == 1
    m_out = band[iy, ix] == 0
    return {
        "RMSE_all": rmse(e),
        "MAE_all": mae(e),
        "RMSE_in": rmse(e[m_in]) if m_in.any() else np.nan,
        "MAE_in": mae(e[m_in]) if m_in.any() else np.nan,
        "RMSE_out": rmse(e[m_out]) if m_out.any() else np.nan,
        "MAE_out": mae(e[m_out]) if m_out.any() else np.nan,
        "n_in": int(m_in.sum()),
        "n_out": int(m_out.sum()),
    }

def eval_dZ(Zmethod, Z1, df, band):
    """Evaluate ΔZ = Zmethod - Z1 statistics"""
    ix = df["ix"].values
    iy = df["iy"].values
    z_method = Zmethod[iy, ix]
    z1 = Z1[iy, ix]
    dz = z_method - z1
    m_in = band[iy, ix] == 1
    m_out = band[iy, ix] == 0
    return {
        "dZ_mean_all": float(np.nanmean(dz)),
        "dZ_std_all": float(np.nanstd(dz)),
        "dZ_max_all": float(np.nanmax(dz)),
        "dZ_min_all": float(np.nanmin(dz)),
        "dZ_mean_in": float(np.nanmean(dz[m_in])) if m_in.any() else np.nan,
        "dZ_std_in": float(np.nanstd(dz[m_in])) if m_in.any() else np.nan,
        "dZ_mean_out": float(np.nanmean(dz[m_out])) if m_out.any() else np.nan,
        "dZ_std_out": float(np.nanstd(dz[m_out])) if m_out.any() else np.nan,
    }

# =========================
# 采样剖面
# =========================
def bilinear_sample(Z, x, y):
    fx = (x - x0) / dx
    fy = (y - y0) / dy
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    ix = np.clip(ix, 0, nx - 2)
    iy = np.clip(iy, 0, ny - 2)
    tx = fx - ix
    ty = fy - iy
    z00 = Z[iy, ix]
    z10 = Z[iy, ix + 1]
    z01 = Z[iy + 1, ix]
    z11 = Z[iy + 1, ix + 1]
    return (1 - tx) * (1 - ty) * z00 + tx * (1 - ty) * z10 + (1 - tx) * ty * z01 + tx * ty * z11

def sample_profile(xa, ya, xb, yb, n=900):
    xp = np.linspace(xa, xb, n)
    yp = np.linspace(ya, yb, n)
    dist = np.sqrt((xp - xp[0])**2 + (yp - yp[0])**2)
    ix = np.clip(((xp - x0) / dx).round().astype(int), 0, nx - 1)
    iy = np.clip(((yp - y0) / dy).round().astype(int), 0, ny - 1)
    return xp, yp, dist, ix, iy

# =========================
# ✅ Fault throw calculation (from sa1.py)
# =========================
def fault_throw_from_field(Z, xp, yp, s_prof, eps_x=None):
    """Compute fault throw (jump in Z) across x=x_f at the profile crossing.

    We locate the closest sign crossing in s_prof, interpolate the crossing point (xc,yc),
    then sample Z on the two sides at (xc-eps_x, yc) and (xc+eps_x, yc).
    This avoids artifacts from nearest-neighbour indexing and from sampling exactly on the fault.
    """
    s = np.asarray(s_prof, float)
    if s.size < 2:
        return np.nan, np.nan, (None, None), np.nan

    left_to_right = (s[:-1] <= 0) & (s[1:] > 0)
    right_to_left = (s[:-1] >= 0) & (s[1:] < 0)
    cross = left_to_right | right_to_left
    idxs = np.where(cross)[0]
    if idxs.size == 0:
        return np.nan, np.nan, (None, None), np.nan

    # choose crossing closest to the fault
    score = np.abs(s[idxs]) + np.abs(s[idxs + 1])
    i = int(idxs[np.argmin(score)])

    s0, s1 = float(s[i]), float(s[i + 1])
    # linear interpolation factor to s=0
    t = 0.0 if (abs(s0) + abs(s1)) < 1e-12 else (abs(s0) / (abs(s0) + abs(s1)))
    xc = float(xp[i] + t * (xp[i + 1] - xp[i]))
    yc = float(yp[i] + t * (yp[i + 1] - yp[i]))

    if eps_x is None:
        eps_x = 0.51 * dx  # slightly > half cell to ensure different columns

    # Sample Z on both sides of the fault
    z_minus = float(bilinear_sample(Z, np.array([xc - eps_x]), np.array([yc]))[0])  # up side (s<0)
    z_plus = float(bilinear_sample(Z, np.array([xc + eps_x]), np.array([yc]))[0])  # down side (s>0)
    jump_signed = z_plus - z_minus
    jump_abs = abs(jump_signed)
    dist_ref = float(np.sqrt((xc - xp[0])**2 + (yc - yp[0])**2))
    return jump_abs, jump_signed, (i, i + 1), dist_ref

# =========================
# ✅ 改法 A：edge jump 取"所有边界中 jump 最大者"
# =========================
def compute_edge_jump(dZ, band_vec):
    b = band_vec.astype(int)
    changes = np.where(b[:-1] != b[1:])[0]
    if len(changes) == 0:
        return np.nan, None
    jumps = np.abs(dZ[changes + 1] - dZ[changes]).astype(float)
    jmax_idx = int(np.nanargmax(jumps))
    k = int(changes[jmax_idx])
    jump = float(jumps[jmax_idx])
    return jump, k

# =========================
# ✅ 新增：边界窗口连续性指标（±EDGE_WIN_M）
# =========================
def window_metrics(dZ, dist, edge_idx, win_m=100.0):
    """
    在 edge_idx 对应位置的 ±win_m 窗口内，计算：
    - gradmax: max |d(dZ)/ds|
    - TVwin:   sum |d(dZ)|
    - meanabs: mean |dZ|
    """
    if edge_idx is None or (not np.isfinite(edge_idx)):
        return np.nan, np.nan, np.nan

    edge_idx = int(edge_idx)
    if edge_idx < 0 or edge_idx >= len(dist):
        return np.nan, np.nan, np.nan

    s0 = float(dist[edge_idx])
    m = np.abs(dist - s0) <= win_m
    if m.sum() < 3:
        return np.nan, np.nan, np.nan

    dZs = np.asarray(dZ[m], dtype=float)
    ds = np.asarray(dist[m], dtype=float)

    # 排序，保证单调
    order = np.argsort(ds)
    ds = ds[order]
    dZs = dZs[order]

    dd = np.diff(ds)
    dz = np.diff(dZs)

    good = dd > 1e-9
    if not np.any(good):
        return np.nan, np.nan, float(np.nanmean(np.abs(dZs)))

    grad = np.abs(dz[good] / dd[good])
    gradmax = float(np.nanmax(grad)) if len(grad) else np.nan
    TVwin = float(np.nansum(np.abs(dz[good])))
    meanabs = float(np.nanmean(np.abs(dZs)))

    return gradmax, TVwin, meanabs

# =========================
# 剖面导出 + 指标输出 + 折线图（每条剖面）
# =========================
def plot_profile_line(df, out_png, title):
    dist = df["dist"].values
    zt = df["Z_true"].values
    z1 = df["Z1"].values
    zf = df["Z_FLC"].values
    zur = df["Z_URp"].values
    band = df["band"].values.astype(int)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.6), sharex=True)

    # Top subplot: Z values
    m = (band == 1)
    if m.any():
        ax1.axvspan(dist[m].min(), dist[m].max(), alpha=0.12)

    ax1.plot(dist, zt, linewidth=2.0, linestyle="--", label="Z_true")
    ax1.plot(dist, z1, linewidth=1.5, linestyle="--", label="Z1")
    ax1.plot(dist, zf, linewidth=1.5, linestyle="--", label="Z_FLC")
    ax1.plot(dist, zur, linewidth=1.5, linestyle="--", label="Z_UR+")
    ax1.set_ylabel("Z")
    # ax1.set_title(title)  # No title needed
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.legend(loc="best", ncol=4, fontsize=9)

    # Bottom subplot: Error
    ax2.plot(dist, z1 - zt, linewidth=2, linestyle="--", label="Z1-True")
    ax2.plot(dist, zf - zt, linewidth=2, linestyle="--", label="FLC-True")
    ax2.plot(dist, zur - zt, linewidth=2, linestyle="--", label="UR+-True")
    ax2.axhline(0, linewidth=1, linestyle=":")
    ax2.set_xlabel("Distance along profile (m)")
    ax2.set_ylabel("Error")
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.legend(loc="best", ncol=3, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_png, dpi=DPI)
    plt.close()

def export_profiles_and_plots(Z1, Z_FLC, Z_URp, band, side, tag):
    prof_dir = os.path.join(OUT, f"profiles_{tag}")
    plot_dir = os.path.join(prof_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # 只保留 4 条剖面（你要求的）
    # H1, H2: 水平线
    # L1, L2: 斜线（从左下到右上，从左上到右下）
    lines = [
        ("H1", xs[0], ys[ny//3], xs[-1], ys[ny//3]),
        ("H2", xs[0], ys[2*ny//3], xs[-1], ys[2*ny//3]),
        ("L1", xs[int(nx*0.1)], ys[int(ny*0.2)], xs[int(nx*0.9)], ys[int(ny*0.8)]),
        ("L2", xs[int(nx*0.1)], ys[int(ny*0.8)], xs[int(nx*0.9)], ys[int(ny*0.2)]),
    ]

    tv_rows, edge_rows, fault_rows = [], [], []

    with pd.ExcelWriter(os.path.join(prof_dir, f"profile_xz_{tag}.xlsx"), engine="openpyxl") as w:
        for name, xa, ya, xb, yb in lines:
            xp, yp, dist, ix, iy = sample_profile(xa, ya, xb, yb, n=900)

            z_true = bilinear_sample(Z_true, xp, yp)
            z1 = bilinear_sample(Z1, xp, yp)
            zf = bilinear_sample(Z_FLC, xp, yp)
            zur = bilinear_sample(Z_URp, xp, yp)

            b = band[iy, ix].astype(int)
            sd = side[iy, ix].astype(int)

            dZ_f = zf - z1
            dZ_ur = zur - z1

            # Signed distance to fault along profile (fault is x = x_f)
            s_prof = xp - x_f

            df = pd.DataFrame({
                "dist": dist,
                "Z_true": z_true,
                "Z1": z1,
                "Z_FLC": zf,
                "Z_URp": zur,
                "band": b,
                "side": sd,
                "dZ_FLC": dZ_f,
                "dZ_URp": dZ_ur,
            })
            df.to_excel(w, sheet_name=name, index=False)

            # 折线图
            plot_profile_line(df, out_png=os.path.join(plot_dir, f"profile_{name}.png"),
                              title=f"{name} (band shaded)")

            # TV_in（可选）
            m_in = (b == 1)
            tv_rows.append({
                "profile": name,
                "TV_in_dZ_FLC": float(np.sum(np.abs(np.diff(dZ_f[m_in])))) if m_in.sum() > 1 else np.nan,
                "TV_in_dZ_URp": float(np.sum(np.abs(np.diff(dZ_ur[m_in])))) if m_in.sum() > 1 else np.nan,
                "n_in": int(m_in.sum()),
            })

            # edge jump（改法A）
            jump_f, idx_f = compute_edge_jump(dZ_f, b)
            jump_u, idx_u = compute_edge_jump(dZ_ur, b)

            # ✅ 新增：边界窗口连续性指标（±100m）
            gradmax_f, tvwin_f, meanabs_f = window_metrics(dZ_f, dist, idx_f, EDGE_WIN_M)
            gradmax_u, tvwin_u, meanabs_u = window_metrics(dZ_ur, dist, idx_u, EDGE_WIN_M)

            edge_rows.append({
                "profile": name,

                "edge_jump_dZ_FLC": jump_f,
                "edge_jump_dZ_URp": jump_u,

                "edge_idx_FLC": idx_f if idx_f is not None else np.nan,
                "edge_idx_URp": idx_u if idx_u is not None else np.nan,
                "edge_dist_FLC": float(dist[idx_f]) if idx_f is not None else np.nan,
                "edge_dist_URp": float(dist[idx_u]) if idx_u is not None else np.nan,

                "edge_gradmax_FLC": gradmax_f,
                "edge_gradmax_URp": gradmax_u,
                "edge_TVwin_FLC": tvwin_f,
                "edge_TVwin_URp": tvwin_u,
                "edge_meanabs_FLC": meanabs_f,
                "edge_meanabs_URp": meanabs_u,

                "edge_win_m": EDGE_WIN_M,
            })

            # --- Physical fault throw (jump in Z across x=x_f) ---
            fj_t_abs, fj_t_signed, pair_ref, dist_ref = fault_throw_from_field(Z_true, xp, yp, s_prof)
            fj_z1_abs, fj_z1_signed, _, _ = fault_throw_from_field(Z1, xp, yp, s_prof)
            fj_f_abs, fj_f_signed, _, _ = fault_throw_from_field(Z_FLC, xp, yp, s_prof)
            fj_u_abs, fj_u_signed, _, _ = fault_throw_from_field(Z_URp, xp, yp, s_prof)

            i0 = pair_ref[0] if pair_ref else None
            i1 = pair_ref[1] if pair_ref else None
            fault_rows.append({
                "profile": name,
                "fault_jump_abs_Z_TRUE": fj_t_abs,
                "fault_jump_signed_Z_TRUE": fj_t_signed,
                "fault_jump_abs_Z1": fj_z1_abs,
                "fault_jump_signed_Z1": fj_z1_signed,
                "fault_jump_abs_Z_FLC": fj_f_abs,
                "fault_jump_signed_Z_FLC": fj_f_signed,
                "fault_jump_abs_Z_URp": fj_u_abs,
                "fault_jump_signed_Z_URp": fj_u_signed,
                "fault_idx0_ref": i0 if i0 is not None else np.nan,
                "fault_idx1_ref": i1 if i1 is not None else np.nan,
                "fault_dist_ref": dist_ref,
            })

    pd.DataFrame(tv_rows).to_csv(os.path.join(prof_dir, f"profile_TV_summary_{tag}.csv"), index=False)
    pd.DataFrame(edge_rows).to_csv(os.path.join(prof_dir, f"profile_edge_metrics_{tag}.csv"), index=False)
    pd.DataFrame(fault_rows).to_csv(os.path.join(prof_dir, f"profile_fault_metrics_{tag}.csv"), index=False)
    return prof_dir, lines

# =========================
# 保存地图图像（叠加断层线 + 剖面线）
# =========================
def save_img(A, title, fname, cmap=CMAP_FIELD, symmetric=False, overlay=None):
    plt.figure(figsize=(6.2, 5.2))
    if symmetric:
        vmax = np.nanmax(np.abs(A))
        plt.imshow(A, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax)
    else:
        plt.imshow(A, origin="lower", cmap=cmap)
    plt.colorbar()
    # plt.title(title)  # No title needed

    if overlay:
        for it in overlay:
            x0w, y0w, x1w, y1w = it["x0"], it["y0"], it["x1"], it["y1"]
            x0p = (x0w - x0) / dx
            x1p = (x1w - x0) / dx
            y0p = (y0w - y0) / dy
            y1p = (y1w - y0) / dy
            plt.plot([x0p, x1p], [y0p, y1p], it.get("style", "-"), linewidth=2.2)
            if it.get("label", ""):
                plt.text(x0p, y0p, it["label"], fontsize=9, weight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=DPI)
    plt.close()

# =========================
# 主流程
# =========================
Z_FLC, Z_URp = run_FLC_URp(
    band=band_base, side=side_base,
    Rup=Rup, gamma=gamma, lam=lam, H=H,
    kappa=kappa, p=p, beta=beta, feather=feather,
    Z1=Z1
)

mZ1 = eval_on_points(Z1, cad_df, band_base)
mF  = eval_on_points(Z_FLC, cad_df, band_base)
mU  = eval_on_points(Z_URp, cad_df, band_base)

# Calculate ΔZ = Zmethod - Z1 statistics
dZF = eval_dZ(Z_FLC, Z1, cad_df, band_base)
dZU = eval_dZ(Z_URp, Z1, cad_df, band_base)

res = pd.DataFrame([
    {"case": "BASE", "method": "Z1", **mZ1},
    {"case": "BASE", "method": "FLC", **mF, **dZF},
    {"case": "BASE", "method": "UR+", **mU, **dZU},
])
res.to_csv(os.path.join(OUT, "metrics_CAD_BASE.csv"), index=False)

prof_dir, lines = export_profiles_and_plots(Z1, Z_FLC, Z_URp, band_base, side_base, tag="BASE")
print("[OK] profiles + plots ->", prof_dir)

# Create overlay with fault line and 4 profile lines
overlay = []
overlay.append({"x0": x_f, "y0": ys[0], "x1": x_f, "y1": ys[-1], "style": "k--", "label": "fault"})
for name, xa, ya, xb, yb in lines:
    overlay.append({"x0": xa, "y0": ya, "x1": xb, "y1": yb, "style": "w--", "label": name})

# Four interpolation maps with profiles
save_img(Z_true, "Z_true", "Z_true.png", cmap=CMAP_FIELD, overlay=overlay)
save_img(Z1, "Z1 (UK)", "Z1.png", cmap=CMAP_FIELD, overlay=overlay)
save_img(Z_FLC, "Z_FLC", "Z_FLC.png", cmap=CMAP_FIELD, overlay=overlay)
save_img(Z_URp, "Z_URp", "Z_URp.png", cmap=CMAP_FIELD, overlay=overlay)

# Three error maps without profiles
save_img(Z1 - Z_true, "Error: Z1 - Z_true", "E_Z1.png", cmap=CMAP_ERROR, symmetric=True)
save_img(Z_FLC - Z_true, "Error: FLC - Z_true", "E_FLC.png", cmap=CMAP_ERROR, symmetric=True)
save_img(Z_URp - Z_true, "Error: UR+ - Z_true", "E_URp.png", cmap=CMAP_ERROR, symmetric=True)

# Two ΔZ maps (ΔZ = Zmethod - Z1) without profiles
save_img(Z_FLC - Z1, "ΔZ_FLC = Z_FLC - Z1", "dZ_FLC.png", cmap=CMAP_ERROR, symmetric=True)
save_img(Z_URp - Z1, "ΔZ_URp = Z_URp - Z1", "dZ_URp.png", cmap=CMAP_ERROR, symmetric=True)

print("\n=== BASE (CAD) ===")
print("Z1 :", mZ1)
print("FLC:", mF)
print("UR+:", mU)
print("\n=== ΔZ = Zmethod - Z1 ===")
print("ΔZ_FLC: mean={dZ_mean_all:.3f}, std={dZ_std_all:.3f}, max={dZ_max_all:.3f}, min={dZ_min_all:.3f} | IN(mean={dZ_mean_in:.3f},std={dZ_std_in:.3f}) OUT(mean={dZ_mean_out:.3f},std={dZ_std_out:.3f})".format(**dZF))
print("ΔZ_UR+: mean={dZ_mean_all:.3f}, std={dZ_std_all:.3f}, max={dZ_max_all:.3f}, min={dZ_min_all:.3f} | IN(mean={dZ_mean_in:.3f},std={dZ_std_in:.3f}) OUT(mean={dZ_mean_out:.3f},std={dZ_std_out:.3f})".format(**dZU))
print("\n[OK] interpolation maps ->", os.path.join(OUT, "Z_true.png, Z1.png, Z_FLC.png, Z_URp.png"))
print("[OK] error maps ->", os.path.join(OUT, "E_Z1.png, E_FLC.png, E_URp.png"))
print("[OK] ΔZ maps ->", os.path.join(OUT, "dZ_FLC.png, dZ_URp.png"))
print("[OK] profile plots ->", os.path.join(OUT, "profiles_BASE", "plots"))
print("[OK] edge metrics ->", os.path.join(OUT, "profiles_BASE", "profile_edge_metrics_BASE.csv"))
print("[OK] fault metrics ->", os.path.join(OUT, "profiles_BASE", "profile_fault_metrics_BASE.csv"))
