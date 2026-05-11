import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 0) 输出目录 & 配色
# =========================
OUT = str(Path(__file__).resolve().parents[2] / "results" / "synthetic_A")
os.makedirs(OUT, exist_ok=True)

CMAP_FIELD = "RdYlBu"   # 红-黄-蓝
CMAP_ERROR = "RdYlBu"
DPI = 220

# =========================
# 1) 网格与坐标
# =========================
nx, ny = 600, 600
dx = dy = 10.0  # m
x0, y0 = 0.0, 0.0
xs = x0 + np.arange(nx) * dx
ys = y0 + np.arange(ny) * dy
X, Y = np.meshgrid(xs, ys)

# =========================
# 2) 断层：直线 x = x_f
#    s>0 设为下盘(1)，s<=0 上盘(0)
# =========================
x_f = xs[nx // 2]
s = X - x_f
side_base = (s > 0).astype(int)

# =========================
# 3) band（影响带）+ 参数
# =========================
Rup = 250.0
gamma = 1.0
Rdn = gamma * Rup
Rsel_base = np.where(side_base == 1, Rdn, Rup)
band_base = (np.abs(s) <= Rsel_base).astype(int)

H = 40.0
lam = 1.0
kappa = 1.0
p = 2.0
beta = 0.37
feather = 120.0  # m

# =========================
# 4) 真值面 Z_true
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

# =========================
# 5) 采样点：钻孔(建模) + CAD(验证)
# =========================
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

n_bore = 70
n_cad = 250
bore = sample_points(n_bore, bias_to_band=False, band=band_base)
cad  = sample_points(n_cad,  bias_to_band=True,  band=band_base)

bore_df = extract_z(bore, sigma=1.5)
cad_df  = extract_z(cad,  sigma=4.0)

bore_df.to_csv(os.path.join(OUT, "bore_points.csv"), index=False)
cad_df.to_csv(os.path.join(OUT, "cad_points.csv"), index=False)

# =========================
# 6) 基线插值 Z1：IDW
# =========================
bx = bore_df["x"].values
by = bore_df["y"].values
bz = bore_df["z"].values

def idw_grid(X, Y, px, py, pz, k=12, power=2.0):
    Z = np.empty_like(X, dtype=float)
    for j in range(Y.shape[0]):
        for i in range(X.shape[1]):
            dx_ = px - X[j, i]
            dy_ = py - Y[j, i]
            d2 = dx_ * dx_ + dy_ * dy_ + 1e-12
            idx = np.argpartition(d2, k)[:k]
            w = 1.0 / (d2[idx] ** (power / 2))
            Z[j, i] = np.sum(w * pz[idx]) / np.sum(w)
    return Z

print("[INFO] building Z1 by IDW ...")
Z1 = idw_grid(X, Y, bx, by, bz, k=12, power=2.0)

# =========================
# 7) 生成 FLC 与 UR+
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
        dist_to_edge = np.clip(Rsel - np.abs(s), 0, None) * band
        w_b = np.clip(dist_to_edge / (feather + 1e-9), 0, 1)

    Z_URp = (1 - w_b) * Z1 + w_b * Z_FLC
    return Z_FLC, Z_URp, W, Uz, w_b

# =========================
# 8) 评价函数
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

def total_variation(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return np.nan
    return float(np.sum(np.abs(np.diff(arr))))

# =========================
# 9) 剖面采样 + 边界跳变 edge_jump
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

def compute_edge_jump(dZ, band_vec):
    """
    在一条剖面线上，band 从 0->1 或 1->0 的所有边界都计算 jump，
    返回 jump 最大的那个边界（更符合“接缝最大处”定义）。
    """
    b = band_vec.astype(int)
    changes = np.where(b[:-1] != b[1:])[0]
    if len(changes) == 0:
        return np.nan, None

    # 所有边界逐个算 jump
    jumps = np.abs(dZ[changes + 1] - dZ[changes]).astype(float)
    jmax_idx = int(np.nanargmax(jumps))
    k = int(changes[jmax_idx])
    jump = float(jumps[jmax_idx])
    return jump, k


def export_profiles(Z1, Z_FLC, Z_URp, band, side, tag):
    prof_dir = os.path.join(OUT, f"profiles_{tag}")
    os.makedirs(prof_dir, exist_ok=True)

    # 关键：竖剖面必须穿断层
    # offset 默认取 0.5*Rup；你要更贴近断层可改成 0.2*Rup
    offset = 0.5 * Rup
    xL = x_f - offset
    xR = x_f + offset

    # 4条：2条横穿断层 + 2条竖穿断层
    lines = [
        ("H1", xs[0], ys[ny//3], xs[-1], ys[ny//3]),
        ("H2", xs[0], ys[2*ny//3], xs[-1], ys[2*ny//3]),
        ("L1", xL, ys[0], xL, ys[-1]),
        ("L2", xR, ys[0], xR, ys[-1]),
    ]

    tv_rows = []
    edge_rows = []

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
            df.to_excel(w, sheet_name=name[:31], index=False)
            
            # Generate line plot for this profile
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
            
            # Top subplot: Z values comparison
            # Use distinct colors, line styles, and markers for each method
            ax1.plot(dist, z_true, color='black', linewidth=3, label='Z_true', 
                   linestyle='-', alpha=0.9, zorder=5)
            ax1.plot(dist, z1, color='#1f77b4', linewidth=2.5, label='Z1 (Baseline)', 
                   linestyle='--', marker='o', markersize=4, markevery=40, 
                   alpha=0.85, zorder=4, markerfacecolor='#1f77b4', markeredgecolor='white', markeredgewidth=0.5)
            ax1.plot(dist, zf, color='#2ca02c', linewidth=2.5, label='FLC', 
                   linestyle='--', marker='s', markersize=4, markevery=40, 
                   alpha=0.85, zorder=3, markerfacecolor='#2ca02c', markeredgecolor='white', markeredgewidth=0.5)
            ax1.plot(dist, zur, color='#d62728', linewidth=2.5, label='UR+', 
                   linestyle='-.', marker='^', markersize=4, markevery=40, 
                   alpha=0.85, zorder=2, markerfacecolor='#d62728', markeredgecolor='white', markeredgewidth=0.5)
            
            # Highlight band region
            band_mask = (b == 1)
            if band_mask.any():
                band_dist = dist[band_mask]
                if len(band_dist) > 0:
                    ax1.axvspan(band_dist.min(), band_dist.max(), alpha=0.2, 
                               color='yellow', label='Band region', zorder=0)
            
            ax1.set_ylabel('Z value', fontsize=12, fontweight='bold')
            ax1.set_title(f'Profile {name} - Z Values Comparison', fontsize=14, fontweight='bold')
            ax1.legend(loc='best', fontsize=10, framealpha=0.95, ncol=2)
            ax1.grid(True, alpha=0.3, linestyle='--')
            
            # Bottom subplot: Error comparison (predicted - true)
            errors_z1 = z1 - z_true
            errors_flc = zf - z_true
            errors_ur = zur - z_true
            
            ax2.plot(dist, errors_z1, color='#1f77b4', linewidth=2, label='Z1 Error', 
                   linestyle='--', marker='o', markersize=3, markevery=40, alpha=0.8, zorder=3)
            ax2.plot(dist, errors_flc, color='#2ca02c', linewidth=2, label='FLC Error', 
                   linestyle='--', marker='s', markersize=3, markevery=40, alpha=0.8, zorder=2)
            ax2.plot(dist, errors_ur, color='#d62728', linewidth=2, label='UR+ Error', 
                   linestyle='-.', marker='^', markersize=3, markevery=40, alpha=0.8, zorder=1)
            ax2.axhline(0, color='black', linestyle=':', linewidth=1.5, alpha=0.5, zorder=0)
            
            if band_mask.any():
                band_dist = dist[band_mask]
                if len(band_dist) > 0:
                    ax2.axvspan(band_dist.min(), band_dist.max(), alpha=0.15, 
                               color='yellow', zorder=0)
            
            ax2.set_xlabel('Distance (m)', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Error (Predicted - True)', fontsize=12, fontweight='bold')
            ax2.set_title('Error Comparison', fontsize=12, fontweight='bold')
            ax2.legend(loc='best', fontsize=10, framealpha=0.95, ncol=3)
            ax2.grid(True, alpha=0.3, linestyle='--')
            
            plt.tight_layout()
            plot_fname = os.path.join(prof_dir, f"profile_{name}_{tag}.png")
            plt.savefig(plot_fname, dpi=DPI, bbox_inches='tight')
            plt.close()

            # TV_in：只在 band==1 上计算
            m = (b == 1)
            tv_rows.append({
                "profile": name,
                "TV_in_dZ_FLC": total_variation(dZ_f[m]),
                "TV_in_dZ_URp": total_variation(dZ_ur[m]),
                "n_in": int(m.sum()),
            })

            # edge_jump：band 边界处的接缝跳变（UR+ 应该更小）
            jump_f, idx_f = compute_edge_jump(dZ_f, b)
            jump_u, idx_u = compute_edge_jump(dZ_ur, b)
            edge_rows.append({
                "profile": name,
                "edge_jump_dZ_FLC": jump_f,
                "edge_jump_dZ_URp": jump_u,
                "edge_idx": idx_f if idx_f is not None else np.nan,
                "edge_dist": float(dist[idx_f]) if idx_f is not None else np.nan,
            })

    pd.DataFrame(tv_rows).to_csv(os.path.join(prof_dir, f"profile_TV_summary_{tag}.csv"), index=False)
    pd.DataFrame(edge_rows).to_csv(os.path.join(prof_dir, f"profile_edge_metrics_{tag}.csv"), index=False)
    return prof_dir, lines

# =========================
# 10) 画图：带 fault + 剖面线显示
# =========================
def save_img(A, title, fname, cmap=CMAP_FIELD, symmetric=False, overlay=None):
    plt.figure(figsize=(6.2, 5.2))
    if symmetric:
        vmax = np.nanmax(np.abs(A))
        plt.imshow(A, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax)
    else:
        plt.imshow(A, origin="lower", cmap=cmap)
    plt.colorbar()
    plt.title(title)

    # overlay: list of dicts {x0,y0,x1,y1,style,label}
    if overlay:
        # First pass: find fault position
        x_fp = None
        for it in overlay:
            if it.get("label") == "fault":
                x_fp = (it["x0"] - x0) / dx
                break
        if x_fp is None:
            # Fallback to global x_f if fault not found in overlay
            x_fp = (x_f - x0) / dx
        
        # Track label positions and processed lines to avoid overlap
        label_positions = []
        processed_lines = {}  # Track (x0, y0, x1, y1) to avoid duplicate labels
        
        for idx, it in enumerate(overlay):
            # world -> pixel coords (imshow uses pixel indices)
            x0w, y0w, x1w, y1w = it["x0"], it["y0"], it["x1"], it["y1"]
            x0p = (x0w - x0) / dx
            x1p = (x1w - x0) / dx
            y0p = (y0w - y0) / dy
            y1p = (y1w - y0) / dy
            plt.plot([x0p, x1p], [y0p, y1p], it.get("style", "-"), linewidth=2.0)

            if "label" in it and it["label"]:
                label = it["label"]
                
                # Check if this is a duplicate line (same coordinates)
                line_key = (round(x0p, 1), round(y0p, 1), round(x1p, 1), round(y1p, 1))
                if line_key in processed_lines:
                    # Skip duplicate label for same line
                    continue
                processed_lines[line_key] = True
                
                # Determine label position based on line type
                is_horizontal = abs(y1p - y0p) < abs(x1p - x0p)
                
                if is_horizontal:
                    # Horizontal line: place label at left end with offset
                    label_x = x0p
                    label_y = y0p
                    ha = 'left'
                    va = 'center'
                    offset_x = 15  # pixels offset from line
                    offset_y = 0
                else:
                    # Vertical line: determine left or right based on x position relative to fault
                    line_x = x0p  # vertical line x position
                    
                    if line_x < x_fp:
                        # Left vertical line (L1): place label on right side of line
                        label_x = x0p
                        label_y = y0p + (y1p - y0p) * 0.25
                        ha = 'left'
                        va = 'center'
                        offset_x = 15
                        offset_y = 0
                    else:
                        # Right vertical line (L2): place label on left side of line
                        label_x = x1p
                        label_y = y0p + (y1p - y0p) * 0.35
                        ha = 'right'
                        va = 'center'
                        offset_x = -15
                        offset_y = 0
                
                # Special handling for fault line
                if label == "fault":
                    label_x = x0p
                    label_y = (y0p + y1p) / 2
                    ha = 'right'
                    va = 'center'
                    offset_x = -20
                    offset_y = 0
                
                # Calculate final label position
                final_x = label_x + offset_x
                final_y = label_y + offset_y
                
                # Check for overlap with existing labels and adjust if needed
                min_dist = 50  # minimum distance in pixels
                max_attempts = 5
                attempt = 0
                overlap = True
                
                while overlap and attempt < max_attempts:
                    overlap = False
                    for prev_x, prev_y in label_positions:
                        dist = np.sqrt((final_x - prev_x)**2 + (final_y - prev_y)**2)
                        if dist < min_dist:
                            overlap = True
                            # Try adjusting position
                            if is_horizontal:
                                offset_y = 25 * (1 if attempt % 2 == 0 else -1) * ((attempt // 2) + 1)
                            else:
                                offset_x = 25 * (1 if attempt % 2 == 0 else -1) * ((attempt // 2) + 1)
                            final_x = label_x + offset_x
                            final_y = label_y + offset_y
                            break
                    attempt += 1
                
                # Add label if no overlap or after max attempts
                label_positions.append((final_x, final_y))
                # Add text with background box for better visibility
                plt.text(final_x, final_y, label, 
                        fontsize=9, weight="bold", ha=ha, va=va,
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                                 edgecolor='black', alpha=0.85, linewidth=1.5))

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=DPI)
    plt.close()

# =========================
# 11) 运行：BASE + 消融
# =========================
cases = [
    ("BASE", dict(
        band=band_base.copy(),
        side=side_base.copy(),
        no_decay=False,
        no_feather=False
    )),
    ("ABL_no_decay", dict(
        band=band_base.copy(),
        side=side_base.copy(),
        no_decay=True,
        no_feather=False
    )),
    ("ABL_no_side", dict(
        band=band_base.copy(),
        side=np.ones_like(side_base),  # 全当下盘
        no_decay=False,
        no_feather=False
    )),
    ("ABL_no_band", dict(
        band=np.ones_like(band_base),
        side=side_base.copy(),
        no_decay=False,
        no_feather=False
    )),
    ("ABL_no_feather", dict(
        band=band_base.copy(),
        side=side_base.copy(),
        no_decay=False,
        no_feather=True
    )),
]

all_rows = []
base_lines = None

for tag, opt in cases:
    band = opt["band"]
    side = opt["side"]

    Z_FLC, Z_URp, W, Uz, w_b = run_FLC_URp(
        band=band, side=side, Rup=Rup, gamma=gamma, lam=lam, H=H,
        kappa=kappa, p=p, beta=beta, feather=feather,
        Z1=Z1,
        no_decay=opt["no_decay"],
        no_feather=opt["no_feather"]
    )

    mZ1 = eval_on_points(Z1, cad_df, band)
    mF  = eval_on_points(Z_FLC, cad_df, band)
    mU  = eval_on_points(Z_URp, cad_df, band)

    all_rows.append({"case": tag, "method": "Z1", **mZ1})
    all_rows.append({"case": tag, "method": "FLC", **mF})
    all_rows.append({"case": tag, "method": "UR+", **mU})

    # BASE 输出图与剖面
    if tag == "BASE":
        prof_dir, lines = export_profiles(Z1, Z_FLC, Z_URp, band, side, tag="BASE")
        base_lines = lines
        print("[OK] profiles ->", prof_dir)

        # overlay: fault + profiles (仅用于插值结果图)
        overlay = []
        # fault line
        overlay.append({"x0": x_f, "y0": ys[0], "x1": x_f, "y1": ys[-1], "style": "k--", "label": "fault"})
        # profile lines
        for name, xa, ya, xb, yb in lines:
            overlay.append({"x0": xa, "y0": ya, "x1": xb, "y1": yb, "style": "w-", "label": name})

        # 真值图（显示剖面线）
        save_img(Z_true, "Z_true", "Z_true.png", cmap=CMAP_FIELD, overlay=overlay)
        
        # 各方法的插值结果图（显示剖面线）
        save_img(Z1, "Z1 Interpolation", "Z1_interpolation.png", cmap=CMAP_FIELD, overlay=overlay)
        save_img(Z_FLC, "FLC Interpolation", "FLC_interpolation.png", cmap=CMAP_FIELD, overlay=overlay)
        save_img(Z_URp, "UR+ Interpolation", "URp_interpolation.png", cmap=CMAP_FIELD, overlay=overlay)
        
        # 误差图（不显示剖面线）
        save_img(Z1 - Z_true, "Error: Z1 - Z_true", "E_Z1.png", cmap=CMAP_ERROR, symmetric=True)
        save_img(Z_FLC - Z_true, "Error: FLC - Z_true", "E_FLC.png", cmap=CMAP_ERROR, symmetric=True)
        save_img(Z_URp - Z_true, "Error: UR+ - Z_true", "E_URp.png", cmap=CMAP_ERROR, symmetric=True)

# 汇总表
res = pd.DataFrame(all_rows)
res.to_csv(os.path.join(OUT, "ablation_metrics_CAD.csv"), index=False)

print("[OK] metrics ->", os.path.join(OUT, "ablation_metrics_CAD.csv"))
print("[OK] interpolation maps ->", os.path.join(OUT, "Z1_interpolation.png, FLC_interpolation.png, URp_interpolation.png"))

# 打印 BASE 方便复制
base = res[res["case"] == "BASE"].copy()
print("\n=== BASE (CAD) ===")
for m in ["Z1", "FLC", "UR+"]:
    r = base[base["method"] == m].iloc[0]
    print(f"{m}: RMSE_all={r.RMSE_all:.3f} MAE_all={r.MAE_all:.3f} | "
          f"IN(RMSE={r.RMSE_in:.3f}, MAE={r.MAE_in:.3f}) OUT(RMSE={r.RMSE_out:.3f}, MAE={r.MAE_out:.3f}) "
          f"| n_in={int(r.n_in)} n_out={int(r.n_out)}")

print("\n[NOTE] BASE profiles edge metrics ->",
      os.path.join(OUT, "profiles_BASE", "profile_edge_metrics_BASE.csv"))
