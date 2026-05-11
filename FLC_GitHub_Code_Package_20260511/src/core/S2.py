import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pykrige.uk import UniversalKriging

# ============================================
# Synthetic benchmark (improved "truth"):
# - Fault jump exists (discontinuity at the fault)
# - Displacement decays with distance AND tapers to 0 at band edge (no hard cliff)
# - Methods: Z1 (UK), FLC (hard-cut band), UR+ (feather blending near band edge)
# ============================================

# ============== Output & plotting ==============
OUT = str(Path(__file__).resolve().parents[2] / "results" / "synthetic_S2")
os.makedirs(OUT, exist_ok=True)

CMAP_FIELD = "RdYlBu"   # red-yellow-blue
CMAP_ERROR = "RdYlBu"
DPI = 300


# Edge-window metrics (± meters around reference edge)
EDGE_WIN_M = 100.0
# ============== Grid ==============
nx, ny = 600, 600
dx = dy = 10.0  # m
x0, y0 = 0.0, 0.0
xs = x0 + np.arange(nx) * dx
ys = y0 + np.arange(ny) * dy
X, Y = np.meshgrid(xs, ys)

# ============== Fault & band ==============
x_f = xs[nx // 2]      # vertical fault x = x_f
s = X - x_f            # signed distance to fault (normal coordinate)
side = (s > 0).astype(int)  # 1=downthrown, 0=upthrown (synthetic convention)

Rup = 250.0
gamma = 1.0
Rdn = gamma * Rup
Rsel = np.where(side == 1, Rdn, Rup)  # per-pixel influence radius
band = (np.abs(s) <= Rsel).astype(int)

# ============== Displacement parameters ==============
H = 40.0
lam = 1.0            # lam=1 => upthrown stays, downthrown upshift
kappa = 1.0
p = 2.0
beta = 0.37
feather = 120.0      # m (UR+ blending width)

# ============== "Truth": smooth taper to 0 at band edge ==============
def smoothstep01(u):
    """u in [0,1] -> smooth 0..1 with zero slope at endpoints"""
    u = np.clip(u, 0.0, 1.0)
    return u*u*(3 - 2*u)

def taper_to_edge(s_abs, Rsel):
    """
    1 at fault (s=0), 0 at edge (s=Rsel), C1 continuous.
    """
    u = s_abs / (Rsel + 1e-9)  # 0..1
    return 1.0 - smoothstep01(u)

def build_W_true(s_abs, Rsel, kappa, p):
    """
    distance decay * edge taper (NO hard band mask)
    -> Z_true has NO artificial cliff at band boundary.
    """
    decay = np.exp(- (s_abs / (kappa * Rsel + 1e-9)) ** p)
    taper = taper_to_edge(s_abs, Rsel)
    return decay * taper  # already 0 outside because taper=0 when s_abs>=Rsel

def build_W_flc(band, s_abs, Rsel, kappa, p):
    """
    FLC typical implementation: decay * hard band cut
    -> may create a discontinuity at band boundary.
    """
    return np.exp(- (s_abs / (kappa * Rsel + 1e-9)) ** p) * band

# Background surface
Zbg = (
    0.002 * X - 0.0015 * Y
    + 20 * np.sin(2 * np.pi * X / (nx * dx))
    + 10 * np.cos(2 * np.pi * Y / (ny * dy))
)

W_true = build_W_true(np.abs(s), Rsel, kappa, p)
dZ_true = np.where(side == 1, +lam * H * W_true, -(1 - lam) * H * W_true)
Z_true = Zbg + dZ_true

# ============== Sampling: bore (model) + CAD (validation) ==============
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
bore = sample_points(n_bore, bias_to_band=False, band=band)
cad  = sample_points(n_cad,  bias_to_band=True,  band=band)

bore_df = extract_z(bore, sigma=1.5)
cad_df  = extract_z(cad,  sigma=4.0)

bore_df.to_csv(os.path.join(OUT, "bore_points.csv"), index=False)
cad_df.to_csv(os.path.join(OUT, "cad_points.csv"), index=False)

# ============== UK（泛克里金）构建 Z1 ==============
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
Z1 = uk_grid(bore_df["x"].values, bore_df["y"].values, bore_df["z"].values, xs, ys)

# ============== FLC + UR+ ==============
def run_FLC_URp(band, side, Rsel, lam, H, kappa, p, beta, feather, Z1, s_signed):
    # FLC field
    W = build_W_flc(band, np.abs(s_signed), Rsel, kappa, p)
    Uz = np.where(side == 1, +lam * H * W, -(1 - lam) * H * W)
    Z_FLC = Z1 + beta * Uz

    # UR+ blending weight inside band near the edge
    # dist_to_edge: 0 at edge, increases to Rsel at the fault
    dist_to_edge = np.clip(Rsel - np.abs(s_signed), 0, None) * band

    # smooth feather: 0 at edge -> 1 inside
    t = np.clip(dist_to_edge / (feather + 1e-9), 0.0, 1.0)
    w_b = smoothstep01(t)  # smoother than linear

    Z_URp = (1.0 - w_b) * Z1 + w_b * Z_FLC
    return Z_FLC, Z_URp

Z_FLC, Z_URp = run_FLC_URp(band, side, Rsel, lam, H, kappa, p, beta, feather, Z1, s)

# ============== Metrics ==============
def rmse(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x**2))) if x.size else np.nan

def mae(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(np.abs(x))) if x.size else np.nan

def eval_on_points(Zpred, df, band):
    ix = df["ix"].values
    iy = df["iy"].values
    zt = Z_true[iy, ix]
    zp = Zpred[iy, ix]
    e = zp - zt
    m_in = (band[iy, ix] == 1)
    m_out = (band[iy, ix] == 0)
    return {
        "RMSE_all": rmse(e), "MAE_all": mae(e),
        "RMSE_in": rmse(e[m_in]) if m_in.any() else np.nan,
        "MAE_in": mae(e[m_in]) if m_in.any() else np.nan,
        "RMSE_out": rmse(e[m_out]) if m_out.any() else np.nan,
        "MAE_out": mae(e[m_out]) if m_out.any() else np.nan,
        "n_in": int(m_in.sum()), "n_out": int(m_out.sum()),
    }

def eval_dZ(Zmethod, Z1, df, band):
    """Evaluate ΔZ = Zmethod - Z1 statistics"""
    ix = df["ix"].values
    iy = df["iy"].values
    z_method = Zmethod[iy, ix]
    z1 = Z1[iy, ix]
    dz = z_method - z1
    m_in = (band[iy, ix] == 1)
    m_out = (band[iy, ix] == 0)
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

mZ1 = eval_on_points(Z1, cad_df, band)
mF  = eval_on_points(Z_FLC, cad_df, band)
mU  = eval_on_points(Z_URp, cad_df, band)

# Calculate ΔZ = Zmethod - Z1 statistics
dZF = eval_dZ(Z_FLC, Z1, cad_df, band)
dZU = eval_dZ(Z_URp, Z1, cad_df, band)

pd.DataFrame([
    {"case": "A", "method": "Z1",  **mZ1},
    {"case": "A", "method": "FLC", **mF, **dZF},
    {"case": "A", "method": "UR+", **mU, **dZU},
]).to_csv(os.path.join(OUT, "metrics_CAD_A.csv"), index=False)

print("[CAD] Z1: RMSE={RMSE_all:.3f} MAE={MAE_all:.3f} | IN(RMSE={RMSE_in:.3f},MAE={MAE_in:.3f},n={n_in}) OUT(RMSE={RMSE_out:.3f},MAE={MAE_out:.3f},n={n_out})".format(**mZ1))
print("[CAD] FLC: RMSE={RMSE_all:.3f} MAE={MAE_all:.3f} | IN(RMSE={RMSE_in:.3f},MAE={MAE_in:.3f},n={n_in}) OUT(RMSE={RMSE_out:.3f},MAE={MAE_out:.3f},n={n_out})".format(**mF))
print("[CAD] UR+: RMSE={RMSE_all:.3f} MAE={MAE_all:.3f} | IN(RMSE={RMSE_in:.3f},MAE={MAE_in:.3f},n={n_in}) OUT(RMSE={RMSE_out:.3f},MAE={MAE_out:.3f},n={n_out})".format(**mU))
print("\n=== ΔZ = Zmethod - Z1 ===")
print("ΔZ_FLC: mean={dZ_mean_all:.3f}, std={dZ_std_all:.3f}, max={dZ_max_all:.3f}, min={dZ_min_all:.3f} | IN(mean={dZ_mean_in:.3f},std={dZ_std_in:.3f}) OUT(mean={dZ_mean_out:.3f},std={dZ_std_out:.3f})".format(**dZF))
print("ΔZ_UR+: mean={dZ_mean_all:.3f}, std={dZ_std_all:.3f}, max={dZ_max_all:.3f}, min={dZ_min_all:.3f} | IN(mean={dZ_mean_in:.3f},std={dZ_std_in:.3f}) OUT(mean={dZ_mean_out:.3f},std={dZ_std_out:.3f})".format(**dZU))

# ============== Profiles & plots ==============
def save_img(A, title, fname, cmap, symmetric=False, overlay=None):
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

def sample_profile(xa, ya, xb, yb, n=900):
    """Sample a polyline segment with n points (continuous coordinates)."""
    xp = np.linspace(xa, xb, n)
    yp = np.linspace(ya, yb, n)
    dist = np.sqrt((xp - xp[0])**2 + (yp - yp[0])**2)
    return xp, yp, dist

def bilinear_sample(Z, xp, yp):
    """Bilinear sample a raster Z defined on a regular grid (x0,dx,y0,dy)."""
    Z = np.asarray(Z, float)
    fx = (np.asarray(xp, float) - x0) / dx
    fy = (np.asarray(yp, float) - y0) / dy
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    tx = fx - ix
    ty = fy - iy

    ix = np.clip(ix, 0, Z.shape[1] - 2)
    iy = np.clip(iy, 0, Z.shape[0] - 2)
    tx = np.clip(tx, 0.0, 1.0)
    ty = np.clip(ty, 0.0, 1.0)

    z00 = Z[iy, ix]
    z10 = Z[iy, ix + 1]
    z01 = Z[iy + 1, ix]
    z11 = Z[iy + 1, ix + 1]
    return (1-tx)*(1-ty)*z00 + tx*(1-ty)*z10 + (1-tx)*ty*z01 + tx*ty*z11

def nearest_sample(Z, xp, yp):
    """Nearest-neighbour sample (for categorical rasters like band/side)."""
    fx = ((np.asarray(xp, float) - x0) / dx)
    fy = ((np.asarray(yp, float) - y0) / dy)
    ix = np.clip(np.round(fx).astype(int), 0, Z.shape[1]-1)
    iy = np.clip(np.round(fy).astype(int), 0, Z.shape[0]-1)
    return np.asarray(Z)[iy, ix]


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

    z_minus = float(bilinear_sample(Z, [xc - eps_x], [yc])[0])  # up side (s<0)
    z_plus  = float(bilinear_sample(Z, [xc + eps_x], [yc])[0])  # down side (s>0)
    jump_signed = z_plus - z_minus
    jump_abs = abs(jump_signed)
    dist_ref = float(np.sqrt((xc - xp[0])**2 + (yc - yp[0])**2))
    return jump_abs, jump_signed, (i, i + 1), dist_ref


def compute_edge_jump(dZ, band_vec):
    """
    Find all band boundaries (0<->1 transitions) along a profile and compute the signed jump
        jump = dZ[i] - dZ[i-1]
    at each boundary i (i is the first sample on the new side).
    Select the boundary with the maximum absolute jump.

    Returns:
        jump_abs (float): |jump| at the selected boundary
        jump_signed (float): signed jump at the selected boundary
        edge_idx (int or None): boundary index i
    """
    b = np.asarray(band_vec, int)
    idxs = np.where(b[1:] != b[:-1])[0] + 1  # boundary positions
    if idxs.size == 0:
        return np.nan, np.nan, None

    jump_signed = (dZ[idxs] - dZ[idxs - 1]).astype(float)
    jump_abs = np.abs(jump_signed)

    jmax = int(np.nanargmax(jump_abs))
    edge_idx = int(idxs[jmax])
    return float(jump_abs[jmax]), float(jump_signed[jmax]), edge_idx


def compute_fault_jump(dZ, s_prof):
    """Fault throw across the fault surface along a profile.

    We locate the *nearest* sign-crossing of s_prof (signed distance to fault)
    and compute the signed jump as dZ[i+1] - dZ[i] for the bracketing pair
    (s_i<=0, s_{i+1}>0) or (s_i>=0, s_{i+1}<0). This avoids the common pitfall
    where a sample exactly at s=0 makes the jump appear as 0.

    Returns
    -------
    jump_signed : float
    idx_pair : tuple[int,int] or None
        (i, i+1) indices that bracket the fault crossing.
    """
    s = np.asarray(s_prof, dtype=float)
    dZ = np.asarray(dZ, dtype=float)

    if s.size < 2:
        return np.nan, None

    left_to_right = (s[:-1] <= 0) & (s[1:] > 0)
    right_to_left = (s[:-1] >= 0) & (s[1:] < 0)
    cross = left_to_right | right_to_left
    idxs = np.where(cross)[0]
    if idxs.size == 0:
        return np.nan, None

    # choose the crossing closest to the fault (min |s_i|+|s_{i+1}|)
    score = np.abs(s[idxs]) + np.abs(s[idxs + 1])
    i = int(idxs[np.argmin(score)])
    jump_signed = float(dZ[i + 1] - dZ[i])
    return jump_signed, (i, i + 1)

def total_variation(x):
    x = np.asarray(x, float)
    return float(np.nansum(np.abs(np.diff(x))))

def window_metrics(dZ, dist, idx_ref, win_m):
    """
    Metrics within ±win_m window around a reference edge index:
      - gradmax: max |d(dZ)/ds| within window (s is along-profile distance)
      - tvwin: sum |Δ(dZ)| within window (total variation in the window)
      - meanabs: mean |dZ| within window
    """
    if idx_ref is None or (not np.isfinite(idx_ref)):
        return np.nan, np.nan, np.nan

    idx_ref = int(idx_ref)
    if idx_ref < 0 or idx_ref >= len(dist):
        return np.nan, np.nan, np.nan

    s0 = float(dist[idx_ref])
    m = np.abs(dist - s0) <= float(win_m)
    if np.count_nonzero(m) < 3:
        return np.nan, np.nan, np.nan

    ds = np.asarray(dist[m], float)
    zz = np.asarray(dZ[m], float)

    order = np.argsort(ds)
    ds = ds[order]
    zz = zz[order]

    dd = np.diff(ds)
    dz = np.diff(zz)

    good = dd > 1e-9
    if not np.any(good):
        return np.nan, np.nan, float(np.nanmean(np.abs(zz)))

    gradmax = float(np.nanmax(np.abs(dz[good] / dd[good])))
    tvwin = float(np.nansum(np.abs(dz[good])))
    meanabs = float(np.nanmean(np.abs(zz)))
    return gradmax, tvwin, meanabs

def profile_lines():
    # 4 profiles (2 horizontal, 2 oblique)
    y1 = ys[int(ny*0.35)]
    y2 = ys[int(ny*0.65)]
    return [
        ("H1", xs[0], y1, xs[-1], y1),
        ("H2", xs[0], y2, xs[-1], y2),
        ("L1", xs[int(nx*0.1)], ys[int(ny*0.2)], xs[int(nx*0.9)], ys[int(ny*0.8)]),
        ("L2", xs[int(nx*0.1)], ys[int(ny*0.8)], xs[int(nx*0.9)], ys[int(ny*0.2)]),
    ]

prof_dir = os.path.join(OUT, "profiles_A_v5")
os.makedirs(prof_dir, exist_ok=True)
plot_dir = os.path.join(prof_dir, "plots")
os.makedirs(plot_dir, exist_ok=True)

edge_rows = []
fault_rows = []
tv_rows = []

# Create overlay with fault line and 4 profile lines
overlay = []
overlay.append({"x0": x_f, "y0": ys[0], "x1": x_f, "y1": ys[-1], "style": "k--", "label": "fault"})
for name, xa, ya, xb, yb in profile_lines():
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

for name, xa, ya, xb, yb in profile_lines():
    xp, yp, dist = sample_profile(xa, ya, xb, yb, n=900)

    # Continuous sampling (bilinear) for Z surfaces
    Zt = bilinear_sample(Z_true, xp, yp)
    Zz1 = bilinear_sample(Z1, xp, yp)
    Zf = bilinear_sample(Z_FLC, xp, yp)
    Zu = bilinear_sample(Z_URp, xp, yp)

    # Band is categorical; sample as float then threshold
    b_raw = bilinear_sample(band.astype(float), xp, yp)
    b = (b_raw > 0.5).astype(int)

    # Signed distance to fault along profile (fault is x = x_f)
    s_prof = xp - x_f

    dZ_t = Zt - Zz1
    dZ_f = Zf - Zz1
    dZ_u = Zu - Zz1

    jumpF_abs, jumpF_signed, eidx_f = compute_edge_jump(dZ_f, b)
    jumpU_abs, jumpU_signed, eidx_u = compute_edge_jump(dZ_u, b)

    # Reference edge for fair comparison: use FLC's max-|jump| boundary when available
    eidx_ref = eidx_f if eidx_f is not None else eidx_u

    gradF, tvF, meanabsF = window_metrics(dZ_f, dist, eidx_ref, EDGE_WIN_M)
    gradU, tvU, meanabsU = window_metrics(dZ_u, dist, eidx_ref, EDGE_WIN_M)

    edge_rows.append({
        "profile": name,

        "edge_jump_abs_dZ_FLC": jumpF_abs,
        "edge_jump_signed_dZ_FLC": jumpF_signed,
        "edge_jump_abs_dZ_URp": jumpU_abs,
        "edge_jump_signed_dZ_URp": jumpU_signed,

        "edge_idx_ref": eidx_ref if eidx_ref is not None else np.nan,
        "edge_dist_ref": float(dist[eidx_ref]) if eidx_ref is not None else np.nan,

        "edge_idx_FLC": eidx_f if eidx_f is not None else np.nan,
        "edge_idx_URp": eidx_u if eidx_u is not None else np.nan,
        "edge_dist_FLC": float(dist[eidx_f]) if eidx_f is not None else np.nan,
        "edge_dist_URp": float(dist[eidx_u]) if eidx_u is not None else np.nan,

        "edge_gradmax_FLC": gradF,
        "edge_gradmax_URp": gradU,
        "edge_TVwin_FLC": tvF,
        "edge_TVwin_URp": tvU,
        "edge_meanabs_FLC": meanabsF,
        "edge_meanabs_URp": meanabsU,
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

    m = (b == 1)
    tv_rows.append({
        "profile": name,
        "TV_in_dZ_TRUE": total_variation(dZ_t[m]) if m.any() else np.nan,
        "TV_in_dZ_FLC": total_variation(dZ_f[m]) if m.any() else np.nan,
        "TV_in_dZ_URp": total_variation(dZ_u[m]) if m.any() else np.nan,
        "n_in": int(m.sum()),
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.6), sharex=True)
    ax1.plot(dist, Zt, linewidth=2, linestyle="--", label="Z_true")
    ax1.plot(dist, Zz1, linewidth=2, linestyle="--", label="Z1 (UK)")
    ax1.plot(dist, Zf, linewidth=2, linestyle="--", label="FLC")
    ax1.plot(dist, Zu, linewidth=2, linestyle="--", label="UR+")
    ax1.set_ylabel("Z")
    # ax1.set_title(f"Profile {name}")  # No title needed
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.legend(loc="best", ncol=4, fontsize=9)

    if m.any():
        ax1.axvspan(dist[m].min(), dist[m].max(), alpha=0.12)

    ax2.plot(dist, Zz1 - Zt, linewidth=2, linestyle="--", label="Z1-True")
    ax2.plot(dist, Zf - Zt, linewidth=2, linestyle="--", label="FLC-True")
    ax2.plot(dist, Zu - Zt, linewidth=2, linestyle="--", label="UR+-True")
    ax2.axhline(0, linewidth=1, linestyle=":")
    ax2.set_xlabel("Distance (m)")
    ax2.set_ylabel("Error")
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.legend(loc="best", ncol=3, fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"profile_{name}.png"), dpi=DPI)
    plt.close()

pd.DataFrame(edge_rows).to_csv(os.path.join(prof_dir, "profile_edge_metrics_A_v5.csv"), index=False)
pd.DataFrame(fault_rows).to_csv(os.path.join(prof_dir, "profile_fault_metrics_A_v5.csv"), index=False)
pd.DataFrame(tv_rows).to_csv(os.path.join(prof_dir, "profile_TV_summary_A_v5.csv"), index=False)

print("[OK] outputs ->", OUT)
print("[OK] interpolation maps ->", os.path.join(OUT, "Z_true.png, Z1.png, Z_FLC.png, Z_URp.png"))
print("[OK] error maps ->", os.path.join(OUT, "E_Z1.png, E_FLC.png, E_URp.png"))
print("[OK] ΔZ maps ->", os.path.join(OUT, "dZ_FLC.png, dZ_URp.png"))
print("[OK] profile plots ->", plot_dir)
