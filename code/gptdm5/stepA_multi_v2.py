# -*- coding: utf-8 -*-
"""
stepA_fixed_like_original.py
写死路径、算法与 stepA_multi.py 对齐（SR_CONST=0.25, alpha0=0.8, alpha1=0.6, gamma=0.5, r_min=5）

输入（你提供）：
- 中心线：C:\\Users\\wangrong\\Desktop\\Interpolation\\数据\\研究区数据\\断层中心线.shp
- 点：    C:\\Users\\wangrong\\Desktop\\Interpolation\\数据\\研究区数据\\along-strike.shp

输出：
- C:\\Users\\wangrong\\Desktop\\Interpolation\\结果\\stepAmu\\
  <fault_id>_points_sided.csv
  <fault_id>_alongstrike.csv
  all_faultsindex.csv
"""

import os, re
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString, MultiLineString

# ============ 写死路径 ============
CENTERLINE_SHP = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\断层中心线.shp"
POINTS_SHP     = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\along-strike.shp"
OUT_DIR        = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepAmu"

# ============ 字段（与 stepA_multi.py 对齐） ============
H_col       = "disp"                # 垂直投掷量 H（米）
dip_cols    = ["dip","倾角"]        # 倾角（度）
dipdir_cols = ["dipdir","倾向"]     # 倾向（方位角或16风向）
SR_col      = "SR"                  # 可选
R_col       = "R"                   # 可选：点上的影响带半宽
updown_col  = "updown"              # 可选：上盘=1，下盘=0
x_col, y_col = "X", "Y"             # 你已确认 X/Y

# ============ 缺省经验参数（与 stepA_multi.py 对齐） ============
SR_CONST = 0.25
alpha0, alpha1 = 0.8, 0.6
gamma = 0.5
r_min = 5.0
DS_ALONG = 10.0
deg2rad = np.pi/180.0

COMPASS = {
    "N":0,"NNE":22.5,"NE":45,"ENE":67.5,"E":90,"ESE":112.5,"SE":135,"SSE":157.5,
    "S":180,"SSW":202.5,"SW":225,"WSW":247.5,"W":270,"WNW":292.5,"NW":315,"NNW":337.5,
    "北":0,"北北东":22.5,"东北":45,"东东北":67.5,"东":90,"东东南":112.5,"东南":135,"南东南":157.5,
    "南":180,"南南西":202.5,"西南":225,"西南西":247.5,"西":270,"西北西":292.5,"西北":315,"北北西":337.5
}

def ensure_linestring(geom):
    if isinstance(geom, LineString): return geom
    if isinstance(geom, MultiLineString):
        # 拼成一条（与原 stepA_multi.py 类似做法）
        pts=[]; [pts.extend(list(ln.coords)) for ln in geom.geoms]
        return LineString(pts)
    raise ValueError("中心线必须是 LineString/MultiLineString")

def parse_dipdir_val(v):
    if v is None: return np.nan
    if isinstance(v, (int,float,np.integer,np.floating)):
        if np.isfinite(v): return float(v) % 360.0
        return np.nan
    s=str(v).strip()
    if s=="": return np.nan
    sU=s.upper().replace("°","")
    if sU in COMPASS: return float(COMPASS[sU])
    try:
        return float(sU) % 360.0
    except Exception:
        return np.nan

def pick_first(cols, candidates):
    for c in candidates:
        if c in cols: return c
    return None

def project_s(xy, line: LineString):
    out = np.empty((xy.shape[0],), dtype="float64")
    for i in range(xy.shape[0]):
        out[i] = float(line.project(Point(float(xy[i,0]), float(xy[i,1]))))
    return out

def sample_on_line(line: LineString, s):
    s = np.asarray(s, float)
    xs = np.empty_like(s)
    ys = np.empty_like(s)
    for i, si in enumerate(s):
        p = line.interpolate(float(si))
        xs[i]=p.x; ys[i]=p.y
    return xs, ys

def spline_fit(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y)
    x=x[m]; y=y[m]
    if len(x)<2:
        return lambda q: np.full_like(np.asarray(q,float), np.nan, dtype="float64")
    idx=np.argsort(x); x=x[idx]; y=y[idx]
    try:
        from scipy.interpolate import UnivariateSpline
        sp=UnivariateSpline(x,y,s=0)
        return lambda q: sp(np.asarray(q,float))
    except Exception:
        return lambda q: np.interp(np.asarray(q,float), x, y)

def spline_fit_circular(x, ang_deg):
    x=np.asarray(x,float); a=np.asarray(ang_deg,float)
    m=np.isfinite(x)&np.isfinite(a)
    x=x[m]; a=a[m]
    if len(x)<2:
        return lambda q: np.full_like(np.asarray(q,float), np.nan, dtype="float64")
    rad=a*deg2rad
    fc=spline_fit(x, np.cos(rad))
    fs=spline_fit(x, np.sin(rad))
    def f(q):
        q=np.asarray(q,float)
        cc=fc(q); ss=fs(q)
        return (np.degrees(np.arctan2(ss,cc))+360.0)%360.0
    return f

def pick_fault_id_field(g_lines, g_pts):
    cols_l=set(map(str,g_lines.columns))
    cols_p=set(map(str,g_pts.columns))
    inter=cols_l & cols_p
    preferred=["fault_id","FAULT_ID","name","NAME","Fault","FAULT","FID","fid","Id","ID","断层名","断层编号"]
    for c in preferred:
        if c in inter: return c
    for c in sorted(inter):
        if re.search(r"(fault|name|断层|编号|id)", c, re.IGNORECASE):
            return c
    return None

def assign_points_by_nearest(g_pts, g_lines):
    try:
        joined = gpd.sjoin_nearest(
            g_pts, g_lines[["geometry"]].reset_index().rename(columns={"index":"fault_idx"}),
            how="left", distance_col="dist_to_fault"
        )
        return joined["fault_idx"].to_numpy(), joined["dist_to_fault"].to_numpy()
    except Exception:
        fault_idxs=np.full((len(g_pts),), -1, dtype=int)
        dists=np.full((len(g_pts),), np.nan, dtype=float)
        lines=[ensure_linestring(g) for g in g_lines.geometry]
        for i,p in enumerate(g_pts.geometry):
            best_j=-1; best_d=1e30
            for j,ln in enumerate(lines):
                d=float(ln.distance(p))
                if d<best_d: best_d=d; best_j=j
            fault_idxs[i]=best_j; dists[i]=best_d
        return fault_idxs, dists

def read_shapefile_safe(filepath):
    """处理 fiona 版本兼容性问题"""
    try:
        return gpd.read_file(filepath)
    except AttributeError as e:
        if "fiona" in str(e) and "path" in str(e):
            try:
                import fiona
                from shapely.geometry import shape
                features=[]
                with fiona.open(filepath) as src:
                    for f in src:
                        features.append({"geometry":shape(f["geometry"]), **f["properties"]})
                if not features: return gpd.GeoDataFrame()
                gdf=gpd.GeoDataFrame(features)
                with fiona.open(filepath) as src:
                    if src.crs: gdf.crs=src.crs
                return gdf
            except ImportError:
                raise ImportError("fiona 模块不可用，请安装: pip install fiona")
            except Exception as fe:
                raise RuntimeError(f"读取 shapefile 失败（geopandas 和 fiona 都失败）。原始错误: {e}, 回退错误: {fe}")
        raise

def run_one_fault(fault_id, line_geom, pts_df):
    line=ensure_linestring(line_geom)
    L=float(line.length)
    if L<=0: raise ValueError(f"{fault_id}: 中心线长度为0")

    dip_col=pick_first(pts_df.columns, dip_cols)
    if dip_col is None:
        raise ValueError(f"{fault_id}: 缺少 dip/倾角 字段")

    dipdir_col=pick_first(pts_df.columns, dipdir_cols)

    for f in [x_col,y_col,H_col,dip_col]:
        if f not in pts_df.columns:
            raise ValueError(f"{fault_id}: 点缺少字段 {f}")

    x=pts_df[x_col].astype(float).to_numpy()
    y=pts_df[y_col].astype(float).to_numpy()
    H=pts_df[H_col].astype(float).to_numpy()
    dip=np.clip(pts_df[dip_col].astype(float).to_numpy(), 0.5, 89.5)

    SR = pts_df[SR_col].astype(float).to_numpy() if SR_col in pts_df.columns else np.full_like(H, SR_CONST, float)
    Rpt = pts_df[R_col].astype(float).to_numpy() if R_col in pts_df.columns else np.full_like(H, np.nan, float)
    updown = pts_df[updown_col].astype(float).to_numpy() if updown_col in pts_df.columns else np.full_like(H, np.nan, float)

    if dipdir_col:
        dipdir_raw = pts_df[dipdir_col].values
        dipdir_deg = np.array([parse_dipdir_val(v) for v in dipdir_raw], dtype=float)
    else:
        dipdir_raw = np.array([np.nan]*len(H))
        dipdir_deg = np.full_like(H, np.nan, float)

    # 投影里程 s
    s_pts=project_s(np.c_[x,y], line)

    # 输出 points_sided
    df_pts_out=pd.DataFrame({
        "fault_id":fault_id,
        "X":x,"Y":y,"s":s_pts,
        "H":H,"dip":dip,
        "dipdir":dipdir_raw,"dipdir_deg":dipdir_deg,
        "SR":SR,"R_point":Rpt,
        "updown":updown
    })
    pts_csv=os.path.join(OUT_DIR, f"{fault_id}_points_sided.csv")
    df_pts_out.to_csv(pts_csv, index=False, encoding="utf-8-sig")

    # 沿线 strike（dipdir 兜底）
    n_strike=max(2, int(L//DS_ALONG)+1)
    s_strike=np.linspace(0.0, L, n_strike)
    xs,ys=sample_on_line(line, s_strike)
    dx=np.gradient(xs, s_strike, edge_order=1)
    dy=np.gradient(ys, s_strike, edge_order=1)
    strike_deg=(np.degrees(np.arctan2(dx,dy))+360.0)%360.0

    fH=spline_fit(s_pts, H)
    fdip=spline_fit(s_pts, dip)
    fSR=spline_fit(s_pts, SR)
    fRpt=spline_fit(s_pts, Rpt)

    if np.isfinite(dipdir_deg).sum()>=2:
        fdir=spline_fit_circular(s_pts, dipdir_deg)
        dipdir_src="point_interp"
    else:
        def fdir(q):
            q=np.asarray(q,float)
            idx=np.clip(np.searchsorted(s_strike,q),1,len(s_strike)-1)
            l=s_strike[idx-1]; r=s_strike[idx]
            w=np.where(r-l>0, (q-l)/(r-l), 0.0)
            st=(1-w)*strike_deg[idx-1]+w*strike_deg[idx]
            return (st+90.0)%360.0
        dipdir_src="fallback_strike_plus_90"

    # 沿走向采样
    n=max(2, int(L//DS_ALONG)+1)
    s=np.linspace(0.0, L, n)
    x_s,y_s=sample_on_line(line, s)

    Hs=fH(s)
    dips=np.clip(fdip(s), 0.5, 89.5)
    SRs=fSR(s)
    Rpts=fRpt(s)
    dipdir_s=fdir(s)

    # === R 计算（与原 stepA_multi.py 一致）===
    D = Hs / np.maximum(np.sin(dips*deg2rad), 1e-2)
    Rup = np.fmax((alpha0 + alpha1*SRs) * D, r_min)
    if np.isfinite(Rpts).sum()>0:
        Rup = np.fmax(Rup, np.nan_to_num(Rpts, nan=-np.inf))
    Rdn = gamma * Rup

    df_along=pd.DataFrame({
        "fault_id":fault_id,
        "s":s,"x_s":x_s,"y_s":y_s,
        "H":Hs,"dip":dips,
        "dipdir":dipdir_s,"dipdir_src":dipdir_src,
        "SR":SRs,"D":D,
        "R_point_interp":Rpts,
        "R_up":Rup,"R_dn":Rdn
    })
    along_csv=os.path.join(OUT_DIR, f"{fault_id}_alongstrike.csv")
    df_along.to_csv(along_csv, index=False, encoding="utf-8-sig")

    return {
        "fault_id":fault_id,
        "L_m":L,
        "n_points":int(len(df_pts_out)),
        "n_along":int(len(df_along)),
        "H_min":float(np.nanmin(Hs)),
        "H_med":float(np.nanmedian(Hs)),
        "H_max":float(np.nanmax(Hs)),
        "Rup_med":float(np.nanmedian(Rup)),
        "Rdn_med":float(np.nanmedian(Rdn)),
        "dipdir_src":dipdir_src,
        "points_csv":pts_csv,
        "along_csv":along_csv,
        "alpha0":float(alpha0),
        "alpha1":float(alpha1),
        "gamma":float(gamma),
        "r_min":float(r_min),
        "SR_CONST":float(SR_CONST),
    }

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    g_lines=read_shapefile_safe(CENTERLINE_SHP)
    g_pts=read_shapefile_safe(POINTS_SHP)
    if g_lines.empty: raise SystemExit("中心线 shp 为空")
    if g_pts.empty: raise SystemExit("点 shp 为空")

    if g_lines.crs and g_pts.crs and g_lines.crs != g_pts.crs:
        g_pts=g_pts.to_crs(g_lines.crs)

    if g_pts.geometry is None or g_pts.geometry.is_empty.all():
        g_pts=g_pts.copy()
        g_pts["geometry"]=[Point(float(x),float(y)) for x,y in zip(g_pts[x_col], g_pts[y_col])]
        g_pts.set_geometry("geometry", inplace=True)

    key = pick_fault_id_field(g_lines, g_pts)
    use_spatial = (key is None)

    if not use_spatial:
        print(f"[INFO] 用字段关联断层：{key}")
        g_lines["_fid_"]=g_lines[key].astype(str)
        g_pts["_fid_"]=g_pts[key].astype(str)
    else:
        print("[WARN] 没共同断层字段，使用‘最近中心线’分配点到断层（建议后续加 fault_id 字段更严谨）")
        idxs, dists = assign_points_by_nearest(g_pts, g_lines)
        g_pts["_fault_idx_"]=idxs
        g_pts["_dist_"]=dists
        g_lines["_fault_idx_"]=np.arange(len(g_lines), dtype=int)

    rows=[]
    for i,row in g_lines.reset_index(drop=True).iterrows():
        if use_spatial:
            fault_id=str(row["_fault_idx_"])
            pts_sub=g_pts[g_pts["_fault_idx_"]==int(row["_fault_idx_"])].copy()
        else:
            fault_id=str(row["_fid_"])
            pts_sub=g_pts[g_pts["_fid_"]==str(row["_fid_"])].copy()

        if pts_sub.empty:
            print(f"[WARN] 断层 {fault_id}: 没有匹配点，跳过")
            continue

        print(f"[INFO] 处理断层 {fault_id}: 点数={len(pts_sub)}")
        info=run_one_fault(fault_id, row.geometry, pts_sub)
        rows.append(info)

    if not rows:
        raise SystemExit("没有成功处理任何断层（点无法匹配或字段缺失）")

    df=pd.DataFrame(rows)
    out_index=os.path.join(OUT_DIR, "all_faultsindex.csv")
    df.to_csv(out_index, index=False, encoding="utf-8-sig")
    print("\n[OK] StepA 完成：", out_index)
    print("    目录：", OUT_DIR)
    print("    已输出：*_points_sided.csv  *_alongstrike.csv")

if __name__=="__main__":
    main()
