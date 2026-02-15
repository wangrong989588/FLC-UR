# -*- coding: utf-8 -*-
"""
StepB_fix_align_calibrated.py
目的：
- 读取 StepA 输出：*_alongstrike.csv + *_points_sided.csv（含 updown）
- 对每条断层：用 updown 点“投票校准” dipdir 侧是否为上盘（全线一致）
- 生成多断层位移场：Uz.tif + band_mask.tif + per_fault_stats.csv
  (Ux/Uy 输出为 0，保持接口完整)

关键点：
- 解决你之前的致命问题：同一条断层局部翻面/延长线切割研究区
  -> 使用 endcap（端帽距离）+ 上盘侧校准（agree_rate）
"""

import os, glob, math
import numpy as np
import pandas as pd

import rasterio
from rasterio.enums import Resampling

try:
    from scipy.spatial import cKDTree
except Exception as e:
    raise SystemExit("需要 scipy（cKDTree）。请在 gmawr 环境安装：pip install scipy") from e


# =========================
# 写死路径（按你给的）
# =========================
REF_TIF    = r"C:\Users\wangrong\Desktop\Interpolation\数据\研究区数据\Z1.tif"
STEP_A_DIR = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepAmu"
OUT_DIR    = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib"

# 组合策略：maxstrength（你说你选这个）
COMBINE_MODE = "maxstrength"  # 可选: "maxstrength"（推荐）/"sum"
# 位移分配：lambda_dn=下盘承担比例（0~1）
LAMBDA_DN = 0.50  # 先默认 0.5（±H/2）。后面我们可以做 lambda sweep。

# 速度/内存：分块处理
BLOCK_ROWS = 256

# 输出 nodata
NODATA_FLOAT = -9999.0

# =========================
# 小工具
# =========================
deg2rad = np.pi / 180.0

def azimuth_to_unitvec(dipdir_deg: np.ndarray):
    """
    dipdir_deg: 0°=北, 90°=东
    返回 (dx, dy) 单位向量（x东, y北）
    """
    a = np.asarray(dipdir_deg, float) * deg2rad
    dx = np.sin(a)
    dy = np.cos(a)
    return dx, dy

def safe_read_csv(path):
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return pd.read_csv(path)

def list_fault_ids(step_a_dir):
    along = glob.glob(os.path.join(step_a_dir, "*_alongstrike.csv"))
    ids = []
    for p in along:
        base = os.path.basename(p)
        fid = base.replace("_alongstrike.csv", "")
        ids.append(fid)
    return sorted(ids)

def build_end_tangent(xs, ys):
    """
    用前两个点/后两个点估计端点切向（单位向量）
    """
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if len(xs) < 2:
        return (1.0, 0.0), (1.0, 0.0)

    # start tangent
    vx0 = xs[1] - xs[0]
    vy0 = ys[1] - ys[0]
    n0 = math.hypot(vx0, vy0) or 1.0
    t0 = (vx0 / n0, vy0 / n0)

    # end tangent
    vx1 = xs[-1] - xs[-2]
    vy1 = ys[-1] - ys[-2]
    n1 = math.hypot(vx1, vy1) or 1.0
    t1 = (vx1 / n1, vy1 / n1)

    return t0, t1

def compute_normal_for_sample(tx, ty, dipdir_deg):
    """
    给定切向 t=(tx,ty) 与 dipdir 方向，构造“朝 dipdir 一侧”的法向 n
    这里我们先取左法向 nL = (-ty, tx)，若 dot(nL, dipvec) <0 则取 n=-nL
    """
    dip_dx, dip_dy = azimuth_to_unitvec(dipdir_deg)
    nLx = -ty
    nLy = tx
    # dot
    dot = nLx * dip_dx + nLy * dip_dy
    flip = dot < 0
    nx = np.where(flip, -nLx, nLx)
    ny = np.where(flip, -nLy, nLy)
    # 归一化
    nn = np.hypot(nx, ny)
    nn = np.where(nn > 0, nn, 1.0)
    return nx / nn, ny / nn

def win_mask_strength(d, R):
    """
    强度：越靠近断层越强。这里用线性衰减 strength = max(0, 1 - d/R)
    """
    R = np.maximum(R, 1e-6)
    s = 1.0 - (d / R)
    return np.clip(s, 0.0, 1.0)

# =========================
# 读取并构建每条断层的“查询结构”
# =========================
class FaultModel:
    def __init__(self, fault_id, along_csv, points_csv):
        self.fault_id = fault_id
        self.along_csv = along_csv
        self.points_csv = points_csv

        along = safe_read_csv(along_csv)
        pts   = safe_read_csv(points_csv)

        # along 必需列
        need_along = ["x_s", "y_s", "H", "R_up", "R_dn", "dipdir"]
        for c in need_along:
            if c not in along.columns:
                raise ValueError(f"{fault_id}: alongstrike 缺少列 {c} in {along_csv}")

        # points 必需列
        if "updown" not in pts.columns:
            raise ValueError(f"{fault_id}: points_sided 缺少 updown 列（必须用来校准）: {points_csv}")
        if "X" not in pts.columns or "Y" not in pts.columns:
            raise ValueError(f"{fault_id}: points_sided 缺少 X/Y 列: {points_csv}")

        self.along = along
        self.pts = pts

        xs = along["x_s"].astype(float).to_numpy()
        ys = along["y_s"].astype(float).to_numpy()
        self.xs = xs
        self.ys = ys
        self.H  = along["H"].astype(float).to_numpy()
        self.Rup = along["R_up"].astype(float).to_numpy()
        self.Rdn = along["R_dn"].astype(float).to_numpy()

        dipdir = along["dipdir"].astype(float).to_numpy()
        self.dipdir = dipdir

        # 计算局部切向（用梯度）
        tx = np.gradient(xs)
        ty = np.gradient(ys)
        tn = np.hypot(tx, ty)
        tn = np.where(tn > 0, tn, 1.0)
        tx = tx / tn
        ty = ty / tn
        self.tx = tx
        self.ty = ty

        # 构造“朝 dipdir 一侧”的法向
        nx, ny = compute_normal_for_sample(tx, ty, dipdir)
        self.nx = nx
        self.ny = ny

        # KDTree：按 along 样点最近邻
        self.kdt = cKDTree(np.c_[xs, ys])

        # 端点/端帽参数
        self.L_est = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
        self.t_start, self.t_end = build_end_tangent(xs, ys)
        self.p_start = (xs[0], ys[0])
        self.p_end   = (xs[-1], ys[-1])

        # --- 用 updown 点投票校准：dipdir侧是否为上盘 ---
        self.dip_side_is_up, self.agree_rate = self._calibrate_with_updown()

    def _query_samples(self, X, Y):
        """
        返回最近 along 样点索引 idx，以及到该样点的欧氏距离 dist
        """
        dist, idx = self.kdt.query(np.c_[X, Y], k=1)
        return idx.astype(int), dist.astype(float)

    def _signed_distance(self, X, Y, idx):
        """
        用最近样点的法向计算 signed distance: sd = (p - p0)·n
        """
        dx = X - self.xs[idx]
        dy = Y - self.ys[idx]
        sd = dx * self.nx[idx] + dy * self.ny[idx]
        return sd

    def _endcap_distance(self, X, Y, idx, sd):
        """
        端帽距离：当像元“超出断层端点外侧”时，距离应按到端点的径向距离增长，
        避免延长线切割研究区。
        返回 d_cap（用于 mask），以及一个 flag 表示是否处在端帽区。
        """
        # 默认：在线内，d = |sd|
        d = np.abs(sd)
        in_cap = np.zeros_like(d, dtype=bool)

        # start cap：用端点切向判断是否在端点外侧
        tx0, ty0 = self.t_start
        x0, y0 = self.p_start
        ax0 = (X - x0) * tx0 + (Y - y0) * ty0  # 沿切向距离
        mask0 = ax0 < 0  # 在起点外侧
        if np.any(mask0):
            de = np.hypot(X[mask0] - x0, Y[mask0] - y0)
            d[mask0] = de
            in_cap[mask0] = True

        # end cap
        tx1, ty1 = self.t_end
        x1, y1 = self.p_end
        ax1 = (X - x1) * tx1 + (Y - y1) * ty1
        mask1 = ax1 > 0  # 在终点外侧
        if np.any(mask1):
            de = np.hypot(X[mask1] - x1, Y[mask1] - y1)
            d[mask1] = de
            in_cap[mask1] = True

        return d, in_cap

    def _calibrate_with_updown(self):
        """
        对 points_sided 中的点：
        - 计算该点的 dip_side（sd>=0 表示 dipdir侧）
        - 看 updown==1 的点有多少落在 dip_side==1
        若多数 updown==1 落在 dip_side==1，则 dip_side_is_up=True
        agree_rate：校准后的整体一致率
        """
        pts = self.pts
        Xp = pts["X"].astype(float).to_numpy()
        Yp = pts["Y"].astype(float).to_numpy()

        up = pts["updown"].to_numpy()
        # 只保留 0/1
        m = np.isfinite(up)
        up = up[m].astype(int)
        Xp = Xp[m]; Yp = Yp[m]
        if len(up) < 5:
            # 点太少就不可靠，默认 dip_side 是上盘（但会在 stats 里提示）
            return True, 0.0

        idx, _ = self._query_samples(Xp, Yp)
        sd = self._signed_distance(Xp, Yp, idx)
        dip_side = (sd >= 0).astype(int)

        # 统计：up==1 在 dip_side==1 的比例
        mask_up = (up == 1)
        if mask_up.sum() == 0:
            return True, 0.0

        p = (dip_side[mask_up] == 1).mean()
        dip_side_is_up = (p >= 0.5)

        # 计算一致率：若 dip_side_is_up=True，则预测 up_pred = dip_side；否则 up_pred = 1-dip_side
        up_pred = dip_side if dip_side_is_up else (1 - dip_side)
        agree = (up_pred == up).mean()

        return dip_side_is_up, float(agree)

    def eval_on_grid(self, X, Y):
        """
        对给定的一堆点（同一块栅格像元坐标）计算：
        - band_mask (bool)
        - strength (0~1)
        - Uz_candidate (float)
        """
        idx, _ = self._query_samples(X, Y)
        sd = self._signed_distance(X, Y, idx)          # signed dist to dipdir side normal
        d_cap, _ = self._endcap_distance(X, Y, idx, sd)  # endcap-corrected distance

        dip_side = (sd >= 0)  # True 表示 dipdir 侧
        # 映射成 up_side / dn_side
        if self.dip_side_is_up:
            up_side = dip_side
        else:
            up_side = ~dip_side
        dn_side = ~up_side

        # 选对应影响半宽
        R_side = np.where(up_side, self.Rup[idx], self.Rdn[idx])

        # mask
        band = d_cap <= R_side

        # 强度
        strength = win_mask_strength(d_cap, R_side)

        # 位移分配：上盘向下（负），下盘向上（正），确保跨断层跳跃为 H
        H = self.H[idx]
        Uz = np.zeros_like(H, dtype=float)
        # dn: +lambda*H , up: -(1-lambda)*H
        Uz = np.where(dn_side, +LAMBDA_DN * H, Uz)
        Uz = np.where(up_side, -(1.0 - LAMBDA_DN) * H, Uz)

        # 只在 band 内起作用
        Uz = np.where(band, Uz * strength, 0.0)

        return band, strength, Uz


# =========================
# 主程序
# =========================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) 找到所有断层的输入
    fids = list_fault_ids(STEP_A_DIR)
    if not fids:
        raise SystemExit(f"在 {STEP_A_DIR} 没找到 *_alongstrike.csv。请确认 StepA 输出目录。")

    faults = []
    for fid in fids:
        along = os.path.join(STEP_A_DIR, f"{fid}_alongstrike.csv")
        pts   = os.path.join(STEP_A_DIR, f"{fid}_points_sided.csv")
        if not os.path.exists(pts):
            print(f"[WARN] {fid}: 缺少 points_sided（无法校准），跳过：{pts}")
            continue
        try:
            fm = FaultModel(fid, along, pts)
            faults.append(fm)
        except Exception as e:
            print(f"[WARN] {fid}: 读取/构建失败，跳过。原因：{e}")

    if not faults:
        raise SystemExit("没有任何断层成功构建（可能 points_sided 缺失或字段不全）。")

    # 2) 输出每条断层校准统计
    stats = []
    for fm in faults:
        stats.append({
            "fault_id": fm.fault_id,
            "dip_side_is_up": fm.dip_side_is_up,
            "agree_rate": fm.agree_rate,
            "n_points": int(len(fm.pts)),
            "n_along": int(len(fm.along)),
            "H_max": float(np.nanmax(fm.H)),
            "Rup_med": float(np.nanmedian(fm.Rup)),
            "Rdn_med": float(np.nanmedian(fm.Rdn)),
        })
    df_stats = pd.DataFrame(stats).sort_values("agree_rate", ascending=True)
    stats_csv = os.path.join(OUT_DIR, "per_fault_stats.csv")
    df_stats.to_csv(stats_csv, index=False, encoding="utf-8-sig")

    print("[INFO] faults loaded:", len(faults))
    print("[OK] per_fault_stats.csv ->", stats_csv)
    print("[INFO] 你需要重点看 agree_rate：越接近 1 越好；如果有很多 <0.8，说明 updown 点或点-线匹配有问题")

    # 3) 打开参考栅格
    with rasterio.open(REF_TIF) as ref:
        prof = ref.profile.copy()
        H, W = ref.height, ref.width
        transform = ref.transform

    # 输出 profile
    out_prof = prof.copy()
    out_prof.update(
        dtype="float32",
        count=1,
        compress="lzw",
        nodata=NODATA_FLOAT
    )
    mask_prof = prof.copy()
    mask_prof.update(
        dtype="uint8",
        count=1,
        compress="lzw",
        nodata=0
    )

    uz_path = os.path.join(OUT_DIR, "Uz.tif")
    ux_path = os.path.join(OUT_DIR, "Ux.tif")
    uy_path = os.path.join(OUT_DIR, "Uy.tif")
    band_path = os.path.join(OUT_DIR, "band_mask.tif")

    # 4) 分块计算 Uz & mask
    with rasterio.open(uz_path, "w", **out_prof) as ds_uz, \
         rasterio.open(ux_path, "w", **out_prof) as ds_ux, \
         rasterio.open(uy_path, "w", **out_prof) as ds_uy, \
         rasterio.open(band_path, "w", **mask_prof) as ds_band:

        # Ux/Uy 暂时为 0（保持接口）
        zero_block = None

        for r0 in range(0, H, BLOCK_ROWS):
            r1 = min(H, r0 + BLOCK_ROWS)
            rr = np.arange(r0, r1)
            cc = np.arange(0, W)
            C, R = np.meshgrid(cc, rr)
            X = transform.c + (C + 0.5) * transform.a + (R + 0.5) * transform.b
            Y = transform.f + (C + 0.5) * transform.d + (R + 0.5) * transform.e
            Xf = X.reshape(-1).astype(float)
            Yf = Y.reshape(-1).astype(float)

            # 初始化
            if COMBINE_MODE == "sum":
                Uz_all = np.zeros_like(Xf, dtype=float)
                Str_all = np.zeros_like(Xf, dtype=float)
            else:
                Uz_all = np.zeros_like(Xf, dtype=float)
                Str_all = np.zeros_like(Xf, dtype=float)  # best strength

            band_any = np.zeros_like(Xf, dtype=bool)

            for fm in faults:
                band, strength, Uz = fm.eval_on_grid(Xf, Yf)
                band_any |= band

                if COMBINE_MODE == "sum":
                    Uz_all += Uz
                    Str_all += strength
                else:
                    # maxstrength：用 strength 选最大者
                    better = strength > Str_all
                    Uz_all = np.where(better, Uz, Uz_all)
                    Str_all = np.where(better, strength, Str_all)

            Uz_block = Uz_all.reshape((r1 - r0, W)).astype("float32")
            band_block = band_any.reshape((r1 - r0, W)).astype("uint8") * 1

            if zero_block is None or zero_block.shape != Uz_block.shape:
                zero_block = np.zeros_like(Uz_block, dtype="float32")

            ds_uz.write(Uz_block, 1, window=((r0, r1), (0, W)))
            ds_ux.write(zero_block, 1, window=((r0, r1), (0, W)))
            ds_uy.write(zero_block, 1, window=((r0, r1), (0, W)))
            ds_band.write(band_block, 1, window=((r0, r1), (0, W)))

            if (r0 // BLOCK_ROWS) % 10 == 0:
                print(f"[INFO] rows {r0}-{r1} done")

    print("\n[OK] StepB calibrated finished")
    print("[OK] Uz  :", uz_path)
    print("[OK] band:", band_path)
    print("[OK] stats:", stats_csv)
    print("\n下一步：你先打开 Uz.tif 检查一件事：同一条断层不再出现“中途翻面”。然后把 per_fault_stats.csv 里 agree_rate 最低的 3 条发我。")

if __name__ == "__main__":
    main()
