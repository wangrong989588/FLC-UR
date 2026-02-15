"""
剖面图绘制脚本
读取 E:\\Interpolation\\结果\\profiles_xz 下的 6 个 profile 表格，
生成与参考图类似的多面板剖面图（白色背景）。

每个表格包含: dist_m, Z1, Z_FLC, band
对应三个子图: A(Z1-红), B(Z_FLC-黄), C(band-蓝)

6 个剖面排成 2 排 3 列，一张图输出，仅一个图例。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path

# 配置
PROFILES_DIR = Path(r"E:\Interpolation\结果\profiles_xz")
OUTPUT_DIR = Path(r"E:\Interpolation\结果\profiles_xz\plots")
PROFILE_FILES = ["profile_1.xlsx", "profile_2.xlsx", "profile_3.xlsx",
                 "profile_4.xlsx", "profile_5.xlsx", "profile_6.xlsx"]

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def apply_axes_style(ax):
    """统一子图样式（白底黑字）"""
    ax.set_facecolor('white')
    ax.tick_params(colors='black')
    for spine in ax.spines.values():
        spine.set_color('black')
    ax.xaxis.label.set_color('black')
    ax.yaxis.label.set_color('black')


def load_and_normalize_df(fpath):
    """读取 Excel 并标准化列名"""
    df = pd.read_excel(fpath)
    required = ['dist_m', 'Z1', 'Z_FLC', 'band']
    renames = {
        'dist_m': ['dist_m', 'dist', 'distance'],
        'Z1': ['Z1', 'z1'],
        'Z_FLC': ['Z_FLC', 'Zflc', 'zf_vals'],
        'band': ['band', 'band_vals']
    }
    for std_name, aliases in renames.items():
        for col in df.columns:
            c = str(col).strip().lower()
            if c in [a.lower() for a in aliases]:
                df = df.rename(columns={col: std_name})
                break
    if len(df.columns) >= 4 and set(required) - set(df.columns):
        rename_map = {df.columns[i]: required[i] for i in range(min(4, len(df.columns)))}
        df = df.rename(columns=rename_map)
    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PROFILES_DIR.exists():
        print(f"[ERROR] 目录不存在: {PROFILES_DIR}")
        return

    print("=" * 50)
    print("剖面图绘制（6 图合一张，2 排）")
    print("=" * 50)
    print(f"数据目录: {PROFILES_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print()

    # 读取 6 个表格
    data_list = []
    for fname in PROFILE_FILES:
        fpath = PROFILES_DIR / fname
        if not fpath.exists():
            print(f"[SKIP] 文件不存在: {fname}")
            data_list.append(None)
            continue
        try:
            df = load_and_normalize_df(fpath)
        except Exception as e:
            print(f"[ERROR] 读取失败 {fname}: {e}")
            data_list.append(None)
            continue
        missing = [c for c in ['dist_m', 'Z1', 'Z_FLC', 'band'] if c not in df.columns]
        if missing:
            print(f"[ERROR] {fname} 缺少列: {missing}")
            data_list.append(None)
            continue
        data_list.append(df)

    if all(d is None for d in data_list):
        print("[ERROR] 无有效数据")
        return

    # 剖面名称映射: 1-4→Y1-Y4, 5-6→X1-X2
    PROFILE_NAMES = ['Y1', 'Y2', 'Y3', 'Y4', 'X1', 'X2']

    # 2 排 3 列，每个格子内 3 个纵向子图
    fig = plt.figure(figsize=(14, 8))
    fig.patch.set_facecolor('white')
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.25)

    for i, df in enumerate(data_list):
        if df is None:
            continue
        row, col = i // 3, i % 3
        gs_inner = gs[row, col].subgridspec(3, 1, hspace=0.08)
        x = df['dist_m'].values

        # Z1 (红)
        ax_a = fig.add_subplot(gs_inner[0])
        apply_axes_style(ax_a)
        ax_a.plot(x, df['Z1'].values, color='red', linewidth=1.0)
        ax_a.tick_params(axis='y', labelsize=8)
        ax_a.set_xlim(left=0)
        ax_a.set_xticklabels([])

        # Z_FLC (橙)
        ax_b = fig.add_subplot(gs_inner[1])
        apply_axes_style(ax_b)
        ax_b.plot(x, df['Z_FLC'].values, color='darkorange', linewidth=1.0)
        ax_b.tick_params(axis='y', labelsize=8)
        ax_b.set_xlim(left=0)
        ax_b.set_xticklabels([])

        # band (蓝)
        ax_c = fig.add_subplot(gs_inner[2])
        apply_axes_style(ax_c)
        band_vals = np.where(np.isfinite(df['band'].values), df['band'].values, 0)
        ax_c.step(x, band_vals, where='mid', color='blue', linewidth=1.0)
        ax_c.set_ylim(-0.1, 1.2)
        ax_c.set_yticks([0, 1])
        ax_c.tick_params(axis='y', labelsize=8)
        ax_c.set_xlim(left=0)
        if row == 1:
            ax_c.set_xlabel('Distance (m)', fontsize=9)
        else:
            ax_c.set_xticklabels([])

        # 每个剖面块顶部标名称
        ax_a.set_title(f'Profile {PROFILE_NAMES[i]}', fontsize=10)

    save_path = OUTPUT_DIR / "profiles_all_2rows.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"  [OK] {save_path.name}")
    print()
    print("=== 全部完成 ===")


if __name__ == "__main__":
    main()
