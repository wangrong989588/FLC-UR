"""
绘制 λ（0.8-1.2）、β（0.3-0.5）的 RMSE 变化曲线
数据来源: E:\\Interpolation\\数据\\upper_data.xlsx
数据结构: 列是 β，行是 λ，单元格为 RMSE 值
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 配置
DATA_PATH = Path(r"E:\Interpolation\数据\upper_data.xlsx")
OUTPUT_DIR = Path(r"E:\Interpolation\结果")
# λ 范围 0.8-1.2, β 范围 0.3-0.5
LAMBDA_RANGE = (0.8, 1.2)
BETA_RANGE = (0.3, 0.5)

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_rmse_data(fpath):
    """读取 Excel，列=β，行=λ，返回 RMSE 矩阵"""
    df = pd.read_excel(fpath, index_col=0)
    df.index = pd.to_numeric(df.index, errors='coerce')
    df.columns = pd.to_numeric(df.columns, errors='coerce')
    df = df.dropna(how='all').dropna(axis=1, how='all')
    # 筛选 λ∈[0.8,1.2], β∈[0.3,0.5]
    df = df.loc[(df.index >= LAMBDA_RANGE[0]) & (df.index <= LAMBDA_RANGE[1])]
    df = df.loc[:, (df.columns >= BETA_RANGE[0]) & (df.columns <= BETA_RANGE[1])]
    return df


def plot_rmse_heatmap(df, ax):
    """单表热力图：行=λ，列=β，颜色=RMSE"""
    im = ax.imshow(df.values, aspect='auto', cmap='viridis', origin='lower',
                   extent=[df.columns.min(), df.columns.max(),
                           df.index.min(), df.index.max()])
    ax.set_xlabel('β')
    ax.set_ylabel('λ')
    ax.set_title('RMSE (λ × β)')
    plt.colorbar(im, ax=ax, label='RMSE')
    ax.set_facecolor('white')


def main():
    if not DATA_PATH.exists():
        print(f"[ERROR] 数据文件不存在: {DATA_PATH}")
        print("请确认文件路径正确，或创建示例数据。")
        return

    df = load_rmse_data(DATA_PATH)
    print(f"数据形状: {df.shape} (行=λ, 列=β)")
    print(f"λ 范围: {df.index.min():.2f} ~ {df.index.max():.2f}")
    print(f"β 范围: {df.columns.min():.2f} ~ {df.columns.max():.2f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('white')

    plot_rmse_heatmap(df, ax)

    plt.tight_layout()
    save_path = OUTPUT_DIR / "rmse_lambda_beta.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[OK] 已保存: {save_path}")


if __name__ == "__main__":
    main()
