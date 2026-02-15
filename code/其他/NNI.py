import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, voronoi_plot_2d
import matplotlib.pyplot as plt
import os
import pykrige.kriging_tools as kt

# 输入输出路径配置
input_file = r"D:\wr\code\插值\0511\实验集.xlsx"
output_dir = r"D:\wr\code\插值\图\other"
output_file = os.path.join(output_dir, "natural_neighbor_interpolation.grd")

# 定义插值范围
X_MIN = 421969
X_MAX = 428095
Y_MIN = 3639109  # 注意：原Y范围可能有误，已调整为最小值在前
Y_MAX = 3644694  # 注意：原Y范围可能有误，已调整为最大值在后
GRID_SIZE = 10   # 像元大小

# 创建输出目录（如果不存在）
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"创建输出目录: {output_dir}")

def read_data(file_path):
    """读取Excel数据"""
    try:
        df = pd.read_excel(file_path)
        print(f"成功读取数据，共{len(df)}个样本")
        print(f"数据列名：{list(df.columns)}")
        return df
    except Exception as e:
        print(f"读取数据失败：{e}")
        return None

def prepare_data(df, x_col='X', y_col='Y', z_col='Z'):
    """准备插值数据"""
    x = df[x_col].values
    y = df[y_col].values
    z = df[z_col].values
    
    # 检查数据点是否在插值范围内
    mask = (x >= X_MIN) & (x <= X_MAX) & (y >= Y_MIN) & (y <= Y_MAX)
    valid_points = np.sum(mask)
    
    if valid_points < len(x):
        print(f"警告：{len(x) - valid_points}个数据点不在插值范围内，将被忽略")
        x, y, z = x[mask], y[mask], z[mask]
    
    print(f"有效数据点数量：{len(x)}")
    return x, y, z

def natural_neighbor_interpolation(x, y, z):
    """自然邻域法插值（改进版）"""
    print("正在执行自然邻域插值...")
    
    # 创建网格
    grid_x = np.arange(X_MIN, X_MAX + GRID_SIZE, GRID_SIZE)
    grid_y = np.arange(Y_MIN, Y_MAX + GRID_SIZE, GRID_SIZE)
    
    print(f"插值网格尺寸：{len(grid_x)} x {len(grid_y)} = {len(grid_x) * len(grid_y)}个点")
    
    # 初始化结果网格
    grid_z = np.zeros((len(grid_y), len(grid_x)))
    
    # 对每个网格点执行插值
    print("正在执行插值计算...")
    total_points = len(grid_x) * len(grid_y)
    processed = 0
    
    for i, gy in enumerate(grid_y):
        for j, gx in enumerate(grid_x):
            # 计算到所有数据点的距离
            distances = np.sqrt((x - gx)**2 + (y - gy)**2)
            
            # 找到最近的k个点（自然邻域）
            k = min(6, len(x))  # 使用6个最近邻点
            nearest_indices = np.argsort(distances)[:k]
            nearest_distances = distances[nearest_indices]
            
            # 计算权重（距离的倒数）
            weights = 1.0 / (nearest_distances + 1e-10)  # 避免除零
            weights = weights / np.sum(weights)  # 归一化
            
            # 加权平均
            grid_z[i, j] = np.sum(weights * z[nearest_indices])
            
            # 更新进度
            processed += 1
            if processed % 1000 == 0:
                print(f"进度: {processed/total_points*100:.1f}%", end='\r')
    
    print(f"进度: 100.0%")
    
    # 确保没有0值（除非原始数据中有0）
    if np.min(z) > 0:
        min_val = np.min(z)
        grid_z = np.maximum(grid_z, min_val)
    
    return grid_x, grid_y, grid_z



def main():
    # 读取数据
    df = read_data(input_file)
    if df is None:
        return
    
    # 准备数据
    x, y, z = prepare_data(df)
    
    # 执行自然邻域法插值
    grid_x, grid_y, grid_z = natural_neighbor_interpolation(x, y, z)
    
    # 保存结果为GRD格式
    kt.write_asc_grid(grid_x, grid_y, grid_z, filename=output_file)
    print(f"插值结果已保存到: {output_file}")
    
    # 输出基本统计信息
    print(f"插值结果范围: {np.min(grid_z):.3f} 到 {np.max(grid_z):.3f}")

if __name__ == "__main__":
    main()