import numpy as np
import pandas as pd
import pykrige.kriging_tools as kt
from pykrige.uk import UniversalKriging
import os
import time
import rasterio
from rasterio.transform import from_bounds

# 输入输出路径配置
input_file = r"C:\Users\wangrong\Desktop\Interpolation\结果\train_unfold.csv"
output_dir = r"C:\Users\wangrong\Desktop\Interpolation\结果"
output_file = os.path.join(output_dir, "Z_unfold_new.tif")

# 定义插值范围
X_MIN = 422590
X_MAX = 427646
Y_MIN = 3639058
Y_MAX = 3642824
GRID_SIZE = 1  # 像元大小

# 创建输出目录（如果不存在）
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"创建输出目录: {output_dir}")

def read_data(file_path):
    """读取CSV数据"""
    try:
        df = pd.read_csv(file_path)
        print(f"成功读取数据，共{len(df)}个样本")
        print(f"数据列名：{list(df.columns)}")
        return df
    except Exception as e:
        print(f"读取数据失败：{e}")
        return None

def prepare_data(df, x_col='X', y_col='Y', z_col='Z'):
    """准备插值数据"""
    x = df[x_col].values.astype(np.float64)
    y = df[y_col].values.astype(np.float64)
    z = df[z_col].values.astype(np.float64)
    
    # 检查数据点是否在插值范围内
    mask = (x >= X_MIN) & (x <= X_MAX) & (y >= Y_MIN) & (y <= Y_MAX)
    valid_points = np.sum(mask)
    
    if valid_points < len(x):
        print(f"警告：{len(x) - valid_points}个数据点不在插值范围内，将被忽略")
        x, y, z = x[mask], y[mask], z[mask]
    
    print(f"有效数据点数量：{len(x)}")
    return x, y, z

def universal_kriging_interpolation(x, y, z):
    """泛克里金插值"""
    print("正在执行泛克里金插值...")
    
    # 创建网格（确保数据类型为float64）
    grid_x = np.arange(X_MIN, X_MAX + GRID_SIZE, GRID_SIZE, dtype=np.float64)
    grid_y = np.arange(Y_MIN, Y_MAX + GRID_SIZE, GRID_SIZE, dtype=np.float64)
    print(f"插值网格尺寸：{len(grid_x)} x {len(grid_y)} = {len(grid_x) * len(grid_y)}个点")
    
    # 计算基本统计量用于初始化变异函数参数
    data_points = np.column_stack((x, y))
    dist_matrix = np.sqrt(((data_points[:, np.newaxis, :] - data_points[np.newaxis, :, :])**2).sum(axis=2))
    valid_distances = dist_matrix[~np.eye(dist_matrix.shape[0], dtype=bool)]
    
    # 初始化变异函数参数
    nugget = 0.0
    sill = np.var(z)
    range_ = np.percentile(valid_distances, 75)  # 使用75%分位数作为变程
    
    # 创建泛克里金模型
    # 这里使用线性趋势模型 (drift_terms=['regional_linear'])
    # 您可以根据数据特性选择其他趋势模型，如 'point_log' 或 'external_Z'
    uk = UniversalKriging(
        x, y, z, 
        variogram_model='spherical',
        variogram_parameters={'sill': sill, 'range': range_, 'nugget': nugget},
        drift_terms=['regional_linear'],  # 考虑区域线性趋势
        verbose=False,
        enable_plotting=False
    )
    
    # 执行插值
    print("正在进行插值计算...")
    start_time = time.time()
    z_grid, _ = uk.execute('grid', grid_x, grid_y)
    elapsed_time = time.time() - start_time
    print(f"插值计算完成，耗时: {elapsed_time:.2f}秒")
    
    return grid_x, grid_y, z_grid

def save_as_tif(grid_x, grid_y, grid_z, output_path):
    """保存插值结果为TIF格式"""
    # pykrige返回的grid_z形状是(len(grid_y), len(grid_x))，即(行, 列)
    # 这已经是rasterio需要的格式
    height, width = grid_z.shape
    
    # 计算实际的地理范围
    # grid_x和grid_y是网格中心点坐标，需要计算边界
    x_min = grid_x[0] - GRID_SIZE / 2
    x_max = grid_x[-1] + GRID_SIZE / 2
    # 注意：在rasterio中，Y轴是从上到下（north to south）
    # grid_y[0]是最大值（north），grid_y[-1]是最小值（south）
    y_max = grid_y[0] + GRID_SIZE / 2
    y_min = grid_y[-1] - GRID_SIZE / 2
    
    # 创建地理变换
    transform = from_bounds(x_min, y_min, x_max, y_max, width, height)
    
    # 保存为TIF
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype=grid_z.dtype,
        crs='EPSG:32633',  # UTM Zone 33N，根据您的坐标系统调整，如果不同请修改
        transform=transform,
        compress='lzw'  # 压缩以减小文件大小
    ) as dst:
        dst.write(grid_z, 1)
    
    print(f"TIF文件已保存到: {output_path}")

def main():
    # 读取数据
    df = read_data(input_file)
    if df is None:
        return
    
    # 准备数据
    x, y, z = prepare_data(df)
    
    # 执行泛克里金插值
    grid_x, grid_y, grid_z = universal_kriging_interpolation(x, y, z)
    
    # 保存结果为TIF格式
    save_as_tif(grid_x, grid_y, grid_z, output_file)
    
    # 输出基本统计信息
    print(f"插值结果范围: {np.min(grid_z):.3f} 到 {np.max(grid_z):.3f}")

if __name__ == "__main__":
    main()