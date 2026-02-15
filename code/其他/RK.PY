import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import pykrige.kriging_tools as kt
import os
import time

# 输入输出路径配置
input_file = r"D:\wr\code\插值\0511\实验集.xlsx"
output_dir = r"D:\wr\code\插值\图\other"
output_file = os.path.join(output_dir, "regression_kriging_interpolation.grd")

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

def regression_kriging_interpolation(x, y, z):
    """回归克里金插值"""
    print("正在执行回归克里金插值...")
    
    # 1. 准备特征（坐标的多项式展开）
    X_features = np.column_stack((x, y))
    
    # 使用二次多项式特征
    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X_features)
    
    # 2. 训练回归模型（可以替换为其他模型如RandomForest）
    print("正在训练回归模型...")
    regression_model = LinearRegression()
    regression_model.fit(X_poly, z)
    
    # 3. 计算残差
    z_pred = regression_model.predict(X_poly)
    residuals = z - z_pred
    
    # 4. 创建网格（确保数据类型为float64）
    grid_x = np.arange(X_MIN, X_MAX + GRID_SIZE, GRID_SIZE, dtype=np.float64)
    grid_y = np.arange(Y_MIN, Y_MAX + GRID_SIZE, GRID_SIZE, dtype=np.float64)
    print(f"插值网格尺寸：{len(grid_x)} x {len(grid_y)} = {len(grid_x) * len(grid_y)}个点")
    
    # 5. 对网格点进行回归预测
    print("正在进行回归预测...")
    grid_points = np.array([[gx, gy] for gy in grid_y for gx in grid_x])
    grid_points_poly = poly.transform(grid_points)
    grid_regression = regression_model.predict(grid_points_poly)
    
    # 6. 对残差进行克里金插值
    print("正在对残差进行克里金插值...")
    from pykrige.ok import OrdinaryKriging
    
    # 创建普通克里金模型
    ok = OrdinaryKriging(
        x, y, residuals,
        variogram_model='spherical',
        verbose=False,
        enable_plotting=False
    )
    
    # 执行插值
    grid_residuals, _ = ok.execute('grid', grid_x, grid_y)
    grid_residuals = grid_residuals.flatten()
    
    # 7. 合并回归预测和残差插值结果
    print("正在合并回归和残差结果...")
    grid_z = grid_regression + grid_residuals
    grid_z = grid_z.reshape(len(grid_y), len(grid_x))
    
    # 输出回归模型评估
    mse = mean_squared_error(z, z_pred)
    print(f"回归模型 MSE: {mse:.4f}")
    
    return grid_x, grid_y, grid_z

def main():
    # 读取数据
    df = read_data(input_file)
    if df is None:
        return
    
    # 准备数据
    x, y, z = prepare_data(df)
    
    # 执行回归克里金插值
    start_time = time.time()
    grid_x, grid_y, grid_z = regression_kriging_interpolation(x, y, z)
    elapsed_time = time.time() - start_time
    print(f"插值完成，耗时: {elapsed_time:.2f}秒")
    
    # 保存结果为GRD格式
    kt.write_asc_grid(grid_x, grid_y, grid_z, filename=output_file)
    print(f"插值结果已保存到: {output_file}")
    
    # 输出基本统计信息
    print(f"插值结果范围: {np.min(grid_z):.3f} 到 {np.max(grid_z):.3f}")

if __name__ == "__main__":
    main()