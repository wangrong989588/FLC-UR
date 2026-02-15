import numpy as np
import pandas as pd
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Conv2D
from keras.callbacks import EarlyStopping, ModelCheckpoint
import os
import pykrige.kriging_tools as kt
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
import time

# 输入输出路径配置
input_file = r"D:\wr\code\插值\0511\实验集.xlsx"
output_dir = r"D:\wr\code\插值\图\other"
output_file = os.path.join(output_dir, "cnn_interpolation.grd")
model_path = os.path.join(output_dir, "cnn_interpolation_model.h5")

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

def create_cnn_model(input_shape):
    """创建简化的CNN模型"""
    model = Sequential([
        # 简化的编码器-解码器结构
        Conv2D(16, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        Conv2D(16, (3, 3), activation='relu', padding='same'),
        
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        
        # 中间层
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        
        # 解码器
        Conv2D(16, (3, 3), activation='relu', padding='same'),
        Conv2D(16, (3, 3), activation='relu', padding='same'),
        
        # 输出层
        Conv2D(1, (3, 3), activation='linear', padding='same')
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def cnn_interpolation(x, y, z):
    """基于CNN的插值方法（改进版）"""
    # 创建网格（像元大小为10）
    grid_x = np.arange(X_MIN, X_MAX + GRID_SIZE, GRID_SIZE)
    grid_y = np.arange(Y_MIN, Y_MAX + GRID_SIZE, GRID_SIZE)
    
    print(f"插值网格尺寸：{len(grid_x)} x {len(grid_y)} = {len(grid_x) * len(grid_y)}个点")
    
    # 使用IDW进行初始插值，避免稀疏矩阵问题
    from scipy.spatial.distance import cdist
    
    # 创建网格点坐标
    grid_xx, grid_yy = np.meshgrid(grid_x, grid_y)
    grid_points = np.column_stack([grid_xx.flatten(), grid_yy.flatten()])
    data_points = np.column_stack([x, y])
    
    # 使用IDW进行初始插值
    print("使用IDW进行初始插值...")
    distances = cdist(grid_points, data_points)
    weights = 1.0 / (distances ** 2 + 1e-10)  # 避免除零
    weights = weights / np.sum(weights, axis=1, keepdims=True)
    initial_interpolation = np.sum(weights * z, axis=1)
    initial_grid = initial_interpolation.reshape(len(grid_y), len(grid_x))
    
    # 标准化数据（只对非零值进行标准化）
    scaler = StandardScaler()
    # 使用原始数据点进行标准化，而不是稀疏网格
    scaler.fit(z.reshape(-1, 1))
    
    # 标准化初始插值结果
    grid_data_scaled = scaler.transform(initial_grid.flatten().reshape(-1, 1)).reshape(len(grid_y), len(grid_x), 1)
    
    # 准备输入数据
    X_train = np.expand_dims(grid_data_scaled, axis=0)
    
    # 创建CNN模型
    model = create_cnn_model((len(grid_y), len(grid_x), 1))
    print(model.summary())
    
    # 设置回调函数
    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint(model_path, save_best_only=True)
    ]
    
    # 训练模型
    print("正在训练CNN模型...")
    start_time = time.time()
    model.fit(X_train, X_train, epochs=30, batch_size=1, callbacks=callbacks, verbose=1)
    training_time = time.time() - start_time
    print(f"模型训练完成，耗时: {training_time:.2f}秒")
    
    # 执行插值
    print("正在执行插值计算...")
    start_time = time.time()
    grid_z_scaled = model.predict(X_train, verbose=1)[0, :, :, 0]
    prediction_time = time.time() - start_time
    print(f"插值计算完成，耗时: {prediction_time:.2f}秒")
    
    # 反标准化
    grid_z = scaler.inverse_transform(grid_z_scaled.flatten().reshape(-1, 1)).reshape(len(grid_y), len(grid_x))
    
    # 确保结果在合理范围内
    grid_z = np.clip(grid_z, np.min(z), np.max(z))
    
    return grid_x, grid_y, grid_z

def main():
    # 读取数据
    df = read_data(input_file)
    if df is None:
        return
    
    # 准备数据
    x, y, z = prepare_data(df)
    
    # 执行CNN插值
    grid_x, grid_y, grid_z = cnn_interpolation(x, y, z)
    
    # 保存结果为GRD格式
    kt.write_asc_grid(grid_x, grid_y, grid_z, filename=output_file)
    print(f"插值结果已保存到: {output_file}")
    
    # 输出基本统计信息
    print(f"插值结果范围: {np.min(grid_z):.3f} 到 {np.max(grid_z):.3f}")
    print(f"总耗时: {(time.time() - getattr(main, 'start_time', time.time())):.2f}秒")

if __name__ == "__main__":
    main.start_time = time.time()
    main()