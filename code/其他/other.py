import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import os
import pykrige.kriging_tools as kt
from pykrige.ok import OrdinaryKriging
from pykrige.uk import UniversalKriging


# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

class InterpolationMethods:
    def __init__(self):
        self.models = {}
        
    def read_data_from_excel(self, file_path):
        """从Excel文件读取数据"""
        try:
            df = pd.read_excel(file_path)
            print(f"成功读取数据，共{len(df)}个样本")
            print(f"数据列名：{list(df.columns)}")
            return df
        except Exception as e:
            print(f"读取数据失败：{e}")
            return None
            
    def prepare_data(self, df, x_col='X', y_col='Y', z_col='Z'):
        """准备插值数据"""
        x = df[x_col].values
        y = df[y_col].values
        z = df[z_col].values
        return x, y, z
    
    def ordinary_kriging(self, x, y, z, grid_x, grid_y):
        """普通克里金插值"""
        # 确保数据类型为float64
        x = np.array(x, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        z = np.array(z, dtype=np.float64)
        grid_x = np.array(grid_x, dtype=np.float64)
        grid_y = np.array(grid_y, dtype=np.float64)
        
        # 计算基本统计量
        data_points = np.column_stack((x, y))
        dist_matrix = squareform(pdist(data_points, 'euclidean'))
        nugget = 0.0
        sill = np.var(z)
        range_ = np.percentile(dist_matrix[dist_matrix > 0], 75)
        
        # 创建普通克里金模型
        ok = OrdinaryKriging(
            x, y, z, 
            variogram_model='spherical',
            variogram_parameters={'sill': sill, 'range': range_, 'nugget': nugget},
            verbose=False,
            enable_plotting=False
        )
        
        # 执行插值
        z_grid, _ = ok.execute('grid', grid_x, grid_y)
        return z_grid
    
    def inverse_distance_weighting(self, x, y, z, grid_x, grid_y, power=2):
        """反距离权重插值"""
        # 确保数据类型为float64
        x = np.array(x, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        z = np.array(z, dtype=np.float64)
        grid_x = np.array(grid_x, dtype=np.float64)
        grid_y = np.array(grid_y, dtype=np.float64)
        
        grid_z = np.zeros((len(grid_y), len(grid_x)))
        
        for i, gy in enumerate(grid_y):
            for j, gx in enumerate(grid_x):
                # 计算距离
                distances = np.sqrt((x - gx)**2 + (y - gy)**2)
                
                # 避免除零错误
                mask = distances < 1e-10
                if np.any(mask):
                    grid_z[i, j] = z[mask][0]
                else:
                    # 计算权重
                    weights = 1.0 / (distances ** power)
                    weights = weights / np.sum(weights)
                    
                    # 加权平均
                    grid_z[i, j] = np.sum(weights * z)
        
        return grid_z
    

    
    def interpolate_and_save_all_methods(self, x, y, z, grid_size=10, output_dir=None):
        """执行所有插值方法并保存结果"""
        # 使用指定的插值范围
        x_min, x_max = 421969, 428095
        y_min, y_max = 3639109, 3644694  # 注意y坐标是从小到大的顺序
        
        # 创建网格（像元大小为10）
        grid_x = np.arange(x_min, x_max + grid_size, grid_size)
        grid_y = np.arange(y_min, y_max + grid_size, grid_size)
        
        # 定义要使用的插值方法
        methods = {
            '普通克里金(OK)': lambda: self.ordinary_kriging(x, y, z, grid_x, grid_y),
            '反距离权重(IDW)': lambda: self.inverse_distance_weighting(x, y, z, grid_x, grid_y),
        }
        
        # 对每种方法执行插值并保存结果
        for method_name, method_func in methods.items():
            try:
                print(f"正在执行{method_name}插值...")
                z_grid = method_func()
                
                # 保存GRD文件
                if output_dir:
                    # 替换文件名中的非法字符
                    safe_method_name = method_name.replace("(", "_").replace(")", "_").replace("/", "_")
                    grd_path = os.path.join(output_dir, f'插值结果_{safe_method_name}.grd')
                    kt.write_asc_grid(grid_x, grid_y, z_grid, filename=grd_path)
                    print(f"已保存{method_name} GRD文件到: {grd_path}")
                    
            except Exception as e:
                print(f"{method_name}插值失败: {e}")

if __name__ == "__main__":
    # 输入输出路径配置
    input_file = r"D:\wr\code\插值\0511\实验集.xlsx"
    output_dir = r"D:\wr\code\插值\图\other"
    
    # 创建输出目录（如果不存在）
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    # 执行插值
    interpolator = InterpolationMethods()
    df = interpolator.read_data_from_excel(input_file)
    
    if df is not None:
        # 准备数据
        # 假设Excel中有'X', 'Y', 'Z'三列
        x, y, z = interpolator.prepare_data(df, 'X', 'Y', 'Z')
        
        # 执行所有插值方法并保存结果
        interpolator.interpolate_and_save_all_methods(x, y, z, grid_size=10, output_dir=output_dir)
        
        print("所有插值方法执行完成!")