import pandas as pd
import numpy as np
import torch

# 读取Excel文件
file_path = "C:\\Users\\admin\\Desktop\\Cepred\\Cedata\\trainCedata.xlsx"
df = pd.read_excel(file_path)

long = len(df)

# 处理缺失值
df_clean = df.dropna()

# 获取列名列表
columns = df_clean.columns.tolist()
# Co、am作为特征
Co1 = columns[8]
Co2 = columns[9]
amh = columns[7]
L8321 = columns[1]
L8322 = columns[2]
L8211 = columns[3]
L8212 = columns[4]
Ly1 = columns[5]
Ly2 = columns[6]
# 9输入
features_columns = [Co1, Co2, amh, L8321, L8322, L8211, L8212, Ly1, Ly2]

# Ce作为标签
label_column = columns[-1]

# 提取数据为NumPy数组
features_np = df_clean[features_columns].values.astype(np.float32)
label_np = df_clean[label_column].values.astype(np.float32).reshape(-1, 1)

# 转换为PyTorch Tensor
features_tensor = torch.tensor(features_np)
label_tensor = torch.tensor(label_np)

# # 验证Tensor形状
# print("特征Tensor形状:", features_tensor.shape)
# print("标签Tensor形状:", label_tensor.shape)
#
# # 示例输出前5行验证
# print("\n前5行特征数据:")
# print(features_tensor[:5])
# print("\n前5行标签数据:")
# print(label_tensor[:5])