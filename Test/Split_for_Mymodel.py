import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import torch.nn as nn
import math
import time
import torch.nn.init as init
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# 导入必要的库
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, confusion_matrix
import os


# def split_and_standardize_data(file_path, test_size=0.2, val_size=0.2, random_state=42):
#     """
#     数据分割与标准化函数，用于将数据分为训练集、验证集和测试集，并对数值和时序特征进行标准化。
#
#     参数:
#         file_path (str): 数据文件路径。
#         test_size (float): 测试集比例，默认为 0.2。
#         val_size (float): 验证集比例，默认为 0.2。
#         random_state (int): 随机种子，默认为 42。
#
#     返回:
#         Tuple: 包含训练集、验证集、测试集以及模型所需参数。
#     """
#
#     # 加载数据
#     data = pd.read_csv(file_path)
#     print(data.columns.tolist())
#     # 分离特征和标签
#     X = data.drop(columns=['label', 'OBJECTID', 'long', 'lat', 'sources'])
#     y = data['label'].values
#
#     # 定义数值特征（包括原类别特征）
#     numerical_features = [
#         'Slope', 'Roughness', 'profile_curvature', 'plan_curvature',
#         'Altitude', 'DTF', 'DTR', 'DTW',
#         'SymbolID', 'DOMSOIL', 'LANDFORM', 'LITHOLOGY', 'SOIL_', 'landuse'
#     ]
#
#     # 定义时序特征（自动提取带后缀的特征）
#     temporal_features = []
#     suffixes = ['FVC_', 'GDP_', 'NDVI_', 'population_density_', '人均道路', '道路密度', '管网密度', 'rainfall_']
#     for suffix in suffixes:
#         temporal_features.extend([col for col in data.columns if col.startswith(suffix)])
#
#     # 检查特征信息
#     print("Numerical Features Info:")
#     print(data[numerical_features].describe())
#     print("\nTemporal Features Info:")
#     print(data[temporal_features].describe())
#
#     # 提取数值特征
#     x_numerical = data[numerical_features].values
#
#     # 提取时序特征并调整形状为 (样本数, 时间步长, 特征数)
#     x_temporal = []
#     for feature_set in temporal_features:
#         feature_data = data[feature_set].values
#         x_temporal.append(feature_data)
#
#     x_temporal = np.stack(x_temporal, axis=1)  # 形状为 (样本数, 特征数, 时间步长)
#     # x_temporal = np.transpose(x_temporal, (0, 2, 1))  # 调整为 (样本数, 时间步长, 特征数)
#     print("Before transpose, x_temporal shape:", x_temporal.shape)
#     x_temporal = np.transpose(x_temporal, (0, 2, 1))
#     print("After transpose, x_temporal shape:", x_temporal.shape)
#     # 数值特征的 Z-Score 标准化
#     scaler_num = StandardScaler()
#     x_numerical = scaler_num.fit_transform(x_numerical)
#
#     # 时序特征矩阵标准化
#     scaler_temporal = StandardScaler()
#     x_temporal = scaler_temporal.fit_transform(x_temporal.reshape(-1, x_temporal.shape[-1])).reshape(x_temporal.shape)
#
#     # 第一次划分：训练集 + 临时测试集
#     x_num_train, x_num_test, x_temp_train, x_temp_test, y_train, y_test = train_test_split(
#         x_numerical, x_temporal, y, test_size=test_size, random_state=random_state
#     )
#
#     # 第二次划分：训练集 + 验证集
#     x_num_train, x_num_val, x_temp_train, x_temp_val, y_train, y_val = train_test_split(
#         x_num_train, x_temp_train, y_train, test_size=val_size, random_state=random_state
#     )
#
#     # 转换为 PyTorch 张量
#     x_num_train = torch.tensor(x_num_train, dtype=torch.float32)
#     x_num_val = torch.tensor(x_num_val, dtype=torch.float32)
#     x_num_test = torch.tensor(x_num_test, dtype=torch.float32)
#
#     x_temp_train = torch.tensor(x_temp_train, dtype=torch.float32)
#     x_temp_val = torch.tensor(x_temp_val, dtype=torch.float32)
#     x_temp_test = torch.tensor(x_temp_test, dtype=torch.float32)
#
#     y_train = torch.tensor(y_train, dtype=torch.float32)
#     y_val = torch.tensor(y_val, dtype=torch.float32)
#     y_test = torch.tensor(y_test, dtype=torch.float32)
#
#     # 自动推断参数
#     num_numerical_cols = len(numerical_features)
#     temporal_feature_size = x_temporal.shape[-1]  # 每个时间步的特征数
#     num_time_steps = x_temporal.shape[-2]  # 时间步数
#
#     return (
#         (x_num_train, x_temp_train, y_train),
#         (x_num_val, x_temp_val, y_val),
#         (x_num_test, x_temp_test, y_test),
#         num_numerical_cols, temporal_feature_size, num_time_steps,
#         scaler_num, scaler_temporal  # 返回标准化器以便后续使用
#     )

def split_and_standardize_data(file_path, test_size=0.2, val_size=0.2, random_state=42):
    """
    数据分割与标准化函数，用于将数据分为训练集、验证集和测试集，并对数值和时序特征进行标准化。

    参数:
        file_path (str): 数据文件路径。
        test_size (float): 测试集比例，默认为 0.2。
        val_size (float): 验证集比例，默认为 0.2。
        random_state (int): 随机种子，默认为 42。

    返回:
        Tuple: 包含训练集、验证集、测试集以及模型所需参数。
    """

    # 加载数据
    data = pd.read_csv(file_path)
    # print("Data Columns:", data.columns.tolist())

    # 分离特征和标签
    X = data.drop(columns=['label', 'OBJECTID', 'long', 'lat', 'sources'], errors='ignore')
    y = data['label'].values

    # 定义数值特征（包括原类别特征）
    numerical_features = [
        'Slope', 'Roughness', 'profile_curvature', 'plan_curvature',
        'Altitude', 'DTF', 'DTR', 'DTW',
        'SymbolID', 'DOMSOIL', 'LANDFORM', 'LITHOLOGY', 'SOIL_', 'landuse'
    ]

    # 定义时序特征（自动提取带后缀的特征）
    suffixes = ['FVC_', 'GDP_', 'NDVI_', 'population_density_', '人均道路', '道路密度', '管网密度', 'rainfall_']
    temporal_features = []
    for suffix in suffixes:
        temporal_features.extend([col for col in data.columns if col.startswith(suffix)])

    # # 检查特征信息
    # print("\nNumerical Features Info:")
    # print(data[numerical_features].describe())
    # print("\nTemporal Features Info:")
    # print(data[temporal_features].describe())

    # 提取数值特征并转换为 NumPy 数组
    x_numerical = data[numerical_features].values

    # 提取时序特征并调整形状为 (样本数, 时间步长, 特征数)
    def construct_temporal_features(data, temporal_features):
        """
        构造时序特征为三维数组 (样本数, 时间步长, 特征数)。

        参数:
            data: 数据集 (DataFrame)
            temporal_features: 所有时序特征的列名列表

        返回:
            x_temporal: 三维数组 (样本数, 时间步长, 特征数)
        """
        # 按特征前缀分组
        feature_groups = {}
        for feature in temporal_features:
            prefix = feature.rsplit('_', 1)[0] if '_' in feature else feature[:-4]
            if prefix not in feature_groups:
                feature_groups[prefix] = []
            feature_groups[prefix].append(feature)

        # 确保所有特征组的时间步长一致
        time_steps = len(next(iter(feature_groups.values())))
        num_samples = data.shape[0]
        num_features = len(feature_groups)

        x_temporal = np.zeros((num_samples, time_steps, num_features))

        for i, (prefix, features) in enumerate(feature_groups.items()):
            if len(features) != time_steps:
                raise ValueError(f"Feature group {prefix} has inconsistent time steps.")
            x_temporal[:, :, i] = data[features].values

        return x_temporal

    x_temporal = construct_temporal_features(data, temporal_features)
    # print("Temporal Features Shape:", x_temporal.shape)

    # 数值特征的 Z-Score 标准化
    scaler_num = StandardScaler()
    x_numerical = scaler_num.fit_transform(x_numerical)

    # 时序特征矩阵标准化
    scaler_temporal = StandardScaler()
    x_temporal = scaler_temporal.fit_transform(x_temporal.reshape(-1, x_temporal.shape[-1])).reshape(x_temporal.shape)

    # 第一次划分：训练集 + 临时测试集
    x_num_train, x_num_test, x_temp_train, x_temp_test, y_train, y_test = train_test_split(
        x_numerical, x_temporal, y, test_size=test_size, random_state=random_state
    )

    # 第二次划分：训练集 + 验证集
    x_num_train, x_num_val, x_temp_train, x_temp_val, y_train, y_val = train_test_split(
        x_num_train, x_temp_train, y_train, test_size=val_size / (1 - test_size), random_state=random_state
    )

    # 转换为 PyTorch 张量
    x_num_train = torch.tensor(x_num_train, dtype=torch.float32)
    x_num_val = torch.tensor(x_num_val, dtype=torch.float32)
    x_num_test = torch.tensor(x_num_test, dtype=torch.float32)

    x_temp_train = torch.tensor(x_temp_train, dtype=torch.float32)
    x_temp_val = torch.tensor(x_temp_val, dtype=torch.float32)
    x_temp_test = torch.tensor(x_temp_test, dtype=torch.float32)

    y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)  # 添加维度以匹配模型输入
    y_val = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    # 自动推断参数
    num_numerical_cols = len(numerical_features)
    temporal_feature_size = x_temporal.shape[-1]  # 每个时间步的特征数
    num_time_steps = x_temporal.shape[-2]  # 时间步数

    return (
        (x_num_train, x_temp_train, y_train),
        (x_num_val, x_temp_val, y_val),
        (x_num_test, x_temp_test, y_test),
        num_numerical_cols, temporal_feature_size, num_time_steps,
        scaler_num, scaler_temporal  # 返回标准化器以便后续使用
    )

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.25, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        if d_model % 2 != 0:
            raise ValueError("d_model must be an even number, but got {}".format(d_model))

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # 变为 (max_len, 1, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


# Transformer Encoder 处理时序特征
class TimeSeriesTransformerEncoder(nn.Module):
    def __init__(self, feature_size, num_layers, nhead, dim_feedforward=512, dropout=0.25):
        super(TimeSeriesTransformerEncoder, self).__init__()
        self.positional_encoding = PositionalEncoding(feature_size, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_size, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, src):
        src = src + self.positional_encoding(src)  # 添加位置编码
        output = self.transformer_encoder(src) + src  # 添加残差连接
        return output.mean(dim=1)  # 对时间步长取平均值作为输出


# 数值特征的 Encoder
class NumericalFeatureEncoder(nn.Module):
    def __init__(self, num_numerical_cols):
        super(NumericalFeatureEncoder, self).__init__()
        self.numerical_bn = nn.BatchNorm1d(num_numerical_cols)

    def forward(self, x_numerical):
        return self.numerical_bn(x_numerical)


# 完整模型
class MyModel(nn.Module):
    def __init__(self, num_numerical_cols, temporal_feature_size, num_layers, nhead, mlp_hidden_size, output_size,
                 dropout_rate=0.25):
        super(MyModel, self).__init__()

        # 数值特征编码器
        self.numerical_encoder = NumericalFeatureEncoder(num_numerical_cols)

        # 时序特征编码器
        self.temporal_encoder = TimeSeriesTransformerEncoder(temporal_feature_size, num_layers, nhead)

        # 动态构建 MLP
        input_size = num_numerical_cols + temporal_feature_size
        mlp_layers = []
        for hidden_size in mlp_hidden_size:
            mlp_layers.append(nn.Linear(input_size, hidden_size))
            mlp_layers.append(nn.BatchNorm1d(hidden_size))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout_rate))  # 添加 Dropout 层
            input_size = hidden_size

        # 输出层
        mlp_layers.append(nn.Linear(input_size, output_size))

        # 组合成 Sequential
        self.mlp = nn.Sequential(*mlp_layers)

        # 初始化模型参数
        self.apply(self.init_weights)

    def forward(self, x_numerical, x_temporal):
        numerical_embedding = self.numerical_encoder(x_numerical)  # 编码数值特征
        temporal_embedding = self.temporal_encoder(x_temporal)  # 编码时序特征

        # 拼接数值特征和时序特征
        combined_embedding = torch.cat([numerical_embedding, temporal_embedding], dim=1)

        # 通过 MLP 得到最终输出
        output = self.mlp(combined_embedding).squeeze(1)
        return output

    def init_weights(self, module):
        """
        自定义权重初始化函数。
        """
        if isinstance(module, nn.Linear):  # 如果是线性层
            init.xavier_uniform_(module.weight)  # 使用 Xavier 初始化
            if module.bias is not None:
                init.zeros_(module.bias)  # 偏置初始化为 0

        elif isinstance(module, nn.BatchNorm1d):  # 如果是 BatchNorm 层
            if module.weight is not None:
                init.ones_(module.weight)  # 缩放参数初始化为 1
            if module.bias is not None:
                init.zeros_(module.bias)  # 偏置初始化为 0

        elif isinstance(module, nn.TransformerEncoderLayer):  # 如果是 Transformer 层
            for name, param in module.named_parameters():
                if 'weight' in name and param.dim() > 1:  # 只初始化权重矩阵
                    init.xavier_uniform_(param)
                elif 'bias' in name:
                    init.zeros_(param)


def build_my_model(num_numerical_cols, temporal_feature_size, num_layers, nhead, mlp_hidden_size, output_size):
    """
    构建模型。

    参数:
        num_numerical_cols: 数值特征的数量。
        temporal_feature_size: 每个时间步长的特征维度。
        num_layers: Transformer Encoder 的层数。
        nhead: Transformer Encoder 中每个 multi-head attention 的头数。
        mlp_hidden_size: MLP 中隐藏层的大小列表。
        output_size: 模型输出大小（例如，二分类问题的输出大小为 1）。
    """
    model = MyModel(
        num_numerical_cols=num_numerical_cols,
        temporal_feature_size=temporal_feature_size,
        num_layers=num_layers,
        nhead=nhead,
        mlp_hidden_size=mlp_hidden_size,
        output_size=output_size
    )
    return model

def train_model(train_loader, val_loader, model, criterion, optimizer, file_name, max_epochs=500, target_loss=1e-3):
    """
    训练模型函数，包含早停机制和学习率调度器，并支持 GPU。
    """
    # 检测是否有可用的 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 将模型移动到指定设备（GPU 或 CPU）
    model.to(device)

    model.train()  # 设置模型为训练模式
    loss_history = []  # 初始化训练损失历史记录
    val_loss_history = []  # 初始化验证损失历史记录

    # 学习率调度器
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)

    # 早停参数
    best_val_loss = float('inf')  # 初始化最佳验证损失
    patience = 25  # 早停的耐心值
    epochs_without_improvement = 0  # 连续没有改进的轮数计数

    for epoch in range(max_epochs):
        start_time = time.time()
        model.train()  # 确保模型处于训练模式
        total_loss = 0

        # 训练阶段
        for batch in train_loader:
            x_numerical, x_temporal, y = batch  # 注意：移除了类别特征

            # 将数据移动到指定设备
            x_numerical, x_temporal, y = x_numerical.to(device), x_temporal.to(device), y.to(device)

            optimizer.zero_grad()  # 清除之前的梯度

            # 前向传播
            outputs = model(x_numerical, x_temporal).unsqueeze(1).unsqueeze(1)  # 输入仅包含数值特征和时序特征

            # 计算损失
            loss = criterion(outputs, y)

            # 反向传播和优化
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        loss_history.append(avg_loss)  # 记录每个 epoch 的平均训练损失

        # 验证阶段
        model.eval()  # 设置模型为评估模式
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                x_numerical, x_temporal, y = batch  # 注意：移除了类别特征

                # 将数据移动到指定设备
                x_numerical, x_temporal, y = x_numerical.to(device), x_temporal.to(device), y.to(device)

                outputs = model(x_numerical, x_temporal).unsqueeze(1).unsqueeze(1)  # 输入仅包含数值特征和时序特征
                loss = criterion(outputs, y)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        val_loss_history.append(avg_val_loss)  # 记录每个 epoch 的平均验证损失

        # 更新学习率调度器
        scheduler.step(avg_val_loss)

        end_time = time.time()
        epoch_duration = end_time - start_time

        # 早停逻辑
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            # 保存当前最佳模型
            torch.save(model.state_dict(), f"{file_name}_best.pth")
            print(f"Epoch {epoch + 1}: Validation loss improved to {avg_val_loss:.4f}. Model saved.")
        else:
            epochs_without_improvement += 1

        # 打印训练和验证结果
        print(f'Epoch [{epoch + 1}/{max_epochs}], '
              f'Train Loss: {avg_loss:.4f}, '
              f'Val Loss: {avg_val_loss:.4f}, '
              f'Time: {epoch_duration:.2f} sec')

        # 检查早停条件
        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered after {epoch + 1} epochs.")
            break

        # 检查训练损失是否小于目标量级
        if avg_loss < target_loss:
            print(f'Stopping training as train loss reached {target_loss}.')
            torch.save(model.state_dict(), f"{file_name}_final.pth")
            print('Final model saved.')
            break

    print('Training complete.')
    return model, loss_history, val_loss_history

# def train_model(train_loader, val_loader, model, criterion, optimizer, file_name, max_epochs=500, target_loss=1e-3):
#     """
#     训练模型函数，包含早停机制和学习率调度器。
#
#     参数:
#         train_loader: 训练数据加载器。
#         val_loader: 验证数据加载器。
#         model: 模型实例。
#         criterion: 损失函数。
#         optimizer: 优化器。
#         file_name: 模型保存文件名前缀。
#         max_epochs: 最大训练轮数，默认为 500。
#         target_loss: 目标训练损失值，默认为 1e-3。
#     """
#
#     model.train()  # 设置模型为训练模式
#     loss_history = []  # 初始化训练损失历史记录
#     val_loss_history = []  # 初始化验证损失历史记录
#
#     # 学习率调度器
#     scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)
#
#     # 早停参数
#     best_val_loss = float('inf')  # 初始化最佳验证损失
#     patience = 25  # 早停的耐心值
#     epochs_without_improvement = 0  # 连续没有改进的轮数计数
#
#     for epoch in range(max_epochs):
#         start_time = time.time()
#         model.train()  # 确保模型处于训练模式
#         total_loss = 0
#
#         # 训练阶段
#         for batch in train_loader:
#             x_numerical, x_temporal, y = batch  # 注意：移除了类别特征
#
#             optimizer.zero_grad()  # 清除之前的梯度
#
#             # 前向传播
#             outputs = model(x_numerical, x_temporal).unsqueeze(1).unsqueeze(1)  # 注意：输入仅包含数值特征和时序特征
#
#             # 计算损失
#             loss = criterion(outputs, y)
#
#             # 反向传播和优化
#             loss.backward()
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         avg_loss = total_loss / len(train_loader)
#         loss_history.append(avg_loss)  # 记录每个 epoch 的平均训练损失
#
#         # 验证阶段
#         model.eval()  # 设置模型为评估模式
#         val_loss = 0
#         with torch.no_grad():
#             for batch in val_loader:
#                 x_numerical, x_temporal, y = batch  # 注意：移除了类别特征
#                 outputs = model(x_numerical, x_temporal).unsqueeze(1).unsqueeze(1)  # 注意：输入仅包含数值特征和时序特征
#                 loss = criterion(outputs, y)
#                 val_loss += loss.item()
#
#         avg_val_loss = val_loss / len(val_loader)
#         val_loss_history.append(avg_val_loss)  # 记录每个 epoch 的平均验证损失
#
#         # 更新学习率调度器
#         scheduler.step(avg_val_loss)
#
#         end_time = time.time()
#         epoch_duration = end_time - start_time
#         # 早停逻辑
#         if avg_val_loss < best_val_loss:
#             best_val_loss = avg_val_loss
#             epochs_without_improvement = 0
#             # 保存当前最佳模型
#             torch.save(model.state_dict(), f"{file_name}_best.pth")
#             print(f"Epoch {epoch + 1}: Validation loss improved to {avg_val_loss:.4f}. Model saved.")
#         else:
#             epochs_without_improvement += 1
#
#         # 打印训练和验证结果
#         print(f'Epoch [{epoch + 1}/{max_epochs}], '
#               f'Train Loss: {avg_loss:.4f}, '
#               f'Val Loss: {avg_val_loss:.4f}',
#               f'Time: {epoch_duration:.2f} sec')
#
#         # 检查早停条件
#         if epochs_without_improvement >= patience:
#             print(f"Early stopping triggered after {epoch + 1} epochs.")
#             break
#
#         # 检查训练损失是否小于目标量级
#         if avg_loss < target_loss:
#             print(f'Stopping training as train loss reached {target_loss}.')
#             torch.save(model.state_dict(), f"{file_name}_final.pth")
#             print('Final model saved.')
#             break
#
#     print('Training complete.')
#     return model, loss_history, val_loss_history

def train_and_evaluate_model(model_name, model, train_loader, val_loader, test_loader, criterion, file_name,
                             optimizer=None, epochs=10):
    """
    训练并评估模型，并支持 GPU。
    """
    print(f'Training and evaluating model: {model_name}')

    # 检测是否有可用的 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if model_name in ['MLP', 'Custom']:
        # 深度学习模型训练
        model.to(device)  # 将模型移动到指定设备
        if model_name == 'Custom':
            model, _, _ = train_model(train_loader, val_loader, model, criterion, optimizer, file_name, epochs)

        model.eval()  # 设置模型为评估模式

    all_targets = []
    all_predictions = []

    with torch.no_grad():
        if model_name in ['MLP', 'Custom']:
            # 深度学习模型测试阶段
            for x_numerical, x_temporal, y in test_loader:  # 注意：移除了类别特征
                # 将数据移动到指定设备
                x_numerical, x_temporal, y = x_numerical.to(device), x_temporal.to(device), y.to(device)

                if model_name == 'Custom':
                    outputs = model(x_numerical, x_temporal)  # 自定义模型输入
                elif model_name == 'MLP':
                    outputs = model(x_numerical)  # MLP 模型输入

                predictions = torch.sigmoid(outputs).round()  # 二分类用 sigmoid
                predictions = predictions.cpu().numpy().flatten()  # 转换为 NumPy 数组并展平
                all_targets.extend(y.cpu().numpy().flatten())
                all_predictions.extend(predictions)

        else:
            # 传统机器学习模型测试阶段
            for batch in test_loader:
                x, y = batch
                x = x.numpy() if hasattr(x, 'numpy') else x  # 转换为 NumPy 数组
                predictions = model.predict(x)  # 使用模型预测
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions)

    # 计算评估指标
    accuracy = accuracy_score(all_targets, all_predictions)
    precision = precision_score(all_targets, all_predictions)
    recall = recall_score(all_targets, all_predictions)
    f1 = f1_score(all_targets, all_predictions)

    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print()

    return {
        'targets': all_targets,
        'predictions': all_predictions,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def data_loader(x_numerical, x_temporal, y=None, batch_size=128, shuffle=True):
    """
    统一的数据加载器函数。

    参数:
        x_numerical: 数值特征 (形状为 [num_samples, num_numerical_features])。
        x_temporal: 时序特征 (形状为 [num_samples, sequence_length, temporal_feature_size])。
        y: 标签 (形状为 [num_samples, ])，如果为 None，则表示是测试集。
        batch_size: 每个批次的样本数，默认为 128。
        shuffle: 是否在每个 epoch 中打乱数据，默认为 True。

    返回:
        DataLoader 对象。
    """
    # 将输入数据转换为 PyTorch 张量
    x_num_tensor = torch.tensor(x_numerical, dtype=torch.float32)
    x_temp_tensor = torch.tensor(x_temporal, dtype=torch.float32)

    if y is not None:
        # 如果有标签，则创建带有标签的 TensorDataset
        y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)  # 确保标签形状为 [num_samples, 1]
        dataset = TensorDataset(x_num_tensor, x_temp_tensor, y_tensor)
    else:
        # 如果没有标签，则仅包含数值和时序特征
        dataset = TensorDataset(x_num_tensor, x_temp_tensor)

    # 创建 DataLoader
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# 定义一个字典来保存所有的结果
results = {
    'Custom': []
}

# 数据文件路径和模型保存前缀
file_path = 'Data_for_DL/rf_sample.csv'
file_name = 'rf_sample'

# 数据分割（注意：这里不再包含类别特征）
train_data_MM, val_data_MM, test_data_MM, num_numerical_cols, temporal_feature_size, time_step, _, _ = split_and_standardize_data(
    file_path
)

# 提取数据（注意：这里不再包含类别特征）
x_num_train, x_temp_train, y_train = train_data_MM
x_num_val, x_temp_val, y_val = val_data_MM
x_num_test, x_temp_test, y_test = test_data_MM

# DataLoader 参数
batch_size = 128

# 创建 DataLoader（注意：这里不再包含类别特征）
train_loader_for_MyModel = data_loader(x_num_train, x_temp_train, y_train, batch_size=batch_size, shuffle=True)
val_loader_for_MyModel = data_loader(x_num_val, x_temp_val, y_val, batch_size=batch_size, shuffle=False)
test_loader_for_MyModel = data_loader(x_num_test, x_temp_test, y_test, batch_size=batch_size)

# 损失函数
criterion = torch.nn.BCEWithLogitsLoss()

# 构建 Custom 模型（注意：不再需要 category_sizes 参数）
custom_model = build_my_model(
    num_numerical_cols=num_numerical_cols,
    temporal_feature_size=temporal_feature_size,
    num_layers=8,
    nhead=4,
    mlp_hidden_size=[512, 256, 256, 128, 64, 32],
    output_size=1
)

# 定义优化器
custom_optimizer = torch.optim.Adam(custom_model.parameters(), lr=0.0005, weight_decay=4e-5)

# 训练并评估模型
custom_result = train_and_evaluate_model(
    model_name='Custom',
    model=custom_model,
    train_loader=train_loader_for_MyModel,
    val_loader=val_loader_for_MyModel,
    test_loader=test_loader_for_MyModel,
    criterion=criterion,
    file_name=file_name,
    optimizer=custom_optimizer,
    epochs=500
)

# 保存结果
for model_name, result in [('Custom', custom_result)]:
    # 计算 AUC 和混淆矩阵
    auc = roc_auc_score(result['targets'], result['predictions'])
    cm = confusion_matrix(result['targets'], result['predictions'])

    # 将结果保存到字典中
    results[model_name].append({
        'file': file_name,
        'accuracy': result['accuracy'],
        'precision': result['precision'],
        'recall': result['recall'],
        'f1': result['f1'],
        'AUC': auc,
        'Confusion Matrix': cm
    })

# 打印结果
for model_name, result_list in results.items():
    print(f'Model: {model_name}')
    df = pd.DataFrame(result_list)
    print(df)
    print()





