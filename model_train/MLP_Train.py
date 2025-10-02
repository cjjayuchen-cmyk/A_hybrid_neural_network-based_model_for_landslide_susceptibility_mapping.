import pandas as pd
import torch
import torch.nn.init as init
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np
import torch.nn as nn
import math
import time
from torch.optim.lr_scheduler import ReduceLROnPlateau
# 导入必要的库
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, confusion_matrix
import os


def split_data_for_DL(file_path, test_size=0.2, val_size=0.2, random_state=42):
    # 加载处理过的数据
    data = pd.read_csv(file_path)
    # 分离特征和标签
    X = data.drop(columns=['label', 'OBJECTID', 'long', 'lat', 'sources'])
    y = data['label']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)  # 归一化后的特征
    X = pd.DataFrame(X_scaled, columns=X.columns)  # 转换回 DataFrame
    # print(X.head())
    # 分割数据

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                        random_state=random_state, stratify= y)
    # 转换为PyTorch张量
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size,
                                                      random_state=random_state, stratify=y_train)
    X_train = torch.tensor(X_train.values, dtype=torch.float32)
    X_test = torch.tensor(X_test.values, dtype=torch.float32)
    X_val = torch.tensor(X_val.values, dtype=torch.float32)
    y_val = torch.tensor(y_val.values, dtype=torch.float32)
    y_train = torch.tensor(y_train.values, dtype=torch.float32)
    y_test = torch.tensor(y_test.values, dtype=torch.float32)
    return X_train, X_val, X_test, y_train, y_val, y_test


def creat_data_loader(X, y, batch_size=64, shuffle=True):
    dataset = TensorDataset(X, y)

    # 创建DataLoader
    Data_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)

    return Data_loader


# class MLPModel(nn.Module):
#     def __init__(self, input_size, hidden_layer_sizes, output_size):
#         super(MLPModel, self).__init__()
#
#         layers = []
#
#         # 创建输入层到第一个隐藏层
#         layers.append(nn.Linear(input_size, hidden_layer_sizes[0]))
#         layers.append(nn.BatchNorm1d(hidden_layer_sizes[0]))
#         layers.append(nn.ReLU())
#
#         # 创建更多隐藏层
#         for i in range(1, len(hidden_layer_sizes)):
#             layers.append(nn.Linear(hidden_layer_sizes[i - 1], hidden_layer_sizes[i]))
#             layers.append(nn.BatchNorm1d(hidden_layer_sizes[i]))
#             layers.append(nn.ReLU())
#
#         # 创建输出层
#         layers.append(nn.Linear(hidden_layer_sizes[-1], output_size))
#         layers.append(nn.Softmax(dim=1))
#
#         # 将所有层组合成一个连续的模块
#         self.model = nn.Sequential(*layers)
#
#     def forward(self, x):
#         # 通过模型传播数据
#         x = self.model(x)
#         return x
#
#     @staticmethod
#     def initialize_weights(net):
#         """
#         权重初始化函数
#         """
#         for m in net.modules():
#             if isinstance(m, nn.Linear):  # 初始化全连接层
#                 init.xavier_uniform_(m.weight)  # 使用 Xavier 初始化
#                 if m.bias is not None:
#                     init.zeros_(m.bias)  # 偏置初始化为零
#             elif isinstance(m, nn.BatchNorm1d):  # 初始化 BatchNorm 层
#                 init.constant_(m.weight, 1)
#                 init.constant_(m.bias, 0)
#     # def l1_loss(self):
#     #     l1_norm = sum(p.abs().sum() for p in self.parameters())
#     #     return self.l1_lambda * l1_norm
class MLPModel(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size, dropout_prob=0.3):
        super(MLPModel, self).__init__()

        layers = []

        # 创建输入层到第一个隐藏层
        layers.append(nn.Linear(input_size, hidden_layer_sizes[0]))
        layers.append(nn.BatchNorm1d(hidden_layer_sizes[0]))
        layers.append(nn.LeakyReLU(negative_slope=0.01))
        layers.append(nn.Dropout(dropout_prob))  # 添加 Dropout 层

        # 创建更多隐藏层
        for i in range(1, len(hidden_layer_sizes)):
            layers.append(nn.Linear(hidden_layer_sizes[i - 1], hidden_layer_sizes[i]))
            layers.append(nn.BatchNorm1d(hidden_layer_sizes[i]))
            layers.append(nn.LeakyReLU(negative_slope=0.01))
            layers.append(nn.Dropout(dropout_prob))  # 添加 Dropout 层

        # 创建输出层
        layers.append(nn.Linear(hidden_layer_sizes[-1], output_size))
        # layers.append(nn.Softmax(dim=1))

        # 将所有层组合成一个连续的模块
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        # 通过模型传播数据
        x = self.model(x)
        return x

    @staticmethod
    def initialize_weights(net):
        """
        权重初始化函数
        """
        for m in net.modules():
            if isinstance(m, nn.Linear):  # 初始化全连接层
                init.xavier_uniform_(m.weight)  # 使用 Xavier 初始化
                if m.bias is not None:
                    init.zeros_(m.bias)  # 偏置初始化为零
            elif isinstance(m, nn.BatchNorm1d):  # 初始化 BatchNorm 层
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)


def build_MLP_model(input_size, hidden_layer_sizes, output_size):
    model = MLPModel(input_size, hidden_layer_sizes, output_size)
    return model


# def MLP_train(train_loader, val_loader, model, criterion, optimizer, num_epochs=500,
#               filename=None, target_loss=1e-3, patience=30, factor=0.5, threshold=1e-4):
#     """
#     训练多层感知机模型的函数。
#
#     参数:
#         train_loader (DataLoader): 训练数据的 DataLoader。
#         val_loader (DataLoader): 验证数据的 DataLoader。
#         model (nn.Module): 要训练的神经网络模型。
#         criterion (nn.Module): 损失函数。
#         optimizer (torch.optim.Optimizer): 优化器。
#         num_epochs (int): 最大训练轮数，默认为 500。
#         filename (str): 保存模型的文件名前缀。
#         target_loss (float): 停止训练的损失阈值，默认为 0.001。
#         patience (int): 早停机制的容忍次数，默认为 10。
#         factor (float): 学习率调度器的学习率缩减因子，默认为 0.5。
#         threshold (float): 学习率调度器检测验证损失变化的阈值，默认为 1e-4。
#
#     返回:
#         model: 训练后的模型。
#         loss_history: 每个 epoch 的平均训练损失列表。
#         val_loss_history: 每个 epoch 的平均验证损失列表。
#     """
#
#     # 初始化损失历史记录
#     loss_history = []
#     val_loss_history = []
#     epoch_time_history = []  # 初始化每个 epoch 的时间记录
#
#     # 定义早停相关参数
#     best_val_loss = float('inf')  # 初始化最佳验证损失
#     trigger_times = 0  # 记录触发早停的次数
#
#     # 定义学习率调度器
#     scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=factor, patience=patience // 3,
#                                   threshold=threshold, verbose=True)
#
#     # 训练模型
#     for epoch in range(num_epochs):
#         start_time = time.time()  # 记录 epoch 开始的时间
#
#         # 训练阶段
#         model.train()  # 将模型设置为训练模式
#         running_loss = 0.0
#         for inputs, labels in train_loader:
#             optimizer.zero_grad()  # 清零梯度缓存
#             outputs = model(inputs)
#             labels = labels.unsqueeze(1) if len(labels.shape) == 1 else labels  # 确保标签形状与输出一致
#             loss = criterion(outputs, labels)
#             loss.backward()
#             # 梯度裁剪
#             # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#             running_loss += loss.item()
#
#         # 计算平均训练损失并记录历史
#         epoch_loss = running_loss / len(train_loader)
#         loss_history.append(epoch_loss)
#
#         # 验证阶段
#         model.eval()  # 将模型设置为评估模式
#         val_running_loss = 0.0
#         with torch.no_grad():  # 在验证阶段不需要计算梯度
#             for val_inputs, val_labels in val_loader:
#                 val_outputs = model(val_inputs)
#                 val_labels = val_labels.unsqueeze(1) if len(val_labels.shape) == 1 else val_labels
#                 val_loss = criterion(val_outputs, val_labels)
#                 val_running_loss += val_loss.item()
#
#         # 计算平均验证损失并记录历史
#         epoch_val_loss = val_running_loss / len(val_loader)
#         val_loss_history.append(epoch_val_loss)
#
#         # 更新学习率调度器
#         scheduler.step(epoch_val_loss)
#
#         # 计算 epoch 持续时间
#         end_time = time.time()
#         epoch_duration = end_time - start_time
#         epoch_time_history.append(epoch_duration)
#
#         # 打印训练和验证损失
#         print(f'Epoch {epoch + 1}/{num_epochs}, '
#               f'Train Loss: {epoch_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Time: {epoch_duration:.2f} sec')
#
#         # 更新早停机制
#         if epoch_val_loss < best_val_loss:  # 如果验证损失降低
#             best_val_loss = epoch_val_loss
#             trigger_times = 0  # 重置触发次数
#             # 保存当前最佳模型
#             save_filename = f"{filename}_MLP_best.pt" if filename else "MLP_best.pt"
#             torch.save(model.state_dict(), save_filename)
#             print(f"Validation loss decreased ({best_val_loss:.4f}). Model saved.")
#         else:  # 如果验证损失没有降低
#             trigger_times += 1
#             print(f"Validation loss did not decrease for {trigger_times} times.")
#
#         # 检查是否达到停止条件
#         if trigger_times >= patience:  # 如果触发次数超过容忍值
#             print(f"Early stopping triggered after {epoch + 1} epochs.")
#             break
#
#         # 如果达到目标损失或最后一个 epoch 也停止
#         if epoch_loss < target_loss or epoch == num_epochs - 1:
#             print('Stopping training...')
#             save_filename = f"{filename}_MLP_drop0.2_epoch{epoch + 1}.pt" if filename else f"MLP_drop0.2_epoch{epoch + 1}.pt"
#             torch.save(model.state_dict(), save_filename)  # 保存模型
#             print('Model saved.')
#             break
#
#     print('Finished Training')
#
#     return model, loss_history, val_loss_history
def evaluate_metrics(targets, predictions, threshold=0.5):
    """
    根据给定的阈值计算多个性能指标。
    """
    binary_predictions = (predictions >= threshold).astype(int)
    accuracy = accuracy_score(targets, binary_predictions)
    recall = recall_score(targets, binary_predictions)
    precision = precision_score(targets, binary_predictions)
    f1 = f1_score(targets, binary_predictions)
    return {
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "f1_score": f1
    }


def find_best_threshold_and_metrics(targets, predictions, threshold_range=np.arange(0.35, 0.55, 0.01)):
    """
    找到最佳的分类阈值，并计算对应的多个性能指标。
    """
    best_threshold = None
    best_metrics = {"accuracy": 0, "recall": 0, "precision": 0}

    for threshold in threshold_range:
        metrics = evaluate_metrics(targets, predictions, threshold)
        print(
            f"Threshold: {threshold:.2f}, accuracy: {metrics["accuracy"]:.4f}, Recall: {metrics['recall']:.4f}, Precision: {metrics['precision']:.4f}")

        if 0.5 * metrics["accuracy"] + 0.5 * metrics["recall"] + 0.5 * metrics['precision'] > 0.5 * best_metrics[
            "accuracy"] + 0.5 * best_metrics["recall"] + 0.5 * best_metrics['precision']:
            best_threshold = threshold
            best_metrics = metrics

    # 使用最佳阈值重新计算所有指标
    final_metrics = evaluate_metrics(targets, predictions, best_threshold)
    return {"threshold": best_threshold, "metrics": final_metrics}



def MLP_train(train_loader, val_loader, model, criterion, optimizer, num_epochs=500,
              filename=None, target_loss=1e-3, patience=30, factor=0.5, threshold=1e-4):
    """
    训练多层感知机模型的函数，支持 GPU 运行。

    参数:
        train_loader (DataLoader): 训练数据的 DataLoader。
        val_loader (DataLoader): 验证数据的 DataLoader。
        model (nn.Module): 要训练的神经网络模型。
        criterion (nn.Module): 损失函数。
        optimizer (torch.optim.Optimizer): 优化器。
        num_epochs (int): 最大训练轮数，默认为 500。
        filename (str): 保存模型的文件名前缀。
        target_loss (float): 停止训练的损失阈值，默认为 0.001。
        patience (int): 早停机制的容忍次数，默认为 10。
        factor (float): 学习率调度器的学习率缩减因子，默认为 0.5。
        threshold (float): 学习率调度器检测验证损失变化的阈值，默认为 1e-4。

    返回:
        model: 训练后的模型。
        loss_history: 每个 epoch 的平均训练损失列表。
        val_loss_history: 每个 epoch 的平均验证损失列表。
    """

    # 检查是否有可用的 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 将模型移动到 GPU（如果可用）
    model.to(device)

    # 初始化损失历史记录
    loss_history = []
    val_loss_history = []
    epoch_time_history = []  # 初始化每个 epoch 的时间记录

    # 定义早停相关参数
    best_val_loss = float('inf')  # 初始化最佳验证损失
    trigger_times = 0  # 记录触发早停的次数

    # 定义学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=factor,
                                                           patience=patience // 6 , threshold=threshold, verbose=True)

    # 训练模型
    for epoch in range(num_epochs):
        start_time = time.time()  # 记录 epoch 开始的时间

        # 训练阶段
        model.train()  # 将模型设置为训练模式
        running_loss = 0.0
        for inputs, labels in train_loader:
            # 将数据移动到 GPU（如果可用）
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()  # 清零梯度缓存
            outputs = model(inputs)
            labels = labels.unsqueeze(1) if len(labels.shape) == 1 else labels  # 确保标签形状与输出一致
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # 计算平均训练损失并记录历史
        epoch_loss = running_loss / len(train_loader)
        loss_history.append(epoch_loss)

        # 验证阶段
        model.eval()  # 将模型设置为评估模式
        val_running_loss = 0.0
        with torch.no_grad():  # 在验证阶段不需要计算梯度
            for val_inputs, val_labels in val_loader:
                # 将数据移动到 GPU（如果可用）
                val_inputs, val_labels = val_inputs.to(device), val_labels.to(device)

                val_outputs = model(val_inputs)
                val_labels = val_labels.unsqueeze(1) if len(val_labels.shape) == 1 else val_labels
                val_loss = criterion(val_outputs, val_labels)
                val_running_loss += val_loss.item()

        # 计算平均验证损失并记录历史
        epoch_val_loss = val_running_loss / len(val_loader)
        val_loss_history.append(epoch_val_loss)

        # 更新学习率调度器
        scheduler.step(epoch_val_loss)

        # 计算 epoch 持续时间
        end_time = time.time()
        epoch_duration = end_time - start_time
        epoch_time_history.append(epoch_duration)

        # 打印训练和验证损失
        print(f'Epoch {epoch + 1}/{num_epochs}, '
              f'Train Loss: {epoch_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Time: {epoch_duration:.2f} sec')

        # 更新早停机制
        if epoch_val_loss < best_val_loss:  # 如果验证损失降低
            best_val_loss = epoch_val_loss
            trigger_times = 0  # 重置触发次数
            # 保存当前最佳模型
            save_filename = f"{filename}_MLP_best.pt" if filename else "MLP_best.pt"
            torch.save(model.state_dict(), save_filename)
            print(f"Validation loss decreased ({best_val_loss:.4f}). Model saved.")
        else:  # 如果验证损失没有降低
            trigger_times += 1
            print(f"Validation loss did not decrease for {trigger_times} times.")

        # 检查是否达到停止条件
        if trigger_times >= patience:  # 如果触发次数超过容忍值
            print(f"Early stopping triggered after {epoch + 1} epochs.")
            break

        # 如果达到目标损失或最后一个 epoch 也停止
        if epoch_loss < target_loss or epoch == num_epochs - 1:
            print('Stopping training...')
            save_filename = f"{filename}_MLP_drop0.2_epoch{epoch + 1}.pt" if filename else f"MLP_drop0.2_epoch{epoch + 1}.pt"
            torch.save(model.state_dict(), save_filename)  # 保存模型
            print('Model saved.')
            break

    print('Finished Training')

    return model, loss_history, val_loss_history

# def train_and_evaluate_model(model_name, model, train_loader, val_loader, test_loader, criterion,
#                              file_name, optimizer=None, epochs=10):
#     print(f'Training and evaluating model: {model_name}')
#
#     if model_name in ['MLP', 'Custom']:
#         # 深度学习模型训练
#         if model_name == 'MLP':
#             model, _, _ = MLP_train(train_loader, val_loader, model, criterion, optimizer, epochs, file_name)
#         # elif model_name == 'Custom':
#         # model, _,  _ = train_model(train_loader, val_loader,model, criterion, optimizer,file_name, epochs)
#         model.eval()
#     all_targets = []
#     all_predictions = []
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     with torch.no_grad():
#         if model_name == 'Custom':
#             for x_numerical, x_categorical, x_temporal, y in test_loader:
#                 outputs = model(x_numerical, x_categorical, x_temporal)
#                 predictions = torch.sigmoid(outputs).round()
#                 predictions = predictions.numpy()  # 二分类用sigmoid，多分类用softmax
#                 all_targets.extend(y.numpy())
#                 all_predictions.extend(predictions)
#         elif model_name == 'MLP':
#             for x, y in test_loader:
#                 x, y = x.to(device), y.to(device)  # 将数据移动到设备（GPU 或 CPU）
#                 outputs = model(x)  # 前向传播
#                 predictions = torch.sigmoid(outputs).round()  # 使用 sigmoid 函数并将结果四舍五入
#
#                 # 将张量移动到 CPU 并转换为 NumPy 数组
#                 all_targets.extend(y.cpu().numpy())  # 将目标值从 GPU 移动到 CPU 并转换为 NumPy 数组
#                 all_predictions.extend(predictions.cpu().numpy())  # 将预测值从 GPU 移动到 CPU 并转换为 NumPy 数组
#         else:
#             for x, y in train_loader, test_loader:
#                 x = x.numpy() if hasattr(x, 'numpy') else x  # 转换为NumPy数组
#                 predictions = model.predict(x)
#                 all_targets.extend(y.numpy())
#                 all_predictions.extend(predictions)
#             # 二分类用sigmoid，多分类用softmax
#
#     # 计算评估指标
#     accuracy = accuracy_score(all_targets, all_predictions)
#     precision = precision_score(all_targets, all_predictions)
#     recall = recall_score(all_targets, all_predictions)
#     f1 = f1_score(all_targets, all_predictions)
#
#     print(f'Accuracy: {accuracy:.4f}')
#     print(f'Precision: {precision:.4f}')
#     print(f'Recall: {recall:.4f}')
#     print(f'F1 Score: {f1:.4f}')
#     print()
#     return {
#         'targets': all_targets,
#         'predictions': all_predictions,
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1
#     }


def train_and_evaluate_model(model_name, model, train_loader, val_loader, test_loader, criterion,
                             file_name, optimizer=None, epochs=10):
    print(f'Training and evaluating model: {model_name}')

    if model_name in ['MLP', 'Custom']:
        # 深度学习模型训练
        if model_name == 'MLP':
            model, _, _ = MLP_train(train_loader, val_loader, model, criterion, optimizer, epochs, file_name)
        # elif model_name == 'Custom':
        # model, _,  _ = train_model(train_loader, val_loader,model, criterion, optimizer,file_name, epochs)
        model.eval()
    all_targets = []
    all_predictions = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        if model_name == 'Custom':
            for x_numerical, x_categorical, x_temporal, y in test_loader:
                outputs = model(x_numerical, x_categorical, x_temporal)
                predictions = torch.sigmoid(outputs).round()
                predictions = predictions.numpy()  # 二分类用sigmoid，多分类用softmax
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions)
        elif model_name == 'MLP':
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)  # 将数据移动到设备（GPU 或 CPU）
                outputs = model(x)  # 前向传播
                predictions = torch.sigmoid(outputs).round()  # 使用 sigmoid 函数并将结果四舍五入

                # 将张量移动到 CPU 并转换为 NumPy 数组
                all_targets.extend(y.cpu().numpy())  # 将目标值从 GPU 移动到 CPU 并转换为 NumPy 数组
                all_predictions.extend(predictions.cpu().numpy())  # 将预测值从 GPU 移动到 CPU 并转换为 NumPy 数组
        else:
            for x, y in train_loader, test_loader:
                x = x.numpy() if hasattr(x, 'numpy') else x  # 转换为NumPy数组
                predictions = model.predict(x)
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions)
            # 二分类用sigmoid，多分类用softmax
    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)

    # 寻找最佳阈值并计算最终指标
    best_result = find_best_threshold_and_metrics(all_targets, all_predictions)
    # 计算评估指标
    accuracy = best_result['metrics']['accuracy']
    precision = best_result['metrics']['precision']
    recall = best_result['metrics']['recall']
    f1 = best_result['metrics']['f1_score']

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


import torch
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
import numpy as np


def evaluate_model_from_checkpoint(model_name, checkpoint_path, test_loader, criterion):
    """
    从保存的检查点文件中加载模型，并在测试集上进行评估。

    参数:
        model_name (str): 模型名称（如 'MLP' 或 'Custom'）。
        checkpoint_path (str): 模型检查点文件路径（.pt 文件）。
        test_loader (DataLoader): 测试数据加载器。
        criterion (torch.nn.Module): 损失函数。

    返回:
        dict: 包含评估指标的结果字典。
    """
    print(f'Evaluating model: {model_name} from checkpoint: {checkpoint_path}')

    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_state_dict = torch.load(checkpoint_path, map_location=device)

    if model_name == 'MLP':
        # 假设你有一个构建 MLP 模型的函数
        model = build_MLP_model(input_size=len(X_train[0]), hidden_layer_sizes=[256, 256, 1024, 256, 256, 128, 64
]
, output_size=1)
        # model.load_state_dict(checkpoint['model_state_dict'])  # 加载模型参数
    # elif model_name == 'Custom':
    #     # 根据你的自定义模型结构调整
    #     # model = CustomModel(...)  # 替换为你的自定义模型初始化代码
    #     # model.load_state_dict(checkpoint['model_state_dict'])  # 加载模型参数
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    model.load_state_dict(model_state_dict)
    model.to(device)  # 将模型移动到设备
    model.eval()  # 设置为评估模式

    # 初始化目标和预测列表
    all_targets = []
    all_probabilities = []

    # 在测试集上进行预测
    with torch.no_grad():
        if model_name == 'Custom':
            for x_numerical, x_categorical, x_temporal, y in test_loader:
                x_numerical, x_categorical, x_temporal, y = (
                    x_numerical.to(device), x_categorical.to(device), x_temporal.to(device), y.to(device)
                )
                outputs = model(x_numerical, x_categorical, x_temporal)
                probabilities = torch.sigmoid(outputs).cpu().numpy()  # 获取概率值
                all_targets.extend(y.cpu().numpy())
                all_probabilities.extend(probabilities.flatten())
        elif model_name == 'MLP':
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)  # 将数据移动到设备
                outputs = model(x)  # 前向传播
                probabilities = torch.sigmoid(outputs).cpu().numpy()  # 获取概率值
                all_targets.extend(y.cpu().numpy())
                all_probabilities.extend(probabilities.flatten())
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

    # 转换为目标和预测数组
    all_targets = np.array(all_targets)
    all_probabilities = np.array(all_probabilities)

    # 寻找最佳阈值并计算最终指标
    best_result = find_best_threshold_and_metrics(all_targets, all_probabilities)

    # 提取指标
    accuracy = best_result['metrics']['accuracy']
    precision = best_result['metrics']['precision']
    recall = best_result['metrics']['recall']
    f1 = best_result['metrics']['f1_score']
    best_threshold = best_result['threshold']

    # 打印结果
    print(f'Best Threshold: {best_threshold:.2f}')
    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print()

    return {
        'targets': all_targets,
        'predictions': (all_probabilities >= best_threshold).astype(int),
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'best_threshold': best_threshold
    }




results = {
    'MLP': [],
    'Custom': []
}

file_path = 'Data_for_DL/iv_sample.csv'
file_name = 'iv_sample_mlp'
X_train, X_val, X_test, y_train, y_val, y_test = split_data_for_DL(
    file_path)
# 加载MyModel data_loader()
bath_size = 128
train_loader_for_MLP = creat_data_loader(X_train, y_train,
                                         batch_size=bath_size, shuffle=True)
val_loader_for_MLP = creat_data_loader(X_val, y_val,
                                       batch_size=bath_size, shuffle=True)
test_loader_for_MLP = creat_data_loader(X_test, y_test,
                                        batch_size=bath_size, shuffle=True)
# 定义损失函数
MLP_criterion = torch.nn.BCEWithLogitsLoss()

# 3. MLP 模型
mlp_model = build_MLP_model(input_size=len(X_train[0]), hidden_layer_sizes=[256, 256, 1024, 256, 256, 128, 64
]
, output_size=1)  # 根据数据调整参数
MLPModel.initialize_weights(mlp_model)
mlp_optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.0005, weight_decay=1e-3)
# 训练和评估
# mlp_result = train_and_evaluate_model('MLP',
#                                       mlp_model,
#                                       train_loader_for_MLP,
#                                       val_loader_for_MLP,
#                                       test_loader_for_MLP,
#                                       MLP_criterion,
#                                       file_name,
#                                       mlp_optimizer,
#                                       epochs=500)
# 仅评估
# 定义参数
model_name = 'MLP'
checkpoint_path = 'path_pt/iv_sample_mlp_MLP_best.pt'
mlp_result = evaluate_model_from_checkpoint(model_name, checkpoint_path, test_loader_for_MLP,MLP_criterion)

for model_name, result in [('MLP', mlp_result)]:
    # , ('LGB', lgb_result), ('MLP', mlp_result)                       ('Custom', custom_result)]:
    auc = roc_auc_score(result['targets'], result['predictions'])
    cm = confusion_matrix(result['targets'], result['predictions'])
    results[model_name].append({
        'file': file_name,
        'accuracy': result['accuracy'],
        'precision': result['precision'],
        'recall': result['recall'],
        'f1': result['f1'],
        'AUC': auc,
        'Confusion Matrix': cm
    })
# 打印出结果
for model_name, result in results.items():
    print(f'Model: {model_name}')
    df = pd.DataFrame(result)
    # csv_file_name = f'{model_name}_results.csv'
    # df.to_csv(csv_file_name, index=False)
    print(df)
    print()
