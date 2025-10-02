import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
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

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)  # 归一化后的特征
    X = pd.DataFrame(X_scaled, columns=X.columns)  # 转换回 DataFrame
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    # 转换为PyTorch张量
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=random_state)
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


class CNNnet(torch.nn.Module):
    def __init__(self):
        super(CNNnet, self).__init__()
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=1,
                            out_channels=16,
                            kernel_size=3,
                            stride=1,
                            padding=1),
            torch.nn.BatchNorm1d(16),
            torch.nn.LeakyReLU()
        )
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv1d(16, 32, 3, 1, 1),
            torch.nn.BatchNorm1d(32),
            torch.nn.ReLU()
        )
        self.conv3 = torch.nn.Sequential(
            torch.nn.Conv1d(32, 64, 3, 1, 1),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU()
        )
        self.conv4 = torch.nn.Sequential(
            torch.nn.Conv1d(64, 64, 2, 2, 0),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU()
        )
        self.mlp1 = torch.nn.Linear(704, 256)
        self.mlp2 = torch.nn.Linear(256, 32)

        self.conv5 = torch.nn.Sequential(
            torch.nn.Linear(32, 1),
            torch.nn.Softmax(dim=1))  # nn.Softmax()作为最后一层

    def forward(self, x):
        x = self.conv1(x)

        x = self.conv2(x)
        x = self.conv3(x)

        x = self.conv4(x)
        x = self.mlp1(x.view(x.size(0), -1))
        x = self.mlp2(x)
        x = self.conv5(x)
        # x = x.unsqueeze(1)
        return x

    def initialize_weights(net):
        for m in net.modules():
            if isinstance(m, nn.Conv1d):
                m.weight.data.normal_(0, 0.02)
                m.bias.data.zero_()
            elif isinstance(m, nn.ConvTranspose2d):
                m.weight.data.normal_(0, 0.02)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.02)
                m.bias.data.zero_()



def MLP_train(train_loader, val_loader, model, criterion, optimizer, num_epochs=500, filename=None, target_loss=1e-3):
    """
    训练多层感知机模型的函数。

    参数:
        train_loader (DataLoader): 训练数据的DataLoader。
        model (nn.Module): 要训练的神经网络模型。
        criterion (nn.Module): 损失函数。
        optimizer (torch.optim.Optimizer): 优化器。
        num_epochs (int): 训练的轮数，最大500。
        target_loss (float): 停止训练的损失阈值，缺省为0.001。

    返回:
        model: 训练后的模型。
        loss_history: 每个epoch的平均损失列表。
    """

    # 初始化损失历史记录
    loss_history = []
    val_loss_history = []
    epoch_time_history = []  # 初始化每个epoch的时间记录
    # 训练模型
    for epoch in range(num_epochs):
        start_time = time.time()  # 记录epoch开始的时间
        model.train()  # 将模型设置为训练模式
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs = inputs.unsqueeze(1)
            optimizer.zero_grad()  # 清零梯度缓存
            outputs = model(inputs)
            labels = labels.unsqueeze(1)
            loss = criterion(outputs, labels)
            # 添加L1正则化项
            # l1_loss = model.l1_loss()
            # loss_with_l1 = loss + l1_loss
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # 计算平均损失并记录历史
        epoch_loss = running_loss / len(train_loader)
        loss_history.append(epoch_loss)
        # 验证阶段
        model.eval()  # 将模型设置为评估模式
        val_running_loss = 0.0
        with torch.no_grad():  # 在验证阶段不需要计算梯度
            for val_inputs, val_labels in val_loader:
                val_inputs = val_inputs.unsqueeze(1)
                val_outputs = model(val_inputs)
                val_labels = val_labels.unsqueeze(1)  # 确保标签形状与输出一致
                val_loss = criterion(val_outputs, val_labels)

                # 不需要在验证阶段添加L1正则化项
                val_running_loss += val_loss.item()

        # 计算平均验证损失并记录历史
        epoch_val_loss = val_running_loss / len(val_loader)
        val_loss_history.append(epoch_val_loss)

        end_time = time.time()  # 记录epoch结束的时间
        epoch_duration = end_time - start_time  # 计算epoch持续的时间
        epoch_time_history.append(epoch_duration)  # 添加到时间记录中
        # 每20个epoch打印一次训练和验证损失
        # if (epoch + 1) % 20 == 0 or epoch == num_epochs - 1:  # 在最后一个epoch也打印
        #     print(f'Epoch {epoch + 1}/{num_epochs}, '
        #           f'Train Loss: {epoch_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Time: {epoch_duration:.2f} sec')
        # 打印训练和验证损失
        print(f'Epoch {epoch + 1}/{num_epochs}, '
              f'Train Loss: {epoch_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Time: {epoch_duration:.2f} sec')
        # 检查是否达到停止条件
        if epoch_loss < target_loss or epoch == num_epochs - 1:
            print('Stopping training...')
            save_filename = f"{filename}_MLP_epoch{epoch + 1}.pt"
            torch.save(model.state_dict(), save_filename)  # 保存模型
            print('Model saved.')
            break

    print('Finished Training')

    return model, loss_history, val_loss_history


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
                x = x.unsqueeze(1)
                outputs = model(x)
                predictions = torch.sigmoid(outputs).round()
                predictions = predictions.numpy()
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions)
        else:
            for x, y in train_loader, test_loader:
                x = x.numpy() if hasattr(x, 'numpy') else x  # 转换为NumPy数组
                predictions = model.predict(x)
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions)
            # 二分类用sigmoid，多分类用softmax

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


results = {
    'MLP': [],
    'Custom': []
}

file_path = 'Landslide/paper/Data_for_ML/buffer_sample.csv'
file_name = 'buffer_sample'
X_train, X_val, X_test, y_train, y_val, y_test = split_data_for_DL(
    file_path)
# 加载MyModel data_loader()
bath_size = 32
train_loader_for_MLP = creat_data_loader(X_train, y_train,
                                         batch_size=bath_size, shuffle=True)
val_loader_for_MLP = creat_data_loader(X_val, y_val,
                                       batch_size=bath_size, shuffle=True)
test_loader_for_MLP = creat_data_loader(X_test, y_test,
                                        batch_size=bath_size, shuffle=True)
# 定义损失函数
# MLP_criterion = torch.nn.CrossEntropyLoss()
MLP_criterion = torch.nn.BCEWithLogitsLoss()
# 3. MLP 模型
mlp_model = CNNnet()
print(mlp_model)
mlp_optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.0005, weight_decay=0)
mlp_result = train_and_evaluate_model('MLP',
                                      mlp_model,
                                      train_loader_for_MLP,
                                      val_loader_for_MLP,
                                      test_loader_for_MLP,
                                      MLP_criterion,
                                      file_name,
                                      mlp_optimizer,
                                      epochs=500)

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
