import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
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



def split_data_for_Mymodel(file_path, test_size=0.2, val_size = 0.2,random_state=42):
    # 加载数据
    data = pd.read_csv(file_path)
    X = data.drop(columns=['label', 'OBJECTID', 'long', 'lat', 'sources'])
    # 分离特征和标签
    y = data['label'].values
    # Numerical features
    numerical_features = [
        'Slope', 'Roughness', 'profile_curvature', 'plan_curvature',
        'Altitude', 'DTF', 'DTR', 'DTW'
    ]

    # Temporal features
    temporal_features = (
            [f'FVC_{year}' for year in range(2014, 2021)] +
            [f'GDP_{year}' for year in range(2014, 2021)] +
            [f'NDVI_{year}' for year in range(2014, 2021)] +
            [f'population_density_{year}' for year in range(2014, 2021)] +
            [f'人均道路{year}' for year in range(2014, 2021)] +
            [f'道路密度{year}' for year in range(2014, 2021)] +
            [f'管网密度{year}' for year in range(2014, 2021)] +
            [f'月均降雨{year}{month:02d}' for year in range(2014, 2021)]
            # + ['dummy_feature{year}' for year in range(2014, 2021)]
    )

    x_numerical = data[numerical_features].values
    x_categorical = data[categorical_features].values
    x_temporal = []
    for feature_set in temporal_features:
        if feature_set.startswith('dummy_feature'):
            # 添加一个全零特征
            feature_data = np.zeros(data.shape[0])
        else:
            # 提取每个 feature_set 并将其形状转换为 (样本数, 时间步长)
            feature_data = np.array(data[feature_set].values)
        #  print(f"Feature {feature_set}: shape {feature_data.shape}")
        x_temporal.append(feature_data)
    # 转换为张量并调整维度
    x_temporal = np.stack(x_temporal, axis=-1)  # 形状为 (样本数, 时间步长, 特征数)
    x_temporal = torch.tensor(x_temporal, dtype=torch.float32)
    # 第一次划分：训练集 + 临时测试集
    x_num_train, x_num_test, x_cat_train, x_cat_test, x_temp_train, x_temp_test, y_train, y_test = train_test_split(
        x_numerical, x_categorical, x_temporal, y, test_size=test_size, random_state=random_state
    )

    # 第二次划分：训练集 + 验证集
    x_num_train, x_num_val, x_cat_train, x_cat_val, x_temp_train, x_temp_val, y_train, y_val = train_test_split(
        x_num_train, x_cat_train, x_temp_train, y_train, test_size=val_size, random_state=random_state
    )

    # 转换为PyTorch张量
    x_num_train = torch.tensor(x_num_train, dtype=torch.float32)
    x_num_val = torch.tensor(x_num_val, dtype=torch.float32)
    x_num_test = torch.tensor(x_num_test, dtype=torch.float32)
    x_cat_train = torch.tensor(x_cat_train, dtype=torch.long)
    x_cat_val = torch.tensor(x_cat_val, dtype=torch.long)
    x_cat_test = torch.tensor(x_cat_test, dtype=torch.long)
    x_temp_train = x_temp_train.clone().detach().view(x_num_train.shape[0], -1, len(temporal_features) // 7)
    x_temp_val = x_temp_val.clone().detach().view(x_num_val.shape[0], -1, len(temporal_features) // 7)
    x_temp_test = x_temp_test.clone().detach().view(x_num_test.shape[0], -1, len(temporal_features) // 7)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    # 自动推断参数
    num_numerical_cols = len(numerical_features)
    category_sizes = [int(data[cat_feature].max()) + 1 for cat_feature in categorical_features]  # 类别从0开始
    temporal_feature_size = len(temporal_features) // 7

    return (x_num_train, x_cat_train, x_temp_train, y_train), \
        (x_num_val, x_cat_val, x_temp_val, y_val), \
        (x_num_test, x_cat_test, x_temp_test, y_test), \
        num_numerical_cols, category_sizes, temporal_feature_size

    # # 自动推断参数
    # num_numerical_cols = len(numerical_features)
    # category_sizes = [int(data[cat_feature].max()) for cat_feature in categorical_features]
    # # for category in category_sizes:
    # #     assert isinstance(category, int) and category > 0, f"Invalid category size: {category}"
    # # print(category_sizes)
    # # for i, size in enumerate(category_sizes):
    # #     max_index = max(data[categorical_features[i]])
    # #     if max_index >= size:
    # #         print(f"Error: Feature {categorical_features[i]} max index {max_index} is out of bounds for size {size}")
    # temporal_feature_size = len(temporal_features) // 7
    # # print(temporal_feature_size)
    #
    # return (x_num_train, x_cat_train, x_temp_train, y_train), (
    # x_num_test, x_cat_test, x_temp_test, y_test), num_numerical_cols, category_sizes, temporal_feature_size


def create_train_loader_Mymodel(x_num_train, x_cat_train, x_temp_train, y_train, batch_size=64, shuffle=True):
    # 创建TensorDataset，将数据组织为元组
    train_dataset = TensorDataset(x_num_train, x_cat_train, x_temp_train, y_train)

    # 创建DataLoader
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=shuffle)

    return train_loader


def create_test_loader_Mymodel(x_num_test, x_cat_test, x_temp_test, y_test, batch_size=64, shuffle=True):
    # 创建TensorDataset，将数据组织为元组
    test_dataset = TensorDataset(x_num_test, x_cat_test, x_temp_test, y_test)

    # 创建DataLoader
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=shuffle)

    return test_loader

def create_val_loader_Mymodel(x_num_val, x_cat_val, x_temp_val, y_val, batch_size=64, shuffle=False):
    # 创建TensorDataset，将数据组织为元组
    val_dataset = TensorDataset(x_num_val, x_cat_val, x_temp_val, y_val)

    # 创建DataLoader
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=shuffle)

    return val_loader

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.4, max_len=5000):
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
        # 确保 x 的第一维（seq_len）与位置编码的行数匹配
        # x 的形状为 (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0), :]  # 加上位置编码
        return self.dropout(x)


# Transformer Encoder处理时序特征
class TimeSeriesTransformerEncoder(nn.Module):
    def __init__(self, feature_size, num_layers, nhead, dim_feedforward=512, dropout=0.1):
        super(TimeSeriesTransformerEncoder, self).__init__()
        self.positional_encoding = PositionalEncoding(feature_size, dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=feature_size, nhead=nhead, dim_feedforward=dim_feedforward,
                                                   dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, src):
        src = self.positional_encoding(src)
        output = self.transformer_encoder(src)
        return output.mean(dim=1)


# 数值特征和类别特征的Encoder
class FeatureEncoder(nn.Module):
    def __init__(self, num_numerical_cols, embedding_size, category_sizes):
        super(FeatureEncoder, self).__init__()
        self.numerical_bn = nn.BatchNorm1d(num_numerical_cols)

    def forward(self, x_numerical, x_categorical):
        numerical_features = self.numerical_bn(x_numerical)
        categorical_features = x_categorical
        return torch.cat([numerical_features, categorical_features], dim=1)


# 完整模型
class MyModel(nn.Module):
    def __init__(self, num_numerical_cols, category_sizes, temporal_feature_size, num_layers, nhead, embedding_size,
                 mlp_hidden_size, output_size,dropout_rate = 0.5):
        super(MyModel, self).__init__()
        # self.input_size = (len(category_sizes) + 1) * embedding_size + temporal_feature_size
        self.feature_encoder = FeatureEncoder(num_numerical_cols, embedding_size, category_sizes)
        self.temporal_feature_encoder = TimeSeriesTransformerEncoder(temporal_feature_size, num_layers, nhead)
        # 动态构建 MLP
        mlp_layers = []
        input_size = 310  # 输入特征维度
        for i, hidden_size in enumerate(mlp_hidden_size):
            mlp_layers.append(nn.Linear(input_size, hidden_size))
            mlp_layers.append(nn.BatchNorm1d(hidden_size))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout_rate))  # 添加 Dropout 层
            input_size = hidden_size  # 更新输入维度

        # 输出层
        mlp_layers.append(nn.Linear(input_size, output_size))

        # 组合成 Sequential
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x_numerical, x_categorical, x_temporal):
        feature_embedding = self.feature_encoder(x_numerical, x_categorical)
        # print(f"Feature embedding shape: {feature_embedding.shape}")  # 例如 (64, 310)
        temporal_embedding = self.temporal_feature_encoder(x_temporal)
        # print(f"Temporal embedding shape: {temporal_embedding.shape}")  # 例如 (64, 20)
        temporal_embedding = self.temporal_feature_encoder(x_temporal)
        combined_embedding = torch.cat([feature_embedding, temporal_embedding], dim=1)
        # print(f"Combined embedding shape: {combined_embedding.shape}")  # 例如 (64, 330)
        output = self.mlp(combined_embedding).squeeze(1)
        return output


def build_my_model(num_numerical_cols, category_sizes, temporal_feature_size, num_layers, nhead, embedding_size,
                   mlp_hidden_size, output_size):
    """
    num_numerical_cols：数值特征的数量。
    category_sizes：一个列表，其中包含每个类别特征的唯一值数量。
    temporal_feature_size：每个时间步长的特征维度。
    num_layers、nhead：Transformer Encoder的层数和每个multi-head attention的头数。
    embedding_size：嵌入层的维度。
    mlp_hidden_size：MLP中隐藏层的大小。
    output_size：模型输出大小，这取决于您的任务（例如，二分类问题的输出大小为1）。
    """
    model = MyModel(
        num_numerical_cols=num_numerical_cols,
        category_sizes=category_sizes,
        temporal_feature_size=temporal_feature_size,
        num_layers=num_layers,
        nhead=nhead,
        embedding_size=embedding_size,
        mlp_hidden_size=[512,128,64],
        output_size=output_size
    )
    return model


# def train_model(train_loader, model, criterion, optimizer, file_name, max_epochs=500, target_loss=1e-3):
#     model.train()  # 设置模型为训练模式
#     loss_history = []  # 初始化损失历史记录
#     epoch_time_history = []  # 初始化每个epoch的时间记录
#
#     for epoch in range(max_epochs):
#         start_time = time.time()  # 记录epoch开始的时间
#         total_loss = 0
#         for batch in train_loader:
#             x_numerical, x_categorical, x_temporal, y = batch
#
#             optimizer.zero_grad()  # 清除之前的梯度
#
#             # 前向传播
#             try:
#                 outputs = model(x_numerical, x_categorical, x_temporal)
#             except IndexError as e:
#                 print(f"An index error occurred with input indices: {x_categorical}")
#                 raise e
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
#         loss_history.append(avg_loss)  # 记录每个epoch的平均损失
#
#         end_time = time.time()  # 记录epoch结束的时间
#         epoch_duration = end_time - start_time  # 计算epoch持续的时间
#         epoch_time_history.append(epoch_duration)  # 添加到时间记录中
#
#         print(f'Epoch [{epoch + 1}/{max_epochs}], Loss: {avg_loss:.4f}, Time: {epoch_duration:.2f} sec')
#
#         # 检查损失是否小于目标量级或者达到最大epoch数
#         if avg_loss < target_loss or epoch == max_epochs - 1:
#             print('Stopping training...')
#             torch.save(model.state_dict(), f"{file_name}__epoch_{epoch}.pth")  # 保存模型
#             print('Model saved.')
#             break
#
#     print('Training complete.')
#     return model, loss_history  # 返回训练后的模型和损失历史

# def train_model(train_loader, val_loader, model, criterion, optimizer, file_name, max_epochs=500, target_loss=1e-3):
#     model.train()  # 设置模型为训练模式
#     loss_history = []  # 初始化训练损失历史记录
#     val_loss_history = []  # 初始化验证损失历史记录
#     val_accuracy_history = []  # 初始化验证准确率历史记录
#     val_f1_history = []  # 初始化验证 F1 分数历史记录
#     epoch_time_history = []  # 初始化每个 epoch 的时间记录
#
#     for epoch in range(max_epochs):
#         start_time = time.time()  # 记录 epoch 开始的时间
#         total_loss = 0
#
#         # 训练阶段
#         model.train()  # 确保模型处于训练模式
#         for batch in train_loader:
#             x_numerical, x_categorical, x_temporal, y = batch
#
#             optimizer.zero_grad()  # 清除之前的梯度
#
#             # 前向传播
#             try:
#                 outputs = model(x_numerical, x_categorical, x_temporal)
#             except IndexError as e:
#                 print(f"An index error occurred with input indices: {x_categorical}")
#                 raise e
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
#         val_preds = []
#         val_targets = []
#         with torch.no_grad():  # 禁用梯度计算
#             for batch in val_loader:
#                 x_numerical, x_categorical, x_temporal, y = batch
#
#                 # 前向传播
#                 outputs = model(x_numerical, x_categorical, x_temporal)
#
#                 # 计算损失
#                 loss = criterion(outputs, y)
#                 val_loss += loss.item()
#
#                 # 记录预测结果和真实标签
#                 predictions = torch.sigmoid(outputs).round().numpy()
#                 # predictions = predictions.numpy() # 假设是分类任务，取最大概率的类别
#                 val_preds.extend(predictions)
#                 val_targets.extend(y.cpu().numpy())
#
#         avg_val_loss = val_loss / len(val_loader)
#         val_loss_history.append(avg_val_loss)  # 记录每个 epoch 的平均验证损失
#
#         # 计算验证集的准确率和 F1 分数
#         val_accuracy = accuracy_score(val_targets, val_preds)
#         val_f1 = f1_score(val_targets, val_preds, average='weighted')  # 加权 F1 分数
#         val_accuracy_history.append(val_accuracy)
#         val_f1_history.append(val_f1)
#
#         end_time = time.time()  # 记录 epoch 结束的时间
#         epoch_duration = end_time - start_time  # 计算 epoch 持续的时间
#         epoch_time_history.append(epoch_duration)  # 添加到时间记录中
#
#         # 打印训练和验证结果
#         print(f'Epoch [{epoch + 1}/{max_epochs}], '
#               f'Train Loss: {avg_loss:.4f}, '
#               f'Val Loss: {avg_val_loss:.4f}, '
#               f'Val Accuracy: {val_accuracy:.4f}, '
#               f'Val F1: {val_f1:.4f}, '
#               f'Time: {epoch_duration:.2f} sec')
#
#         # 检查训练损失是否小于目标量级或者达到最大 epoch 数
#         if avg_loss < target_loss or epoch == max_epochs - 1:
#             print('Stopping training...')
#             torch.save(model.state_dict(), f"{file_name}__epoch_{epoch}.pth")  # 保存模型
#             print('Model saved.')
#             break
#
#     print('Training complete.')
#     return model, loss_history, val_loss_history, val_accuracy_history, val_f1_history


def train_model(train_loader, val_loader, model, criterion, optimizer, file_name, max_epochs=500, target_loss=1e-3):
    model.train()  # 设置模型为训练模式
    loss_history = []  # 初始化训练损失历史记录
    val_loss_history = []  # 初始化验证损失历史记录

    # 学习率调度器
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

    # 早停参数
    best_val_loss = float('inf')
    patience = 5
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        model.train()  # 确保模型处于训练模式
        total_loss = 0

        # 训练阶段
        for batch in train_loader:
            x_numerical, x_categorical, x_temporal, y = batch

            optimizer.zero_grad()  # 清除之前的梯度

            # 前向传播
            outputs = model(x_numerical, x_categorical, x_temporal)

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
                x_numerical, x_categorical, x_temporal, y = batch
                outputs = model(x_numerical, x_categorical, x_temporal)
                loss = criterion(outputs, y)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        val_loss_history.append(avg_val_loss)  # 记录每个 epoch 的平均验证损失

        # 学习率调度
        scheduler.step(avg_val_loss)

        # # 早停逻辑
        # if avg_val_loss < best_val_loss:
        #     best_val_loss = avg_val_loss
        #     epochs_without_improvement = 0
        # else:
        #     epochs_without_improvement += 1

        # 打印训练和验证结果
        print(f'Epoch [{epoch + 1}/{max_epochs}], '
              f'Train Loss: {avg_loss:.4f}, '
              f'Val Loss: {avg_val_loss:.4f}')

        # # 检查早停条件
        # if epochs_without_improvement >= patience:
        #     print("Early stopping triggered.")
        #     break

        # 检查训练损失是否小于目标量级
        if avg_loss < target_loss:
            print('Stopping training...')
            torch.save(model.state_dict(), f"{file_name}__epoch_{epoch}.pth")
            print('Model saved.')
            break

    print('Training complete.')
    return model, loss_history, val_loss_history

def train_and_evaluate_model(model_name, model, train_loader,val_loader, test_loader, criterion, file_name,optimizer=None, epochs=10):
    print(f'Training and evaluating model: {model_name}')

    if model_name in ['MLP', 'Custom']:
        # 深度学习模型训练
        if model_name == 'MLP':
            model, _ = MLP_train(train_loader, model, criterion, optimizer, file_name,epochs)
        elif model_name == 'Custom':
            model, _,  _ = train_model(train_loader, val_loader,model, criterion, optimizer,file_name, epochs)
        model.eval()
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        if model_name == 'Custom':
            for x_numerical, x_categorical, x_temporal, y in test_loader:
                outputs = model(x_numerical, x_categorical, x_temporal)
                predictions = torch.sigmoid(outputs).round()
                predictions = predictions.numpy()# 二分类用sigmoid，多分类用softmax
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions)
        elif model_name == 'MLP':
            for x, y in test_loader:
                outputs = model(x)
                predictions = torch.sigmoid(outputs).round()
                predictions = predictions.numpy()
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions)
        else:
            for x, y in train_loader,test_loader:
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



# 定义一个字典来保存所有的结果
results = {
    'MLP': [],
    'Custom': []
}
file_path = 'final_data/buffer_sample.csv'
file_name = 'buffer_sample'
train_data_MM, val_data_MM,test_data_MM, num_numerical_cols, category_sizes, temporal_feature_size = split_data_for_Mymodel(
        file_path)
# 加载MyModel data_loader()
x_num_train, x_cat_train, x_temp_train, y_train = train_data_MM
x_num_val, x_cat_val, x_temp_val, y_val = val_data_MM
x_num_test, x_cat_test, x_temp_test, y_test = test_data_MM
bath_size = 128
train_loader_for_MyModel = create_train_loader_Mymodel(x_num_train, x_cat_train, x_temp_train, y_train,
                                                           batch_size=bath_size, shuffle=True)
val_loader_for_MyModel = create_val_loader_Mymodel(x_num_val, x_cat_val, x_temp_val, y_val,
                                                           batch_size=bath_size, shuffle=True)
test_loader_for_MyModel = create_test_loader_Mymodel(x_num_test, x_cat_test, x_temp_test, y_test, batch_size=bath_size)
# 定义损失函数
criterion = torch.nn.BCEWithLogitsLoss()


# 3. MLP 模型
custom_model = build_my_model(
    num_numerical_cols=num_numerical_cols,
    category_sizes=category_sizes,
    temporal_feature_size=temporal_feature_size,
    num_layers=2,
    nhead=2,
    embedding_size=16,
    mlp_hidden_size=[64,64,32],
    output_size=1
)
custom_optimizer = torch.optim.Adam(custom_model.parameters(), lr=0.0005, weight_decay=1e-5)
custom_result = train_and_evaluate_model(
    'Custom',
    custom_model,
    train_loader_for_MyModel,
    val_loader_for_MyModel, # 使用正确val DataLoader
    test_loader_for_MyModel,   # 使用正确的测试 DataLoader
    criterion,
    file_name,
    custom_optimizer,
    epochs=100
)
for model_name, result in [('Custom', custom_result)]:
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
