# 导入机器学习模型库
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVC
import lightgbm as lgb
from scipy.stats import randint
import numpy as np
# 导入深度学习模型库
import torch
import torch.nn as nn
import math
import time
# 随机森林模型
def build_RF_model_with_random_search(X_train, y_train, n_iter=100, cv=5, random_state=42):
    # 定义随机森林模型
    model = RandomForestClassifier(random_state=random_state)
    
    # 定义参数分布
    param_grid = {
    'n_estimators': [100, 200, 500],           # 4个选项
    'max_depth': [ 5, 10, 15],            # 4个选项
    'min_samples_split': [2, 5, 10],           # 3个选项
    'min_samples_leaf': [ 1, 2,  4],          # 4个选项
    'max_features': ['sqrt', 'log2']           # 2个选项
}
    
    # 创建RandomizedSearchCV实例
    grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,  # 交叉验证的折数
    verbose=2,
    n_jobs=-1  # 使用所有可用的CPU核心
)

    # 训练模型
    # X_train, y_train 是你的训练数据
    grid_search.fit(X_train, y_train)
    
    # 获取最佳参数和最佳模型
    best_params = grid_search.best_params_
    best_model = grid_search.best_estimator_
    
    print(f"Best parameters found: {best_params}")
    
    # 返回最佳模型
    return best_model, best_params

def build_lgb_model_with_grid_search(X_train, y_train, cv=5):
    # 定义LGB模型
    model = lgb.LGBMClassifier()

    # 定义参数网格
    param_grid = {
        'num_leaves': [31, 127],
        'reg_alpha': [0.1, 0.5],
        'min_data_in_leaf': [30, 50, 100, 300, 400],
        'lambda_l1': [0, 1, 1.5],
        'lambda_l2': [0, 1]
    }

    # 创建GridSearchCV实例
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,  # 交叉验证的折数
        verbose=2,
        n_jobs=-1  # 使用所有可用的CPU核心
    )

    # 执行网格搜索
    grid_search.fit(X_train, y_train)

    # 获取最佳参数和最佳模型
    best_params = grid_search.best_params_
    best_model = grid_search.best_estimator_

    # 输出最佳参数和最佳模型
    print("Best parameters found: ", best_params)
    print("Best model found: ", best_model)

    # 返回最佳模型
    return best_model, best_params

# 支持向量机模型
def build_SVM_model_with_random_search(X_train, y_train, n_iter=100, cv=5, random_state=42):
    # 定义SVM模型
    model = SVC(random_state=random_state)

    # 定义参数分布
    param_grid = {
        'C': np.logspace(-4, 4, 4),  # C参数，从10^-4到10^4的对数均匀分布
        'gamma': np.logspace(-4, 4, 4),  # gamma参数，从10^-4到10^4的对数均匀分布
        'kernel': ['linear', 'rbf']  # 添加kernel参数选项
        # 如果需要多项式核，可以添加 'degree': [2, 3, 4]
    }

    # 创建GridSearchCV实例
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,  # 交叉验证的折数
        verbose=2,
        n_jobs=-1  # 使用所有可用的CPU核心
    )

    # 执行网格搜索
    grid_search.fit(X_train, y_train)

    # 获取最佳参数和最佳模型
    best_params = grid_search.best_params_
    best_model = grid_search.best_estimator_

    # 输出最佳参数和最佳模型
    print("Best parameters found: ", best_params)
    print("Best model: ", best_model)

    # 返回最佳模型
    return best_model


# MLP模型
class MLPModel(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        super(MLPModel, self).__init__()
        layers = []
        
        # 创建输入层到第一个隐藏层
        layers.append(nn.Linear(input_size, hidden_layer_sizes[0]))
        layers.append(nn.BatchNorm1d())
        layers.append(nn.ReLU())
        
        # 创建更多隐藏层
        for i in range(1, len(hidden_layer_sizes)):
            layers.append(nn.Linear(hidden_layer_sizes[i-1], hidden_layer_sizes[i]))
            layers.append(nn.BatchNorm1d())
            layers.append(nn.ReLU())
        
        # 创建输出层
        layers.append(nn.Linear(hidden_layer_sizes[-1], output_size))
        
        # 将所有层组合成一个连续的模块
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        # 通过模型传播数据
        x = self.model(x)
        return x



def build_MLP_model(input_size, hidden_layer_sizes, output_size):
    model = MLPModel(input_size, hidden_layer_sizes, output_size)
    return model


def MLP_train(train_loader, model, criterion, optimizer, num_epochs=500, target_loss=1e-3):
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
    epoch_time_history = []  # 初始化每个epoch的时间记录

    # 训练模型
    for epoch in range(num_epochs):
        start_time = time.time()  # 记录epoch开始的时间
        model.train()  # 将模型设置为训练模式
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()  # 清零梯度缓存
            outputs = model(inputs)
            labels = labels.unsqueeze(1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # 计算平均损失并记录历史
        epoch_loss = running_loss / len(train_loader)
        loss_history.append(epoch_loss)

        end_time = time.time()  # 记录epoch结束的时间
        epoch_duration = end_time - start_time  # 计算epoch持续的时间
        epoch_time_history.append(epoch_duration)  # 添加到时间记录中
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss:.4f}, Time: {epoch_duration:.2f} sec')

        # 检查是否达到停止条件
        if epoch_loss < target_loss or epoch == num_epochs - 1:
            print('Stopping training...')
            torch.save(model.state_dict(), 'MLP_model.pth')  # 保存模型
            print('Model saved.')
            break

    print('Finished Training')

    return model, loss_history
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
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
    def __init__(self, feature_size, num_layers, nhead, dim_feedforward=2048, dropout=0.1):
        super(TimeSeriesTransformerEncoder, self).__init__()
        self.positional_encoding = PositionalEncoding(feature_size, dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=feature_size, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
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
    def __init__(self, num_numerical_cols, category_sizes, temporal_feature_size, num_layers, nhead, embedding_size, mlp_hidden_size, output_size):
        super(MyModel, self).__init__()
        # self.input_size = (len(category_sizes) + 1) * embedding_size + temporal_feature_size
        self.feature_encoder = FeatureEncoder(num_numerical_cols, embedding_size, category_sizes)
        self.temporal_feature_encoder = TimeSeriesTransformerEncoder(temporal_feature_size, num_layers, nhead)
        self.mlp = nn.Sequential(
            nn.Linear(310, mlp_hidden_size), 
            nn.ReLU(),
            nn.Linear(mlp_hidden_size, output_size)
        )
        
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

def build_my_model(num_numerical_cols, category_sizes, temporal_feature_size, num_layers, nhead, embedding_size, mlp_hidden_size, output_size):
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
        mlp_hidden_size=mlp_hidden_size, 
        output_size=output_size
    )
    return model


def train_model(train_loader, model, criterion, optimizer, file_name,max_epochs=500, target_loss=1e-3):
    model.train()  # 设置模型为训练模式
    loss_history = []  # 初始化损失历史记录
    epoch_time_history = []  # 初始化每个epoch的时间记录

    for epoch in range(max_epochs):
        start_time = time.time()  # 记录epoch开始的时间
        total_loss = 0
        for batch in train_loader:
            x_numerical, x_categorical, x_temporal, y = batch

            optimizer.zero_grad()  # 清除之前的梯度

            # 前向传播
            try:
                outputs = model(x_numerical, x_categorical, x_temporal)
            except IndexError as e:
                print(f"An index error occurred with input indices: {x_categorical}")
                raise e

            # 计算损失
            loss = criterion(outputs, y)

            # 反向传播和优化
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        loss_history.append(avg_loss)  # 记录每个epoch的平均损失

        end_time = time.time()  # 记录epoch结束的时间
        epoch_duration = end_time - start_time  # 计算epoch持续的时间
        epoch_time_history.append(epoch_duration)  # 添加到时间记录中

        print(f'Epoch [{epoch + 1}/{max_epochs}], Loss: {avg_loss:.4f}, Time: {epoch_duration:.2f} sec')

        # 检查损失是否小于目标量级或者达到最大epoch数
        if avg_loss < target_loss or epoch == max_epochs - 1:
            print('Stopping training...')
            torch.save(model.state_dict(), f"{model_name}_{dataset_name}_epoch_{epoch}.pth")  # 保存模型
            print('Model saved.')
            break

    print('Training complete.')
    return model, loss_history # 返回训练后的模型和损失历史

    