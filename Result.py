import os
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch.nn as nn

# 假设你已经有了这些工具函数
def split_data_for_DL(file_path, test_size=0.2, val_size=0.2, random_state=42):
    # 加载处理过的数据
    data = pd.read_csv(file_path)
    # 分离特征和标签
    original_info = data[['label', 'OBJECTID', 'long', 'lat', 'sources']]  # 保留原始信息
    X = data.drop(columns=['label', 'OBJECTID', 'long', 'lat', 'sources'])
    y = data['label']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)  # 归一化后的特征
    X = pd.DataFrame(X_scaled, columns=X.columns)  # 转换回 DataFrame

    # 分割数据
    X_train, X_test, y_train, y_test, info_train, info_test = train_test_split(
        X, y, original_info, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val, info_train, info_val = train_test_split(
        X_train, y_train, info_train, test_size=val_size, random_state=random_state, stratify=y_train
    )

    # 转换为PyTorch张量
    X_train = torch.tensor(X_train.values, dtype=torch.float32)
    X_test = torch.tensor(X_test.values, dtype=torch.float32)
    X_val = torch.tensor(X_val.values, dtype=torch.float32)
    y_train = torch.tensor(y_train.values, dtype=torch.float32)
    y_test = torch.tensor(y_test.values, dtype=torch.float32)
    y_val = torch.tensor(y_val.values, dtype=torch.float32)

    return X_train, X_val, X_test, y_train, y_val, y_test, info_train, info_val, info_test

def creat_data_loader(X, y, batch_size=64, shuffle=True):
    dataset = TensorDataset(X, y)
    Data_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)
    return Data_loader

class MLPModel(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size, dropout_prob=0.3):
        super(MLPModel, self).__init__()

        layers = []
        layers.append(nn.Linear(input_size, hidden_layer_sizes[0]))
        layers.append(nn.BatchNorm1d(hidden_layer_sizes[0]))
        layers.append(nn.LeakyReLU(negative_slope=0.01))
        layers.append(nn.Dropout(dropout_prob))

        for i in range(1, len(hidden_layer_sizes)):
            layers.append(nn.Linear(hidden_layer_sizes[i - 1], hidden_layer_sizes[i]))
            layers.append(nn.BatchNorm1d(hidden_layer_sizes[i]))
            layers.append(nn.LeakyReLU(negative_slope=0.01))
            layers.append(nn.Dropout(dropout_prob))

        layers.append(nn.Linear(hidden_layer_sizes[-1], output_size))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

    @staticmethod
    def initialize_weights(net):
        for m in net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

def build_MLP_model(input_size, hidden_layer_sizes, output_size):
    model = MLPModel(input_size, hidden_layer_sizes, output_size)
    return model

# 加载模型
def load_model(model_path, test_loader):
    model = build_MLP_model(input_size=len(test_loader.dataset[0][0]),
                            hidden_layer_sizes=[256, 256, 1024, 256, 256, 128, 64], output_size=1)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    return model

# 预测函数
def predict(model, data_loader):
    predictions = []
    with torch.no_grad():
        for X, _ in data_loader:
            outputs = model(X)
            predictions.extend(outputs.numpy())
    return predictions

# 主函数
def main(data_dir, model_dir, output_dir):
    # 获取所有CSV文件
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

    # 遍历每个CSV文件
    for data_file in data_files:
        print(f"Processing file: {data_file}")

        # 构造完整的文件路径
        file_path = os.path.join(data_dir, data_file)

        # 加载数据并分割为训练集、验证集和测试集
        X_train, X_val, X_test, y_train, y_val, y_test, info_train, info_val, info_test = split_data_for_DL(file_path)

        # 创建数据加载器
        train_loader = creat_data_loader(X_train, y_train, shuffle=False)
        val_loader = creat_data_loader(X_val, y_val, shuffle=False)
        test_loader = creat_data_loader(X_test, y_test, shuffle=False)

        # 根据文件名找到对应的模型文件
        model_name = os.path.splitext(data_file)[0]  # 去掉扩展名作为模型名称
        model_file = os.path.join(model_dir, f"{model_name}_mlp_MLP_best.pt")  # 模型文件路径

        # 检查模型是否存在
        if not os.path.exists(model_file):
            print(f"Model for {data_file} not found. Skipping...")
            continue

        # 加载模型
        model = load_model(model_file, test_loader)

        # 进行预测
        train_predictions = predict(model, train_loader)
        val_predictions = predict(model, val_loader)
        test_predictions = predict(model, test_loader)

        # 将预测结果与原始信息合并
        train_info = info_train.copy()
        train_info['prediction'] = train_predictions
        train_info['split'] = 'train'

        val_info = info_val.copy()
        val_info['prediction'] = val_predictions
        val_info['split'] = 'val'

        test_info = info_test.copy()
        test_info['prediction'] = test_predictions
        test_info['split'] = 'test'

        # 合并所有结果
        combined_results = pd.concat([train_info, val_info, test_info], axis=0)

        # 保存结果到CSV
        output_path = os.path.join(output_dir, f"combined_results_{data_file}")
        combined_results.to_csv(output_path, index=False)

        print(f"Combined results for {data_file} saved to {output_path}")

# 运行主函数
if __name__ == "__main__":
    data_dir = 'Data_for_DL'  # CSV文件目录
    model_dir = 'path_pt'  # 模型文件目录
    output_dir = 'result'  # 输出目录
    main(data_dir, model_dir, output_dir)