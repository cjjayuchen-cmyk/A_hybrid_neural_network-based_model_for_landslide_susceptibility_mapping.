import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np


# 数据分割函数
def split_data_for_DL(file_path, test_size=0.2, val_size=0.2, random_state=42):
    # 加载处理过的数据
    data = pd.read_csv(file_path)
    # 分离特征和标签
    X = data.drop(columns=['label', 'OBJECTID', 'long', 'lat', 'sources'])
    y = data['label']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)  # 归一化后的特征
    X = pd.DataFrame(X_scaled, columns=X.columns)  # 转换回 DataFrame

    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                        random_state=random_state, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size,
                                                      random_state=random_state, stratify=y_train)

    # 转换为PyTorch张量
    X_train = torch.tensor(X_train.values, dtype=torch.float32)
    X_test = torch.tensor(X_test.values, dtype=torch.float32)
    X_val = torch.tensor(X_val.values, dtype=torch.float32)
    y_train = torch.tensor(y_train.values, dtype=torch.float32)
    y_test = torch.tensor(y_test.values, dtype=torch.float32)
    y_val = torch.tensor(y_val.values, dtype=torch.float32)

    return X_train, X_val, X_test, y_train, y_val, y_test


# 创建数据加载器
def creat_data_loader(X, y, batch_size=64, shuffle=True):
    dataset = TensorDataset(X, y)
    Data_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)
    return Data_loader


# 定义 MLP 模型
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


# 构建 MLP 模型
def build_MLP_model(input_size, hidden_layer_sizes, output_size):
    model = MLPModel(input_size, hidden_layer_sizes, output_size)
    return model


# 计算评价指标
def evaluate_metrics(targets, predictions, threshold=0.5):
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


# 寻找最佳阈值及指标
def find_best_threshold_and_metrics(targets, predictions, threshold_range=np.arange(0.35, 0.55, 0.01)):
    best_threshold = None
    best_metrics = {"accuracy": 0, "recall": 0, "precision": 0}

    for threshold in threshold_range:
        metrics = evaluate_metrics(targets, predictions, threshold)

        score = 0.5 * metrics["accuracy"] + 1 * metrics["recall"] + 0.5 * metrics["precision"]
        if score > (0.5 * best_metrics["accuracy"] + 1 * best_metrics["recall"] + 0.5 * best_metrics["precision"]):
            best_threshold = threshold
            best_metrics = metrics

    final_metrics = evaluate_metrics(targets, predictions, best_threshold)
    return {"threshold": best_threshold, "metrics": final_metrics}


# 模型评估函数
def evaluate_model_from_checkpoint(model_name, checkpoint_path, test_loader, criterion):
    print(f'Evaluating model: {model_name} from checkpoint: {checkpoint_path}')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_state_dict = torch.load(checkpoint_path, map_location=device)

    if model_name == 'MLP':
        model = build_MLP_model(input_size=len(test_loader.dataset[0][0]),
                                hidden_layer_sizes=[256, 256, 1024, 256, 256, 128, 64], output_size=1)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    model.load_state_dict(model_state_dict)
    model.to(device)
    model.eval()

    all_targets = []
    all_probabilities = []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            probabilities = torch.sigmoid(outputs).cpu().numpy()
            all_targets.extend(y.cpu().numpy())
            all_probabilities.extend(probabilities.flatten())

    all_targets = np.array(all_targets)
    all_probabilities = np.array(all_probabilities)

    best_result = find_best_threshold_and_metrics(all_targets, all_probabilities)
    accuracy = best_result['metrics']['accuracy']
    precision = best_result['metrics']['precision']
    recall = best_result['metrics']['recall']
    f1 = best_result['metrics']['f1_score']
    best_threshold = best_result['threshold']

    auc = roc_auc_score(all_targets, all_probabilities)
    binary_predictions = (all_probabilities >= best_threshold).astype(int)
    cm = confusion_matrix(all_targets, binary_predictions)

    print(f'Best Threshold: {best_threshold:.2f}')
    print(
        f'Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}, AUC: {auc:.4f}')
    print(f'Confusion Matrix:\n{cm}\n')

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'best_threshold': best_threshold
    }


def save_predictions_with_metadata(data, predictions, probabilities, threshold, output_path):
    # 将预测的概率值和二分类预测结果添加到数据中
    data['predicted_probability'] = probabilities
    data['predicted_label'] = (probabilities >= threshold).astype(int)

    # 仅保留指定列
    columns_to_keep = ['label', 'OBJECTID', 'long', 'lat', 'sources', 'predicted_probability', 'predicted_label']
    filtered_data = data[columns_to_keep]

    # 保存到文件
    filtered_data.to_csv(output_path, index=False)
    print(f"Predictions with metadata saved to: {output_path}")




# 主程序
if __name__ == "__main__":
    # 定义数据目录和模型目录
    data_dir = "Data_for_DL"  # 替换为你的数据目录路径
    model_dir = "path_pt"  # 替换为你的模型目录路径

    # 获取数据文件列表
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

    # 创建一个列表来存储所有结果
    all_results_list = []

    # 遍历每个数据文件
    for data_file in data_files:
        print(f"Processing file: {data_file}")

        # 构造完整的文件路径
        file_path = os.path.join(data_dir, data_file)

        # 加载数据并分割为训练集、验证集和测试集
        X_train, X_val, X_test, y_train, y_val, y_test = split_data_for_DL(file_path)

        # 创建数据加载器
        test_loader = creat_data_loader(X_test, y_test)

        # 根据文件名找到对应的模型文件
        model_name = os.path.splitext(data_file)[0]  # 去掉扩展名作为模型名称
        model_file = os.path.join(model_dir, f"{model_name}_mlp_MLP_best.pt")  # 模型文件路径

        if not os.path.exists(model_file):
            print(f"Model file not found for {data_file}. Skipping...")
            continue

        # 评估模型
        test_result = evaluate_model_from_checkpoint("MLP", model_file, test_loader, nn.BCEWithLogitsLoss())

        # 将测试集的结果添加到列表中
        all_results_list.append({
            "file": model_name,
            "accuracy": test_result['accuracy'],
            "precision": test_result['precision'],
            "recall": test_result['recall'],
            "f1": test_result['f1'],
            "AUC": test_result['auc'],
            "Confusion Matrix": str(test_result['confusion_matrix'].tolist())  # 转换为字符串
        })

    # 将结果转换为 DataFrame
    results_df = pd.DataFrame(all_results_list)

    # 打印结果表格
    print(results_df.to_string(index=False))

    # 保存结果到 CSV 文件
    output_csv_path = os.path.join(data_dir, "evaluation_results.csv")
    results_df.to_csv(output_csv_path, index=False)
    print(f"Evaluation results saved to: {output_csv_path}")