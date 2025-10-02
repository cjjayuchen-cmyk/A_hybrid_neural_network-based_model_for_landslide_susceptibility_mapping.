import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

def split_data_for_ML(file_path, test_size=0.2, random_state=42):
    # 加载处理过的数据
    data = pd.read_csv(file_path)
    # 分离特征和标签
    X = data.drop(columns=['label','OBJECTID','long','lat','sources'])
    y = data['label']
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test

def split_data_for_DL(file_path, test_size=0.2, random_state=42):
    # 加载处理过的数据
    data = pd.read_csv(file_path)
    # 分离特征和标签
    X = data.drop(columns=['label','OBJECTID','经度','纬度','来源'])
    y = data['label']
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    # 转换为PyTorch张量
    X_train = torch.tensor(X_train.values, dtype=torch.float32)
    X_test = torch.tensor(X_test.values, dtype=torch.float32)
    y_train = torch.tensor(y_train.values, dtype=torch.float32)
    y_test = torch.tensor(y_test.values, dtype=torch.float32)
    return X_train, X_test, y_train, y_test

def create_train_loader(X_train, y_train, batch_size=64, shuffle=True):
    # 创建TensorDataset，它能够同时存储特征和标签
    train_dataset = TensorDataset(X_train, y_train)
    
    # 创建DataLoader
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=shuffle)
    
    return train_loader

def create_test_loader(X_test, y_test, batch_size=64, shuffle=False):
    # 创建测试集的TensorDataset
    test_dataset = TensorDataset(X_test, y_test)
    
    # 创建DataLoader
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=shuffle)
    
    return test_loader

def split_data_for_Mymodel(file_path, test_size=0.2, random_state=42):
    # 加载数据
    data = pd.read_csv(file_path)

    # 分离特征和标签
    y = data['label'].values
    # Numerical features
    numerical_features = [
        'Slope', 'Roughness', 'profile_curvature', 'plan_curvature', 
        'Altitude', 'DTF', 'DTR', 'DTW'
    ]

    # Categorical features
    categorical_features = (
        [f'SymbolID_{i}' for i in range(9)] +
        [f'DOMSOIL_{i}' for i in range(25)] +
        [f'LANDFORM_{i}' for i in range(9)] +
        [f'LITHOLOGY_{i}' for i in range(24)] +
        [f'SOIL__{i}' for i in range(115)] +  # Adjust the range according to actual data
        [f'hash_feature_{i}' for i in range(100)]  # Adjust the range according to actual data
    )

    # Temporal features
    temporal_features = (
        [f'FVC_{year}' for year in range(2014, 2021)] +
        [f'GDP_{year}' for year in range(2014, 2021)] +
        [f'NDVI_{year}' for year in range(2014, 2021)] +
        [f'population_density_{year}' for year in range(2014, 2021)] +
        [f'人均道路{year}' for year in range(2014, 2021)] +
        [f'道路密度{year}' for year in range(2014, 2021)] +
        [f'管网密度{year}' for year in range(2014, 2021)] +
        [f'月均降雨{year}{month:02d}' for year in range(2014, 2021) for month in range(1, 13)] +
        ['dummy_feature{year}' for year in range(2014, 2021)]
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
    # 分割数据
    x_num_train, x_num_test, x_cat_train, x_cat_test, x_temp_train, x_temp_test, y_train, y_test = train_test_split(
        x_numerical, x_categorical, x_temporal, y, test_size=test_size, random_state=random_state
    )

    # 转换为PyTorch张量
    x_num_train = torch.tensor(x_num_train, dtype=torch.float32)
    x_num_test = torch.tensor(x_num_test, dtype=torch.float32)
    x_cat_train = torch.tensor(x_cat_train, dtype=torch.long)
    x_cat_test = torch.tensor(x_cat_test, dtype=torch.long)
    x_temp_train = x_temp_train.clone().detach().view(x_num_train.shape[0], -1, len(temporal_features)//7)
    x_temp_test = x_temp_test.clone().detach().view(x_num_test.shape[0], -1, len(temporal_features)//7)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    # 自动推断参数
    num_numerical_cols = len(numerical_features)
    category_sizes = [int(data[cat_feature].max())  for cat_feature in categorical_features]
    # for category in category_sizes:
    #     assert isinstance(category, int) and category > 0, f"Invalid category size: {category}"
    # print(category_sizes)
    # for i, size in enumerate(category_sizes):
    #     max_index = max(data[categorical_features[i]])
    #     if max_index >= size:
    #         print(f"Error: Feature {categorical_features[i]} max index {max_index} is out of bounds for size {size}")
    temporal_feature_size = len(temporal_features)//7
    # print(temporal_feature_size)

    return (x_num_train, x_cat_train, x_temp_train, y_train), (x_num_test, x_cat_test, x_temp_test, y_test) ,  num_numerical_cols, category_sizes, temporal_feature_size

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

if __name__ == "__main__":
    print(0)
    X_train, X_test, y_train, y_test = split_data_for_ML('final_data/buffer_sample.csv')

    print(f"训练集样本数量: {len(X_train)}")
    print(f"测试集样本数量: {len(X_test)}")
    print(f"训练集标签分布:\n{y_train.value_counts()}")
    print(f"测试集标签分布:\n{y_test.value_counts()}")