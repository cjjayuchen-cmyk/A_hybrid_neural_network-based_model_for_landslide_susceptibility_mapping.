import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, confusion_matrix
from a1_data import split_data_for_DL, create_train_loader, split_data_for_ML, create_test_loader, \
    split_data_for_Mymodel, create_test_loader_Mymodel, create_train_loader_Mymodel
from a2_train import build_RF_model_with_random_search, build_SVM_model_with_random_search, build_MLP_model, \
    build_my_model, train_model, MLP_train, build_lgb_model_with_grid_search
import os
import pandas as pd


data_dir = 'final_data'
# 定义一个字典来保存所有的结果
results = {
    'RandomForest': [],
    'LGB': [],
    'MLP': [],
    'Custom': []
}

for file in os.listdir(data_dir):
    file_path = os.path.join(data_dir, file)
    file_name = os.path.splitext(file)[0]

    X_train_data_ML, X_test_data_ML, Y_train_data_ML, Y_test_data_ML = split_data_for_ML(file_path)
    print(type(X_test_data_ML))
    print(X_test_data_ML.dtypes)  # 检查每列的数据类型（如果是 DataFrame）
    print(type(Y_test_data_ML))
    print(Y_test_data_ML.dtypes)
    # for x, y in zip(X_test_data_ML, Y_test_data_ML):
    #     print(type(x))
    #     print((type(y)))