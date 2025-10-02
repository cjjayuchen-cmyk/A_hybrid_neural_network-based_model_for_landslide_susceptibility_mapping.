# 导入必要的库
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



# 定义一个通用的训练和评估函数
def train_and_evaluate_model(model_name, model, train_loader, test_loader, criterion, optimizer=None, epochs=10):
    print(f'Training and evaluating model: {model_name}')

    if model_name in ['MLP', 'Custom']:
        # 深度学习模型训练
        if model_name == 'MLP':
            model, _ = MLP_train(train_loader, model, criterion, optimizer, epochs)
        elif model_name == 'Custom':
            model, _ = train_model(train_loader, model, criterion, optimizer, epochs)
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
            predictions = model.predict(train_loader)
            all_targets.extend(test_loader)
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


data_dir = 'Landslide/paper/Data_for_DL_copy'
# 定义一个字典来保存所有的结果
results = {
    'RandomForest': [],
    'LGB': [],
    'MLP': [],
    'Custom': []
}
best_params_of_rf = {}
for file in os.listdir(data_dir):
    file_path = os.path.join(data_dir, file)
    file_name = os.path.splitext(file)[0]
    # 加载和准备数据
    X_train_data_ML, X_test_data_ML, Y_train_data_ML, Y_test_data_ML = split_data_for_ML(file_path)
    # X_train_data_DL, X_test_data_DL, Y_train_data_DL, Y_test_data_DL = split_data_for_DL(file_path)
    # train_data_MM, test_data_MM, num_numerical_cols, category_sizes, temporal_feature_size = split_data_for_Mymodel(
    #     file_path)
    # # 加载MyModel data_loader()
    # x_num_train, x_cat_train, x_temp_train, y_train = train_data_MM
    # x_num_test, x_cat_test, x_temp_test, y_test = test_data_MM
    # train_loader_for_Mymodel = create_train_loader_Mymodel(x_num_train, x_cat_train, x_temp_train, y_train,
    #                                                        batch_size=64, shuffle=True)
    # test_loader_for_Mymodel = create_test_loader_Mymodel(x_num_test, x_cat_test, x_temp_test, y_test, batch_size=64)
    # # 创建 MLP DataLoader
    # train_loader = create_train_loader(X_train_data_DL, Y_train_data_DL, batch_size=64, shuffle=True)
    # test_loader = create_test_loader(X_test_data_DL, Y_test_data_DL, batch_size=64, shuffle=False)
    #
    # # 定义损失函数
    criterion = torch.nn.BCEWithLogitsLoss()

    # 训练和评估每个模型
    # 1. 随机森林模型
    rf_model, params = build_RF_model_with_random_search(X_train_data_ML, Y_train_data_ML)
    rf_result = train_and_evaluate_model('RandomForest', rf_model, X_test_data_ML, Y_test_data_ML , criterion)
    best_params_of_rf[file_name] = params
    # # 2. LGB模型
    # lgb_model = build_lgb_model_with_grid_search(X_train_data_ML, Y_train_data_ML)
    # lgb_result =train_and_evaluate_model('LGB', lgb_model, X_train_data_ML, Y_test_data_ML, criterion)
    #
    # # 3. MLP 模型
    # mlp_model = build_MLP_model(input_size=len(X_train_data_DL[0]), hidden_layer_sizes=[64, 32], output_size=1)  # 根据数据调整参数
    # mlp_optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.001)
    # mlp_result = train_and_evaluate_model('MLP', mlp_model, train_loader, test_loader, criterion, mlp_optimizer, epochs=500)
    #
    # # 4. 自定义模型
    # custom_model = build_my_model(
    #     num_numerical_cols=num_numerical_cols,
    #     category_sizes=category_sizes,
    #     temporal_feature_size=temporal_feature_size,
    #     num_layers=2,
    #     nhead=2,
    #     embedding_size=16,
    #     mlp_hidden_size=64,
    #     output_size=1
    # )
    # custom_optimizer = torch.optim.Adam(custom_model.parameters(), lr=0.001)
    # custom_result = train_and_evaluate_model(
    #     'Custom',
    #     custom_model,
    #     train_loader_for_Mymodel,  # 使用正确的训练 DataLoader
    #     test_loader_for_Mymodel,   # 使用正确的测试 DataLoader
    #     criterion,
    #     custom_optimizer,
    #     epochs=500
    # )
    for model_name, result in [('RandomForest', rf_result)]:
        # , ('LGB', lgb_result), ('MLP', mlp_result)                       ('Custom', custom_result)]:
        auc = roc_auc_score(result['targets'], result['predictions'])
        cm = confusion_matrix(result['targets'], result['predictions'])
        results[model_name].append({
            'file': file,
            'accuracy': result['accuracy'],
            'precision': result['precision'],
            'recall': result['recall'],
            'f1': result['f1'],
            'AUC': auc,
            'Confusion Matrix': cm
        })
output_file = "Landslide/paper/Result/best_params_of_rf_DL.csv"  # 输出文件名

# 展开字典，将每个参数作为单独的列
best_params_of_rf = pd.json_normalize(best_params_of_rf).T.reset_index()
best_params_of_rf.columns = ['file_name'] + list(best_params_of_rf.loc[0][1:].keys())  # 设置列名

# 保存为 CSV 文件
best_params_of_rf.to_csv(output_file, index=False, encoding='utf-8-sig')
# 打印结果
for model_name, result in results.items():
    print(f'Model: {model_name}')
    df = pd.DataFrame(result)
    df.to_csv('Landslide/paper/Result/result_of_RF_DL.csv')
    print('结果已保存')
    print(df)
    print()
