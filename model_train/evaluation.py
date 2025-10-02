import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

def train_and_evaluate_model(model_name, model, train_loader, test_loader, criterion, optimizer=None, epochs=10):
    print(f'Training and evaluating model: {model_name}')
    
    if model_name == 'MLP':
        model, _ = MLP_train(train_loader, model, criterion, optimizer, epochs)
    if model_name == 'Custom':
        # 对于深度学习模型，进行训练
        model, _ = train_model(train_loader, model, criterion, optimizer, epochs)

    model.eval()  # 设置模型为评估模式
    all_targets = []
    all_predictions = []
    all_probs = []  # 用于存储概率以计算 ROC 和 AUC

    with torch.no_grad():
        if model_name == 'Custom':
            for x_numerical, x_categorical, x_temporal, y in test_loader:
                outputs = model(x_numerical, x_categorical, x_temporal)
                predictions = torch.sigmoid(outputs).round()  # 二分类用sigmoid
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions.numpy())
                all_probs.extend(torch.sigmoid(outputs).numpy())
        if model_name == 'MLP':
            for x, y in test_loader:
                outputs = model(x)
                predictions = torch.sigmoid(outputs).round()  # 二分类用sigmoid
                all_targets.extend(y.numpy())
                all_predictions.extend(predictions.numpy())
                all_probs.extend(torch.sigmoid(outputs).numpy())

    # 计算评估指标
    accuracy = accuracy_score(all_targets, all_predictions)
    precision = precision_score(all_targets, all_predictions)
    recall = recall_score(all_targets, all_predictions)
    f1 = f1_score(all_targets, all_predictions)

    # 计算混淆矩阵
    cm = confusion_matrix(all_targets, all_predictions)
    print(f'Confusion Matrix:\n{cm}')

    # 绘制混淆矩阵
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Class 0', 'Class 1'])
    plt.yticks(tick_marks, ['Class 0', 'Class 1'])
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()

    # 计算 ROC 和 AUC
    fpr, tpr, thresholds = roc_curve(all_targets, all_probs)
    roc_auc = auc(fpr, tpr)

    # 绘制 ROC 曲线
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc='lower right')
    plt.show()

    # 打印最终结果
    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print(f'AUC: {roc_auc:.4f}')