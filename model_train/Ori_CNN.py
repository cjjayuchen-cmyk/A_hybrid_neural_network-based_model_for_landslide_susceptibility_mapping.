import numpy as np
import torch
import time
import torch.utils.data as Data
import torch.nn as nn
from matplotlib import pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader


# from dataloader_ori_CNN import data_train_input,data_train_label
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
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    # 转换为PyTorch张量
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size, random_state=random_state)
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


X_train, X_val, X_test, y_train, y_val, y_test = split_data_for_DL('Landslide/paper/Data_for_DL/rf_sample.csv')
batch_size = 64
train_loader = creat_data_loader(X_train, y_train, batch_size=batch_size)
test_loader = creat_data_loader(X_test, y_test, batch_size=batch_size)
val_loader = creat_data_loader(X_val, y_val, batch_size=batch_size)



# y = y.unsqueeze(1)



# 定义网络结构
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
        self.mlp1 = torch.nn.Linear(2240, 256)
        self.mlp2 = torch.nn.Linear(256, 32)

        self.conv5 = torch.nn.Sequential(
            torch.nn.Linear(32, 2),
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


model = CNNnet()
print(model)
CNNnet.initialize_weights(model)

loss_func = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
loss_count = []
loss_re = []
li_acc = []
model.train()
for epoch in range(500):
    start_time = time.time()  # 记录epoch开始的时间
    running_loss = 0.0
    for x, y in train_loader:
        x = x.unsqueeze(1)
        batch_x = x
        batch_y = y
        batch_y = batch_y.view((batch_y.shape[0])).long()
        # print(batch_x.shape)
        # 获取最后输出
        out = model(batch_x)  # torch.Size([128,10])

        # 获取损失
        loss = loss_func(out, batch_y)

        running_loss += loss.item()
        # 使用优化器优化损失
        out_test = out.data.cpu().numpy()[:, 1]
        for i in range(out.data.cpu().numpy()[:, 1].shape[0]):
            if (out.data.cpu().numpy()[:, 1][i] < 0.5):
                out_test[i] = 0
            else:
                out_test[i] = 1

        # accuracy = (out_test == batch_y.numpy()).astype(np.int)
        # acc_batch = np.mean(accuracy)

        opt.zero_grad()  # 清空上一步残余更新参数值
        loss.backward()  # 误差反向传播，计算参数更新值
        opt.step()  # 将参数更新值施加到net的parmeters上
    #     if epoch==0 and epoch == 1000:
    # li_acc.append(acc_batch)
    epoch_loss = running_loss / len(train_loader)
    # loss_history.append(epoch_loss)
    model.eval()  # 将模型设置为评估模式
    val_running_loss = 0.0
    with torch.no_grad():  # 在验证阶段不需要计算梯度
        for val_inputs, val_labels in val_loader:
            val_inputs = val_inputs.unsqueeze(1)
            val_outputs = model(val_inputs)
            # print("Output shape:", val_outputs.shape)  # 应该是 [batch_size, C]
            # print("Target shape:", val_labels.shape)  # 应该是 [batch_size]
            val_labels = val_labels.long()  # 确保标签形状与输出一致
            val_loss = loss_func(val_outputs, val_labels)

            # 不需要在验证阶段添加L1正则化项
            val_running_loss += val_loss.item()

    # 计算平均验证损失并记录历史
    epoch_val_loss = val_running_loss / len(val_loader)
    # val_loss_history.append(epoch_val_loss)

    # if epoch % 20 == 0:
    #     loss_print = np.mean(loss_count)
    #     loss_re.append(loss_print)
    #     acc_print = np.mean(li_acc)
    #     print(f"epoch:{epoch}',loss:{loss_mean},acc:{acc_print}")
    #     #         for name, parms in model.named_parameters():
    #     #               print('-->name:', name, '-->grad_requirs:',parms.requires_grad, ' -->grad_value:',parms.grad)
    #
    #     li_acc = []
    #     loss_count = []
    end_time = time.time()  # 记录epoch结束的时间
    epoch_duration = end_time - start_time  # 计算epoch持续的时间
    # epoch_time_history.append(epoch_duration)  # 添加到时间记录中
    # 每20个epoch打印一次训练和验证损失
    # if (epoch + 1) % 20 == 0 or epoch == num_epochs - 1:  # 在最后一个epoch也打印
    #     print(f'Epoch {epoch + 1}/{num_epochs}, '
    #           f'Train Loss: {epoch_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Time: {epoch_duration:.2f} sec')
    # 打印训练和验证损失
    print(f'Epoch {epoch + 1}/{500}, '
          f'Train Loss: {epoch_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Time: {epoch_duration:.2f} sec')
    if epoch == 499:
        #         torch.save(model,'./CNNmodel'+str(epoch))
        torch.save(model, './ori-CNNmodel' + str(epoch))

#         if epoch % 1000 == 0:
#             torch.save(model,'./smote1'+str(epoch))
#             print(f"epoch:{epoch}',loss:{loss_mean},")


plt.figure('PyTorch_CNN_Loss')
plt.plot(loss_re, label='Loss')
plt.legend()
plt.show()
