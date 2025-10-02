def train_model(train_loader, model, criterion, optimizer, epochs):
    model.train()  # 设置模型为训练模式
    loss_history = []  # 初始化损失历史记录

    for epoch in range(epochs):
        total_loss = 0
        for batch in train_loader:
            # 假设batch是一个包含(x_numerical, x_categorical, x_temporal, y)的元组
            x_numerical, x_categorical, x_temporal, y = batch

            # 检查 x_categorical 中的索引是否超出嵌入层的范围
            # for i, embedding in enumerate(model.feature_encoder.embeddings):
            #     max_index = x_categorical[:, i].max().item()
            #     if max_index >= embedding.num_embeddings:
            #         raise ValueError(f"Index {max_index} out of range for embedding {i} with size {embedding.num_embeddings}")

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
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}')
    
    # 保存整个模型
    torch.save(model, 'model.pth')

    #   或者只保存模型的参数
    torch.save(model.state_dict(), 'params.pth')   
    # 加载整个模型
    model = torch.load('model.pth')

    # 或者加载模型参数
    model = Model()  # 先定义模型结构
    model.load_state_dict(torch.load('params.pth')) 
    print('Training complete.')
    return model, loss_history  # 返回训练后的模型和损失历史