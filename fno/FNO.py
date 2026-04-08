import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# === 关键导入 ===
# 注意：包名虽然叫 neuraloperator，但在代码中导入通常用 neuralop
from neuralop.models import FNO

# 检查是否可用 GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_fMRI_inverse_model():
    # ==========================================
    # 1. 准备数据 (模拟你的虚拟脑数据)
    # ==========================================
    
    # 假设参数
    n_samples = 100      # 样本数
    time_points = 200    # 时间点 (Grid Size)
    n_rois = 246         # 脑区数量 (Input Channels)
    n_stimuli = 1        # 刺激源数量 (Output Channels, 假设我们要反推1维刺激)

    # --- 生成模拟输入 (虚拟脑生成的 fMRI) ---
    # 原始形状通常是 [Batch, Time, ROIs]
    raw_fmri = torch.randn(n_samples, time_points, n_rois)
    
    # !!! 关键步骤 !!!
    # neuralop 的 FNO 期望形状: [Batch, Channels, Grid_Size]
    # 所以我们需要把 ROIs (246) 放到中间，把 Time (200) 放到最后
    x_train = raw_fmri.permute(0, 2, 1).to(device) # 变成 [100, 246, 200]

    # --- 生成模拟标签 (真实的刺激函数) ---
    # 假设刺激也是随时间变化的
    raw_stimulus = torch.sin(torch.linspace(0, 10, time_points)).repeat(n_samples, n_stimuli, 1)
    y_train = raw_stimulus.to(device) # 形状已经是 [100, 1, 200]

    # 创建 DataLoader
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=16, shuffle=True)

    print(f"输入数据形状 (Batch, Channels, Time): {x_train.shape}")
    print(f"输出数据形状 (Batch, Channels, Time): {y_train.shape}")

    # ==========================================
    # 2. 调用官方 FNO 模型
    # ==========================================
    
    # 初始化 FNO
    # n_modes: 一个元组，表示在每个维度上保留的低频模式数量。
    #          对于 1D 时间序列，元组里只有一个数字 (例如 16)。
    model = FNO(
        n_modes=(16,),       # 1D 数据的模态数 (只保留前16个低频分量)
        hidden_channels=64,  # 隐藏层宽度 (类似于 CNN 的 channel 数)
        in_channels=n_rois,  # 输入通道 = 246 (脑区)
        out_channels=n_stimuli # 输出通道 = 1 (刺激)
    ).to(device)

    print("\n模型结构已加载 (官方库 neuralop):")
    # print(model) # 如果你想看详细结构可以取消注释

    # ==========================================
    # 3. 训练循环 (Standard PyTorch Loop)
    # ==========================================
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss() # 回归问题用 MSE

    print("\n开始训练...")
    epochs = 50
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            
            # 前向传播
            # 官方库会自动处理 FFT -> 频域乘法 -> IFFT
            pred = model(batch_x)
            
            # 计算损失
            loss = criterion(pred, batch_y)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        # 打印进度
        if (epoch + 1) % 10 == 0:
            avg_loss = train_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")

    # ==========================================
    # 4. 推理 / 验证
    # ==========================================
    model.eval()
    with torch.no_grad():
        # 拿出一个样本进行测试
        test_input = x_train[0:1] # [1, 246, 200]
        test_pred = model(test_input)
        
        print("\n训练完成，推理测试:")
        print(f"预测刺激形状: {test_pred.shape} (应为 [1, 1, 200])")
        print("前 5 个时间点的预测值:", test_pred[0, 0, :5].cpu().numpy())

if __name__ == "__main__":
    train_fMRI_inverse_model()