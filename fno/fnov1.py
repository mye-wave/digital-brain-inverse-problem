import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import gc

# 导入你刚刚保存的 loader
from digital_brain_loader import DigitalBrainLoader

# ==========================================
# 1. FNO 模型定义 (1D 傅里叶神经算子)
# ==========================================
class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super(SpectralConv1d, self).__init__()
        self.modes = modes
        self.weights = nn.Parameter(torch.view_as_complex(
            torch.randn(in_channels, out_channels, modes, 2) * (1 / (in_channels * out_channels))
        ))

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros([batchsize, self.weights.shape[1], x_ft.shape[-1]], dtype=torch.cfloat, device=x.device)
        # 核心：在频域进行线性变换
        out_ft[:, :, :self.modes] = torch.einsum("bix,iox->box", x_ft[:, :, :self.modes], self.weights)
        return torch.fft.irfft(out_ft, n=x.shape[-1])

class FNO1d(nn.Module):
    def __init__(self, modes, width, in_dim, out_dim):
        super(FNO1d, self).__init__()
        self.p = nn.Linear(in_dim, width)
        self.convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(4)])
        self.ws = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(4)])
        self.q = nn.Linear(width, 128)
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x):
        # x: (Batch, Grid, Features)
        x = self.p(x).permute(0, 2, 1)
        for conv, w in zip(self.convs, self.ws):
            x = F.gelu(conv(x) + w(x))
        x = x.permute(0, 2, 1)
        return self.fc(F.gelu(self.q(x)))

# ==========================================
# 2. 辅助训练函数
# ==========================================
def preprocess_chunk(raw_x, raw_y, scaler_x, scaler_y, is_train=True):
    """处理数据形状并进行标准化"""
    shape_x = raw_x.shape # (T, N, 2)
    shape_y = raw_y.shape # (T, N, 1)
    
    x_flat = raw_x.reshape(-1, shape_x[-1])
    y_flat = raw_y.reshape(-1, shape_y[-1])
    
    if is_train:
        scaler_x.partial_fit(x_flat)
        scaler_y.partial_fit(y_flat)
        
    x_scaled = scaler_x.transform(x_flat).reshape(shape_x)
    y_scaled = scaler_y.transform(y_flat).reshape(shape_y)
    
    return torch.FloatTensor(x_scaled), torch.FloatTensor(y_scaled)

# ==========================================
# 3. 主程序入口
# ==========================================
def main():
    # --- 超参数与路径配置 ---
    DATA_ROOT = "./data"          # 修改为你的数据实际目录
    IS_PDE = True                 # True: 跑 PDE (2048点), False: 跑 ODE (246点)
    CHUNK_SIZE = 2                # 每次读取的文件数 (显存大可调高)
    MODES = 64 if IS_PDE else 16  # 频域截断
    WIDTH = 64                    # 通道宽度
    EPOCHS_PER_CHUNK = 10         # 每个数据块训练几轮
    LR = 1e-3
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device} | 任务模式: {'PDE' if IS_PDE else 'ODE'}")

    # 实例化 Loader
    loader = DigitalBrainLoader(data_root=DATA_ROOT)
    env_name = "pde" if IS_PDE else "ode_withSC"
    all_files = loader.get_all_files(env_name)
    
    if len(all_files) == 0:
        print(f"错误: 在 {os.path.join(DATA_ROOT, env_name)} 未找到数据文件")
        return

    # 初始化模型与优化器
    # 输入特征通常是 [信号, 梯度]，所以 in_dim=2
    model = FNO1d(modes=MODES, width=WIDTH, in_dim=2, out_dim=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    # --- 训练循环 ---
    model.train()
    for chunk_idx in range(0, len(all_files), CHUNK_SIZE):
        batch_files = all_files[chunk_idx : chunk_idx + CHUNK_SIZE]
        
        # 加载本批次数据
        X_list, Y_list = [], []
        for f in batch_files:
            try:
                if IS_PDE:
                    sample = loader.load_pde_sample(f, envname=env_name)
                else:
                    sample = loader.load_ode_sample(f, envname=env_name)
                
                # 构造特征 (信号 + 梯度)
                x_data = sample['x'].astype(np.float32)
                grad_data = np.gradient(x_data, axis=1 if IS_PDE else 0).astype(np.float32)
                X_list.append(np.stack([x_data, grad_data], axis=-1))
                Y_list.append(sample['u'][..., np.newaxis].astype(np.float32))
            except Exception as e:
                print(f"文件 {f} 加载失败: {e}")

        if not X_list: continue
        
        # 标准化变换
        x_tensor, y_tensor = preprocess_chunk(np.vstack(X_list), np.vstack(Y_list), scaler_x, scaler_y)
        x_tensor, y_tensor = x_tensor.to(device), y_tensor.to(device)

        # 针对该 Chunk 进行训练
        for sub_epoch in range(EPOCHS_PER_CHUNK):
            optimizer.zero_grad()
            output = model(x_tensor)
            loss = criterion(output, y_tensor)
            loss.backward()
            optimizer.step()
        
        print(f"进度: {chunk_idx+len(batch_files)}/{len(all_files)} | 当前 Loss: {loss.item():.6f}")
        
        # 内存清理
        del x_tensor, y_tensor
        gc.collect()
        torch.cuda.empty_cache()

    # --- 保存模型 ---
    torch.save({
        'model_state': model.state_dict(),
        'scaler_x': scaler_x,
        'scaler_y': scaler_y,
        'config': {'modes': MODES, 'width': WIDTH, 'is_pde': IS_PDE}
    }, "fno_brain_model.pt")
    print("训练结束，模型已保存为 fno_brain_model.pt")

    # --- 可视化验证 ---
    model.eval()
    with torch.no_grad():
        # 拿最后一个 chunk 的数据做演示
        test_pred = model(torch.FloatTensor(scaler_x.transform(X_list[0].reshape(-1,2)).reshape(X_list[0].shape)).to(device))
        pred_real = scaler_y.inverse_transform(test_pred.cpu().reshape(-1,1)).reshape(test_pred.shape[:-1])
        true_real = Y_list[0].squeeze(-1)

        plt.figure(figsize=(10, 4))
        plt.plot(true_real[0, :], label="True Stimulus", color='blue')
        plt.plot(pred_real[0, :], label="FNO Prediction", color='red', linestyle='--')
        plt.title(f"{'PDE' if IS_PDE else 'ODE'} Sample Prediction")
        plt.legend()
        plt.show()

if __name__ == "__main__":
    main()