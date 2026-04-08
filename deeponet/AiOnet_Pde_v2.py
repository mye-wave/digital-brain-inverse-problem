import os
import matplotlib.pyplot as plt
import deepxde as dde
import numpy as np
from sklearn.preprocessing import StandardScaler
import gc
from digital_brain_loader import DigitalBrainLoader

# ==========================================
# 辅助函数：文件分块
# ==========================================
def get_file_chunks(file_list, chunk_size=1):
    # 这里的chunk_size不建议更改，因为数据展平后占据大量内存
    """
    每次只返回 chunk_size 个文件，防止内存爆炸。
    对于 PDE 全场数据，建议 chunk_size = 1
    """
    for i in range(0, len(file_list), chunk_size):
        yield file_list[i:i + chunk_size]

# ==========================================
# 核心数据处理：加载并展平一个批次
# ==========================================
def load_data_chunk_flattened(loader, file_list, env_name):
    """
    读取一个小批次的文件，展平为 (Total_Time * 2048, Features)
    """
    X_branch_list = []
    X_trunk_list = []
    y_list = []

    for fname in file_list:
        try:
            sample = loader.load_pde_sample(fname, load_stimulus=True, envname=env_name)
        except Exception as e:
            print(f"跳过坏文件 {fname}: {e}")
            continue

        state_signal = sample['x'].astype(np.float32) # (T, 2048)
        stimulus = sample['u'].astype(np.float32)     # (T, 2048)

        n_time = state_signal.shape[0]
        n_space = state_signal.shape[1] # 2048

        # 1. 特征工程 (State + Gradient)
        state_derivative = np.gradient(state_signal, axis=0).astype(np.float32)
        features = np.hstack([state_signal, state_derivative]) # (T, 4096)

        # 2. 展平 Branch (重复扩展)
        # (T, 4096) -> (T, 1, 4096) -> (T, 2048, 4096) -> Flatten
        X_branch = np.repeat(features[:, np.newaxis, :], n_space, axis=1)
        X_branch_flat = X_branch.reshape(-1, features.shape[1])
        del X_branch # 释放中间变量

        # 3. 构造 Trunk (Time, Space_ID)
        time_steps = np.linspace(0, 1, n_time).astype(np.float32)
        space_ids = np.linspace(0, 1, n_space).astype(np.float32)
        
        # 网格化
        gt, gs = np.meshgrid(time_steps, space_ids, indexing='ij')
        X_trunk_flat = np.stack([gt.flatten(), gs.flatten()], axis=1)

        # 4. Label 展平
        y_flat = stimulus.flatten().reshape(-1, 1)

        X_branch_list.append(X_branch_flat)
        X_trunk_list.append(X_trunk_flat)
        y_list.append(y_flat)

    if not X_branch_list:
        return None, None, None

    # 合并批次内数据
    X_branch_all = np.vstack(X_branch_list)
    X_trunk_all = np.vstack(X_trunk_list)
    y_all = np.vstack(y_list)
    
    return X_branch_all, X_trunk_all, y_all

# ==========================================
# 预计算全局标准化参数
# ==========================================
def precompute_global_scaler(loader, file_list, env_name, chunk_size=1):
    print("--- 阶段 0: 预扫描 PDE 数据以计算全局标准化参数 ---")
    scaler_branch = StandardScaler()
    scaler_y = StandardScaler()
    
    chunks = list(get_file_chunks(file_list, chunk_size))
    
    for i, chunk in enumerate(chunks):
        print(f"  预扫描进度 [{i+1}/{len(chunks)}]...")
        xb, _, yb = load_data_chunk_flattened(loader, chunk, env_name)
        if xb is not None:
            scaler_branch.partial_fit(xb)
            scaler_y.partial_fit(yb)
            del xb, yb
            gc.collect()
            
    print("全局参数计算完成。")
    return scaler_branch, scaler_y

# ==========================================
# 主程序
# ==========================================
def main():
    data_root_path = r"C:\class_mtters\25_Autumn\本学期课程\认知神经科学\大作业\data_train"
    train_env = "pde"       # 应该替换为运算上的文件夹
    test_env = "pde_test"   # 注意替换为测试集数据文件夹
    
    loader = DigitalBrainLoader(data_root=data_root_path)

    # 1. 构造文件列表 (模拟 900+ 个文件)
    # 实际使用时可以用 os.listdir 获取所有 .h5 文件
    all_train_files = [f"pde ({i}).h5" for i in range(1, 11)] # 这里先用10个演示
    all_test_files = [f"pde_test ({i}).h5" for i in range(1, 3)] # 假设有测试集

    # 批次大小: PDE 数据巨大，建议每次只读 1 个文件
    BATCH_SIZE = 1

    try:
        # --- 步骤 1: 计算全局 Scaler ---
        scaler_branch, scaler_y = precompute_global_scaler(loader, all_train_files, train_env, BATCH_SIZE)

        # --- 步骤 2: 初始化网络 (1个大模型) ---
        # 维度探测
        temp_b, temp_t, _ = load_data_chunk_flattened(loader, all_train_files[:1], train_env)
        dim_branch = temp_b.shape[1] # 4096
        dim_trunk = temp_t.shape[1]  # 2
        del temp_b, temp_t
        gc.collect()

        net = dde.nn.DeepONet(
            layer_sizes_branch=[dim_branch, 512, 256, 128], # 加大网络容量
            layer_sizes_trunk=[dim_trunk, 256, 256, 128],
            activation="sin",
            kernel_initializer="Glorot normal"
        )
        
        # 这里的 Model 对象需要在循环中不断重新封装，但 net 对象保持不变
        
        # --- 步骤 3: 准备测试集数据 (常驻内存) ---
        # 如果测试集太大，也可以只取一部分
        print("--- 加载测试集 ---")
        raw_Tb, raw_Tt, raw_Ty = load_data_chunk_flattened(loader, all_test_files, test_env)
        # 标准化测试集
        test_branch = scaler_branch.transform(raw_Tb)
        test_trunk = raw_Tt
        test_y = scaler_y.transform(raw_Ty)
        del raw_Tb, raw_Tt, raw_Ty
        gc.collect()

        # --- 步骤 4: 分批增量训练 ---
        chunks = list(get_file_chunks(all_train_files, BATCH_SIZE))
        
        print(f"--- 开始增量训练 (共 {len(chunks)} 批次) ---")
        
        for i, chunk in enumerate(chunks):
            print(f"Batch [{i+1}/{len(chunks)}]: 加载数据...")
            
            # 加载并标准化当前批次
            raw_b, raw_t, raw_y = load_data_chunk_flattened(loader, chunk, train_env)
            if raw_b is None: continue
            
            X_branch = scaler_branch.transform(raw_b)
            y_train = scaler_y.transform(raw_y)
            X_trunk = raw_t
            
            # 封装 Dataset
            data = dde.data.Triple(
                X_train=(X_branch, X_trunk),
                y_train=y_train,
                X_test=(test_branch, test_trunk), # 使用固定的测试集验证
                y_test=test_y
            )
            
            # 训练 (继承 net 权重)
            model = dde.Model(data, net)
            
            # 可以在第一批次初始化优化器，后续批次减小学习率
            lr = 0.0005 if i == 0 else 0.0001
            model.compile("adam", lr=lr)
            
            # 每个文件训练一定步数，比如 2000 步
            print(f"Batch [{i+1}]: 训练中...")
            model.train(iterations=2000, batch_size=4096, display_every=1000)
            
            # 内存清理
            del raw_b, raw_t, raw_y, X_branch, y_train, data, model
            gc.collect()

        # --- 步骤 5: 保存与绘图 ---
        print("--- 训练完成，保存模型 ---")
        # 重新封装一个 dummy model 用于保存
        model_final = dde.Model(dde.data.Triple(
            X_train=(test_branch, test_trunk), y_train=test_y,
            X_test=(test_branch, test_trunk), y_test=test_y
        ), net)
        
        save_dir = "saved_models_pde_full"
        if not os.path.exists(save_dir): os.makedirs(save_dir)
        model_final.save(os.path.join(save_dir, "pde_full_model"))

        # 绘图：重构测试集的空间场
        print("--- 生成测试集热力图 ---")
        # 预测
        pred_test = model_final.predict((test_branch, test_trunk))
        
        # 反归一化
        pred_real = scaler_y.inverse_transform(pred_test)
        true_real = scaler_y.inverse_transform(test_y)
        
        # 重塑回 (Time, Space)
        # 假设测试集有 N 个时间步
        n_space = 2048
        n_time_test = len(pred_real) // n_space
        
        pred_matrix = pred_real.reshape(n_time_test, n_space)
        true_matrix = true_real.reshape(n_time_test, n_space)
        
        # 画图
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.imshow(true_matrix.T, aspect='auto', cmap='viridis', origin='lower')
        plt.colorbar(label="Stimulus")
        plt.title("True Stimulus (Test Set)")
        plt.xlabel("Time")
        plt.ylabel("Space Index (0-2047)")
        
        plt.subplot(1, 2, 2)
        plt.imshow(pred_matrix.T, aspect='auto', cmap='viridis', origin='lower')
        plt.colorbar(label="Stimulus")
        plt.title("Predicted Stimulus")
        plt.xlabel("Time")
        plt.ylabel("Space Index (0-2047)")
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "test_result.png"))
        print(f"结果已保存至 {save_dir}")

    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()