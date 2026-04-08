import os
import math
import shutil
from digital_brain_loader import DigitalBrainLoader
import matplotlib.pyplot as plt
import deepxde as dde
import numpy as np
from sklearn.preprocessing import StandardScaler
import gc  # 用于垃圾回收，防止循环训练内存溢出


def get_file_chunks(file_list, chunk_size=50):
    """
    将文件列表切分为多个小批次，防止内存爆炸，默认每一批次都是50个文件样本
    """
    for i in range(0, len(file_list), chunk_size):
        yield file_list[i:i + chunk_size]


def load_data_chunk(loader, file_list, env_name):
    """
    读取一个小批次的文件，返回拼接好的 Branch, Trunk, Label 数据
    """
    X_branch_list = []
    X_trunk_list = []
    y_list = []
    
    # 测试程序运行时候可以进行下面打印，请云端训练同学在测试完后注释掉这段代码
    # print(f"  正在加载批次: {len(file_list)} 个文件...")

    for fname in file_list:
        sample = loader.load_ode_sample(fname, env_name)
        bold_signal = sample['x']  # (Time, 246)
        stimulus = sample['u']     # (Time, 246)

        len_signal = len(bold_signal)
        time_steps = np.linspace(0, sample['TR'] * len_signal, len_signal).astype(np.float32)

        # 1. 计算微分
        bold_derivative = np.gradient(bold_signal, axis=0).astype(np.float32)
        # Branch 输入: BOLD + 导数
        branch_input_enhanced = np.hstack([bold_signal, bold_derivative])
        
        # Trunk 输入: 时间
        t_norm = (time_steps / time_steps[-1]).astype(np.float32)
        
        X_branch_list.append(branch_input_enhanced)
        X_trunk_list.append(t_norm.reshape(-1, 1))
        y_list.append(stimulus)

    X_branch = np.vstack(X_branch_list).astype(np.float32)
    X_trunk = np.vstack(X_trunk_list).astype(np.float32)
    y = np.vstack(y_list).astype(np.float32)

    return X_branch, X_trunk, y


def precompute_global_scaler(loader, all_train_files, train_env, chunk_size=50):
    # 传入参数：加载器，全部待训练文件的文件名数组，训练文件所在文件夹路径，批次大小
    """
    预扫描：分批读取所有数据，计算全局的均值和方差。
    这是为了保证分批训练时，标准化标准是一致的。
    """
    print("--- 阶段 0: 预扫描全量数据以计算全局标准化参数 ---")
    scaler_branch = StandardScaler()
    scaler_y = StandardScaler()
    
    chunks = list(get_file_chunks(all_train_files, chunk_size))
    total_chunks = len(chunks)
    
    for i, chunk_files in enumerate(chunks):
        # 将所有的待训练文件全部读取一遍并总的计算方差和平均值
        print(f"  预扫描批次 [{i+1}/{total_chunks}]...")
        # 加载数据
        raw_branch, _, raw_y = load_data_chunk(loader, chunk_files, train_env)
        
        # 增量计算均值和方差 (partial_fit)
        scaler_branch.partial_fit(raw_branch)
        scaler_y.partial_fit(raw_y)
        
        # 释放内存
        del raw_branch, raw_y
        gc.collect()
        
    print("全局标准化参数计算完成。")
    return scaler_branch, scaler_y


def main():
    # --- 配置路径 ---
    # 请云端训练同学改成标准云端标准路径
    data_root_path = r"C:\class_mtters\25_Autumn\本学期课程\认知神经科学\大作业\data_train"
    
    # 结果保存目录
    save_dir_models = "saved_models"
    save_dir_figs = "saved_figures"
    
    os.makedirs(save_dir_models, exist_ok=True)
    os.makedirs(save_dir_figs, exist_ok=True)

    train_env = "ode_withSC"        # 应更改为训练集所在云端目录
    test_env = "target_ode_bold"    # 应更改为测试集所在云端目录

    loader = DigitalBrainLoader(data_root=data_root_path)

    # --- 1. 构造文件列表 (模拟海量数据) ---
    # 假设你有 900+ 个文件，这里用 range 模拟，请替换为你真实的逻辑
    # 比如: train_files = [f for f in os.listdir(...) if f.endswith('.npz')]
    train_files = []
    # 这里为了演示代码逻辑，我还是用你原来的 43 个，实际使用时这里可以是 900 个
    for i in range(1, 43):  # 云端训练同学注意一下更改这里
        target_filename = f"OdeSample_descwith_SC_Mask ({i}).npz"
        # 如果云端数据做了同意重命名可以这样，否则如上面注释中代码将所有.npz文件全部获取，推荐上面那个
        train_files.append(target_filename)
        
    # 构造测试集文件列表
    test_files = []
    for i in range(1, 13):
        test_filename = f"ode_target ({i}).npy"
        # 如上面训练集的构造，需要更改 q
        test_files.append(test_filename)

    # 定义批次大小 (根据你的显存大小调整，比如 50 或 100)
    BATCH_SIZE = 10 

    try:
        # ==========================================
        # 阶段一：计算全局标准化器 (Global Scaler)
        # ==========================================
        # 这一步非常重要，确保第1批数据和第10批数据的归一化尺度是一样的
        scaler_branch, scaler_y = precompute_global_scaler(loader, train_files, train_env, chunk_size=BATCH_SIZE)
        
        # ==========================================
        # 阶段二：加载测试集 (Test Set)
        # ==========================================
        # 测试集通常比较小，可以一次性加载并标准化，常驻内存
        print("--- 阶段 1: 加载测试集 ---")
        raw_test_branch, raw_test_trunk, raw_test_y = load_data_chunk(loader, test_files, test_env)
        
        # 使用全局 scaler 转换测试集
        T_branch = scaler_branch.transform(raw_test_branch)
        t_all_scaled = scaler_y.transform(raw_test_y)
        T_trunk = raw_test_trunk
        
        # 释放原始测试数据
        del raw_test_branch, raw_test_y
        gc.collect()

        # ==========================================
        # 阶段三：按脑区循环，进行增量训练
        # ==========================================
        total_rois = 246
        file_chunks = list(get_file_chunks(train_files, BATCH_SIZE))
        
        for place in range(total_rois):
            print(f"\n[{place+1}/{total_rois}] 正在训练 ROI {place} ...")
            
            # --- A. 初始化网络 ---
            # 针对当前 ROI，创建一个全新的网络
            # 维度需要在第一次知道，这里我们用 scaler 的维度
            dim_branch = scaler_branch.n_features_in_
            dim_trunk = 1 # 时间维度
            p_dim = 128

            net = dde.nn.DeepONet(
                layer_sizes_branch=[dim_branch, 128, 128, p_dim],
                layer_sizes_trunk=[dim_trunk, 128, 128, p_dim],
                activation="sin",
                kernel_initializer="Glorot normal"
            )
            
            # 准备测试集切片 (Target 只取当前 ROI)
            y_test_roi = t_all_scaled[:, place:place+1]

            # --- B. 分批次增量训练 (Incremental Training) ---
            for chunk_idx, chunk_files in enumerate(file_chunks):
                # print(f"  - ROI {place}: 训练批次 {chunk_idx+1}/{len(file_chunks)}")
                
                # 1. 加载当前批次数据
                raw_branch, raw_trunk, raw_y = load_data_chunk(loader, chunk_files, train_env)
                
                # 2. 标准化 & 切片
                X_branch = scaler_branch.transform(raw_branch)
                y_train_roi = scaler_y.transform(raw_y)[:, place:place+1]
                X_trunk = raw_trunk
                
                # 3. 构建 Dataset
                # 注意：DeepXDE 支持重新封装 Dataset
                data = dde.data.Triple(
                    X_train=(X_branch, X_trunk),
                    y_train=y_train_roi,
                    X_test=(T_branch, T_trunk), # 验证集始终是那个固定的测试集
                    y_test=y_test_roi
                )
                
                # 4. 封装模型并训练
                # 关键：传入同一个 net 对象，这样权重会继承
                model = dde.Model(data, net)
                
                # 第一个批次初始化优化器，后续批次继续优化
                # 减小学习率衰减的影响，或者每批次训练步数少一点
                model.compile("adam", lr=0.001) 
                
                # 训练
                # 如果是增量训练，每个批次跑的步数可以少一点，比如 2000
                model.train(iterations=2000, batch_size=128, display_every=10000)
                
                # 5. 释放当前批次内存
                del raw_branch, raw_trunk, raw_y, X_branch, y_train_roi, data, model
                gc.collect()
            
            # --- C. 训练完成，进行最终测试与保存 ---
            
            # 重新封装模型用于预测 (因为之前的 model 对象被删了，但 net 还在且保留了权重)
            # 这里的 data 可以随便给一个占位，或者用测试集构建
            data_dummy = dde.data.Triple(
                X_train=(T_branch, T_trunk), y_train=y_test_roi,
                X_test=(T_branch, T_trunk), y_test=y_test_roi
            )
            model_final = dde.Model(data_dummy, net)
            
            # 1. 保存模型
            model_path = os.path.join(save_dir_models, f"model_{place}")
            model_final.save(model_path)
            
            # 2. 绘图 (使用测试集)
            plot_len = 100
            
            # 预测
            pred_scaled = model_final.predict((T_branch[-plot_len:], T_trunk[-plot_len:]))
            target_scaled = y_test_roi[-plot_len:]
            
            # 逆变换 (手动还原)
            # y_real = y_scaled * std + mean
            roi_std = scaler_y.scale_[place]
            roi_mean = scaler_y.mean_[place]
            
            pred_real = pred_scaled * roi_std + roi_mean
            target_real = target_scaled * roi_std + roi_mean

            plt.figure(figsize=(10, 5))
            plt.plot(target_real, label=f"True Stimulus (Test Set, ROI {place})", color='black', alpha=0.7)
            plt.plot(pred_real, label=f"Predicted (ROI {place})", color='red', linestyle='--')
            plt.legend()
            plt.title(f"DeepONet Result - ROI {place} (Incremental Training)")
            
            fig_path = os.path.join(save_dir_figs, f"figure_{place}.png")
            plt.savefig(fig_path)
            
            plt.close()
            del model_final, net, data_dummy
            gc.collect()
            
            print(f"ROI {place} 完成。")

    except Exception as e:
        print(f"严重错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()