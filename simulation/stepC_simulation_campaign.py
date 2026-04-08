import os
import glob
import time
import numpy as np
import h5py
import pandas as pd
from tqdm import tqdm

# 引入我们优化好的引擎
from stepB1_ode_numba import BrainODE_Numba
from stepB2_pde_imex import BrainPDE_Hybrid_IMEX
from helper_task_stimulus import TaskStimulusGenerator

# ==========================================
# 1. 全局配置 (Configuration)
# ==========================================
CONFIG = {
    "START_SAMPLE_ID": 601,  # 起始样本编号
    "N_SAMPLES": 65,          # 目标生成样本数 (建议先设为 5 测试，再跑 1000)
    "DURATION_SEC": 562,        # 仿真时长 (与真实数据对齐，约 9分22秒)
    "TR": 2.0,                  # 重复时间
    "DT": 0.01,                 # 仿真时间步长 (10ms) 
    
    # Path 设置
    "EC_DIR": "param_lib/ode_ec",
    "SC_PATH": "reorganized_data/00_Atlas_Info/BNA_matrix_binary_246x246.csv",

    "PDE_L_GEO_PATH": "param_lib/pde_geo/Laplacian_hemi-L_k2048.npz",
    "PDE_L_MAP_PATH": "param_lib/pde_geo/PDE_ROI_Map_hemi-L_k2048.npy",
    "PDE_R_GEO_PATH": "param_lib/pde_geo/Laplacian_hemi-R_k2048.npz",
    "PDE_R_MAP_PATH": "param_lib/pde_geo/PDE_ROI_Map_hemi-R_k2048.npy",

    # 随机化策略
    "SC_MASK_PROB": 0.8,     # 80 % 样本使用SC掩码
    
    # 输出路径
    "OUT_DIR": "reorganized_data/03_SIM_DATA",

    "BASED_SEED": 2025
}

# 确保输出目录存在
os.makedirs(os.path.join(CONFIG["OUT_DIR"], "ode"), exist_ok=True)
os.makedirs(os.path.join(CONFIG["OUT_DIR"], "pde"), exist_ok=True)

# ==========================================
# 2. 辅助函数
# ==========================================
def expand_stimulus_to_pde(u_whole_brain, mapping_path):
    """
    将全脑刺激 (246 ROI) 映射到 单侧半球 PDE 节点。
    
    原理：
    Brainnetome Atlas 的 ROI ID 是 1~246。
    mapping_path 里的内容是: [Node_0_ROI, Node_1_ROI, ...]
    我们根据这个映射，从 u_whole_brain 中取值。
    """
    if not os.path.exists(mapping_path):
        print(f"⚠️ Warning: Mapping {mapping_path} missing.")
        raise FileNotFoundError(f"Mapping file {mapping_path} not found.")
    
    # 加载映射 (Length = 2048, Values = ROI ID 0~246)
    mapping = np.load(mapping_path).astype(int)
    print(f"   Loaded PDE mapping from {mapping_path}, {len(mapping)} nodes.")
    n_time = u_whole_brain.shape[0]
    n_pde = len(mapping)
    u_hemi = np.zeros((n_time, n_pde), dtype=np.float32)
    
    for i in range(n_pde):
        roi_label = mapping[i]
        # 注意: 
        # ROI Label 通常是 1~246 (0是背景)
        # u_whole_brain 的索引是 0~245
        # 所以取值时用 roi_label - 1
        
        if 0 < roi_label <= 246:
            u_hemi[:, i] = u_whole_brain[:, roi_label - 1]
        # else: leave as 0 (background)
            
    return u_hemi

def get_ec_files(ec_dir):
    '''
    获取指定目录下的所有 EC 文件路径列表。
    '''
    files = glob.glob(os.path.join(ec_dir, "*.npy"))
    if not files:
        raise FileNotFoundError(f"No EC files found in directory: {ec_dir}")
    print(f"Found {len(files)} EC files in {ec_dir}.")
    return files

# ==========================================
# 3. 主程序
# ==========================================
def run_campaign():
    print("🚀 Starting Comprehensive Simulation Campaign")
    print(f"   Target: {CONFIG['N_SAMPLES']} samples")
    print(f"   Strategy: Random EC selection + SC Masking ({CONFIG['SC_MASK_PROB']*100}%)")
    print("-" * 50)

    # 1. 准备资源池
    ec_files = get_ec_files(CONFIG["EC_DIR"])
    stim_gen = TaskStimulusGenerator(tr=CONFIG["TR"], n_nodes=246)
    
    start_time = time.time()

    start_id = CONFIG["START_SAMPLE_ID"]
    end_id = start_id + CONFIG["N_SAMPLES"]

    # 2. 生产循环
    for i in tqdm(range(start_id, end_id), desc="Batch Processing"):
        sample_id = f"sample-{i:03d}"

        # --- A: 随机化配置 ---
        # 1. 随机选择 EC 文件
        current_ec_path = np.random.choice(ec_files)
        ec_name = os.path.basename(current_ec_path).replace(".npy", "").replace("EC_sub-01_", "")

        # 2. 随机化 SC 掩码
        use_sc_mask = np.random.rand() < CONFIG["SC_MASK_PROB"]
        sc_path_for_run = CONFIG["SC_PATH"] if use_sc_mask else None
        mask_status = "with_SC_Mask" if use_sc_mask else "no_SC_Mask"

        # 3. 随机任务参数
        rnd_task_str = np.random.uniform(0.05, 0.2)
        rnd_noise_lvl = np.random.uniform(0.1, 0.3)
    
        current_seed = CONFIG["BASED_SEED"] + i # 保证每个样本不同
        np.random.seed(current_seed)

        # --- B: 初始化引擎 ---

        # 1. Init ODE 引擎
        # global_coupling = 0.5
        ode_engine = BrainODE_Numba(
            ec_file_path=current_ec_path,
            sc_file_path=sc_path_for_run,
            tr=CONFIG["TR"],
            dt=CONFIG["DT"],
            global_coupling=0.5
        )

        # 2. Init PDE 引擎 (左脑)
        temp_w_path = f"temp_w_{current_seed}.npy"
        np.save(temp_w_path, ode_engine.W)  # 临时保存权重矩阵

        # 使用 ODE 处理过的 W 初始化 PDE
        pde_engine_L = BrainPDE_Hybrid_IMEX(
            laplacian_path=CONFIG["PDE_L_GEO_PATH"],
            ec_path=temp_w_path,
            mapping_file_path=CONFIG["PDE_L_MAP_PATH"],
            tr=CONFIG["TR"],
            dt=CONFIG["DT"],
            long_range_gain= 0.02
        )

        pde_engine_R = BrainPDE_Hybrid_IMEX(
            laplacian_path=CONFIG["PDE_R_GEO_PATH"],
            ec_path=temp_w_path,
            mapping_file_path=CONFIG["PDE_R_MAP_PATH"],
            tr=CONFIG["TR"],
            dt=CONFIG["DT"],
            long_range_gain= 0.02
        )

        if os.path.exists(temp_w_path):
            os.remove(temp_w_path)  # 删除临时文件

        # --- C: 生成刺激 ---
        # 生成u
        u_ode = stim_gen.generate_mixed_task(
            duration_sec=CONFIG["DURATION_SEC"],
            task_strength=rnd_task_str,
            noise_level=rnd_noise_lvl,
            seed=current_seed
        )

        u_pde_L = expand_stimulus_to_pde(u_ode, CONFIG["PDE_L_MAP_PATH"])
        u_pde_R = expand_stimulus_to_pde(u_ode, CONFIG["PDE_R_MAP_PATH"])

        # --- D: 运行仿真 ---
        # 1. ODE 仿真
        y_ode = ode_engine.simulate(u_ode)

        # 保存 ODE 结果 (.npz)
        np.savez_compressed(
            os.path.join(CONFIG["OUT_DIR"], "ode", f"sub-01_{sample_id}_desc-{mask_status}_{ec_name}_ode.npz"),
            data=y_ode.astype(np.float32),
            stimulus=u_ode.astype(np.float32),
            weights=ode_engine.W.astype(np.float32),
            TR=CONFIG["TR"],
            seed=current_seed,
            ec_source=ec_name,
            sc_mask=use_sc_mask
        )

        # 2. PDE_L 仿真
        y_pde_L = pde_engine_L.simulate(u_pde_L)

        # 保存 PDE 结果 (.h5)
        with h5py.File(os.path.join(CONFIG["OUT_DIR"], "pde", f"sub-01_{sample_id}_hemi-L_desc-{mask_status}_{ec_name}_pde.h5"), 'w') as hf:
            hf.create_dataset('x', data=y_pde_L.astype(np.float32), compression="gzip")
            hf.create_dataset('u', data=u_pde_L.astype(np.float32), compression="gzip")
            hf.attrs['TR'] = CONFIG["TR"]
            hf.attrs['seed'] = current_seed
            hf.attrs['hemi'] = "L"
            hf.attrs['ec_source'] = ec_name
            hf.attrs['sc_mask'] = use_sc_mask
            hf.attrs['desc'] = 'Hybrid PDE with IMEX & Long-range'

        # 3. PDE_R 仿真
        y_pde_R = pde_engine_R.simulate(u_pde_R)
        # 保存 PDE 结果 (.h5)
        with h5py.File(os.path.join(CONFIG["OUT_DIR"], "pde", f"sub-01_{sample_id}_hemi-R_desc-{mask_status}_{ec_name}_pde.h5"), 'w') as hf:
            hf.create_dataset('x', data=y_pde_R.astype(np.float32), compression="gzip")
            hf.create_dataset('u', data=u_pde_R.astype(np.float32), compression="gzip")
            hf.attrs['TR'] = CONFIG["TR"]
            hf.attrs['seed'] = current_seed
            hf.attrs['hemi'] = "R"
            hf.attrs['ec_source'] = ec_name
            hf.attrs['sc_mask'] = use_sc_mask
            hf.attrs['desc'] = 'Hybrid PDE with IMEX & Long-range'
        
    total_time = time.time() - start_time
    print("-" * 50)
    print(f"🎉 Full Campaign Finished!")
    print(f"   Avg Time per Sample: {total_time / CONFIG['N_SAMPLES']:.2f}s")

if __name__ == "__main__":
    run_campaign()