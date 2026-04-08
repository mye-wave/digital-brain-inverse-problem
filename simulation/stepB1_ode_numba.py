import numpy as np
import pandas as pd
import os
import time
from numba import jit, float64, int32
from helper_task_stimulus import TaskStimulusGenerator # 导入刚才写的模块

# ==========================================
# Configuration Parameters
# ==========================================
DT = 1e-2  # 时间步长 (秒)
TR = 2.0   # 重复时间 (秒)

# ==========================================
# Numba JIT Kernels (核心物理引擎)
# 这些函数会被编译成机器码，不能使用 Python 对象
# ==========================================

@jit(nopython=True, fastmath=True)
def compute_sigmoid(x):
    return np.tanh(x)

@jit(nopython=True, fastmath=True)
def _integrate_numba(n_nodes, n_trs, total_steps, steps_per_tr, dt, 
                     W, tau_vec, u_tr_array, 
                     x_init, s_init, f_init, v_init, q_init):
    """
    包含 ODE + Balloon Model 的主积分循环。
    所有输入必须是 Numpy 数组或标量。
    """
    # 准备输出容器
    bold_out = np.zeros((n_trs, n_nodes), dtype=np.float64)
    
    # 初始化状态变量
    x = x_init.copy()
    s = s_init.copy()
    f = f_init.copy()
    v = v_init.copy()
    q = q_init.copy()
    
    # Balloon 参数 (Friston 2000)
    # 可以在这里扩展为异质参数，目前保持均质
    kappa = 0.65
    gamma = 0.41
    tau_hemo = 0.98
    alpha = 0.32
    E0 = 0.4
    V0 = 40.3
    k1 = 7.0 * E0
    k2 = 2.0
    k3 = 2.0 * E0 - 0.2
    
    # 预计算 dt/tau (向量除法)
    dt_over_tau = dt / tau_vec
    
    current_tr_idx = 0
    
    # === Main Time Loop ===
    for step in range(total_steps):
        # 0. 获取当前时刻的输入 u(t)
        # 假设 u 在一个 TR 内保持恒定 (Zero-order hold)
        input_idx = step // steps_per_tr
        if input_idx >= n_trs: input_idx = n_trs - 1
        
        # 注意：u_tr_array 是 (Time, Nodes)
        u_t = u_tr_array[input_idx, :]
        
        # ---------------------------
        # 1. Neural Dynamics (ODE)
        # ---------------------------
        # Equation: tau * dx/dt = -x + W * sigmoid(x) + u
        # 矩阵乘法: (N,N) @ (N,) -> (N,)
        # Numba 对 np.dot 支持很好
        network_input = np.dot(W, np.tanh(x))
        
        # 显式欧拉更新
        # 这里的 dt_over_tau 是一个向量，实现了时间常数的异质性
        dxdt = (-x + network_input + u_t) * dt_over_tau
        x += dxdt # In-place update
        
        # ---------------------------
        # 2. Hemodynamics (Balloon)
        # ---------------------------
        # Input to Balloon is x (Neural Activity)
        
        # s: Signal
        ds = x - kappa * s - gamma * (f - 1.0)
        s += ds * dt
        
        # f: Flow
        df = s
        f += df * dt


        
        # v: Volume
        # outflow = v^(1/alpha)
        outflow = v ** (1.0 / alpha)
        dv = (f - outflow) / tau_hemo
        v += dv * dt

        
        # q: Deoxy-Hb
        # E = 1 - (1-E0)^(1/f)
        E = 1.0 - (1.0 - E0) ** (1.0 / f)
        dq = (f * (E / E0) - outflow * (q / v)) / tau_hemo
        q += dq * dt

        # Clamping
        lower_bound = 0.90
        upper_bound = 1.10

        for i in range(n_nodes):
            if s[i] < -1.0:
                s[i] = -1.0
            elif s[i] > 1.0:
                s[i] = 1.0

            if f[i] < lower_bound:
                f[i] = lower_bound
            elif f[i] > upper_bound:
                f[i] = upper_bound

            if v[i] < lower_bound:
                v[i] = lower_bound
            elif v[i] > upper_bound:
                v[i] = upper_bound

            if q[i] < lower_bound:
                q[i] = lower_bound
            elif q[i] > upper_bound:
                q[i] = upper_bound

        # ---------------------------
        # 3. Downsampling & BOLD
        # ---------------------------
        if (step + 1) % steps_per_tr == 0:
            if current_tr_idx < n_trs:
                # Calculate BOLD y
                y = V0 * (k1 * (1.0 - q) + k2 * (1.0 - q / v) + k3 * (1.0 - v))
                bold_out[current_tr_idx, :] = y
                current_tr_idx += 1
                
    return bold_out

# ==========================================
# Python Wrapper Class (面向用户的接口)
# ==========================================

class BrainODE_Numba:
    def __init__(self, ec_file_path, sc_file_path=None, tr=TR, dt=DT, global_coupling=0.5):
        self.tr = tr
        self.dt = dt
        self.steps_per_tr = int(tr / dt)
        
        # 1. Load Data
        ec_numpy = np.load(ec_file_path).astype(np.float64)
        
        if sc_file_path and os.path.exists(sc_file_path):
            sc_df = pd.read_csv(sc_file_path, header=None)
            sc_numpy = sc_df.values.astype(np.float64)
            # Mask EC with SC
            raw_W = ec_numpy * sc_numpy
            print(f"   [ODE-Numba] W loaded with SC mask.")
        else:
            raw_W = ec_numpy
            print(f"   [ODE-Numba] W loaded (Pure EC).")
            
        max_eig = np.max(np.abs(np.linalg.eigvals(raw_W)))
        if max_eig > 0:
            raw_W = raw_W / max_eig  # Normalize to ensure stability

        self.W = global_coupling * raw_W
        print(f"   [ODE-Numba] Final W Shape: {self.W.shape}, Spectral Radius: {global_coupling}")
        
        self.n_nodes = self.W.shape[0]
        
        # 2. Setup Heterogeneous Tau (Time Constants)
        # 模拟大脑的时间层级：
        # 我们随机生成 0.05s (50ms) 到 0.2s (200ms) 之间的值
        # 如果有真实图谱（如 T1w/T2w 映射），可以在这里替换
        np.random.seed(42) # 固定种子以保证模型结构一致，只改变刺激
        self.tau_vec = np.random.uniform(0.05, 0.2, size=self.n_nodes).astype(np.float64)
        print(f"   [ODE-Numba] Heterogeneous Tau initialized (Mean: {self.tau_vec.mean():.3f}s)")

    def simulate(self, u_stimulus):
        """
        Args:
            u_stimulus: (n_trs, n_nodes) numpy array from TaskStimulusGenerator
        """
        n_trs = u_stimulus.shape[0]
        total_steps = n_trs * self.steps_per_tr
        
        # Initial Conditions (Random perturbation around 0/1)
        x_init = np.random.normal(0, 0.1, size=self.n_nodes).astype(np.float64)
        s_init = np.zeros(self.n_nodes, dtype=np.float64)
        f_init = np.ones(self.n_nodes, dtype=np.float64)
        v_init = np.ones(self.n_nodes, dtype=np.float64)
        q_init = np.ones(self.n_nodes, dtype=np.float64)
        
        # Check inputs types for Numba
        if u_stimulus.dtype != np.float64:
            u_stimulus = u_stimulus.astype(np.float64)
            
        # Call JIT function
        # Numba will compile this on the first call (might take 1-2 sec), then run instantly
        bold_output = _integrate_numba(
            self.n_nodes, n_trs, total_steps, self.steps_per_tr, self.dt,
            self.W, self.tau_vec, u_stimulus,
            x_init, s_init, f_init, v_init, q_init
        )
        
        return bold_output

# ==========================================
# 快速测试块
# ==========================================
if __name__ == "__main__":
    # Mock paths for testing
    print("Testing BrainODE_Numba...")
    
    # Create dummy EC matrix if file doesn't exist
    test_ec_path = "param_lib\\ode_ec\\EC_sub-01_run-01.npy"
    
    # 1. Initialize Engine
    engine = BrainODE_Numba(test_ec_path, tr=2.0)
    
    # 2. Generate Stimulus (Task)
    stim_gen = TaskStimulusGenerator(tr=2.0, n_nodes=246)
    u = stim_gen.generate_mixed_task(duration_sec=562) # 281 TRs
    
    # 3. Run Simulation
    start_t = time.time()
    # First run includes compilation time
    y = engine.simulate(u)
    print(f"First run (Compile + Exec): {time.time() - start_t:.4f}s")
    
    start_t = time.time()
    # Second run is pure execution
    y = engine.simulate(u)
    print(f"Second run (Pure Exec):     {time.time() - start_t:.4f}s")
    
    print(f"Output Shape: {y.shape}")