import torch
import numpy as np
import scipy.sparse as sp
import os
import time
from helper_task_stimulus import TaskStimulusGenerator
from helper_sc_expander import SCExpander

# ==========================================
# Configuration Parameters
# ==========================================
DT = 1e-2  # 时间步长 (秒)
TR = 2.0   # 重复时间 (秒)

PARAM_LIB = "param_lib"
PDE_GEO_PATH = os.path.join(PARAM_LIB, "pde_geo")
ROI_MAP_L_PATH = os.path.join(PDE_GEO_PATH, "PDE_ROI_Map_hemi-L_k2048.npy")
ROI_MAP_R_PATH = os.path.join(PDE_GEO_PATH, "PDE_ROI_Map_hemi-R_k2048.npy")


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"⚡ Hybrid PDE Engine utilizing: {DEVICE}")

class HemodynamicModel:
    """
    Standard Balloon Model (PyTorch Vectorized).
    We use explicit Euler here because Hemo dynamics are slow.
    """
    def __init__(self, n_nodes, batch_size, dt):
        self.dt = dt
        self.n_nodes = n_nodes
        self.batch_size = batch_size
        
        # Standard Parameters
        self.kappa = 0.65; self.gamma = 0.41; self.tau = 0.98; self.alpha = 0.32; self.E0 = 0.4
        self.V0 = 40.3
        self.k1 = 7.0 * self.E0
        self.k2 = 2.0
        self.k3 = 2.0 * self.E0 - 0.2
        
        # States
        self.s = torch.zeros(batch_size, n_nodes, device=DEVICE)
        self.f = torch.ones(batch_size, n_nodes, device=DEVICE)
        self.v = torch.ones(batch_size, n_nodes, device=DEVICE)
        self.q = torch.ones(batch_size, n_nodes, device=DEVICE)

    def step(self, z):
        # Explicit Euler for Hemo (Stable enough at dt=10ms-50ms usually)
        ds = z - self.kappa * self.s - self.gamma * (self.f - 1.0)
        df = self.s
        outflow = torch.pow(self.v, 1.0 / self.alpha)
        dv = (self.f - outflow) / self.tau
        E = 1.0 - torch.pow(1.0 - self.E0, 1.0 / self.f)
        dq = (self.f * (E / self.E0) - outflow * (self.q / self.v)) / self.tau
        
        self.s += ds * self.dt
        self.f += df * self.dt
        self.v += dv * self.dt
        self.q += dq * self.dt
        
        # Clamping
        lower_bound = 0.90
        upper_bound = 1.10

        self.s = torch.clamp(self.s, -1.0, 1.0)
        self.f = torch.clamp(self.f, lower_bound, upper_bound)
        self.v = torch.clamp(self.v, lower_bound, upper_bound)
        self.q = torch.clamp(self.q, lower_bound, upper_bound)

    def get_bold(self):
        return self.V0 * (self.k1 * (1 - self.q) + self.k2 * (1 - self.q / self.v) + self.k3 * (1 - self.v))

class BrainPDE_Hybrid_IMEX:
    def __init__(self, laplacian_path, ec_path, mapping_file_path=None,
                 tr=TR, dt=DT, # dt 设为 10ms (0.01s)
                 tau=0.1, diff_coef=1.0, long_range_gain=0.02):
        
        self.tr = tr
        self.dt = dt
        self.tau = tau
        self.steps_per_tr = int(tr / dt)
        
        # 1. Load Geometry (Laplacian)
        print("   Loading Laplacian...")
        L_scipy = sp.load_npz(laplacian_path)
        self.n_vertices = L_scipy.shape[0]
        
        # Convert to Dense Tensor (2048x2048 is small enough for GPU memory)
        # Dense is faster for IMEX inverse calculation
        L_dense = torch.tensor(L_scipy.toarray(), dtype=torch.float32, device=DEVICE)
        
        # 2. Load Long-Range SC (Expanded)
        print("   Expanding SC for Hybrid Model...")
        expander = SCExpander(n_pde_nodes=self.n_vertices, n_roi_nodes=246)
        # Mapping path can be passed here if you have it
        if mapping_file_path and os.path.exists(mapping_file_path):
            W_long_np = expander.expand(ec_path, mapping_file_path=mapping_file_path)
            if np.max(np.abs(W_long_np)) > 0:
             W_long_np = W_long_np / np.max(np.abs(W_long_np))  # Normalize
        else:
            print("   ⚠️ No Mapping file provided, utilizing Random Mapping.")
            W_long_np = expander.expand(ec_path, mapping_file_path=None)
            if np.max(np.abs(W_long_np)) > 0:
             W_long_np = W_long_np / np.max(np.abs(W_long_np))  # Normalize
        
        self.W_long = torch.tensor(W_long_np, dtype=torch.float32, device=DEVICE) * long_range_gain
        
        # 3. Pre-compute IMEX Matrices
        # Equation: (I - dt/tau * D * L) * x_new = x_old + dt/tau * Explicit_Terms
        # Let alpha = dt * D / tau
        # LHS Matrix A = I - alpha * L
        # Operator M = A^{-1}
        print("   Pre-computing IMEX Inverse Operator...")
        alpha = (dt * diff_coef) / tau
        Identity = torch.eye(self.n_vertices, device=DEVICE)
        
        # 注意：拉普拉斯矩阵定义通常是 L = D - A (半正定)。扩散项是 -L * x。
        # 方程: dx/dt = -x - D*L*x + ...
        # 离散化: (1 + dt/tau + dt/tau * D * L) x_new = x_old + ...
        # 系数调整：确保您的 Laplacian 定义符号正确。
        # 这里假设 L_scipy 是标准的 Graph Laplacian (Row sum = 0, positive eigenvalues)
        # 扩散项通常写为 -L x。
        
        A_matrix = (1.0 + dt/tau) * Identity + alpha * L_dense
        
        # 求逆 (只做一次)
        self.IMEX_Operator = torch.linalg.inv(A_matrix)
        
        self.dt_tau = dt / tau
        print("   ✅ Engine Initialized (Hybrid + IMEX).")

    def simulate(self, u_stimulus):
        """
        Args:
            u_stimulus: (N_TRs, N_Nodes) array (numpy)
        """
        # Data prep
        if isinstance(u_stimulus, np.ndarray):
            u_stimulus = torch.tensor(u_stimulus, dtype=torch.float32, device=DEVICE)
            
        n_trs = u_stimulus.shape[0]
        total_steps = n_trs * self.steps_per_tr
        batch_size = 1 # 目前只支持单 Batch，若需多 Batch 需扩展维度
        
        # Initialize States
        x = torch.zeros(batch_size, self.n_vertices, device=DEVICE)
        
        # Initialize Hemo
        hemo = HemodynamicModel(self.n_vertices, batch_size, self.dt)
        
        # Output
        bold_out = torch.zeros(n_trs, self.n_vertices, device='cpu') # Save memory
        current_tr_idx = 0
        
        # Cache variables
        M = self.IMEX_Operator
        W_long = self.W_long
        dt_tau = self.dt_tau
        steps_per_tr = self.steps_per_tr
        
        # === Time Loop ===
        # 由于我们使用 dense matrix，PyTorch 开销依然有，但 dt=10ms 意味着步数只有 20,000
        # 20k steps on GPU is fast.
        
        for step in range(total_steps):
            # Input
            input_idx = min(step // steps_per_tr, n_trs - 1)
            u_t = u_stimulus[input_idx].unsqueeze(0) # (1, N)
            
            # --- 1. Hybrid PDE Step (IMEX) ---
            # Implicit part is handled by M.
            # Explicit part: Long-range + Activation + Stimulus
            # x_explicit = x_old + dt/tau * (W_long @ x_old + sigmoid(x_old) + u_t)
            
            # Long range term (ODE part)
            long_term = torch.matmul(x, W_long.t())
            
            # Explicit update vector
            rhs_explicit = x + dt_tau * (long_term + torch.tanh(x) + u_t)
            
            # Implicit solve: x_new = M @ rhs
            x = torch.matmul(rhs_explicit, M.t())
            
            # --- 2. Balloon Model ---
            hemo.step(x)
            
            # --- 3. Downsample ---
            if (step + 1) % steps_per_tr == 0:
                if current_tr_idx < n_trs:
                    y_bold = hemo.get_bold()
                    bold_out[current_tr_idx] = y_bold.detach().cpu().squeeze()
                    current_tr_idx += 1
                    
        return bold_out.numpy()

# ==========================================
# 快速测试
# ==========================================
if __name__ == "__main__":
    # Mock files
    print("Testing BrainPDE_Hybrid_IMEX...")
    
    # 1. Mock Laplacian (2048 nodes)
    # create a random sparse matrix
    N = 2048
    # 3. Initialize
    engine = BrainPDE_Hybrid_IMEX("param_lib\pde_geo\Laplacian_hemi-L_k2048.npz", 
                                  "param_lib\ode_ec\EC_sub-01_run-01.npy",
                                  mapping_file_path=ROI_MAP_L_PATH, dt=0.01) # dt=10ms
    
    # 4. Generate Stimulus (Expanded)
    gen = TaskStimulusGenerator(tr=TR, n_nodes=246)
    u_low = gen.generate_mixed_task(562) # (281, 246)
    # Expand u to 2048 (Simple mapping for test)
    # In reality, reuse SCExpander mapping logic or interpolate
    u_high = np.repeat(u_low, N // 246 + 1, axis=1)[:, :N]
    
    # 5. Run
    start_t = time.time()
    y = engine.simulate(u_high)
    end_t = time.time()
    
    print(f"Simulation Time (281 TRs, dt=10ms): {end_t - start_t:.4f}s")
    print(f"Output Shape: {y.shape}")