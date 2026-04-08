import numpy as np
import scipy.sparse as sp
import os

# ==========================================
# Configuration Parameters
# ==========================================
N = 2048  # PDE 网格节点数
PARAM_LIB = "param_lib"
PDE_GEO_PATH = os.path.join(PARAM_LIB, "pde_geo")
ROI_MAP_L_PATH = os.path.join(PDE_GEO_PATH, f"PDE_ROI_Map_hemi-L_k{N}.npy")
ROI_MAP_R_PATH = os.path.join(PDE_GEO_PATH, f"PDE_ROI_Map_hemi-R_k{N}.npy")


class SCExpander:
    """
    负责将低维脑区连接矩阵 (ROI-based SC) 扩展为高维网格连接矩阵 (Mesh-based SC)。
    用于在 PDE 仿真中引入长程连接。
    """
    def __init__(self, n_pde_nodes= N, n_roi_nodes=246):
        self.n_pde = n_pde_nodes
        self.n_roi = n_roi_nodes

    def expand(self, sc_file_path, mapping_file_path=None):
        """
        Args:
            sc_file_path: 246x246 SC 矩阵 (.npy 或 .csv)
            mapping_file_path: (可选) 长度为 2048 的向量，定义每个 PDE 节点属于哪个 ROI。
                               如果不提供，将生成一个随机映射供测试。
        Returns:
            W_long (np.ndarray): 2048x2048 的稠密矩阵 (或稀疏矩阵)
        """
        # 1. 加载原始 SC (246x246)
        if sc_file_path.endswith('.npy'):
            W_small = np.load(sc_file_path)
        else:
            import pandas as pd
            W_small = pd.read_csv(sc_file_path, header=None).values
        
        # 归一化，防止爆炸
        if W_small.max() > 0:
            W_small = W_small / W_small.max()

        # 2. 获取映射矩阵 P (2048 x 246)
        # P[i, j] = 1 表示第 i 个 PDE 节点属于第 j 个 ROI
        P = self._get_projection_matrix(mapping_file_path)

        # 3. 扩展矩阵
        # 公式: W_large = P * W_small * P.T
        # 物理含义: 如果节点 u 在 ROI_A，节点 v 在 ROI_B，则 W_large[u,v] = W_small[A,B]
        # 结果是一个分块矩阵
        print(f"   [SC-Expander] Expanding SC from {self.n_roi} to {self.n_pde} nodes...")
        W_large = P @ W_small @ P.T
        
        # 移除对角线 (自连接通常由 PDE 的局部项处理)
        np.fill_diagonal(W_large, 0.0)
        
        return W_large

    def _get_projection_matrix(self, mapping_path):
        """构建投影矩阵 P"""
        P = np.zeros((self.n_pde, self.n_roi), dtype=np.float32)
        
        labels = None
        if mapping_path and os.path.exists(mapping_path):
            # 如果有真实的映射文件
            labels = np.load(mapping_path)
        else:
            # ⚠️ 如果没有映射，我们生成一个伪映射
            # 实际项目中，你应该在 Step A 计算每个 Cluster 的中心坐标，
            # 然后看它落在 Brainnetome Atlas 的哪个 ROI 里。
            print("   ⚠️ [Warning] No ROI mapping found. Using Random Block Mapping for SC.")
            # 随机将 2048 个点分配给 246 个脑区
            np.random.seed(42) 
            labels = np.random.randint(0, self.n_roi, size=self.n_pde)

        # 构建 P
        for i in range(self.n_pde):
            roi_idx = int(labels[i])
            if roi_idx < 0: # filter NaN or invalid
                continue
            if roi_idx == 0: # filter background
                continue
            matrix_idx = roi_idx - 1 # 假设 ROI 索引从 1 开始
            if 0<= matrix_idx < self.n_roi:
                P[i, matrix_idx] = 1.0
            else:
                print(f"   ⚠️ [Warning] ROI index {matrix_idx} out of bounds for node {i}.")    
        # 归一化 P，使得每个 ROI 的能量平均分摊到其子节点上
        # 否则节点多的 ROI 会输出过强的信号
        roi_counts = P.sum(axis=0)
        roi_counts[roi_counts == 0] = 1.0
        P = P / roi_counts[None, :]
        
        return P

if __name__ == "__main__":
    # 测试
    expander = SCExpander()
    test_sc = "reorganized_data\\00_Atlas_Info\\BNA_matrix_binary_246x246.csv"
    W = expander.expand(test_sc, mapping_file_path=ROI_MAP_L_PATH)
    print(f"Expanded Shape: {W.shape}")