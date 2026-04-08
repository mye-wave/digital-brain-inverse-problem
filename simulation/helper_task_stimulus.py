import numpy as np

class TaskStimulusGenerator:
    """
    生成用于神经动力学仿真的外部输入 u(t)。
    支持：
    1. 随机噪声 (Resting state noise)
    2. 任务态方波 (Block design task)
    3. 空间网络激活 (Spatially structured input)
    """
    def __init__(self, tr=2.0, n_nodes=246):
        self.tr = tr
        self.n_nodes = n_nodes

    def generate_mixed_task(self, duration_sec, task_strength=1.0, noise_level=0.5, seed=None):
        """
        生成混合了 "Block Design Task" 和 "随机噪声" 的刺激。
        
        Args:
            duration_sec (float): 总时长
            task_strength (float): 任务信号的强度
            noise_level (float): 背景噪声的标准差
            seed (int): 随机种子
            
        Returns:
            u (np.array): shape [n_trs, n_nodes]
        """
        if seed is not None:
            np.random.seed(seed)
            
        n_trs = int(duration_sec / self.tr)
        
        # 1. 基础背景噪声 (Background Noise)
        # 模拟大脑的自发活动
        u_noise = np.random.normal(0, noise_level, size=(n_trs, self.n_nodes))
        
        # 2. 任务结构 (Block Design)
        # 模拟一个简单的 On-Off 任务：20s ON, 20s OFF
        u_task = np.zeros((n_trs, self.n_nodes))
        
        block_len_sec = 20.0
        block_len_tr = int(block_len_sec / self.tr)
        
        # 创建方波 (Boxcar function)
        boxcar = np.zeros(n_trs)
        for t in range(n_trs):
            # 每 40s 一个周期，前 20s 为 ON
            cycle_time = (t * self.tr) % (2 * block_len_sec)
            if cycle_time < block_len_sec:
                boxcar[t] = 1.0
                
        # 3. 空间映射 (Spatial Mapping)
        # 并不是全脑都响应任务，通常只有特定网络（如视觉网络）响应
        # 这里我们随机选择 10% 的脑区作为 "Task Positive Network"
        # 在实际应用中，这应该根据 Yeo Network 模板来设定
        task_regions_idx = np.random.choice(self.n_nodes, size=int(self.n_nodes * 0.1), replace=False)
        
        # 将方波施加到特定脑区
        u_task[:, task_regions_idx] = boxcar[:, None] * task_strength
        
        # 4. 合成
        u_total = u_noise + u_task
        
        return u_total.astype(np.float64)

# 测试代码
if __name__ == "__main__":
    gen = TaskStimulusGenerator(tr=2.0, n_nodes=246)
    u = gen.generate_mixed_task(200, seed=42)
    print(f"Stimulus Generated: {u.shape}, Max: {u.max():.2f}")