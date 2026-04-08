import os
import h5py
import numpy as np

class DigitalBrainLoader:
    def __init__(self, data_root):
        """
        初始化数据加载器
        :param data_root: 数据存储的根目录，下含 'ode_withSC' 和 'pde' 文件夹
        """
        self.data_root = data_root

    def load_ode_sample(self, file_name, envname="ode_withSC"):
        """
        加载 ODE 数据 (.npz)
        """
        path = os.path.join(self.data_root, envname, file_name)
        data = np.load(path, allow_pickle=True)
        
        # 根据常见的脑科学数据格式提取
        # x: 脑区信号 (BOLD), u: 刺激信号
        # 如果你的 npz 键名不同，请根据 data.files 修改
        return {
            'x': data['data'],        # 形状通常为 (Time, 246)
            'u': data['stimulus'],    # 形状通常为 (Time, 246)
            'TR': data.get('TR', 2.0) # 扫描时间间隔，默认2.0s
        }

    def load_pde_sample(self, file_name, load_stimulus=True, envname="pde"):
        """
        加载 PDE 数据 (.h5)
        """
        path = os.path.join(self.data_root, envname, file_name)
        with h5py.File(path, 'r') as f:
            # 提取空间场数据
            # 假设数据在 'data' 或 'x' 组下，刺激在 'u' 下
            # 针对你的 h5 文件，我们提取核心数据集
            state = f['data'][:]      # 形状通常为 (Time, 2048)
            stimulus = f['u'][:] if load_stimulus else None
            
            return {
                'x': state,           # 场状态
                'u': stimulus,        # 外部激励
                'TR': f.attrs.get('TR', 2.0)
            }

    def get_all_files(self, envname):
        """
        获取指定环境下的所有文件名
        """
        target_dir = os.path.join(self.data_root, envname)
        if not os.path.exists(target_dir):
            return []
        return [f for f in os.listdir(target_dir) if f.endswith(('.h5', '.npz'))]