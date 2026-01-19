import torch
from torch.utils.data import Dataset
import os


class MaterialDataset(Dataset):
    def __init__(self, data_dir):
        """
        加载晶体结构及其性质标签
        假设数据以 .pt 格式存储，包含:
          - pos: 原子坐标 [N, 3]
          - atomic_numbers: 元素类型 [N]
          - delta_g_h: HER自由能 (float)
          - e_above_hull: 热力学稳定性 (float)
          - is_synthesized: 是否已合成 (bool)
        """
        self.data_dir = data_dir
        self.files = [f for f in os.listdir(data_dir) if f.endswith('.pt')]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(os.path.join(self.data_dir, self.files[idx]))
        return {
            'pos': data['pos'].float(),
            'z': data['atomic_numbers'].long(),
            'delta_g_h': torch.tensor(data['delta_g_h']).float(),
            'stability': torch.tensor(data['e_above_hull'] < 0.1).float(),  # 二值化
            'synthesizability': torch.tensor(float(data['is_synthesized']))
        }