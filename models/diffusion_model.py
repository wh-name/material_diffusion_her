import torch
import torch.nn as nn


class MaterialDiffusionModel(nn.Module):
    def __init__(self, hidden_dim=128, num_elements=94):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_elements = num_elements

        # 简化的GNN主干（实际可用EGNN/SE3Transformer替换）
        self.gnn = nn.Sequential(
            nn.Linear(3 + num_elements, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 预测头
        self.noise_pred = nn.Linear(hidden_dim, 3)  # 坐标噪声
        self.atom_pred = nn.Linear(hidden_dim, num_elements)  # 元素类型
        self.dg_h_head = nn.Linear(hidden_dim, 1)  # ΔG_H
        self.stab_head = nn.Linear(hidden_dim, 1)  # 稳定性
        self.syn_head = nn.Linear(hidden_dim, 1)  # 可合成性

    def forward(self, pos, z, t_batch):
        """
        pos: [B, N, 3]
        z: [B, N] (atomic numbers)
        t: [B] (time step)
        """
        B, N = z.shape
        # 添加数据验证和修正
        z = torch.clamp(z, min=0, max=self.num_elements - 1)  # 限制z的取值范围
        # one-hot元素编码
        z_onehot = torch.nn.functional.one_hot(z.long(), num_classes=self.num_elements).float()
        # one-hot元素编码
        # z_onehot = torch.nn.functional.one_hot(z, num_classes=self.num_elements).float()
        x = torch.cat([pos, z_onehot], dim=-1)  # [B, N, 3+94]

        h = self.gnn(x)  # [B, N, hidden_dim]
        h_mean = h.mean(dim=1)  # [B, hidden_dim]

        noise_out = self.noise_pred(h)  # [B, N, 3]
        atom_out = self.atom_pred(h)  # [B, N, 94]
        dg_h = self.dg_h_head(h_mean).squeeze(-1)  # [B]
        stability = torch.sigmoid(self.stab_head(h_mean)).squeeze(-1)  # [B]
        syn_prob = torch.sigmoid(self.syn_head(h_mean)).squeeze(-1)  # [B]

        return {
            'noise': noise_out,
            'atom_logits': atom_out,
            'delta_g_h': dg_h,
            'stability': stability,
            'synthesizability': syn_prob
        }