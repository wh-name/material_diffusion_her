import torch


def sample_material(model, num_atoms=20, guidance_scale=3.0, device='cpu'):
    """从噪声生成新材料结构"""
    model.eval()
    with torch.no_grad():
        # 初始化随机噪声
        pos = torch.randn(1, num_atoms, 3).to(device)
        z = torch.randint(1, 95, (1, num_atoms)).to(device)  # 元素1-94

        # 简化DDPM采样（T=100步）
        T = 100
        for t in reversed(range(T)):
            t_batch = torch.tensor([t / T]).float().to(device)
            out = model(pos, z, t_batch)

            # TODO: 添加引导梯度修正（见optimization.py）
            pos = pos - 0.01 * out['noise']  # 简化去噪

        return {
            'pos': pos[0].cpu(),
            'atomic_numbers': z[0].cpu(),
            'delta_g_h': out['delta_g_h'].item(),
            'stability': out['stability'].item(),
            'synthesizability': out['synthesizability'].item()
        }