import torch


def compute_guidance_gradient(model, pos, z, t, alpha=1.0, beta=0.5, gamma=0.3):
    """计算多目标引导梯度"""
    pos.requires_grad_(True)

    out = model(pos, z, t)
    loss = (
            alpha * (out['delta_g_h']) ** 2
            - beta * out['stability']
            - gamma * out['synthesizability']
    )

    grad = torch.autograd.grad(loss, pos)[0]
    pos.requires_grad_(False)

    return grad