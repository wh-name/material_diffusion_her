import torch
from dataset.material_dataset import MaterialDataset
from models.diffusion_model import MaterialDiffusionModel
import os
# ===== 新增：绘图支持 =====
import matplotlib.pyplot as plt


# =======================

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = MaterialDiffusionModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 假设数据在 ./data 下
    dataset = MaterialDataset('./data')
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

    # ===== 新增：记录 loss =====
    losses = []
    # =========================

    for epoch in range(10):
        epoch_loss = 0.0  # 新增：累计每个 batch 的 loss
        num_batches = 0  # 新增：batch 计数

        for batch in dataloader:
            pos = batch['pos'].to(device)
            z = batch['z'].to(device)
            t = torch.rand(pos.size(0)).to(device)  # 随机时间步
            out = model(pos, z, t)

            # 损失计算（简化版）
            loss_diff = torch.mean((out['noise']) ** 2)
            loss_her = torch.mean(out['delta_g_h'] ** 2)
            loss_stab = torch.mean(-torch.log(out['stability'] + 1e-8))
            loss_syn = torch.mean(-torch.log(out['synthesizability'] + 1e-8))
            total_loss = loss_diff + loss_her + 0.5 * loss_stab + 0.3 * loss_syn

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            # ===== 新增：累加 loss =====
            epoch_loss += total_loss.item()
            num_batches += 1
            # =========================

        # ===== 新增：计算平均 loss 并记录 =====
        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)
        print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
        # ===================================

    torch.save(model.state_dict(), 'best_model.pth')  # 保存模型

    # ===== 新增：绘制并保存 loss 曲线 =====
    os.makedirs('results', exist_ok=True)
    plt.figure()
    plt.plot(losses, marker='o')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig('results/loss_curve.png')
    plt.close()
    # ===================================


if __name__ == "__main__":
    main()