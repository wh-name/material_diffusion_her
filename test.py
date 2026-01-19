import torch
from models.structure_generator import sample_material
from models.diffusion_model import MaterialDiffusionModel
from utils.vis import plot_results
from utils.vis import visualize_structures
from utils.geo_utils import evaluate_structure
import os


def main():
    os.makedirs('results', exist_ok=True)

    device = 'cpu'
    model = MaterialDiffusionModel()
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    model.to(device)

    generated = []
    for i in range(10):
        struct = sample_material(model, num_atoms=8, device=device)
        generated.append(struct)

        # 保存CIF（简化：仅打印）
        print(f"Generated #{i}: ΔG_H={struct['delta_g_h']:.3f} eV")

    # 可视化
    plot_results(generated, save_dir='results')
    print("✅ Results saved to ./results/")
    # 保存真实结构图
    visualize_structures(generated, "results/generated_structures.png")


if __name__ == "__main__":
    main()