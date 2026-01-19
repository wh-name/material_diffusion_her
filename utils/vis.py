import matplotlib.pyplot as plt
import os
from pymatgen.core import Structure
import numpy as np
import torch


def plot_results(generated, save_dir):
    dg_h_vals = [s['delta_g_h'] for s in generated]
    stab_vals = [s['stability'] for s in generated]
    syn_vals = [s['synthesizability'] for s in generated]

    # HER性能图
    plt.figure()
    plt.hist(dg_h_vals, bins=10, alpha=0.7)
    plt.axvline(0, color='r', linestyle='--')
    plt.xlabel('ΔG_H (eV)')
    plt.title('HER Catalytic Activity')
    plt.savefig(os.path.join(save_dir, 'her_performance.png'))

    # 稳定性曲线（简化）
    plt.figure()
    plt.scatter(stab_vals, syn_vals, alpha=0.7)
    plt.xlabel('Stability Score')
    plt.ylabel('Synthesizability')
    plt.savefig(os.path.join(save_dir, 'stability_curve.png'))

    # 生成结构图（占位）
    plt.figure()
    plt.text(0.5, 0.5, "Generated Structures\n(Visualization Placeholder)",
             ha='center', va='center', fontsize=14)
    plt.axis('off')
    plt.savefig(os.path.join(save_dir, 'generated_structures.png'))

    # Loss曲线（占位）
    plt.figure()
    plt.plot([0.5] * 10)
    plt.title('Training Loss (Placeholder)')
    plt.savefig(os.path.join(save_dir, 'loss_curve.png'))


def visualize_structures(structures, save_path):
    """可视化分子结构"""
    if not structures:
        print("Warning: No structures to visualize")
        return

    # 调试：检查第一个结构的键
    print(f"Available keys in structure: {structures[0].keys()}")

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    # 定义元素到颜色的映射
    element_colors = {
        'H': 'white',
        'C': 'black',
        'O': 'red',
        'N': 'blue',
        'S': 'yellow',
        'P': 'orange',
        'Cl': 'green',
        'F': 'purple',
        'Br': 'brown',
        'I': 'pink',
        'Se': 'gray',
        'Mo': 'cyan',
    }

    for i, structure in enumerate(structures[:10]):
        if i >= len(axes):
            break

        ax = axes[i]

        # 检查必需的键是否存在
        if 'pos' not in structure:
            print(f"Structure {i} missing 'pos' key")
            continue

        if 'atomic_numbers' not in structure:
            print(f"Structure {i} missing 'atomic_numbers' key")
            continue

        pos = structure['pos']
        atomic_numbers = structure['atomic_numbers']

        # 将原子序数转换为元素符号
        from ase.data import chemical_symbols
        symbols = [chemical_symbols[atom_num] for atom_num in atomic_numbers]

        # 根据元素符号获取对应颜色
        colors = [element_colors.get(symbol, 'gray') for symbol in symbols]

        ax.scatter(pos[:, 0], pos[:, 1], c=colors, s=100)
        ax.set_title(f"Structure {i}")
        ax.set_aspect('equal')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

