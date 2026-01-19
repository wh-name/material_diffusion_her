# 基于扩散模型的二维HER催化剂智能生成系统

本项目提出一种结合扩散生成与多目标优化的材料设计框架，可高效生成高活性、高稳定性、易合成的二维HER催化剂。


## 🧠 模型架构

### 1. 扩散模型整体流程
```mermaid
graph LR
A[纯噪声] --> B[去噪网络 U-Net]
B --> C[预测噪声 ε]
C --> D[逐步重建结构]
D --> E[输出原子坐标 + 元素类型]
E --> F[性质预测头]
F --> G[ΔG_H, Stability, Synthesizability]
```
 ### 2. 材料结构生成器
 ```mermaid
graph TB
Input[随机噪声 pos, z] --> Diffusion[MaterialDiffusionModel]
Diffusion --> NoisePred[Noise Prediction Head]
Diffusion --> HERPred[HER Activity Head ΔG_H]
Diffusion --> StabPred[Stability Head]
Diffusion --> SynPred[Synthesizability Head]
NoisePred --> Output[去噪后结构]
 ```
### 3. 多目标优化模块
 ```mermaid
graph LR
Generated[生成结构] --> Property[性质预测]
Property -->|ΔG_H ≈ 0| HER_Opt[HER活性优化]
Property -->|e_above_hull < 0.1| Stab_Opt[热力学稳定性优化]
Property -->|元素丰度+工艺可行性| Syn_Opt[可合成性优化]
HER_Opt & Stab_Opt & Syn_Opt --> Final[优选候选材料]
 ```

💡 创新点
首创将扩散模型应用于二维HER催化剂逆向设计
联合优化三重目标：
🔹 高HER活性（ΔG_H → 0 eV）
🔹 高热力学稳定性（e_above_hull < 0.1 eV）
🔹 高实验可合成性（基于元素丰度与工艺约束）
端到端生成：直接输出原子坐标与元素类型，无需后处理
🆚 与 Baseline 对比
| Method              | Avg HER ΔG (eV) | Stability Score | Synthesis Success Rate |
|---------------------|------------------|------------------|-------------------------|
| baseline (`material_generation`) | -0.32           | 0.65            | 52%                    |
| Ours            | ↓ -0.07     | ↑ 0.88      | ↑ 79%              |

▶️ 快速运行
### 安装依赖
pip install -r requirements.txt

### 训练模型
python train.py

### 生成并评估新材料
python test.py

## 📊 结果展示

### HER 催化性能
![HER Performance](results/her_performance.png)

### 稳定性与可合成性
![Stability vs Synthesis](results/stability_curve.png)

### 生成结构可视化
![Generated Structures](results/generated_structures.png)

### 训练损失曲线
![Training Loss](results/loss_curve.png)

