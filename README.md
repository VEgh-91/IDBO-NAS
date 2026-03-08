# IDBO-NAS: Improved Dung Beetle Optimizer for Neural Architecture Search

> 基于改进蜣螂优化算法的神经网络架构搜索框架，在 NATS-Bench TSS 和 SBS 两个搜索空间上验证，使用 ImageNet16-120 数据集。

---

## 项目简介

本项目提出 **IDBO-NAS**，一个将改进蜣螂优化算法（Improved Dung Beetle Optimizer, IDBO）应用于神经架构搜索（Neural Architecture Search, NAS）的框架。

核心贡献是一套**连续-离散编码桥接方法**（等距区间映射），将连续搜索空间的优化算法无缝接入离散 NAS 搜索空间，无需修改算法本身即可在不同搜索空间间迁移。

IDBO 在标准 DBO 基础上融合三项改进策略：

| 策略 | 作用 |
|---|---|
| Tent 混沌映射初始化 | 提升种群多样性，减少早熟收敛 |
| 非线性自适应权重 | 动态平衡探索与开发（余弦 R + 二次 w） |
| 对立学习跳变（OBL） | 系统性覆盖互补搜索区域，逃离局部最优 |

---

## 环境配置

**Python 版本要求：** Python 3.10+

```bash
pip install numpy scipy matplotlib nats-bench
```

**NATS-Bench 数据集下载：**

前往 [https://github.com/D-X-Y/NATS-Bench#download](https://github.com/D-X-Y/NATS-Bench#download) 下载以下文件并解压到 `./data/` 目录：

| 文件 | 搜索空间 | 用途 |
|---|---|---|
| `NATS-tss-v1_0-3ffb9-simple.tar` | TSS | 主实验（必须） |
| `NATS-sss-v1_0-50262-simple.tar` | SBS | 跨空间实验（可选） |

---

## 项目结构

```
Dung/
├── config.py                    # 全局配置（数据集、超参数）
├── nas_evaluator.py             # NATS-Bench 评估器（支持 TSS / SBS 双空间）
├── dbo.py                       # 标准 DBO 基线
├── optimizers.py                # IDBO 算法实现（含三项改进策略）
├── baseline.py                  # 随机搜索（Random Search）基线
├── evo_baselines.py             # 进化类基线：PSO + GA
├── ablation_study.py            # 消融实验 + FHT 统计检验（自动串联）
├── statistical_test.py          # FHT 统计检验模块（可单独运行）
├── lambda_sensitivity.py        # λ 惩罚系数敏感性分析
├── cross_space_experiment.py    # 跨搜索空间泛化验证（TSS + SBS）
├── plot_convergence.py          # 收敛曲线图（五算法对比）
├── plot_ablation.py             # 消融实验柱状图
├── plot_fht.py                  # FHT 箱线图 + CD 图
├── data/
│   ├── NATS-tss-v1_0-3ffb9-simple/    # TSS 数据集
│   ├── NATS-sss-v1_0-50262-simple/    # SBS 数据集（可选）
│   ├── search_log.json                 # 消融实验原始数据（含收敛曲线）
│   ├── lambda_sensitivity.json         # λ 敏感性实验数据
│   ├── lambda_sensitivity.png/.pdf     # λ 敏感性折线图
│   ├── cross_space_results.json        # 跨空间实验数据
│   └── cross_space_comparison.png/.pdf # 跨空间收敛曲线图
└── output/
    ├── convergence_curve.png/.pdf      # 五算法收敛曲线对比图
    ├── ablation_barplot.png/.pdf       # 消融实验柱状图
    ├── fht_boxplot.png/.pdf            # FHT 箱线图
    └── fht_cd_diagram.png/.pdf         # CD 图（Friedman p<0.05 时生成）
```

---

## 配置说明

运行任何实验前，先确认 `config.py` 中的参数：

```python
DATA_PATH      = './data/NATS-tss-v1_0-3ffb9-simple'
DATASET        = 'ImageNet16-120'   # 可选: 'cifar10-valid', 'cifar-100', 'ImageNet16-120'
EPOCHS         = 200                # TSS 空间对应的训练轮数
PENALTY_LAMBDA = 0.01               # 参数量惩罚系数 λ
POP_SIZE       = 20                 # 种群大小
MAX_ITER       = 100                # 最大迭代次数
DIM            = 6                  # TSS 搜索空间维度（SBS 内部固定为 5）
NUM_RUNS       = 10                 # 每个算法独立运行次数
```

> **注意**：`EPOCHS` 参数与搜索空间强绑定。TSS 使用 `200`，SBS 内部固定使用 `90`，两者不可混用。

---

## 运行顺序

### 第一阶段：基线与主算法实验

```bash
python baseline.py
# 输出：data/rs_convergence.npy

python optimizers.py
# 输出：data/dbo_convergence.npy
#       data/idbo_convergence.npy

python evo_baselines.py
# 输出：data/pso_convergence.npy
#       data/ga_convergence.npy
```

### 第二阶段：消融实验

```bash
python ablation_study.py
# 输出：data/search_log.json（含原始收敛曲线 Raw_Curves）
#       控制台打印 FHT 检验结果 + LaTeX 消融表格
```

### 第三阶段：超参数与泛化分析

```bash
python lambda_sensitivity.py
# 输出：data/lambda_sensitivity.json
#       data/lambda_sensitivity.png / .pdf

python cross_space_experiment.py
# 输出：data/cross_space_results.json
#       data/cross_space_comparison.png / .pdf
```

### 第四阶段：可视化（需要前三阶段全部完成）

```bash
python plot_convergence.py
# 输出：output/convergence_curve.png / .pdf

python plot_ablation.py
# 输出：output/ablation_barplot.png / .pdf

python plot_fht.py
# 输出：output/fht_boxplot.png / .pdf
#       output/fht_cd_diagram.png / .pdf（Friedman p<0.05 时）
```

---

## 可视化文件说明

| 脚本 | 依赖数据 | 输出图 | 论文位置 |
|---|---|---|---|
| `plot_convergence.py` | `data/*.npy`（需第一阶段全部完成） | 五算法收敛曲线对比 | 主实验对比图 |
| `plot_ablation.py` | `data/search_log.json` | 消融柱状图（Fitness + Accuracy） | 消融实验小节 |
| `plot_fht.py` | `data/search_log.json` | FHT 箱线图 / CD 图 | 统计检验小节 |
| `lambda_sensitivity.py` | 自动运行实验并出图 | λ 敏感性折线图 | 超参数分析小节 |
| `cross_space_experiment.py` | 自动运行实验并出图 | TSS / SBS 收敛曲线 | 泛化实验小节 |

---

## 统计检验说明

本项目采用**首次命中时间（First Hitting Time, FHT）**作为统计检验指标，而非最终适应度值。

**原因**：NATS-Bench TSS 搜索空间仅 15,625 个架构，不同算法最终往往收敛到同一最优解，最终值分布完全相同，传统 Wilcoxon 检验对最终值无法得出显著结论。FHT 度量的是算法**收敛速度**，能有效区分算法在效率上的差异。

检验流程：Friedman 整体检验 → Nemenyi 事后检验 → Wilcoxon 两两检验 + Cohen's d 效应量。

如需单独重跑统计检验（无需重新跑实验）：

```bash
python statistical_test.py
# 读取 data/search_log.json 中的 Raw_Curves 字段
# 自动计算 FHT 阈值并输出完整检验报告 + LaTeX 表格
```

---

## 算法对比

| 算法 | 类型 | 实现文件 |
|---|---|---|
| Random Search (RS) | 随机搜索 | `baseline.py` |
| Genetic Algorithm (GA) | 进化算法 | `evo_baselines.py` |
| PSO | 群体智能 | `evo_baselines.py` |
| DBO | 群体智能 | `dbo.py` |
| **IDBO（本文）** | **群体智能** | `optimizers.py` |

---

## 引用

如使用本代码，请引用：

```bibtex
@inproceedings{idbo-nas-2025,
  title     = {IDBO-NAS: Improved Dung Beetle Optimizer for Neural Architecture Search},
  booktitle = {Proceedings of ICIC 2025},
  year      = {2025}
}
```

---

## 联系方式

如有问题，请通过 Issues 反馈。