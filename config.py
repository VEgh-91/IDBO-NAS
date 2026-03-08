# config.py
# ==========================================
# 全局实验超参数配置中心 (Global Configuration)
# ==========================================

# 1. 启发式算法参数
POP_SIZE = 30        # 种群规模 (N)
MAX_ITER = 100       # 最大迭代次数
DIM = 6              # 搜索空间的维度 (NATS-Bench TSS共有6条边需要选择)
NUM_RUNS = 10        # 独立运行的次数 (用于消除随机性，计算 Mean ± Std)

# 2. NATS-Bench 评估器参数
DATA_PATH = './data/NATS-tss-v1_0-3ffb9-simple'  # 你的 fast_mode 文件夹路径
DATASET = 'ImageNet16-120'                        # 严格使用带验证集划分的数据集
EPOCHS = 200                                     # 提取多少个 epoch 时的收敛指标
PENALTY_LAMBDA = 0.01                            # 多目标适应度公式中的参数量惩罚系数