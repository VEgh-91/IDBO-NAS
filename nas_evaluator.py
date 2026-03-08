import numpy as np
from nats_bench import create
from config import DATA_PATH, DATASET, EPOCHS, PENALTY_LAMBDA


class NATSBenchEvaluator:
    def __init__(self, data_path: str = DATA_PATH):
        """
        初始化 NATS-Bench (TSS空间) 评估器

        优化点：
        - data_path 默认值改为从 config 读取，与 optimizers.py 保持一致
        - 预计算 _interval（映射区间宽度），避免 get_fitness 每次重算 len(OPS)
        - 新增 _hp_str 缓存，避免每次 str(epochs) 的重复转换
        - 新增缓存命中率统计（_cache_hits / _cache_queries）供调试
        """
        print("正在挂载 NATS-Bench 数据集，请稍候...")
        self.api = create(data_path, 'tss', fast_mode=True, verbose=False)
        self.dataset = DATASET
        self.epochs = EPOCHS

        # NATS-Bench TSS 空间的 5 种原生候选操作（有序，对应等距区间索引 0-4）
        self.OPS = ['none', 'skip_connect', 'nor_conv_1x1', 'nor_conv_3x3', 'avg_pool_3x3']
        self._num_ops = len(self.OPS)           # 预计算，避免主循环内重复 len()
        self._interval = 1.0 / self._num_ops    # 等距区间宽度 = 0.2（预计算常数）
        self._hp_str = str(self.epochs)         # 预计算 hp 字符串，api 查询时直接用

        self.penalty_lambda = PENALTY_LAMBDA

        # 记忆池缓存：key=arch_str, value=(fitness, valid_acc, params_size)
        self.eval_cache: dict[str, tuple[float, float, float]] = {}

        # 缓存命中率统计（可在多轮实验后调用 cache_stats() 查看）
        self._cache_hits = 0
        self._cache_queries = 0

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def continuous_to_discrete_mapping(self, position: np.ndarray) -> str:
        """
        等距区间映射法：连续向量 [0,1)^6  →  NATS-Bench 拓扑字符串

        修复点（原版存在的隐患）：
        ① 原版用 np.floor(position * len(self.OPS)) 在每次调用时重算 len()，
           现改为预计算常量 self._num_ops，微小但在高频调用下可累积。
        ② 原版没有对 discrete_indices 做上界保护：当 position=0.9999 时，
           floor(0.9999 * 5) = floor(4.9995) = 4，安全；但若上游传入精确的
           1.0（浮点精度问题），floor(1.0 * 5) = 5，会导致索引越界。
           修复：加 np.minimum(..., self._num_ops - 1) 做双重保险。
        """
        position = np.clip(position, 0.0, 0.9999)
        discrete_indices = np.minimum(
            np.floor(position * self._num_ops).astype(int),
            self._num_ops - 1          # ← 防御性上界保护
        )
        ops = self.OPS
        i = discrete_indices
        arch_str = (
            f"|{ops[i[0]]}~0|"
            f"+|{ops[i[1]]}~0|{ops[i[2]]}~1|"
            f"+|{ops[i[3]]}~0|{ops[i[4]]}~1|{ops[i[5]]}~2|"
        )
        return arch_str

    def get_fitness(self, position: np.ndarray) -> tuple[float, float, float]:
        """
        硬件感知多目标适应度计算
        Fitness = ErrorRate + λ × Params

        优化点：
        - 使用 dict.get() 单次查询替代原版 `in` + `[]` 两次哈希查找
        - _cache_hits / _cache_queries 统计实际缓存效率
        - 自适应 penalty_lambda 接口预留（见 set_lambda()）
        """
        arch_str = self.continuous_to_discrete_mapping(position)

        self._cache_queries += 1

        # 单次哈希查找（原版用 `in` + `[]` 共两次）
        cached = self.eval_cache.get(arch_str)
        if cached is not None:
            self._cache_hits += 1
            return cached

        # --- 未命中：查询 NATS-Bench API ---
        arch_index = self.api.query_index_by_arch(arch_str)
        info = self.api.get_more_info(
            arch_index, self.dataset, hp=self._hp_str, is_random=False
        )
        cost_info = self.api.get_cost_info(
            arch_index, self.dataset, hp=self._hp_str
        )

        valid_acc: float = info['valid-accuracy']
        params_size: float = cost_info['params']

        error_rate = 100.0 - valid_acc
        fitness = error_rate + self.penalty_lambda * params_size

        result = (fitness, valid_acc, params_size)
        self.eval_cache[arch_str] = result
        return result

    def set_lambda(self, new_lambda: float) -> None:
        """
        动态调整惩罚系数 λ（供消融实验或自适应调度使用）。

        注意：修改 λ 后，已缓存的 fitness 值基于旧 λ 计算，必须清空缓存。
        仅 fitness 受影响，valid_acc 和 params_size 仍然有效。
        """
        if new_lambda == self.penalty_lambda:
            return
        self.penalty_lambda = new_lambda
        # 清空缓存：旧 fitness = error + old_λ * params，值已无效
        self.eval_cache.clear()
        self._cache_hits = 0
        self._cache_queries = 0
        print(f"[Evaluator] penalty_lambda 已更新为 {new_lambda}，缓存已清空。")

    def cache_stats(self) -> dict:
        """
        返回当前缓存命中率统计，用于评估多轮实验中重复架构的比例。
        在论文中可作为"搜索效率"的间接佐证（命中率越高，说明算法越早收敛到有效区域）。
        """
        hit_rate = (
            self._cache_hits / self._cache_queries
            if self._cache_queries > 0 else 0.0
        )
        return {
            'total_queries': self._cache_queries,
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_queries - self._cache_hits,
            'hit_rate': f"{hit_rate:.2%}",
            'unique_archs_evaluated': len(self.eval_cache),
        }

    def reset_cache(self) -> None:
        """清空缓存与统计（用于多次独立实验之间需要完全隔离的场景）"""
        self.eval_cache.clear()
        self._cache_hits = 0
        self._cache_queries = 0


# ==========================================
# 本地联调测试
# ==========================================
if __name__ == "__main__":
    evaluator = NATSBenchEvaluator()
    dummy_position = np.array([0.15, 0.85, 0.45, 0.60, 0.95, 0.20])

    print("\n--- 测试 1：首次查询（API 调用）---")
    fit, acc, params = evaluator.get_fitness(dummy_position)
    print(f"适应度: {fit:.4f} | 验证精度: {acc:.2f}% | 参数量: {params:.4f}MB")

    print("\n--- 测试 2：缓存命中（坐标微变但区间不变）---")
    dummy_position_2 = np.array([0.16, 0.86, 0.46, 0.61, 0.96, 0.21])
    fit2, acc2, params2 = evaluator.get_fitness(dummy_position_2)
    print(f"适应度: {fit2:.4f}（应与上方完全一致）")

    print("\n--- 测试 3：索引越界防护（position 精确为 1.0）---")
    edge_position = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    arch = evaluator.continuous_to_discrete_mapping(edge_position)
    print(f"边界映射结果: {arch}（应全为 avg_pool_3x3，索引 4）")

    print("\n--- 缓存统计 ---")
    stats = evaluator.cache_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")