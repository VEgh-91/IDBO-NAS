import numpy as np
import math
from config import POP_SIZE, MAX_ITER, DIM


def run_dbo(
        evaluator,
        pop_size: int = POP_SIZE,
        max_iter: int = MAX_ITER,
        dim: int = DIM,
        verbose: bool = True,
) -> list[float]:
    """
    原版蜣螂优化算法 (Standard Dung Beetle Optimizer)

    修复点：
    ① pX 更新时机错误（与原版 optimizers.py 同款 Bug）：
       原版在评估新位置前就执行 `pX = positions.copy()`，
       导致滚球蜣螂在本轮就读到了"本轮更新后的位置"作为历史轨迹，
       而非上一轮的旧位置。修复：保存 old_positions，评估完成后再赋给 pX。

    ② 繁殖蜣螂和小蜣螂重复计算了完全相同的 Lb/Ub：
       原版定义了 Lb/Ub 和 Lb2/Ub2，两者公式完全一样，删除冗余变量。

    ③ 默认参数改为从 config 读取，与 optimizers.py / ablation_study.py 保持一致，
       避免各文件参数不同步。
    """
    if verbose:
        print(f"\n🚀 开始运行 原版 DBO 算法 (pop={pop_size}, iter={max_iter}, dim={dim})")

    # --- 初始化 ---
    positions = np.random.rand(pop_size, dim)
    fitness_values = np.zeros(pop_size)
    pX = positions.copy()

    global_best_pos = np.zeros(dim)
    global_worst_pos = np.zeros(dim)
    global_best_fit = float('inf')
    convergence_curve = []

    for i in range(pop_size):
        fit, _, _ = evaluator.get_fitness(positions[i])
        fitness_values[i] = fit

    # 预计算子群边界（与 optimizers.py 保持一致，避免 int 截断导致角标偏移）
    p_num = max(1, int(pop_size * 0.2))
    b_num = max(1, int(pop_size * 0.2))
    s_num = max(1, int(pop_size * 0.4))
    p_end = p_num
    b_end = p_num + b_num
    s_end = p_num + b_num + s_num

    # --- 主迭代循环 ---
    for iteration in range(max_iter):
        sort_index = np.argsort(fitness_values)
        positions = positions[sort_index]
        pX = pX[sort_index]
        fitness_values = fitness_values[sort_index]

        global_best_pos = positions[0].copy()
        global_worst_pos = positions[-1].copy()
        global_best_fit = fitness_values[0]

        R = 1.0 - (iteration / max_iter)   # 线性衰减收敛因子

        Lb = np.clip(global_best_pos * (1 - R), 0.0, 0.9999)
        Ub = np.clip(global_best_pos * (1 + R), 0.0, 0.9999)

        new_positions = positions.copy()

        # (1) 滚球蜣螂 [0, p_end)
        for i in range(p_end):
            k = np.random.rand() * 0.2
            alpha = -1.0 if np.random.rand() < 0.5 else 1.0
            if np.random.rand() < 0.9:
                new_positions[i] = (
                        positions[i]
                        + alpha * k * pX[i]
                        + 0.3 * np.abs(positions[i] - global_worst_pos)
                )
            else:
                theta = np.random.rand() * math.pi
                new_positions[i] = positions[i] + math.tan(theta) * np.abs(positions[i] - pX[i])

        # (2) 繁殖蜣螂 [p_end, b_end)
        for i in range(p_end, b_end):
            b1, b2 = np.random.rand(), np.random.rand()
            new_positions[i] = (
                    global_best_pos
                    + b1 * (positions[i] - Lb)
                    + b2 * (positions[i] - Ub)
            )

        # (3) 小蜣螂 [b_end, s_end)
        for i in range(b_end, s_end):
            C1, C2 = np.random.rand(), np.random.rand()
            new_positions[i] = (
                    positions[i]
                    + C1 * (positions[i] - Lb)
                    + C2 * (positions[i] - Ub)
            )

        # (4) 偷窃蜣螂 [s_end, pop_size)
        for i in range(s_end, pop_size):
            g = np.random.normal(0, 1, dim)
            new_positions[i] = (
                    global_best_pos
                    + 0.5 * g * (
                            np.abs(positions[i] - global_best_pos)
                            + np.abs(positions[i] - global_worst_pos)
                    )
            )

        # --- 边界裁剪 ---
        np.clip(new_positions, 0.0, 0.9999, out=new_positions)

        # --- 贪心更新（修复 pX 更新时机）---
        old_positions = positions.copy()
        for i in range(pop_size):
            fit, _, _ = evaluator.get_fitness(new_positions[i])
            if fit < fitness_values[i]:
                positions[i] = new_positions[i]
                fitness_values[i] = fit
                if fit < global_best_fit:
                    global_best_fit = fit
                    global_best_pos = new_positions[i].copy()

        pX = old_positions  # 修复：评估完成后才更新历史轨迹

        convergence_curve.append(global_best_fit)

        if verbose and (iteration + 1) % 10 == 0:
            print(f"[原版 DBO] Iter {iteration + 1:3d}/{max_iter} | "
                  f"Best Fitness: {global_best_fit:.4f}")

    if verbose:
        print(f"🎉 原版 DBO 运行完毕！最终 Fitness: {global_best_fit:.4f}\n")

    return convergence_curve, global_best_pos, global_best_fit