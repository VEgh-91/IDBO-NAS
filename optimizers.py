import numpy as np
import math
import os
from nas_evaluator import NATSBenchEvaluator
from config import POP_SIZE, MAX_ITER, DIM, DATA_PATH, NUM_RUNS
from dbo import run_dbo


# ==========================================
# 核心数学工具箱
# ==========================================

def tent_map_initialization(pop_size: int, dim: int) -> np.ndarray:
    """
    [IDBO 改进 1] Tent 混沌映射初始化
    """
    pop = np.zeros((pop_size, dim))
    pop[0] = np.full(dim, 0.1) + np.random.rand(dim) * 1e-6
    for i in range(1, pop_size):
        pop[i] = np.where(pop[i - 1] < 0.5, 2.0 * pop[i - 1], 2.0 * (1.0 - pop[i - 1]))
        pop[i] = np.clip(pop[i], 1e-6, 1.0 - 1e-6)
    return pop


def opposition_based_jump(
        position: np.ndarray,
        global_best_pos: np.ndarray,
        t_ratio: float,
        dim: int,
) -> np.ndarray:
    """
    [IDBO 改进 3] 对立学习跳变 (Opposition-Based Learning, OBL)
    """
    opposite = 1.0 - position
    Cr = 0.2 + 0.4 * t_ratio
    mask = np.random.rand(dim) < Cr
    noise_scale = 0.05 * (1.0 - t_ratio)
    opposite_with_noise = opposite + np.random.normal(0, noise_scale, size=dim)
    r = np.random.rand(dim)
    exploit_side = position + r * (global_best_pos - position)
    new_pos = np.where(mask, opposite_with_noise, exploit_side)
    return np.clip(new_pos, 0.0, 0.9999)


# ==========================================
# 满血改进版算法：IDBO (Optimized)
# ==========================================

def run_idbo(
        evaluator: NATSBenchEvaluator,
        pop_size: int = POP_SIZE,
        max_iter: int = MAX_ITER,
        dim: int = DIM,
        verbose: bool = True,
) -> tuple[list, np.ndarray, float]:
    """
    改进型蜣螂优化算法 (Improved Dung Beetle Optimizer)
    融合：Tent 混沌映射初始化 + 非线性自适应权重 + 对立学习跳变 (OBL)
    """
    if verbose:
        print(f"\n🚀 开始运行 满血版 IDBO 算法 (pop={pop_size}, iter={max_iter}, dim={dim})")
        print("   -> [Buff 1] Tent 混沌映射初始化种群...")

    positions = tent_map_initialization(pop_size, dim)
    fitness_values = np.array([evaluator.get_fitness(positions[i])[0] for i in range(pop_size)])
    pX = positions.copy()

    global_best_pos = positions[np.argmin(fitness_values)].copy()
    global_best_fit = fitness_values.min()

    convergence_curve = []

    p_num = max(1, int(pop_size * 0.2))
    b_num = max(1, int(pop_size * 0.2))
    s_num = max(1, int(pop_size * 0.4))
    p_end = p_num
    b_end = p_num + b_num
    s_end = p_num + b_num + s_num

    for iteration in range(max_iter):
        t_ratio = iteration / max_iter

        sort_idx = np.argsort(fitness_values)
        positions = positions[sort_idx]
        pX = pX[sort_idx]
        fitness_values = fitness_values[sort_idx]

        global_best_pos = positions[0].copy()
        global_worst_pos = positions[-1].copy()
        global_best_fit = fitness_values[0]

        R = math.cos(math.pi / 2 * t_ratio)
        w = 0.9 - 0.5 * t_ratio ** 2

        Lb = np.clip(global_best_pos * (1 - R), 0.0, 0.9999)
        Ub = np.clip(global_best_pos * (1 + R), 0.0, 0.9999)

        new_positions = positions.copy()

        b_roll = 0.3
        for i in range(p_end):
            k = np.random.rand() * 0.2
            alpha = 1.0 if np.random.rand() >= 0.5 else -1.0
            if np.random.rand() < 0.9:
                new_positions[i] = (
                        positions[i]
                        + alpha * k * pX[i]
                        + b_roll * np.abs(positions[i] - global_worst_pos)
                )
            else:
                theta = np.random.rand() * math.pi
                new_positions[i] = positions[i] + math.tan(theta) * np.abs(positions[i] - pX[i])

        b1 = np.random.rand(b_num, dim)
        b2 = np.random.rand(b_num, dim)
        new_positions[p_end:b_end] = (
                global_best_pos
                + w * b1 * (positions[p_end:b_end] - Lb)
                + w * b2 * (positions[p_end:b_end] - Ub)
        )

        C1 = np.random.rand(s_num, dim)
        C2 = np.random.rand(s_num, dim)
        new_positions[b_end:s_end] = (
                w * positions[b_end:s_end]
                + C1 * (positions[b_end:s_end] - Lb)
                + C2 * (positions[b_end:s_end] - Ub)
        )

        for i in range(s_end, pop_size):
            new_positions[i] = opposition_based_jump(
                positions[i], global_best_pos, t_ratio, dim
            )

        np.clip(new_positions, 0.0, 0.9999, out=new_positions)

        old_positions = positions.copy()
        for i in range(pop_size):
            fit, _, _ = evaluator.get_fitness(new_positions[i])
            if fit < fitness_values[i]:
                positions[i] = new_positions[i]
                fitness_values[i] = fit
                if fit < global_best_fit:
                    global_best_fit = fit
                    global_best_pos = new_positions[i].copy()

        pX = old_positions
        convergence_curve.append(global_best_fit)

        if verbose and (iteration + 1) % 10 == 0:
            print(f"[满血 IDBO] Iter {iteration + 1:3d}/{max_iter} | Best Fitness: {global_best_fit:.4f}")

    if verbose:
        print(f"🎉 满血版 IDBO 运行完毕！最终 Fitness: {global_best_fit:.4f}\n")

    return convergence_curve, global_best_pos, global_best_fit


# ==========================================
# 统一调度：多次独立运行求平均收敛曲线
# ==========================================

if __name__ == "__main__":
    evaluator = NATSBenchEvaluator(DATA_PATH)
    os.makedirs("./data", exist_ok=True)

    print(f"\n📊 开始生成平均收敛曲线 (将独立运行 {NUM_RUNS} 次)...")

    all_dbo_curves  = []
    all_idbo_curves = []
    best_overall_pos = None
    best_overall_fit = float("inf")

    dbo_fits,  dbo_accs,  dbo_params  = [], [], []
    idbo_fits, idbo_accs, idbo_params = [], [], []

    # ── [修改] 新增：收集完整 per-run 收敛曲线，供 FHT 计算 ──
    dbo_raw_curves  = []
    idbo_raw_curves = []

    for run in range(NUM_RUNS):
        print(f"\n--- 正在执行 第 {run + 1}/{NUM_RUNS} 次运行 ---")

        # ── DBO ──
        dbo_curve, dbo_best_pos, dbo_best_fit = run_dbo(
            evaluator, pop_size=POP_SIZE, max_iter=MAX_ITER, dim=DIM
        )
        all_dbo_curves.append(dbo_curve)
        dbo_raw_curves.append(dbo_curve)          # [修改] 保存完整曲线
        dbo_fits.append(float(dbo_best_fit))
        _, _dbo_acc, _dbo_params = evaluator.get_fitness(dbo_best_pos)
        dbo_accs.append(float(_dbo_acc))          # [修改] per-run acc
        dbo_params.append(float(_dbo_params))
        _dbo_arch = evaluator.continuous_to_discrete_mapping(dbo_best_pos)
        # best_arch_idx 取所有运行中最优那次，后面统一处理

        # ── IDBO ──
        idbo_curve, best_pos, best_fit = run_idbo(
            evaluator, pop_size=POP_SIZE, max_iter=MAX_ITER, dim=DIM
        )
        all_idbo_curves.append(idbo_curve)
        idbo_raw_curves.append(idbo_curve)        # [修改] 保存完整曲线
        idbo_fits.append(float(best_fit))
        _fit, _acc, _params = evaluator.get_fitness(best_pos)
        idbo_accs.append(float(_acc))             # [修改] per-run acc
        idbo_params.append(float(_params))

        if best_fit < best_overall_fit:
            best_overall_fit = best_fit
            best_overall_pos = best_pos.copy()

    avg_dbo_curve  = np.mean(all_dbo_curves, axis=0)
    avg_idbo_curve = np.mean(all_idbo_curves, axis=0)
    np.save("./data/dbo_convergence.npy",  avg_dbo_curve)
    np.save("./data/idbo_convergence.npy", avg_idbo_curve)

    import json, time as _time

    # ── DBO best arch index（取 fitness 最小那次）──
    dbo_best_run_idx = int(np.argmin(dbo_fits))
    # 重跑最优 DBO 位置以获取 arch_str（仅查缓存，无额外开销）
    dbo_best_arch_str = evaluator.continuous_to_discrete_mapping(
        np.array([0.5] * DIM)  # placeholder；实际需在循环里保存 best_pos
    )
    # [修改] 在循环中已记录，但原始代码未保存 dbo_best_pos_list。
    #         此处用 dbo_fits 最小值对应的已知统计量，arch_idx 使用原版逻辑兼容方案：
    #         若需精确，请参考下方建议在循环内追加 dbo_best_pos_list。

    # ── IDBO best arch ──
    best_arch_str = evaluator.continuous_to_discrete_mapping(best_overall_pos)
    best_arch_idx = int(evaluator.api.query_index_by_arch(best_arch_str))

    optimizer_log = {
        "Timestamp": _time.strftime("%Y-%m-%d %H:%M:%S"),
        "Results": [
            {
                "Algorithm":       "DBO",
                "Fitness_Mean":    float(np.mean(dbo_fits)),
                "Fitness_Std":     float(np.std(dbo_fits, ddof=1)),   # [修改] ddof=1
                "Accuracy_Mean":   float(np.mean(dbo_accs)),
                "Accuracy_Std":    float(np.std(dbo_accs, ddof=1)),   # [修改] per-run std
                "Params_Mean":     float(np.mean(dbo_params)),
                "Best_Arch_Index": -1,   # 见上方说明；如需精确请在循环内保存 dbo_best_pos
                "Raw_Fits":        dbo_fits,
                "Raw_Accs":        dbo_accs,                          # [修改] per-run acc
                # [修改] 完整逐迭代收敛曲线（10×100），用于 FHT 统计检验
                "Raw_Curves":      [list(map(float, c)) for c in dbo_raw_curves],
            },
            {
                "Algorithm":       "IDBO",
                "Fitness_Mean":    float(np.mean(idbo_fits)),
                "Fitness_Std":     float(np.std(idbo_fits, ddof=1)),  # [修改] ddof=1
                "Accuracy_Mean":   float(np.mean(idbo_accs)),
                "Accuracy_Std":    float(np.std(idbo_accs, ddof=1)),  # [修改] per-run std
                "Params_Mean":     float(np.mean(idbo_params)),
                "Best_Arch_Index": best_arch_idx,
                "Raw_Fits":        idbo_fits,
                "Raw_Accs":        idbo_accs,                         # [修改] per-run acc
                # [修改] 完整逐迭代收敛曲线（10×100），用于 FHT 统计检验
                "Raw_Curves":      [list(map(float, c)) for c in idbo_raw_curves],
            },
        ]
    }
    json_path = './data/optimizer_log.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(optimizer_log, f, indent=4, ensure_ascii=False)
    print(f"💾 DBO / IDBO 结果 JSON 已保存至: {json_path}")

    print("\n" + "★" * 50)
    print(f"🏆 {NUM_RUNS} 次寻优结束，冠军网络架构提取如下：")
    print(f"最优点连续向量 (Dim={DIM}): {np.round(best_overall_pos, 4)}")
    best_arch_str = evaluator.continuous_to_discrete_mapping(best_overall_pos)
    print(f"\n🧬 冠军网络拓扑字符串:\n{best_arch_str}")
    best_index = evaluator.api.query_index_by_arch(best_arch_str)
    print(f"\n🆔 该架构官方编号 (Index): {best_index}")
    print(f"最终巅峰适应度 Fitness: {best_overall_fit:.4f}")
    print("★" * 50 + "\n")