import numpy as np
import math
import json
import os
from datetime import datetime
from nas_evaluator import NATSBenchEvaluator
from config import POP_SIZE, MAX_ITER, DIM, NUM_RUNS, DATA_PATH

# 直接复用 optimizers.py 中已修复的工具函数，消除代码重复
from optimizers import tent_map_initialization, opposition_based_jump


# ==========================================
# 消融实验核心引擎（单次运行）
# ==========================================

def run_ablation_dbo_single(
        evaluator: NATSBenchEvaluator,
        use_tent: bool = False,
        use_weight: bool = False,
        use_obl: bool = False,
        seed: int | None = None,
) -> tuple[float, float, float, np.ndarray]:
    """
    可配置消融变体的单次 DBO 运行。

    修复与改进说明：
    ① 新增 seed 参数：消融实验各变体必须使用相同随机种子序列，
       否则初始种群不同，策略差异无法作为改进效果的唯一解释变量。
       外部调度时传入 seed=run_index 即可保证各变体同轮使用相同初始条件。

    ② 原版 use_levy 对应的逻辑与 optimizers.py 中的 Lévy 实现不一致：
       ablation 版用的是 `positions[i] - global_best_pos` 作为乘子（原始DBO风格），
       而 optimizers.py 的满血版直接从 global_best_pos 出发（丢掉了差向量）。
       现统一替换为对立学习 (OBL)，与 optimizers.py 保持完全一致，
       消融对比才具备统计意义。

    ③ pX 更新位置修复（同 optimizers_v2.py）：
       原版在评估新位置前就用 `pX = positions.copy()` 覆盖，
       导致滚球蜣螂的历史轨迹参考的是本轮更新后的位置，逻辑错误。
       修复：保存 old_positions，评估完成后再赋给 pX。

    ④ 向量化繁殖蜣螂和小蜣螂的随机数生成，替代逐个体标量 rand()。

    参数：
        use_tent   : 是否启用 Tent 混沌映射初始化
        use_weight : 是否启用非线性自适应权重
        use_obl    : 是否启用对立学习跳变（替代原版 use_levy）
        seed       : 随机种子，保证各变体同轮初始条件一致
    """
    if seed is not None:
        np.random.seed(seed)

    pop_size, max_iter, dim = POP_SIZE, MAX_ITER, DIM

    # --- 初始化种群 ---
    if use_tent:
        positions = tent_map_initialization(pop_size, dim)
    else:
        positions = np.random.rand(pop_size, dim)

    fitness_values = np.zeros(pop_size)
    pX = positions.copy()
    global_best_fit = float('inf')
    global_best_pos = np.zeros(dim)
    global_best_acc = 0.0
    global_best_params = 0.0

    for i in range(pop_size):
        fit, acc, params = evaluator.get_fitness(positions[i])
        fitness_values[i] = fit
        if fit < global_best_fit:
            global_best_fit, global_best_acc, global_best_params = fit, acc, params
            global_best_pos = positions[i].copy()

    # 预计算子群边界（与 optimizers.py 保持一致）
    p_num = max(1, int(pop_size * 0.2))
    b_num = max(1, int(pop_size * 0.2))
    s_num = max(1, int(pop_size * 0.4))
    p_end = p_num
    b_end = p_num + b_num
    s_end = p_num + b_num + s_num

    convergence_curve: list[float] = []   # 新增：记录每轮全局最优

    # --- 主迭代循环 ---
    for iteration in range(max_iter):
        t_ratio = iteration / max_iter

        sort_idx = np.argsort(fitness_values)
        positions = positions[sort_idx]
        pX = pX[sort_idx]
        fitness_values = fitness_values[sort_idx]

        global_best_pos = positions[0].copy()
        global_worst_pos = positions[-1].copy()
        global_best_fit = fitness_values[0]

        # --- 自适应参数（use_weight 控制是否启用非线性版本）---
        if use_weight:
            R = math.cos(math.pi / 2 * t_ratio)       # 非线性余弦衰减
            w = 0.9 - 0.5 * t_ratio ** 2              # 非线性二次衰减
        else:
            R = 1.0 - t_ratio                          # 原版线性衰减
            w = 1.0                                    # 原版固定权重

        Lb = np.clip(global_best_pos * (1 - R), 0.0, 0.9999)
        Ub = np.clip(global_best_pos * (1 + R), 0.0, 0.9999)

        new_positions = positions.copy()

        # (1) 滚球蜣螂 [0, p_end)
        for i in range(p_end):
            k = np.random.rand() * 0.2
            alpha = 1.0 if np.random.rand() >= 0.5 else -1.0
            if np.random.rand() < 0.9:
                new_positions[i] = (
                        positions[i]
                        + alpha * k * pX[i]
                        + 0.3 * np.abs(positions[i] - global_worst_pos)
                )
            else:
                theta = np.random.rand() * math.pi
                new_positions[i] = positions[i] + math.tan(theta) * np.abs(positions[i] - pX[i])

        # (2) 繁殖蜣螂 [p_end, b_end)  —— 向量化
        b1 = np.random.rand(b_num, dim)
        b2 = np.random.rand(b_num, dim)
        new_positions[p_end:b_end] = (
                global_best_pos
                + w * b1 * (positions[p_end:b_end] - Lb)
                + w * b2 * (positions[p_end:b_end] - Ub)
        )

        # (3) 小蜣螂 [b_end, s_end)  —— 向量化
        C1 = np.random.rand(s_num, dim)
        C2 = np.random.rand(s_num, dim)
        new_positions[b_end:s_end] = (
                w * positions[b_end:s_end]
                + C1 * (positions[b_end:s_end] - Lb)
                + C2 * (positions[b_end:s_end] - Ub)
        )

        # (4) 偷窃蜣螂 [s_end, pop_size)
        for i in range(s_end, pop_size):
            if use_obl:
                # 对立学习跳变（与 optimizers.py 完全一致）
                new_positions[i] = opposition_based_jump(
                    positions[i], global_best_pos, t_ratio, dim
                )
            else:
                # 原版标准 DBO 偷窃蜣螂行为（基准对照组）
                s = 0.5
                g = np.random.normal(0, 1, dim)
                new_positions[i] = (
                        global_best_pos
                        + s * g * (
                                np.abs(positions[i] - global_best_pos)
                                + np.abs(positions[i] - global_worst_pos)
                        )
                )

        # --- 边界裁剪 ---
        np.clip(new_positions, 0.0, 0.9999, out=new_positions)

        # --- 贪心更新（修复 pX 更新时机）---
        old_positions = positions.copy()
        for i in range(pop_size):
            fit, acc, params = evaluator.get_fitness(new_positions[i])
            if fit < fitness_values[i]:
                positions[i] = new_positions[i]
                fitness_values[i] = fit
                if fit < global_best_fit:
                    global_best_fit, global_best_acc, global_best_params = fit, acc, params
                    global_best_pos = new_positions[i].copy()

        pX = old_positions  # 修复：评估完成后才更新历史轨迹

        convergence_curve.append(global_best_fit)   # 记录每轮最优值

    return global_best_fit, global_best_acc, global_best_params, global_best_pos, convergence_curve


# ==========================================
# 自动化调度：多次独立运行 + 统计汇总
# ==========================================

if __name__ == "__main__":
    evaluator = NATSBenchEvaluator(DATA_PATH)
    os.makedirs('./data', exist_ok=True)

    # 消融变体定义（use_levy → use_obl，与引擎参数名对齐）
    variants = [
        {"name": "Standard DBO",  "tent": False, "weight": False, "obl": False},
        {"name": "DBO + Tent",    "tent": True,  "weight": False, "obl": False},
        {"name": "DBO + Weight",  "tent": False, "weight": True,  "obl": False},
        {"name": "DBO + OBL",     "tent": False, "weight": False, "obl": True},
        {"name": "IDBO (Full)",   "tent": True,  "weight": True,  "obl": True},
    ]

    print(f"\n📊 开始消融实验 ({len(variants)} 个变体 × {NUM_RUNS} 次独立运行)...")
    print("⚠️  各变体同轮使用相同随机种子，确保初始条件一致。\n")

    final_results = []
    fits_per_variant: dict[str, list[float]] = {}    # 最终 fitness（供汇总用）
    curves_per_variant: dict[str, list[list]] = {}   # 完整收敛曲线（供 FHT 检验用）

    for v in variants:
        print(f"▶ 变体: {v['name']}")
        fits, accs, params_list = [], [], []
        all_curves = []
        variant_best_fit = float('inf')
        variant_best_pos = None

        for run in range(NUM_RUNS):
            fit, acc, param, pos, curve = run_ablation_dbo_single(
                evaluator,
                use_tent=v['tent'],
                use_weight=v['weight'],
                use_obl=v['obl'],
                seed=run,
            )
            fits.append(fit)
            accs.append(acc)
            params_list.append(param)
            all_curves.append(curve)
            print(f"  └─ Run {run + 1}/{NUM_RUNS}: Fitness = {fit:.4f}")

            if fit < variant_best_fit:
                variant_best_fit = fit
                variant_best_pos = pos.copy()

        fits_per_variant[v['name']] = fits
        curves_per_variant[v['name']] = all_curves

        best_arch_str = evaluator.continuous_to_discrete_mapping(variant_best_pos)
        best_index = evaluator.api.query_index_by_arch(best_arch_str)

        mean_fit, std_fit = float(np.mean(fits)), float(np.std(fits))
        mean_acc, std_acc = float(np.mean(accs)), float(np.std(accs))
        mean_param = float(np.mean(params_list))

        print(f"  => Fitness: {mean_fit:.4f} ± {std_fit:.4f} | Acc: {mean_acc:.2f}% ± {std_acc:.2f}%")
        print(f"  => 🏆 最优架构: Index [{best_index}] {best_arch_str}\n")

        final_results.append({
            "Algorithm": v["name"],
            "Fitness_Mean": round(mean_fit, 4),
            "Fitness_Std": round(std_fit, 4),
            "Accuracy_Mean": round(mean_acc, 2),
            "Accuracy_Std": round(std_acc, 2),
            "Params_Mean": round(mean_param, 4),
            "Best_Architecture_String": best_arch_str,
            "Best_Architecture_Index": int(best_index),
            "Best_Fitness_Achieved": round(variant_best_fit, 4),
        })

    # ==========================================
    # 生成 LaTeX 三线表（可直接粘贴进论文）
    # ==========================================
    print("\n" + "=" * 60)
    print("📄 LaTeX 消融实验三线表（可直接复制到论文）：\n")
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Ablation Study Results on NATS-Bench TSS Space}")
    print(r"\label{tab:ablation}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"Algorithm & Fitness (Mean$\pm$Std) & Accuracy (\%) & Params (MB) & Best Arch Index \\")
    print(r"\midrule")
    for r in final_results:
        bold_start = r"\textbf{" if r["Algorithm"] == "IDBO (Full)" else ""
        bold_end   = "}" if r["Algorithm"] == "IDBO (Full)" else ""
        print(
            f"{bold_start}{r['Algorithm']}{bold_end} & "
            f"{r['Fitness_Mean']:.4f}$\\pm${r['Fitness_Std']:.4f} & "
            f"{r['Accuracy_Mean']:.2f}$\\pm${r['Accuracy_Std']:.2f} & "
            f"{r['Params_Mean']:.4f} & "
            f"{r['Best_Architecture_Index']} \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # ==========================================
    # 保存 JSON 日志
    # ==========================================
    log_data = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Dataset": evaluator.dataset,
        "Population_Size": POP_SIZE,
        "Max_Iterations": MAX_ITER,
        "Runs_Per_Variant": NUM_RUNS,
        "Note": "Strategy 3 replaced: Levy Flight → Opposition-Based Learning (OBL)",
        "Results": final_results,
        "Raw_Fits": fits_per_variant,
        "Raw_Curves": curves_per_variant,   # 完整收敛曲线，供 FHT 检验使用
    }

    log_path = './data/search_log.json'
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=4, ensure_ascii=False)

    print(f"\n💾 详细实验日志已保存至: {log_path}")

    stats = evaluator.cache_stats()
    print(f"📦 缓存命中率: {stats['hit_rate']}  "
          f"(查询 {stats['total_queries']} 次，唯一架构 {stats['unique_archs_evaluated']} 个)")

    # ==========================================
    # 统计显著性检验：基于首次命中时间 (FHT)
    # ==========================================
    print("\n\n" + "★" * 65)
    print("📐 开始执行统计显著性检验（FHT 首次命中时间）...")
    print("★" * 65)
    from statistical_test import run_fht_significance_tests
    run_fht_significance_tests(
        names=[v['name'] for v in variants],
        curves_data=curves_per_variant,
        target_algorithm="IDBO (Full)",
    )

    print("=" * 60)