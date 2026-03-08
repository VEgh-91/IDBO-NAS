import numpy as np
import time
import os
from nas_evaluator import NATSBenchEvaluator
from config import POP_SIZE, MAX_ITER, NUM_RUNS, DIM, DATA_PATH


def run_random_search_single(
        evaluator: NATSBenchEvaluator,
        pop_size: int = POP_SIZE,
        max_iter: int = MAX_ITER,
        dim: int = DIM,
) -> tuple[list, np.ndarray, float, float, float]:
    """
    单次随机搜索基线 (Random Search)
    返回值新增 convergence_curve（完整逐迭代收敛曲线），供 FHT 分析使用。
    """
    global_best_fitness = float('inf')
    global_best_position = None
    global_best_acc = 0.0
    global_best_params = 0.0
    convergence_curve = []

    for _ in range(max_iter):
        pop_positions = np.random.rand(pop_size, dim)

        for i in range(pop_size):
            fitness, acc, params = evaluator.get_fitness(pop_positions[i])
            if fitness < global_best_fitness:
                global_best_fitness = fitness
                global_best_position = pop_positions[i].copy()
                global_best_acc = acc
                global_best_params = params

        # ── [修改] 记录每次迭代后的全局最优，用于 FHT 计算 ──
        convergence_curve.append(global_best_fitness)

    return convergence_curve, global_best_position, global_best_fitness, global_best_acc, global_best_params


# ==========================================
# 统一调度：多次独立运行求平均收敛曲线
# ==========================================
if __name__ == "__main__":
    evaluator = NATSBenchEvaluator(DATA_PATH)
    os.makedirs('./data', exist_ok=True)

    print(f"\n🚀 开始执行随机搜索 (RS) 基线测试 (将独立运行 {NUM_RUNS} 次求平均)...")

    all_rs_curves = []
    best_overall_pos = None
    best_overall_fit = float('inf')
    best_overall_acc = 0.0
    best_overall_params = 0.0

    # ── [修改] 新增：记录每次运行的末尾 fitness、acc、收敛曲线，供 JSON 完整保存 ──
    all_fits   = []
    all_accs   = []
    all_params = []

    start_time = time.time()

    for run in range(NUM_RUNS):
        print(f"--- 正在执行 第 {run + 1}/{NUM_RUNS} 次运行 ---")
        rs_curve, best_pos, best_fit, best_acc, best_params = run_random_search_single(
            evaluator, POP_SIZE, MAX_ITER, DIM
        )
        all_rs_curves.append(rs_curve)

        # ── [修改] 记录每次运行的 per-run 统计量 ──
        all_fits.append(float(best_fit))
        all_accs.append(float(best_acc))
        all_params.append(float(best_params))

        if best_fit < best_overall_fit:
            best_overall_fit = best_fit
            best_overall_pos = best_pos.copy()
            best_overall_acc = best_acc
            best_overall_params = best_params

    avg_rs_curve = np.mean(all_rs_curves, axis=0)
    save_path = './data/rs_convergence.npy'
    np.save(save_path, avg_rs_curve)

    elapsed = time.time() - start_time
    stats = evaluator.cache_stats()

    print("\n" + "=" * 50)
    print("🎉 随机搜索 (RS) 基线测试完成！")
    print(f"⏱️  总耗时: {elapsed:.2f} 秒")
    print(f"📦 缓存命中率: {stats['hit_rate']}  "
          f"(共 {stats['total_queries']} 次查询，"
          f"唯一架构 {stats['unique_archs_evaluated']} 个)")
    print("\n🏆 全局最优网络架构：")
    best_arch_str = evaluator.continuous_to_discrete_mapping(best_overall_pos)
    print(f"   连续向量 : {np.round(best_overall_pos, 4)}")
    print(f"   拓扑字符串: {best_arch_str}")
    print(f"   验证精度  : {best_overall_acc:.2f}%")
    print(f"   参数量    : {best_overall_params:.4f} MB")
    print(f"   适应度    : {best_overall_fit:.4f}")
    print(f"\n💾 平均收敛曲线已保存至: {save_path}")

    # ── 保存 JSON（含完整 raw_curves 和 per-run acc/params）──
    import json

    best_arch_idx = evaluator.api.query_index_by_arch(best_arch_str)

    baseline_log = {
        "Timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "Results": [{
            "Algorithm":       "RS",
            "Fitness_Mean":    float(np.mean(all_fits)),
            "Fitness_Std":     float(np.std(all_fits, ddof=1)),    # [修改] ddof=1 无偏估计
            "Accuracy_Mean":   float(np.mean(all_accs)),
            "Accuracy_Std":    float(np.std(all_accs, ddof=1)),    # [修改] per-run acc 标准差
            "Params_Mean":     float(np.mean(all_params)),
            "Best_Arch_Index": int(best_arch_idx),
            "Raw_Fits":        all_fits,
            "Raw_Accs":        all_accs,                           # [修改] 新增 per-run 精度
            # [修改] 新增：完整逐迭代收敛曲线（10×100 矩阵），用于 FHT 统计检验
            "Raw_Curves":      [list(map(float, c)) for c in all_rs_curves],
        }]
    }
    json_path = './data/baseline_log.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(baseline_log, f, indent=4, ensure_ascii=False)
    print(f"💾 RS 结果 JSON 已保存至: {json_path}")
    print("=" * 50)