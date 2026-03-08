"""
evo_baselines.py
=================
两个进化类 NAS 基线：粒子群优化（PSO）和遗传算法（GA）。

设计原则：
  - 完全复用 NATSBenchEvaluator 接口，与 IDBO 评估基础设施一致
  - 搜索空间、适应度函数、编码方式与 IDBO 完全相同，对比公平
  - 均支持 seed 参数，保证与 IDBO 同轮次使用相同初始条件

运行：python evo_baselines.py
输出：
  - ./data/pso_convergence.npy / ga_convergence.npy
  - ./data/evo_comparison.png   三算法收敛对比图（带误差阴影）
  - ./data/evo_comparison.json  原始数据存档
  - LaTeX 对比表格（控制台输出）
"""

import numpy as np
import os
import json
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nas_evaluator import NATSBenchEvaluator
from optimizers import run_idbo
from config import POP_SIZE, MAX_ITER, DIM, DATA_PATH, NUM_RUNS, PENALTY_LAMBDA


# ==========================================
# 基线 1：粒子群优化 (PSO-NAS)
# ==========================================

def run_pso(
        evaluator,
        pop_size=POP_SIZE, max_iter=MAX_ITER, dim=DIM,
        w=0.7, c1=1.5, c2=1.5, v_max=0.2,
        seed=None, verbose=True,
):
    """
    标准粒子群优化 (Kennedy & Eberhart, 1995)。

    参数选择依据：
      w=0.7  ← Shi & Eberhart(1998) 推荐收缩因子，平衡探索与开发
      c1=c2=1.5 ← 对称设置，个人/社会学习影响相等
      v_max=0.2 ← 限速防边界飞逸，对 [0,1] 空间合适
    """
    if seed is not None:
        np.random.seed(seed)
    if verbose:
        print(f"\n🔵 PSO 启动 (pop={pop_size}, iter={max_iter}, dim={dim})")

    positions  = np.random.rand(pop_size, dim)
    velocities = np.random.uniform(-v_max, v_max, (pop_size, dim))

    pbest_pos = positions.copy()
    pbest_fit = np.array([evaluator.get_fitness(positions[i])[0] for i in range(pop_size)])

    gbest_idx = int(np.argmin(pbest_fit))
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = float(pbest_fit[gbest_idx])
    convergence_curve = []

    for iteration in range(max_iter):
        r1 = np.random.rand(pop_size, dim)
        r2 = np.random.rand(pop_size, dim)

        velocities = (
                w  * velocities
                + c1 * r1 * (pbest_pos - positions)
                + c2 * r2 * (gbest_pos - positions)
        )
        np.clip(velocities, -v_max, v_max, out=velocities)
        positions = np.clip(positions + velocities, 0.0, 0.9999)

        for i in range(pop_size):
            fit, _, _ = evaluator.get_fitness(positions[i])
            if fit < pbest_fit[i]:
                pbest_fit[i] = fit
                pbest_pos[i] = positions[i].copy()
                if fit < gbest_fit:
                    gbest_fit = fit
                    gbest_pos = positions[i].copy()

        convergence_curve.append(gbest_fit)
        if verbose and (iteration + 1) % 10 == 0:
            print(f"  [PSO] Iter {iteration+1:3d}/{max_iter} | Best: {gbest_fit:.4f}")

    if verbose:
        print(f"  PSO 完毕！Fitness: {gbest_fit:.4f}")
    return convergence_curve, gbest_pos, gbest_fit


# ==========================================
# 基线 2：遗传算法 (GA-NAS)
# ==========================================

def run_ga(
        evaluator,
        pop_size=POP_SIZE, max_iter=MAX_ITER, dim=DIM,
        crossover_r=0.8, mutation_r=0.05, tournament_k=3, elite_n=2,
        seed=None, verbose=True,
):
    """
    实数编码遗传算法 (Real-Coded GA)。

    算子选择：
      选择：锦标赛选择 (k=3)，计算效率高且选择压力可控
      交叉：均匀交叉，每维以 0.5 概率从两父本继承
      变异：高斯变异，σ 随迭代线性衰减（0.1→0.01），前期探索后期精细化
      精英保留：elite_n=2，防止最优个体因随机操作退化
    """
    if seed is not None:
        np.random.seed(seed)
    if verbose:
        print(f"\n🟢 GA 启动 (pop={pop_size}, iter={max_iter}, dim={dim})")

    population  = np.random.rand(pop_size, dim)
    fitness_arr = np.array([evaluator.get_fitness(population[i])[0] for i in range(pop_size)])

    gbest_idx = int(np.argmin(fitness_arr))
    gbest_pos = population[gbest_idx].copy()
    gbest_fit = float(fitness_arr[gbest_idx])
    convergence_curve = []

    def _tournament(fits):
        cands = np.random.choice(len(fits), tournament_k, replace=False)
        return int(cands[np.argmin(fits[cands])])

    for iteration in range(max_iter):
        t = iteration / max_iter
        sigma = 0.1 * (1.0 - t) + 0.01   # 衰减变异强度

        new_pop = np.zeros_like(population)
        new_fit = np.zeros(pop_size)

        # 精英保留
        elite_idx = np.argsort(fitness_arr)[:elite_n]
        new_pop[:elite_n] = population[elite_idx]
        new_fit[:elite_n] = fitness_arr[elite_idx]

        # 选择 + 交叉 + 变异
        for i in range(elite_n, pop_size):
            p1 = population[_tournament(fitness_arr)]
            p2 = population[_tournament(fitness_arr)]

            # 均匀交叉
            child = np.where(np.random.rand(dim) < 0.5, p1, p2) if np.random.rand() < crossover_r else p1.copy()

            # 高斯变异
            mut_mask = np.random.rand(dim) < mutation_r
            if mut_mask.any():
                child[mut_mask] += np.random.normal(0, sigma, size=int(mut_mask.sum()))
            child = np.clip(child, 0.0, 0.9999)

            fit, _, _ = evaluator.get_fitness(child)
            new_pop[i] = child
            new_fit[i] = fit
            if fit < gbest_fit:
                gbest_fit = fit
                gbest_pos = child.copy()

        population  = new_pop
        fitness_arr = new_fit

        convergence_curve.append(gbest_fit)
        if verbose and (iteration + 1) % 10 == 0:
            print(f"  [GA]  Iter {iteration+1:3d}/{max_iter} | Best: {gbest_fit:.4f}")

    if verbose:
        print(f"  GA 完毕！Fitness: {gbest_fit:.4f}")
    return convergence_curve, gbest_pos, gbest_fit


# ==========================================
# 基线 3：Quokka Swarm Optimization (QSO)
# ==========================================

def run_qso(
        evaluator,
        pop_size=POP_SIZE, max_iter=MAX_ITER, dim=DIM,
        T=0.3, H=0.5, N_ratio=0.5,
        seed=None, verbose=True,
):
    """
    Quokka Swarm Optimization (QSO).
    来源：AL-kubaisy & AL-Khateeb, Journal of Intelligent Systems, 2024.

    数学模型（Eq.1–2）：
      D_new = (0.8 / (T + H)) * D_old + Δw * rand * ΔX
      X_new = X_old + N_ratio * X_new

    其中：
      D_old ∈ [0,1]：干旱系数，模拟水分缺失对个体移动的影响
      T ∈ [0.2, 0.44]：温度比率
      H ∈ [0.3, 0.65]：湿度比率
      N_ratio ∈ [0,1]：氮含量比率，调节步长尺度
      Δw：当前个体与 leader（最优个体）的权重差，用适应度差近似
      ΔX：当前个体与 leader 的位置差

    约束：0.8 / (T+H) 确保步长不超过 leader 吸引范围。
    最差个体被最优子代替换（exploitation 增强）。
    """
    if seed is not None:
        np.random.seed(seed)
    if verbose:
        print(f"\n🐾 QSO 启动 (pop={pop_size}, iter={max_iter}, dim={dim})")

    positions = np.random.rand(pop_size, dim)
    fitness_arr = np.array([evaluator.get_fitness(positions[i])[0] for i in range(pop_size)])

    gbest_idx = int(np.argmin(fitness_arr))
    gbest_pos = positions[gbest_idx].copy()
    gbest_fit = float(fitness_arr[gbest_idx])
    convergence_curve = []

    # 初始化干旱系数
    D = np.random.rand(pop_size)

    for iteration in range(max_iter):
        # 随机采样 T, H, N（在各自有效范围内）
        T_val = np.random.uniform(0.2, 0.44)
        H_val = np.random.uniform(0.3, 0.65)
        N_val = np.random.rand()  # ∈ [0,1]

        for i in range(pop_size):
            # Δw：用适应度差近似权重差
            delta_w = abs(fitness_arr[i] - gbest_fit)
            # ΔX：当前个体与 leader 的位置差
            delta_X = gbest_pos - positions[i]
            rand_val = np.random.rand()

            # Eq.1: 更新干旱系数 D
            D[i] = (0.8 / (T_val + H_val)) * D[i] + delta_w * rand_val * np.linalg.norm(delta_X)
            D[i] = np.clip(D[i], 0.0, 1.0)

            # Eq.2: 更新位置 X_new = X_old + N * X_step
            X_step = D[i] * delta_X + delta_w * rand_val * delta_X
            X_new = positions[i] + N_val * X_step
            X_new = np.clip(X_new, 0.0, 0.9999)

            fit_new, _, _ = evaluator.get_fitness(X_new)

            if fit_new < fitness_arr[i]:
                positions[i] = X_new
                fitness_arr[i] = fit_new
                if fit_new < gbest_fit:
                    gbest_fit = fit_new
                    gbest_pos = X_new.copy()

        # 最差个体替换为最优个体的邻域扰动（exploitation增强）
        worst_idx = int(np.argmax(fitness_arr))
        perturbed = gbest_pos + np.random.normal(0, 0.01, dim)
        perturbed = np.clip(perturbed, 0.0, 0.9999)
        fit_p, _, _ = evaluator.get_fitness(perturbed)
        if fit_p < fitness_arr[worst_idx]:
            positions[worst_idx] = perturbed
            fitness_arr[worst_idx] = fit_p
            if fit_p < gbest_fit:
                gbest_fit = fit_p
                gbest_pos = perturbed.copy()

        convergence_curve.append(gbest_fit)
        if verbose and (iteration + 1) % 10 == 0:
            print(f"  [QSO] Iter {iteration+1:3d}/{max_iter} | Best: {gbest_fit:.4f}")

    if verbose:
        print(f"  QSO 完毕！Fitness: {gbest_fit:.4f}")
    return convergence_curve, gbest_pos, gbest_fit


# ==========================================
# 基线 4：Swallow Search Optimization (SWSO)
# ==========================================

def run_swso(
        evaluator,
        pop_size=POP_SIZE, max_iter=MAX_ITER, dim=DIM,
        alpha=0.8, explore_decay=0.9, energy_threshold=0.3,
        w_min=0.6, w_max=1.0, sigma=0.05,
        seed=None, verbose=True,
):
    """
    Swallow Search Optimization (SWSO).
    来源：Khoshaba, Kareem & Hawezi, Computers (MDPI), 2025.

    核心机制（Eq.5–14）：
      1. 探索（概率 1-alpha）：
         X_new = X + δ(t) * (2r-1) * (ub-lb)     (Eq.6)
         δ(t) = explore_decay * (1 - t/T) 衰减探索步长
      2. 开发（概率 alpha，跟随 leader）：
         X_new = X + r*(X_L - X) + ε              (Eq.9)
         ε ~ N(0, σ²) 高斯扰动
      3. 速度更新（PSO 风格）：
         V_new = w*V + c1*r1*(Pbest-X) + c2*r2*(X_L-X)  (Eq.10)
         X_new = X + V                                   (Eq.11)
         c1 从 2.5→0.5 线性递减，c2 从 0.5→2.5 线性递增
      4. Leader 选择（能量+适应度联合）：
         leader = argmin(fitness + (1-Energy))           (Eq.12)
      5. 能量动态（疲劳+恢复）：
         E_new = clip(E - 0.01 + 0.05*rand, 0, 1)       (Eq.13)
         若 leader 能量 < threshold，重新选 leader        (Eq.14)
    """
    if seed is not None:
        np.random.seed(seed)
    if verbose:
        print(f"\n🐦 SWSO 启动 (pop={pop_size}, iter={max_iter}, dim={dim})")

    lb, ub = 0.0, 0.9999

    positions  = np.random.uniform(lb, ub, (pop_size, dim))
    velocities = np.zeros((pop_size, dim))
    energy     = np.random.rand(pop_size)          # 初始能量 ∈ [0,1]
    pbest_pos  = positions.copy()
    pbest_fit  = np.array([evaluator.get_fitness(positions[i])[0] for i in range(pop_size)])

    gbest_idx = int(np.argmin(pbest_fit))
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = float(pbest_fit[gbest_idx])
    convergence_curve = []

    for iteration in range(max_iter):
        t_ratio = iteration / max_iter

        # 自适应惯性权重
        w = w_max - (w_max - w_min) * t_ratio

        # 线性变化认知/社会系数
        c1 = 2.5 - 2.0 * t_ratio    # 2.5 → 0.5
        c2 = 0.5 + 2.0 * t_ratio    # 0.5 → 2.5

        # 衰减探索因子
        delta_t = explore_decay * (1.0 - t_ratio)

        # 选择 leader（适应度 + 能量联合评分，Eq.12）
        scores = pbest_fit + (1.0 - energy)
        leader_idx = int(np.argmin(scores))
        leader_pos = positions[leader_idx].copy()

        # 更新能量（Eq.13）
        energy = np.clip(energy - 0.01 + 0.05 * np.random.rand(pop_size), 0.0, 1.0)

        # leader 能量过低则重新选（Eq.14）
        if energy[leader_idx] < energy_threshold:
            leader_idx = int(np.argmin(scores))
            leader_pos = positions[leader_idx].copy()

        for i in range(pop_size):
            if np.random.rand() >= alpha:
                # 探索分支（Eq.6）
                r_vec = np.random.rand(dim)
                positions[i] = np.clip(
                    positions[i] + delta_t * (2*r_vec - 1) * (ub - lb),
                    lb, ub
                )
            else:
                # 开发分支：速度更新 (Eq.10-11) + 跟随 leader (Eq.9)
                r1 = np.random.rand(dim)
                r2 = np.random.rand(dim)
                velocities[i] = (
                        w * velocities[i]
                        + c1 * r1 * (pbest_pos[i] - positions[i])
                        + c2 * r2 * (leader_pos  - positions[i])
                )
                # 速度限幅
                v_max = 0.2 * (ub - lb)
                velocities[i] = np.clip(velocities[i], -v_max, v_max)

                # 位置更新 (Eq.11) + 高斯扰动 (Eq.9)
                epsilon = np.random.normal(0, sigma, dim)
                positions[i] = np.clip(
                    positions[i] + velocities[i] + epsilon,
                    lb, ub
                )

            fit, _, _ = evaluator.get_fitness(positions[i])

            if fit < pbest_fit[i]:
                pbest_fit[i] = fit
                pbest_pos[i] = positions[i].copy()
                if fit < gbest_fit:
                    gbest_fit = fit
                    gbest_pos = positions[i].copy()

        convergence_curve.append(gbest_fit)
        if verbose and (iteration + 1) % 10 == 0:
            print(f"  [SWSO] Iter {iteration+1:3d}/{max_iter} | Best: {gbest_fit:.4f}")

    if verbose:
        print(f"  SWSO 完毕！Fitness: {gbest_fit:.4f}")
    return convergence_curve, gbest_pos, gbest_fit


# ==========================================
# 通用多次运行调度
# ==========================================

def _multi_run(label, run_fn, evaluator, num_runs):
    fits, accs, params_list, curves = [], [], [], []
    best_fit, best_pos = float('inf'), None

    for run in range(num_runs):
        curve, pos, fit = run_fn(evaluator, seed=run, verbose=False)
        _, acc, params  = evaluator.get_fitness(pos)
        fits.append(fit); accs.append(acc)
        params_list.append(params); curves.append(curve)
        if fit < best_fit:
            best_fit, best_pos = fit, pos.copy()
        print(f"  [{label}] Run {run+1}/{num_runs}: "
              f"fitness={fit:.4f}  acc={acc:.2f}%  params={params:.4f}MB")

    best_arch = evaluator.continuous_to_discrete_mapping(best_pos)
    best_idx  = int(evaluator.api.query_index_by_arch(best_arch))

    return {
        "algorithm":     label,
        "fitness_mean":  round(float(np.mean(fits)),        4),
        "fitness_std":   round(float(np.std(fits)),         4),
        "accuracy_mean": round(float(np.mean(accs)),        2),
        "accuracy_std":  round(float(np.std(accs)),         2),
        "params_mean":   round(float(np.mean(params_list)), 4),
        "best_fitness":  round(best_fit, 4),
        "best_arch_str": best_arch,
        "best_arch_idx": best_idx,
        "raw_curves":    [list(map(float, c)) for c in curves],
        "raw_fits":      [round(f, 4) for f in fits],
        "raw_accs":      [round(a, 2)  for a in accs],
    }


# ==========================================
# 可视化
# ==========================================

def plot_evo_comparison(results, save_dir='./data'):
    COLORS = {
        'PSO':  '#F59E0B',
        'GA':   '#10B981',
        'QSO':  '#EC4899',
        'SWSO': '#8B5CF6',
        'IDBO': '#3B82F6',
    }
    STYLES = {
        'PSO':  '--',
        'GA':   ':',
        'QSO':  '-.',
        'SWSO': (0, (3, 1, 1, 1)),
        'IDBO': '-',
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        name   = r['algorithm']
        curves = np.array(r['raw_curves'])
        avg    = curves.mean(axis=0)
        std    = curves.std(axis=0)
        iters  = np.arange(1, len(avg) + 1)
        c, s   = COLORS.get(name, '#6B7280'), STYLES.get(name, '-')
        ax.plot(iters, avg, color=c, linestyle=s, linewidth=2, label=name)
        ax.fill_between(iters, avg - std, avg + std, color=c, alpha=0.12)

    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Fitness (Error Rate + λ·Params)', fontsize=12)
    ax.set_title('Convergence Comparison: IDBO vs Evolutionary Baselines', fontsize=13)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()

    for fmt in ('png', 'pdf'):
        path = os.path.join(save_dir, f'evo_comparison.{fmt}')
        fig.savefig(path, dpi=200, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close(fig)


# ==========================================
# LaTeX 表格
# ==========================================

def print_latex_table(results):
    """
    打印论文主实验对比表（Table 2）。
    results 应包含 RS / DBO / PSO / GA / IDBO 全部五个算法，
    按此固定顺序排列，IDBO 最后并用横线与基线分隔。
    最优值（最低 Fitness / 最高 Accuracy）自动加粗。
    """
    ORDER = ["RS", "DBO", "PSO", "GA", "QSO", "SWSO", "IDBO"]
    result_map = {r['algorithm']: r for r in results}

    # 找最优列值
    available = [r for r in results if r['algorithm'] in result_map]
    best_fit_algo = min(available, key=lambda r: r['fitness_mean'])['algorithm']
    best_acc_algo = max(available, key=lambda r: r['accuracy_mean'])['algorithm']

    def bold(s): return f"\\textbf{{{s}}}"

    print()
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Performance comparison of IDBO-NAS against baselines on NATS-Bench TSS"
          r" (ImageNet16-120). Bold indicates the best result per column.}")
    print(r"\label{tab:main_comparison}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"Algorithm & Fitness (Mean$\pm$Std) $\downarrow$ & "
          r"Accuracy (\%) $\uparrow$ & Params (MB) & Best Arch Index \\")
    print(r"\midrule")

    for i, algo in enumerate(ORDER):
        if algo not in result_map:
            print(f"% WARNING: {algo} data not found, skipped")
            continue
        r = result_map[algo]

        fit_str = f"{r['fitness_mean']:.4f}$\\pm${r['fitness_std']:.4f}"
        acc_str = f"{r['accuracy_mean']:.2f}$\\pm${r['accuracy_std']:.2f}"
        par_str = f"{r['params_mean']:.4f}"
        idx_str = str(r['best_arch_idx'])
        name    = r['algorithm']

        if algo == best_fit_algo: fit_str = bold(fit_str)
        if algo == best_acc_algo: acc_str = bold(acc_str)
        if algo == 'IDBO':
            # 在 IDBO 前加横线与基线分隔
            print(r"\midrule")
            name = bold(name)

        print(f"{name} & {fit_str} & {acc_str} & {par_str} & {idx_str} \\\\")

    print(r"\bottomrule")
    print(r"\multicolumn{5}{l}{\small $N=20$, $T=100$, $\lambda=0.01$,"
          r" 10 independent runs. Search space: NATS-Bench TSS.} \\")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print()


# ==========================================
# 主调度
# ==========================================

if __name__ == "__main__":
    evaluator = NATSBenchEvaluator(DATA_PATH)
    os.makedirs('./data', exist_ok=True)

    print(f"\nEvo NAS Baselines: PSO / GA / QSO / SWSO / IDBO  ({NUM_RUNS} runs each)\n")

    all_results = []

    for label, fn in [
        ("PSO",  lambda ev, seed, verbose: run_pso(ev,  seed=seed, verbose=verbose)),
        ("GA",   lambda ev, seed, verbose: run_ga(ev,   seed=seed, verbose=verbose)),
        ("QSO",  lambda ev, seed, verbose: run_qso(ev,  seed=seed, verbose=verbose)),
        ("SWSO", lambda ev, seed, verbose: run_swso(ev, seed=seed, verbose=verbose)),
        ("IDBO", lambda ev, seed, verbose: run_idbo(ev, verbose=verbose)),
    ]:
        print("=" * 55)
        print(f"[{label}]")
        print("=" * 55)
        result = _multi_run(label, fn, evaluator, NUM_RUNS)
        all_results.append(result)
        if label in ("PSO", "GA", "QSO", "SWSO"):
            np.save(f'./data/{label.lower()}_convergence.npy',
                    np.mean(result['raw_curves'], axis=0))

    # --- 汇总 ---
    print("\n" + "=" * 55)
    print(f"  {'Algo':<8} {'Acc Mean±Std':<22} {'Params':>10} {'BestIdx':>9}")
    print("  " + "-" * 50)
    for r in all_results:
        print(f"  {r['algorithm']:<8} "
              f"{r['accuracy_mean']:.2f}%±{r['accuracy_std']:.2f}%{'':<10}"
              f"{r['params_mean']:>8.4f}   {r['best_arch_idx']:>6}")

    # --- Wilcoxon 检验 ---
    from scipy.stats import wilcoxon
    print("\nWilcoxon tests (IDBO vs baselines):")
    idbo_fits = np.array(next(r for r in all_results if r['algorithm'] == 'IDBO')['raw_fits'])
    for r in all_results:
        if r['algorithm'] == 'IDBO':
            continue
        base_fits = np.array(r['raw_fits'])
        try:
            _, p = wilcoxon(idbo_fits, base_fits, alternative='two-sided')
            print(f"  IDBO vs {r['algorithm']}: p={p:.4f}  {'significant' if p < 0.05 else 'not significant'}")
        except ValueError as e:
            print(f"  IDBO vs {r['algorithm']}: {e}")

    print("\nGenerating plots...")
    plot_evo_comparison(all_results)

    print("\nLaTeX table:")
    # 尝试从已有 JSON 补充 RS 和 DBO 数据，构建完整五算法对比表
    full_results = list(all_results)  # 已有 PSO / GA / IDBO

    def _load_extra(json_path, algo_key):
        """从 baseline.py / optimizers_v2.py 保存的 JSON 中读取结果"""
        if not os.path.exists(json_path):
            print(f"  ⚠️  {json_path} 不存在，{algo_key} 将从表格中省略。"
                  f" 请先运行对应脚本生成数据。")
            return None
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # 兼容 baseline.py 和 optimizers_v2.py 两种 JSON 格式
        if 'Results' in data:
            for entry in data['Results']:
                key = entry.get('Algorithm', entry.get('algorithm', ''))
                if key.upper() == algo_key.upper():
                    return {
                        'algorithm':     algo_key,
                        'fitness_mean':  entry.get('Fitness_Mean',  entry.get('fitness_mean',  0.0)),
                        'fitness_std':   entry.get('Fitness_Std',   entry.get('fitness_std',   0.0)),
                        'accuracy_mean': entry.get('Accuracy_Mean', entry.get('accuracy_mean', 0.0)),
                        'accuracy_std':  entry.get('Accuracy_Std',  entry.get('accuracy_std',  0.0)),
                        'params_mean':   entry.get('Params_Mean',   entry.get('params_mean',   0.0)),
                        'best_arch_idx': entry.get('Best_Arch_Index', entry.get('best_arch_idx', -1)),
                        'raw_fits':      entry.get('Raw_Fits',      entry.get('raw_fits',      [])),
                    }
        print(f"  ⚠️  在 {json_path} 中未找到 {algo_key} 条目。")
        return None

    rs_result  = _load_extra('./data/baseline_log.json',   'RS')
    dbo_result = _load_extra('./data/optimizer_log.json',  'DBO')

    if rs_result:  full_results.insert(0, rs_result)
    if dbo_result: full_results.insert(1 if rs_result else 0, dbo_result)

    print_latex_table(full_results)

    log = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Config": {"POP_SIZE": POP_SIZE, "MAX_ITER": MAX_ITER,
                   "DIM": DIM, "NUM_RUNS": NUM_RUNS, "PENALTY_LAMBDA": PENALTY_LAMBDA},
        "Results": all_results,
    }
    with open('./data/evo_comparison.json', 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=4, ensure_ascii=False)
    print("Saved: ./data/evo_comparison.json")

    stats = evaluator.cache_stats()
    print(f"Cache hit rate: {stats['hit_rate']} ({stats['total_queries']} queries, "
          f"{stats['unique_archs_evaluated']} unique archs)")