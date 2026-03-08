"""
cross_space_experiment.py
==========================
跨搜索空间泛化验证实验。

实验设计：
  在 NATS-Bench TSS（拓扑搜索空间）和 SBS（大小搜索空间）两个完全不同的
  搜索空间上运行 RS / DBO / PSO / GA / IDBO 五种算法，
  验证"连续-离散编码桥接"方法的跨空间泛化能力，并在 SBS 上提供完整的基线对比。

[修改] 相比原版，主要变化：
  1. _run_space() 新增 algo_name 参数，支持调度任意算法
  2. 新增 run_rs_sbs / run_dbo_sbs / run_pso_sbs / run_ga_sbs，与 run_idbo_sbs 结构一致
  3. main 中对 TSS 和 SBS 分别运行全部 5 个算法，保存完整对比结果
  4. 所有算法均保存 raw_curves / raw_fits / raw_accs，供 FHT 统计检验使用
  5. JSON 结构改为 {"TSS": {algo: result}, "SBS": {algo: result}}

两个空间的本质差异：
  TSS (Topology Search Space)
    搜索目标：DAG 中 6 条边各自选操作（5选1）
    空间大小：5^6 = 15,625 个架构  /  编码维度：DIM = 6

  SBS (Size Search Space)
    搜索目标：5 个 stage 各自选通道数（8选1）
    空间大小：8^5 = 32,768 个架构  /  编码维度：DIM = 5
"""

import numpy as np
import math
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nats_bench import create
from config import DATA_PATH, DATASET, EPOCHS, PENALTY_LAMBDA, POP_SIZE, MAX_ITER, NUM_RUNS
from optimizers import tent_map_initialization, opposition_based_jump, run_idbo
from nas_evaluator import NATSBenchEvaluator
from dbo import run_dbo
from evo_baselines import run_pso, run_ga, run_qso, run_swso   # [修改] 引入 PSO/GA/QSO/SWSO


# ==========================================
# SBS 空间配置
# ==========================================

SBS_DATA_PATH = './data/NATS-sss-v1_0-50262-simple'
DIM_SBS       = 5
SBS_CHANNELS  = [8, 16, 24, 32, 40, 48, 56, 64]
_N_SBS        = len(SBS_CHANNELS)   # = 8
SBS_EPOCHS    = '90'


# ==========================================
# SBS 空间评估器（与原版相同，不修改）
# ==========================================

class NATSBenchSBSEvaluator:
    """NATS-Bench SBS（大小搜索空间）评估器。"""

    def __init__(self, data_path: str = SBS_DATA_PATH):
        print("正在挂载 NATS-Bench SBS 数据集，请稍候...")
        self.api = create(data_path, 'sss', fast_mode=True, verbose=False)
        self.dataset        = DATASET
        self._hp_str        = SBS_EPOCHS
        self.penalty_lambda = PENALTY_LAMBDA
        self._num_ops       = _N_SBS
        self.eval_cache: dict[str, tuple[float, float, float]] = {}
        self._cache_hits    = 0
        self._cache_queries = 0
        print(f"  ✅ SBS 空间就绪：{_N_SBS} 候选通道数，"
              f"维度={DIM_SBS}，空间大小={_N_SBS ** DIM_SBS:,}")

    def continuous_to_discrete_mapping(self, position: np.ndarray) -> str:
        position = np.clip(position, 0.0, 0.9999)
        indices  = np.minimum(
            np.floor(position * self._num_ops).astype(int),
            self._num_ops - 1
        )
        channels = [SBS_CHANNELS[idx] for idx in indices]
        return ':'.join(str(c) for c in channels)

    def get_fitness(self, position: np.ndarray) -> tuple[float, float, float]:
        arch_str = self.continuous_to_discrete_mapping(position)
        self._cache_queries += 1
        cached = self.eval_cache.get(arch_str)
        if cached is not None:
            self._cache_hits += 1
            return cached
        arch_index = self.api.query_index_by_arch(arch_str)
        info       = self.api.get_more_info(arch_index, self.dataset, hp=self._hp_str, is_random=False)
        cost_info  = self.api.get_cost_info(arch_index, self.dataset, hp=self._hp_str)
        valid_acc  = float(info['valid-accuracy'])
        params_sz  = float(cost_info['params'])
        fitness    = (100.0 - valid_acc) + self.penalty_lambda * params_sz
        result     = (fitness, valid_acc, params_sz)
        self.eval_cache[arch_str] = result
        return result

    def cache_stats(self) -> dict:
        rate = self._cache_hits / self._cache_queries if self._cache_queries > 0 else 0.0
        return {
            'total_queries':          self._cache_queries,
            'cache_hits':             self._cache_hits,
            'hit_rate':               f"{rate:.2%}",
            'unique_archs_evaluated': len(self.eval_cache),
        }


# ==========================================
# [修改] SBS 专用算法：RS / DBO / PSO / GA / IDBO
# 所有算法 dim=DIM_SBS=5，接口统一为 (evaluator, verbose) -> (curve, best_pos, best_fit)
# ==========================================

def run_rs_sbs(evaluator: NATSBenchSBSEvaluator, verbose: bool = False) -> tuple:
    """随机搜索 (RS) on SBS。"""
    dim = DIM_SBS
    global_best_fit = float('inf')
    global_best_pos = None
    convergence_curve = []
    for _ in range(MAX_ITER):
        pop = np.random.rand(POP_SIZE, dim)
        for i in range(POP_SIZE):
            fit, _, _ = evaluator.get_fitness(pop[i])
            if fit < global_best_fit:
                global_best_fit = fit
                global_best_pos = pop[i].copy()
        convergence_curve.append(global_best_fit)
    return convergence_curve, global_best_pos, global_best_fit


def run_dbo_sbs(evaluator: NATSBenchSBSEvaluator, verbose: bool = False) -> tuple:
    """标准 DBO on SBS（直接复用 run_dbo，传入 dim=DIM_SBS）。"""
    curve, pos, fit = run_dbo(evaluator, pop_size=POP_SIZE, max_iter=MAX_ITER, dim=DIM_SBS)
    return curve, pos, fit


def run_pso_sbs(evaluator: NATSBenchSBSEvaluator, verbose: bool = False) -> tuple:
    """PSO on SBS。调用 evo_baselines.run_pso，传入 dim=DIM_SBS。"""
    curve, pos, fit = run_pso(evaluator, pop_size=POP_SIZE,
                              max_iter=MAX_ITER, dim=DIM_SBS, verbose=verbose)
    return curve, pos, fit


def run_ga_sbs(evaluator: NATSBenchSBSEvaluator, verbose: bool = False) -> tuple:
    """GA on SBS。调用 evo_baselines.run_ga，传入 dim=DIM_SBS。"""
    curve, pos, fit = run_ga(evaluator, pop_size=POP_SIZE,
                             max_iter=MAX_ITER, dim=DIM_SBS, verbose=verbose)
    return curve, pos, fit



def run_idbo_sbs(
        evaluator: NATSBenchSBSEvaluator,
        pop_size: int = POP_SIZE,
        max_iter: int = MAX_ITER,
        verbose:  bool = True,
) -> tuple[list, np.ndarray, float]:
    """IDBO on SBS（算法逻辑与 TSS 版完全相同，dim=5）。"""
    dim = DIM_SBS
    if verbose:
        print(f"\n🚀 [SBS] IDBO 启动 (pop={pop_size}, iter={max_iter}, dim={dim})")

    positions      = tent_map_initialization(pop_size, dim)
    fitness_values = np.array([evaluator.get_fitness(positions[i])[0] for i in range(pop_size)])
    pX             = positions.copy()
    global_best_pos = positions[np.argmin(fitness_values)].copy()
    global_best_fit = fitness_values.min()
    convergence_curve = []

    p_num = max(1, int(pop_size * 0.2))
    b_num = max(1, int(pop_size * 0.2))
    s_num = max(1, int(pop_size * 0.4))
    p_end, b_end, s_end = p_num, p_num + b_num, p_num + b_num + s_num

    for iteration in range(max_iter):
        t = iteration / max_iter
        sort_idx = np.argsort(fitness_values)
        positions, pX, fitness_values = positions[sort_idx], pX[sort_idx], fitness_values[sort_idx]
        global_best_pos  = positions[0].copy()
        global_worst_pos = positions[-1].copy()
        global_best_fit  = fitness_values[0]

        R  = math.cos(math.pi / 2 * t)
        w  = 0.9 - 0.5 * t ** 2
        Lb = np.clip(global_best_pos * (1 - R), 0.0, 0.9999)
        Ub = np.clip(global_best_pos * (1 + R), 0.0, 0.9999)

        new_positions = positions.copy()

        for i in range(p_end):
            k = np.random.rand() * 0.2
            alpha = 1.0 if np.random.rand() >= 0.5 else -1.0
            if np.random.rand() < 0.9:
                new_positions[i] = (positions[i] + alpha * k * pX[i]
                                    + 0.3 * np.abs(positions[i] - global_worst_pos))
            else:
                theta = np.random.rand() * math.pi
                new_positions[i] = positions[i] + math.tan(theta) * np.abs(positions[i] - pX[i])

        b1, b2 = np.random.rand(b_num, dim), np.random.rand(b_num, dim)
        new_positions[p_end:b_end] = (global_best_pos
                                      + w * b1 * (positions[p_end:b_end] - Lb)
                                      + w * b2 * (positions[p_end:b_end] - Ub))

        C1, C2 = np.random.rand(s_num, dim), np.random.rand(s_num, dim)
        new_positions[b_end:s_end] = (w * positions[b_end:s_end]
                                      + C1 * (positions[b_end:s_end] - Lb)
                                      + C2 * (positions[b_end:s_end] - Ub))

        for i in range(s_end, pop_size):
            new_positions[i] = opposition_based_jump(positions[i], global_best_pos, t, dim)

        np.clip(new_positions, 0.0, 0.9999, out=new_positions)
        old_positions = positions.copy()

        for i in range(pop_size):
            fit, _, _ = evaluator.get_fitness(new_positions[i])
            if fit < fitness_values[i]:
                positions[i], fitness_values[i] = new_positions[i], fit
                if fit < global_best_fit:
                    global_best_fit, global_best_pos = fit, new_positions[i].copy()

        pX = old_positions
        convergence_curve.append(global_best_fit)

        if verbose and (iteration + 1) % 10 == 0:
            print(f"  [SBS] Iter {iteration + 1:3d}/{max_iter} | Best: {global_best_fit:.4f}")

    if verbose:
        print(f"  🎉 SBS IDBO 完毕！Fitness: {global_best_fit:.4f}")
    return convergence_curve, global_best_pos, global_best_fit


# ==========================================
# [修改] 通用多次运行调度（支持任意算法、任意空间）
# ==========================================

def _run_space(evaluator, run_fn, space_label: str, algo_name: str, num_runs: int) -> dict:
    """
    对指定算法在指定空间运行 num_runs 次，收集并返回完整统计结果。

    [修改] 相比原版：
      - 新增 algo_name 参数，输出信息更清晰
      - 保存完整 raw_curves（10×100 矩阵），用于 FHT 统计检验
      - 保存 raw_accs（per-run 精度），统计标准差使用 ddof=1
    """
    fits, accs, params_list, curves = [], [], [], []
    best_fit, best_pos = float('inf'), None

    for run in range(num_runs):
        np.random.seed(run)
        curve, pos, fit = run_fn(evaluator)
        _, acc, params  = evaluator.get_fitness(pos)
        fits.append(float(fit))
        accs.append(float(acc))
        params_list.append(float(params))
        curves.append(curve)
        if fit < best_fit:
            best_fit, best_pos = fit, pos.copy()
        print(f"  [{space_label}][{algo_name}] Run {run + 1}/{num_runs}: "
              f"fitness={fit:.4f}  acc={acc:.2f}%  params={params:.4f}MB")

    best_arch = evaluator.continuous_to_discrete_mapping(best_pos)
    best_idx  = int(evaluator.api.query_index_by_arch(best_arch))

    return {
        "space":         space_label,
        "algorithm":     algo_name,
        "fitness_mean":  float(np.mean(fits)),
        "fitness_std":   float(np.std(fits, ddof=1)),    # [修改] ddof=1
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std":  float(np.std(accs, ddof=1)),    # [修改] ddof=1
        "params_mean":   float(np.mean(params_list)),
        "best_fitness":  float(best_fit),
        "best_arch_str": best_arch,
        "best_arch_idx": best_idx,
        # [修改] 完整逐迭代收敛曲线（num_runs × MAX_ITER），用于 FHT 统计检验
        "raw_curves":    [list(map(float, c)) for c in curves],
        "raw_fits":      [round(f, 4) for f in fits],
        "raw_accs":      [round(a, 4) for a in accs],
    }


# ==========================================
# 可视化（支持多算法）
# ==========================================

def plot_cross_space(tss_results: dict, sbs_results: dict, save_dir: str = './data') -> None:
    """
    [修改] 绘制 TSS 和 SBS 两个空间的收敛曲线对比图，每个空间展示全部 5 个算法。
    """
    COLORS = {
        'RS':   '#9CA3AF',
        'DBO':  '#3B82F6',
        'PSO':  '#F59E0B',
        'GA':   '#EF4444',
        'QSO':  '#EC4899',
        'SWSO': '#8B5CF6',
        'IDBO': '#10B981',
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    spaces = [
        (tss_results, 'TSS (Topology Search Space, 15,625 archs)'),
        (sbs_results, 'SBS (Size Search Space, 32,768 archs)'),
    ]
    for ax, (results, title) in zip(axes, spaces):
        for algo, result in results.items():
            curves = np.array(result['raw_curves'])
            avg = curves.mean(axis=0)
            std = curves.std(axis=0)
            iters = np.arange(1, len(avg) + 1)
            color = COLORS.get(algo, '#6B7280')
            ax.plot(iters, avg, color=color, linewidth=2, label=algo)
            ax.fill_between(iters, avg - std, avg + std, color=color, alpha=0.12)
        ax.set_xlabel('Iteration', fontsize=11)
        ax.set_ylabel('Fitness', fontsize=11)
        ax.set_title(title, fontsize=10, pad=8)
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(axis='y', linestyle='--', alpha=0.4)

    plt.suptitle('Cross-Space Generalization on NATS-Bench', fontsize=13, y=1.01)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    for fmt in ('png', 'pdf'):
        path = os.path.join(save_dir, f'cross_space_comparison.{fmt}')
        fig.savefig(path, dpi=200, bbox_inches='tight')
        print(f"  📊 已保存：{path}")
    plt.close(fig)


# ==========================================
# LaTeX 表格（5算法 × 2空间）
# ==========================================

def print_latex_table(tss_results: dict, sbs_results: dict) -> None:
    """[修改] 生成含全部 5 个算法的跨空间对比 LaTeX 表格。"""
    algo_order = ['RS', 'DBO', 'PSO', 'GA', 'IDBO']
    print()
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Cross-Space Generalization: All Baselines on NATS-Bench TSS and SBS}")
    print(r"\label{tab:cross_space_full}")
    print(r"\begin{tabular}{llcccc}")
    print(r"\toprule")
    print(r"Space & Algorithm & Fitness (Mean$\pm$Std) & Accuracy (\%, Mean$\pm$Std) & Best Index \\")
    print(r"\midrule")
    for space_name, results in [("TSS", tss_results), ("SBS", sbs_results)]:
        for algo in algo_order:
            if algo not in results:
                continue
            r = results[algo]
            prefix = r"\textbf{" + space_name + "}" if algo == algo_order[0] else ""
            bold_open  = r"\textbf{" if algo == "IDBO" else ""
            bold_close = r"}"        if algo == "IDBO" else ""
            print(f"{prefix if algo == algo_order[0] else ''} & "
                  f"{bold_open}{algo}{bold_close} & "
                  f"{bold_open}{r['fitness_mean']:.4f}$\\pm${r['fitness_std']:.4f}{bold_close} & "
                  f"{bold_open}{r['accuracy_mean']:.2f}$\\pm${r['accuracy_std']:.2f}{bold_close} & "
                  f"{bold_open}{r['best_arch_idx']}{bold_close} \\\\")
        print(r"\midrule")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print()


# ==========================================
# 辅助函数（需在 main 之前定义）
# ==========================================

def run_random_search_single_tss(evaluator) -> tuple:
    """RS on TSS，返回 (curve, pos, fit)。"""
    from baseline import run_random_search_single
    curve, pos, fit, _, _ = run_random_search_single(evaluator, POP_SIZE, MAX_ITER, 6)
    return curve, pos, fit


def _wrap_evo(run_fn, evaluator, dim: int) -> tuple:
    """将 evo_baselines 的 run_pso/run_ga 返回的 3 元组直接透传。"""
    return run_fn(evaluator, pop_size=POP_SIZE, max_iter=MAX_ITER, dim=dim, verbose=False)


# ==========================================
# 主调度
# ==========================================

if __name__ == "__main__":
    os.makedirs('./data', exist_ok=True)

    # ── 算法注册表（TSS 版，dim=6）──
    TSS_ALGOS = {
        'RS':   lambda ev: run_random_search_single_tss(ev),
        'DBO':  lambda ev: run_dbo(ev, pop_size=POP_SIZE, max_iter=MAX_ITER, dim=6),
        'PSO':  lambda ev: _wrap_evo(run_pso,  ev, dim=6),
        'GA':   lambda ev: _wrap_evo(run_ga,   ev, dim=6),
        'QSO':  lambda ev: _wrap_evo(run_qso,  ev, dim=6),
        'SWSO': lambda ev: _wrap_evo(run_swso, ev, dim=6),
        'IDBO': lambda ev: run_idbo(ev, pop_size=POP_SIZE, max_iter=MAX_ITER, dim=6),
    }
    # ── 算法注册表（SBS 版，dim=5）──
    SBS_ALGOS = {
        'RS':   run_rs_sbs,
        'DBO':  run_dbo_sbs,
        'PSO':  run_pso_sbs,
        'GA':   run_ga_sbs,
        'IDBO': lambda ev, verbose=False: run_idbo_sbs(ev, verbose=verbose),
    }

    # ── TSS ──
    print("\n" + "=" * 60)
    print("【1/2】TSS 拓扑搜索空间 —— 7 个算法全量跑")
    print("=" * 60)
    tss_ev      = NATSBenchEvaluator(DATA_PATH)
    tss_results = {}
    for algo, run_fn in TSS_ALGOS.items():
        print(f"\n  ▶ TSS / {algo}")
        tss_results[algo] = _run_space(tss_ev, run_fn, "TSS", algo, NUM_RUNS)

    # ── SBS ──
    print("\n" + "=" * 60)
    print("【2/2】SBS 大小搜索空间 —— 5 个算法全量跑")
    print("=" * 60)
    sbs_results = {}
    if not os.path.exists(SBS_DATA_PATH):
        print(f"\n⚠️  未找到 SBS 数据集路径：{SBS_DATA_PATH}")
        print("   请下载 NATS-sss-v1_0-50262-simple.tar 后解压到 ./data/")
        print("   https://github.com/D-X-Y/NATS-Bench#download")
    else:
        sbs_ev = NATSBenchSBSEvaluator(SBS_DATA_PATH)
        for algo, run_fn in SBS_ALGOS.items():
            print(f"\n  ▶ SBS / {algo}")
            sbs_results[algo] = _run_space(sbs_ev, run_fn, "SBS", algo, NUM_RUNS)

    # ── 汇总打印 ──
    print("\n" + "★" * 60)
    print("📊 跨空间泛化实验汇总")
    print("★" * 60)
    for space_name, results in [("TSS", tss_results), ("SBS", sbs_results)]:
        if not results:
            print(f"\n  [{space_name}] 数据集未就绪，已跳过")
            continue
        print(f"\n  [{space_name}]")
        for algo, r in results.items():
            print(f"    {algo:6s}: Fit={r['fitness_mean']:.4f}±{r['fitness_std']:.4f}  "
                  f"Acc={r['accuracy_mean']:.2f}%±{r['accuracy_std']:.2f}%  "
                  f"BestIdx={r['best_arch_idx']}")

    # ── 可视化 & LaTeX ──
    if tss_results and sbs_results:
        print("\n📊 生成对比图...")
        plot_cross_space(tss_results, sbs_results)
        print("\n📄 LaTeX 表格：")
        print_latex_table(tss_results, sbs_results)

    # ── 保存 JSON ──
    log = {
        "Timestamp":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Dataset":     DATASET,
        "NUM_RUNS":    NUM_RUNS,
        "TSS_Results": tss_results,
        "SBS_Results": sbs_results,
    }
    json_path = './data/cross_space_results.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=4, ensure_ascii=False)
    print(f"\n💾 原始数据已保存：{json_path}")