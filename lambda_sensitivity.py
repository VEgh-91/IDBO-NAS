"""
lambda_sensitivity.py
======================
惩罚系数 λ 敏感性实验。

实验设计：
  固定 IDBO 算法（满血版），在一组候选 λ 值下分别运行 NUM_RUNS 次，
  统计每个 λ 对应的 Fitness / 验证精度 / 参数量的均值与标准差，
  分析算法对 λ 的敏感程度，为论文中 λ 的取值提供实验依据。

运行方式：
  python lambda_sensitivity.py

输出：
  - 控制台打印完整统计表
  - ./data/lambda_sensitivity.json   原始数据存档
  - ./data/lambda_sensitivity.png    精度–参数量权衡折线图（双纵轴）
  - 控制台打印 LaTeX 表格（可直接粘贴论文）
"""

import numpy as np
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use('Agg')   # 无 GUI 环境下使用非交互后端
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from nas_evaluator import NATSBenchEvaluator
from optimizers import run_idbo
from config import POP_SIZE, MAX_ITER, DIM, DATA_PATH, NUM_RUNS


# ==========================================
# 实验配置
# ==========================================

# 候选 λ 值：跨越 3 个数量级，覆盖"只关注精度"到"强烈惩罚参数量"的完整范围
LAMBDA_CANDIDATES = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5]

# 论文中使用的基准 λ（来自 config.py），用于在图中标注
from config import PENALTY_LAMBDA as BASELINE_LAMBDA


# ==========================================
# 单 λ 多次运行
# ==========================================

def run_single_lambda(
    evaluator: NATSBenchEvaluator,
    lam: float,
    num_runs: int = NUM_RUNS,
    seed_offset: int = 0,
) -> dict:
    """
    在给定 λ 下独立运行 IDBO num_runs 次，返回汇总统计。

    参数：
        evaluator  : 评估器实例（set_lambda 会清空其缓存）
        lam        : 当前测试的 λ 值
        num_runs   : 独立运行次数
        seed_offset: 随机种子偏移，保证不同 λ 的同轮次使用相同初始种群
    """
    evaluator.set_lambda(lam)   # 切换 λ，自动清空缓存

    fits, accs, params_list = [], [], []
    best_fit = float('inf')
    best_pos = None

    for run in range(num_runs):
        np.random.seed(seed_offset + run)   # 同轮次各 λ 共享相同种子
        curve, pos, fit = run_idbo(evaluator, verbose=False)

        # 重新查询该位置对应的原始精度和参数量（不受 λ 影响的真实指标）
        # 注意：get_fitness 返回的 fitness 已包含 λ 惩罚，需分离出 acc 和 params
        _, acc, params = evaluator.get_fitness(pos)

        fits.append(fit)
        accs.append(acc)
        params_list.append(params)

        if fit < best_fit:
            best_fit = fit
            best_pos = pos.copy()

        print(f"    Run {run + 1}/{num_runs}: fitness={fit:.4f}  acc={acc:.2f}%  params={params:.4f}MB")

    best_arch = evaluator.continuous_to_discrete_mapping(best_pos)
    best_index = int(evaluator.api.query_index_by_arch(best_arch))

    return {
        "lambda": lam,
        "fitness_mean":  round(float(np.mean(fits)),  4),
        "fitness_std":   round(float(np.std(fits)),   4),
        "accuracy_mean": round(float(np.mean(accs)),  2),
        "accuracy_std":  round(float(np.std(accs)),   2),
        "params_mean":   round(float(np.mean(params_list)), 4),
        "params_std":    round(float(np.std(params_list)),  4),
        "best_fitness":  round(best_fit, 4),
        "best_arch_str": best_arch,
        "best_arch_idx": best_index,
        "raw_fits":      [round(f, 4) for f in fits],
        "raw_accs":      [round(a, 2) for a in accs],
        "raw_params":    [round(p, 4) for p in params_list],
    }


# ==========================================
# 可视化：双纵轴折线图
# ==========================================

def plot_lambda_sensitivity(results: list[dict], save_dir: str = './data') -> str:
    """
    绘制 λ 敏感性分析图（双纵轴）：
      左轴：验证精度均值 ± 标准差（越高越好）
      右轴：参数量均值 ± 标准差（越低越好）
    基准 λ 用竖虚线标注。
    """
    lambdas    = [r['lambda'] for r in results]
    acc_means  = [r['accuracy_mean'] for r in results]
    acc_stds   = [r['accuracy_std']  for r in results]
    par_means  = [r['params_mean']   for r in results]
    par_stds   = [r['params_std']    for r in results]

    x = np.arange(len(lambdas))
    x_labels = [str(l) for l in lambdas]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax2 = ax1.twinx()

    # --- 精度曲线（左轴，蓝色）---
    color_acc = '#2563EB'
    ax1.errorbar(
        x, acc_means, yerr=acc_stds,
        color=color_acc, marker='o', linewidth=2, markersize=6,
        capsize=4, capthick=1.5, label='Validation Accuracy (%)',
        zorder=3,
    )
    ax1.set_ylabel('Validation Accuracy (%)', color=color_acc, fontsize=11)
    ax1.tick_params(axis='y', labelcolor=color_acc)
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    # --- 参数量曲线（右轴，橙色）---
    color_par = '#D97706'
    ax2.errorbar(
        x, par_means, yerr=par_stds,
        color=color_par, marker='s', linewidth=2, markersize=6,
        capsize=4, capthick=1.5, linestyle='--', label='Params (MB)',
        zorder=3,
    )
    ax2.set_ylabel('Parameters (MB)', color=color_par, fontsize=11)
    ax2.tick_params(axis='y', labelcolor=color_par)

    # --- 基准 λ 标注 ---
    if BASELINE_LAMBDA in lambdas:
        bx = lambdas.index(BASELINE_LAMBDA)
        ax1.axvline(x=bx, color='gray', linestyle=':', linewidth=1.5,
                    label=f'Baseline λ={BASELINE_LAMBDA}')

    # --- 坐标轴与图例 ---
    ax1.set_xlabel('Penalty Coefficient λ', fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9)
    ax1.set_title('Sensitivity Analysis of Penalty Coefficient λ', fontsize=12, pad=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    # 合并两轴图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc='lower left', fontsize=9, framealpha=0.85)

    plt.tight_layout()

    png_path = os.path.join(save_dir, 'lambda_sensitivity.png')
    pdf_path = os.path.join(save_dir, 'lambda_sensitivity.pdf')
    fig.savefig(png_path, dpi=200, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)

    print(f"  📊 图表已保存：{png_path}")
    print(f"  📊 图表已保存：{pdf_path}")
    return png_path


# ==========================================
# LaTeX 表格生成
# ==========================================

def print_latex_table(results: list[dict]) -> None:
    """打印可直接粘贴进论文的 LaTeX 三线表"""
    print()
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Effect of Penalty Coefficient $\lambda$ on IDBO Search Results}")
    print(r"\label{tab:lambda_sensitivity}")
    print(r"\begin{tabular}{ccccc}")
    print(r"\toprule")
    print(r"$\lambda$ & Fitness (Mean$\pm$Std) & Accuracy (\%, Mean$\pm$Std) "
          r"& Params (MB) & Best Arch Index \\")
    print(r"\midrule")

    # 找出精度最高的行，加粗
    best_acc_lam = max(results, key=lambda r: r['accuracy_mean'])['lambda']

    for r in results:
        bold = (r['lambda'] == best_acc_lam)
        is_baseline = (r['lambda'] == BASELINE_LAMBDA)
        lam_str = f"{r['lambda']}"
        if is_baseline:
            lam_str = r"\underline{" + lam_str + r"}"  # 下划线标注基准值
        if bold:
            row = (
                f"{lam_str} & "
                f"\\textbf{{{r['fitness_mean']:.4f}$\\pm${r['fitness_std']:.4f}}} & "
                f"\\textbf{{{r['accuracy_mean']:.2f}$\\pm${r['accuracy_std']:.2f}}} & "
                f"\\textbf{{{r['params_mean']:.4f}}} & "
                f"\\textbf{{{r['best_arch_idx']}}} \\\\"
            )
        else:
            row = (
                f"{lam_str} & "
                f"{r['fitness_mean']:.4f}$\\pm${r['fitness_std']:.4f} & "
                f"{r['accuracy_mean']:.2f}$\\pm${r['accuracy_std']:.2f} & "
                f"{r['params_mean']:.4f} & "
                f"{r['best_arch_idx']} \\\\"
            )
        print(row)

    print(r"\bottomrule")
    print(r"\multicolumn{5}{l}{\small Underline: baseline $\lambda$ used in main experiments. "
          r"Bold: best validation accuracy.} \\")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print()


# ==========================================
# 敏感性量化：稳定性指数
# ==========================================

def sensitivity_analysis(results: list[dict]) -> None:
    """
    计算并打印两个量化指标，供论文"超参数分析"小节引用：

    1. 精度变异系数 CV = std / mean：CV < 0.01 可声明"对 λ 不敏感"
    2. 精度极差 = max_acc - min_acc：极差 < 0.5% 属于可接受波动范围
    3. 参数量单调性检验：λ 增大时参数量是否单调下降（符合理论预期）
    """
    accs   = np.array([r['accuracy_mean']  for r in results])
    params = np.array([r['params_mean']    for r in results])
    lams   = np.array([r['lambda']         for r in results])

    cv_acc    = float(np.std(accs) / np.mean(accs)) if np.mean(accs) > 0 else 0.0
    range_acc = float(accs.max() - accs.min())
    range_par = float(params.max() - params.min())

    # 检验参数量是否随 λ 单调递减（排除 λ=0 的特殊情况）
    nonzero_mask = lams > 0
    par_nonzero  = params[nonzero_mask]
    lam_nonzero  = lams[nonzero_mask]
    is_monotone  = bool(np.all(np.diff(par_nonzero[np.argsort(lam_nonzero)]) <= 0))

    print("\n" + "─" * 55)
    print("📐 敏感性量化指标：")
    print("─" * 55)
    print(f"  精度变异系数 (CV)     : {cv_acc:.4f}  "
          f"{'✅ 不敏感 (CV<0.01)' if cv_acc < 0.01 else '⚠️  存在波动 (CV≥0.01)'}")
    print(f"  精度极差 (max-min)    : {range_acc:.4f}%  "
          f"{'✅ 可接受 (<0.5%)' if range_acc < 0.5 else '⚠️  波动较大 (≥0.5%)'}")
    print(f"  参数量极差            : {range_par:.4f} MB")
    print(f"  参数量随 λ 单调递减   : {'✅ 是（符合理论预期）' if is_monotone else '❌ 否（需分析原因）'}")

    # 给出推荐 λ 范围（精度下降不超过 0.2% 的区间）
    best_acc = accs.max()
    robust_lams = [r['lambda'] for r in results
                   if best_acc - r['accuracy_mean'] <= 0.2]
    print(f"\n  推荐稳健 λ 区间（精度损失 ≤ 0.2%）: {robust_lams}")
    print("─" * 55)


# ==========================================
# 主调度
# ==========================================

if __name__ == "__main__":
    evaluator = NATSBenchEvaluator(DATA_PATH)
    os.makedirs('./data', exist_ok=True)

    print(f"\n🔬 开始 λ 敏感性实验")
    print(f"   候选 λ 值 : {LAMBDA_CANDIDATES}")
    print(f"   每个 λ 运行: {NUM_RUNS} 次独立实验")
    print(f"   基准 λ    : {BASELINE_LAMBDA}（来自 config.py）\n")

    all_results = []

    for idx, lam in enumerate(LAMBDA_CANDIDATES):
        marker = " ← 基准值" if lam == BASELINE_LAMBDA else ""
        print(f"\n{'─' * 55}")
        print(f"▶ λ = {lam}{marker}  [{idx + 1}/{len(LAMBDA_CANDIDATES)}]")
        print(f"{'─' * 55}")

        result = run_single_lambda(
            evaluator,
            lam=lam,
            num_runs=NUM_RUNS,
            seed_offset=0,      # 所有 λ 同轮次使用相同种子，保证对照公平
        )
        all_results.append(result)

        print(f"  => 精度: {result['accuracy_mean']:.2f}% ± {result['accuracy_std']:.2f}%  "
              f"| 参数量: {result['params_mean']:.4f} ± {result['params_std']:.4f} MB  "
              f"| 最优架构 Index: {result['best_arch_idx']}")

    # --- 恢复 evaluator 为基准 λ ---
    evaluator.set_lambda(BASELINE_LAMBDA)

    # --- 量化敏感性指标 ---
    sensitivity_analysis(all_results)

    # --- 可视化 ---
    print("\n📊 生成可视化图表...")
    plot_lambda_sensitivity(all_results, save_dir='./data')

    # --- LaTeX 表格 ---
    print("\n" + "=" * 55)
    print("📄 LaTeX 表格（可直接复制到论文）：")
    print("=" * 55)
    print_latex_table(all_results)

    # --- 保存 JSON ---
    log = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Dataset": evaluator.dataset,
        "Population_Size": POP_SIZE,
        "Max_Iterations": MAX_ITER,
        "Runs_Per_Lambda": NUM_RUNS,
        "Baseline_Lambda": BASELINE_LAMBDA,
        "Lambda_Candidates": LAMBDA_CANDIDATES,
        "Results": all_results,
    }
    json_path = './data/lambda_sensitivity.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=4, ensure_ascii=False)

    print(f"💾 原始数据已保存至: {json_path}")

    # --- 缓存统计 ---
    stats = evaluator.cache_stats()
    print(f"📦 缓存命中率: {stats['hit_rate']}  "
          f"(查询 {stats['total_queries']} 次，唯一架构 {stats['unique_archs_evaluated']} 个)\n")
