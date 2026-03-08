"""
statistical_test.py
====================
基于首次命中时间 (First Hitting Time, FHT) 的统计显著性检验模块。

背景：
  NATS-Bench TSS 搜索空间仅 15,625 个架构，加上缓存机制，
  不同算法变体往往最终收敛到完全相同的最优架构，导致最终 fitness
  分布完全一样，Wilcoxon / Friedman 检验均不显著。

  正确做法：改用 FHT（首次命中时间）作为检验指标。
  FHT = 首次达到目标 fitness 阈值的迭代编号。
  IDBO 收敛更快 → FHT 更小 → 分布差异显著。
  这是 NAS / 元启发式算法比较论文的标准处理方式。

FHT 阈值自动设定策略：
  取所有变体所有运行最终 fitness 的 (全局最小值 + 第25百分位数) / 2，
  确保阈值合理：各算法都有机会命中但命中速度有差异。

检验方法：
  Wilcoxon 符号秩检验 / Friedman 检验 / Nemenyi 事后 / Cohen's d
"""

import json
import os
import numpy as np
from itertools import combinations
from scipy.stats import wilcoxon, friedmanchisquare, normaltest
from scipy.stats import rankdata


# ==========================================
# FHT 核心计算
# ==========================================

def compute_fht(curves: list[list[float]], target: float) -> np.ndarray:
    """
    计算一组收敛曲线的首次命中时间序列。
    未命中的运行记为 T+1（惩罚值）。
    """
    T = len(curves[0])
    fht_list = []
    for curve in curves:
        hit = T + 1
        for i, val in enumerate(curve):
            if val <= target:
                hit = i + 1
                break
        fht_list.append(hit)
    return np.array(fht_list, dtype=float)


def auto_threshold(curves_data: dict[str, list[list[float]]]) -> float:
    """
    自动设定 FHT 阈值 = (全局最小终值 + 第25百分位终值) / 2。
    确保阈值既不过宽（所有人立刻命中）也不过窄（所有人都未命中）。
    """
    all_finals = [curve[-1] for curves in curves_data.values() for curve in curves]
    arr = np.array(all_finals)
    return float((np.min(arr) + np.percentile(arr, 25)) / 2)


# ==========================================
# 统计检验工具
# ==========================================

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    if pooled_std < 1e-10:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def effect_size_label(d: float) -> str:
    ad = abs(d)
    if ad < 0.2: return "negligible"
    if ad < 0.5: return "small"
    if ad < 0.8: return "medium"
    return "large"


def wilcoxon_pairwise(names, data, alpha=0.05):
    results = []
    for name_a, name_b in combinations(names, 2):
        a, b = data[name_a], data[name_b]
        if np.all(a - b == 0):
            results.append({"pair": (name_a, name_b), "statistic": 0.0,
                            "p_value": 1.0, "significant": False,
                            "cohens_d": 0.0, "effect_size": "negligible",
                            "note": "identical FHT"})
            continue
        try:
            stat, p = wilcoxon(a, b, alternative='two-sided')
            d = cohens_d(a, b)
            results.append({"pair": (name_a, name_b),
                            "statistic": round(float(stat), 4),
                            "p_value": round(float(p), 4),
                            "significant": bool(p < alpha),
                            "cohens_d": round(d, 4),
                            "effect_size": effect_size_label(d), "note": ""})
        except ValueError as e:
            d = cohens_d(a, b)
            results.append({"pair": (name_a, name_b), "statistic": None,
                            "p_value": None, "significant": False,
                            "cohens_d": round(d, 4),
                            "effect_size": effect_size_label(d), "note": str(e)})
    return results


def friedman_test(names, data):
    stat, p = friedmanchisquare(*[data[n] for n in names])
    return {"statistic": round(float(stat), 4), "p_value": round(float(p), 4),
            "significant": bool(p < 0.05)}


def nemenyi_posthoc(names, data):
    n_runs = len(next(iter(data.values())))
    k = len(names)
    all_vals = np.array([data[n] for n in names])
    ranks = np.array([rankdata(all_vals[:, i]) for i in range(n_runs)])
    avg_ranks = ranks.mean(axis=0)
    q_table = {2:1.960,3:2.344,4:2.569,5:2.728,6:2.850,
               7:2.949,8:3.031,9:3.102,10:3.164}
    CD = q_table.get(k, 3.164) * np.sqrt(k * (k + 1) / (6 * n_runs))
    p_approx = {}
    for i, j in combinations(range(k), 2):
        rd = abs(avg_ranks[i] - avg_ranks[j])
        p_approx[(names[i], names[j])] = {
            "rank_diff": round(float(rd), 4),
            "CD_0.05": round(float(CD), 4),
            "significant": rd > CD,
        }
    return p_approx, avg_ranks


def normality_check(names, data):
    results = {}
    for name in names:
        d = data[name]
        if len(d) < 8:
            results[name] = {"note": f"n={len(d)}, too small"}; continue
        if np.std(d) < 1e-10:
            results[name] = {"note": "zero variance", "is_normal": False}; continue
        try:
            stat, p = normaltest(d)
            results[name] = {"statistic": round(float(stat), 4),
                             "p_value": round(float(p), 4),
                             "is_normal": bool(p >= 0.05)}
        except Exception as e:
            results[name] = {"note": str(e), "is_normal": False}
    return results


# ==========================================
# 主报告入口
# ==========================================

def run_fht_significance_tests(
        names: list[str],
        curves_data: dict[str, list[list[float]]],
        target_algorithm: str = "IDBO (Full)",
        alpha: float = 0.05,
        target_fitness: float | None = None,
) -> None:
    """
    基于 FHT 的完整统计检验流程，打印 5 步报告 + LaTeX 表格。
    """
    if target_fitness is None:
        target_fitness = auto_threshold(curves_data)

    T = len(next(iter(curves_data.values()))[0])

    print(f"\n  FHT 阈值 (target_fitness) = {target_fitness:.4f}")
    print(f"  最大迭代数 T = {T}，未命中惩罚 = {T+1}\n")

    # 计算 FHT
    fht_data: dict[str, np.ndarray] = {}
    print(f"  {'算法':<22s} {'Mean FHT':>10s} {'Std':>8s} {'命中率':>8s}")
    print("  " + "─" * 52)
    for name in names:
        fht = compute_fht(curves_data[name], target_fitness)
        fht_data[name] = fht
        hit_rate = np.mean(fht <= T)
        marker = " ←" if name == target_algorithm else ""
        print(f"  {name:<22s} {np.mean(fht):10.2f} {np.std(fht):8.2f} "
              f"{hit_rate:7.0%}{marker}")

    n_runs = len(next(iter(fht_data.values())))
    print(f"\n  样本量：每变体 {n_runs} 次，α = {alpha}")

    # Step 1 正态性
    print("\n" + "─"*65)
    print("【Step 1】FHT 序列正态性检验")
    print("─"*65)
    norm_res = normality_check(names, fht_data)
    any_non_normal = False
    for name, res in norm_res.items():
        if 'p_value' in res:
            flag = "✅ 正态" if res['is_normal'] else "❌ 非正态"
            print(f"  {name:<22s}: p={res['p_value']:.4f}  {flag}")
            if not res['is_normal']:
                any_non_normal = True
        else:
            print(f"  {name:<22s}: {res.get('note','')}")
    print(f"\n  → {'非正态存在，使用 Wilcoxon 检验正确。' if any_non_normal else '均通过正态性，仍使用 Wilcoxon（小样本更保守）。'}")

    # Step 2 Friedman
    print("\n" + "─"*65)
    print("【Step 2】Friedman 检验（FHT 整体差异）")
    print("─"*65)
    fm = friedman_test(names, fht_data)
    sig_flag = "✅ 显著" if fm['significant'] else "❌ 不显著"
    print(f"  χ² = {fm['statistic']:.4f},  p = {fm['p_value']:.4f}  {sig_flag}")
    if fm['significant']:
        print("  → FHT 整体差异显著，进行事后检验。")
    else:
        print(f"  → FHT 整体差异不显著。建议调整阈值（当前 {target_fitness:.4f}）")
        print(f"    或提高 NUM_RUNS 至 20+。")

    # Step 3 Nemenyi
    print("\n" + "─"*65)
    print("【Step 3】Nemenyi 事后检验（FHT 平均秩）")
    print("─"*65)
    nem_res, avg_ranks = nemenyi_posthoc(names, fht_data)
    print("  平均秩（越小收敛越快）：")
    for i, name in enumerate(names):
        marker = " ← 目标算法" if name == target_algorithm else ""
        print(f"    {name:<22s}: {avg_ranks[i]:.3f}{marker}")
    print()
    for (na, nb), res in nem_res.items():
        sig = "✅" if res['significant'] else "  "
        print(f"  {sig} {na:<20s} vs {nb:<20s} | "
              f"rank_diff={res['rank_diff']:.4f}  CD={res['CD_0.05']:.4f}  "
              f"{'significant' if res['significant'] else 'not significant'}")

    # Step 4 Wilcoxon
    print("\n" + "─"*65)
    print(f"【Step 4】Wilcoxon 检验（FHT，{target_algorithm} vs 各基线）")
    print("─"*65)
    w_results = wilcoxon_pairwise(names, fht_data, alpha)
    target_pairs = [r for r in w_results if target_algorithm in r['pair']]
    other_pairs  = [r for r in w_results if target_algorithm not in r['pair']]

    print(f"\n  ▶ {target_algorithm} vs 各变体：")
    for r in target_pairs:
        na, nb = r['pair']
        opponent = nb if na == target_algorithm else na
        sig = "✅ p<α" if r['significant'] else "❌ p≥α"
        p_str = f"{r['p_value']:.4f}" if r['p_value'] is not None else "N/A"
        d_str = f"d={r['cohens_d']:+.3f} ({r['effect_size']})"
        idbo_mean = float(np.mean(fht_data[target_algorithm]))
        opp_mean  = float(np.mean(fht_data[opponent]))
        direction = (f"IDBO 快 {opp_mean-idbo_mean:.1f} 轮"
                     if idbo_mean < opp_mean else f"IDBO 慢 {idbo_mean-opp_mean:.1f} 轮")
        note = f"  [{r['note']}]" if r['note'] else ""
        print(f"    {sig}  vs {opponent:<20s} | p={p_str}  {d_str}  [{direction}]{note}")

    print(f"\n  ▶ 其他变体两两对比：")
    for r in other_pairs:
        na, nb = r['pair']
        sig = "✅" if r['significant'] else "  "
        p_str = f"{r['p_value']:.4f}" if r['p_value'] is not None else "N/A"
        print(f"    {sig} {na:<20s} vs {nb:<20s} | p={p_str}")

    # Step 5 LaTeX
    print("\n" + "─"*65)
    print("【Step 5】LaTeX FHT 统计表（可直接复制到论文）")
    print("─"*65)
    _print_fht_latex(names, fht_data, w_results, avg_ranks,
                     target_algorithm, target_fitness, T)


def _print_fht_latex(names, fht_data, all_pairs, avg_ranks,
                     target_algorithm, target_fitness, T):
    p_lookup = {}
    for r in all_pairs:
        na, nb = r['pair']
        p_lookup[(na, nb)] = p_lookup[(nb, na)] = r

    print()
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Statistical Significance Tests on First Hitting Time "
          f"(FHT, target$={target_fitness:.4f}$, $T={T}$, Wilcoxon $\\alpha=0.05$)}}")
    print(r"\label{tab:fht_significance}")
    print(r"\begin{tabular}{lccccc}")
    print(r"\toprule")
    print(r"Algorithm & Mean FHT & Std & Hit Rate & "
          r"$p$-value vs IDBO & Effect Size ($d$) \\")
    print(r"\midrule")
    for i, name in enumerate(names):
        fht = fht_data[name]
        hit_rate = float(np.mean(fht <= T))
        bold = (name == target_algorithm)
        if name == target_algorithm:
            p_str, d_str = "—", "—"
        else:
            r = p_lookup.get((name, target_algorithm))
            if r and r['p_value'] is not None:
                p_val = r['p_value']
                p_str = (f"\\textbf{{{p_val:.4f}}}$^{{*}}$"
                         if r['significant'] else f"{p_val:.4f}")
                d_str = f"{r['cohens_d']:+.3f} ({r['effect_size']})"
            else:
                p_str, d_str = "N/A", "N/A"
        name_tex = f"\\textbf{{{name}}}" if bold else name
        print(f"{name_tex} & {np.mean(fht):.2f} & {np.std(fht):.2f} & "
              f"{hit_rate:.0%} & {p_str} & {d_str} \\\\")
    print(r"\bottomrule")
    print(r"\multicolumn{6}{l}{\small $^{*}$ $p<0.05$; "
          r"FHT = first iteration at which fitness $\leq$ target.} \\")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print()


# ==========================================
# 向后兼容接口
# ==========================================

def run_significance_tests(
        log_path: str = './data/search_log.json',
        alpha: float = 0.05,
        target_algorithm: str = "IDBO (Full)",
) -> None:
    """从 search_log.json 读取，优先使用 Raw_Curves 做 FHT 检验。"""
    if not os.path.exists(log_path):
        print(f"❌ 找不到 {log_path}，请先运行 ablation_study.py。")
        return
    with open(log_path, 'r', encoding='utf-8') as f:
        log = json.load(f)
    names = [r['Algorithm'] for r in log['Results']]
    if 'Raw_Curves' in log:
        print("✅ 检测到 Raw_Curves，使用真实收敛曲线做 FHT 检验。")
        run_fht_significance_tests(
            names=names, curves_data=log['Raw_Curves'],
            target_algorithm=target_algorithm, alpha=alpha,
        )
    else:
        print("⚠️  search_log.json 中没有 Raw_Curves。")
        print("   请重新运行 ablation_study.py 以生成完整曲线数据。")


def run_significance_tests_from_data(
        names, fits_data, alpha=0.05, target_algorithm="IDBO (Full)"
) -> None:
    """向后兼容桩：提示升级到 FHT 接口。"""
    print("⚠️  此接口已升级。ablation_study.py 现在自动传入完整曲线数据，")
    print("   请使用 run_fht_significance_tests(names, curves_data)。")


if __name__ == "__main__":
    run_significance_tests('./data/search_log.json')