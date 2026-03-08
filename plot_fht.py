"""
plot_fht.py
============
FHT（首次命中时间）可视化模块。

自动从 ./data/search_log.json 读取 Raw_Curves，
根据 Friedman 检验结果自动决定输出内容：
  - 始终生成：FHT 箱线图
  - Friedman p < 0.05：额外生成 Nemenyi CD 图

运行：
  python plot_fht.py

输出：
  output/fht_boxplot.png / .pdf
  output/fht_cd_diagram.png / .pdf（Friedman 显著时）
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from itertools import combinations
from scipy.stats import friedmanchisquare, rankdata


# ==========================================
# 配置
# ==========================================

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif']  = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['font.size']   = 11
plt.rcParams['axes.linewidth'] = 1.2

LOG_PATH   = './data/search_log.json'
OUTPUT_DIR = './output'

# 各变体颜色（与消融表格配色保持一致）
VARIANT_COLORS = {
    'Standard DBO': '#6B7280',
    'DBO + Tent':   '#F59E0B',
    'DBO + Weight': '#3B82F6',
    'DBO + OBL':    '#10B981',
    'IDBO (Full)':  '#EF4444',
}


# ==========================================
# FHT 计算（与 statistical_test.py 保持一致）
# ==========================================

def compute_fht(curves: list[list[float]], target: float) -> np.ndarray:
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


def auto_threshold(curves_data: dict) -> float:
    all_finals = [curve[-1] for curves in curves_data.values() for curve in curves]
    arr = np.array(all_finals)
    return float((np.min(arr) + np.percentile(arr, 25)) / 2)


# ==========================================
# 图1：FHT 箱线图
# ==========================================

def plot_fht_boxplot(
    names: list[str],
    fht_data: dict[str, np.ndarray],
    target_fitness: float,
    T: int,
    save_dir: str = OUTPUT_DIR,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    plot_data  = [fht_data[n] for n in names]
    colors     = [VARIANT_COLORS.get(n, '#94A3B8') for n in names]

    bp = ax.boxplot(
        plot_data,
        patch_artist=True,
        notch=False,
        widths=0.5,
        medianprops=dict(color='black', linewidth=2),
        whiskerprops=dict(linewidth=1.5),
        capprops=dict(linewidth=1.5),
        flierprops=dict(marker='o', markersize=4, alpha=0.6),
    )

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    for i, (name, fht) in enumerate(zip(names, plot_data)):
        mean_val = np.mean(fht)
        ax.plot(i + 1, mean_val, marker='D', color='black',
                markersize=5, zorder=5, label='Mean' if i == 0 else '')

    # 标注 IDBO Full
    idbo_idx = names.index('IDBO (Full)') + 1 if 'IDBO (Full)' in names else None
    if idbo_idx:
        ax.get_xticklabels()
        ax.axvline(idbo_idx, color='#EF4444', linestyle='--', alpha=0.3, linewidth=1)

    # T+1 惩罚线
    ax.axhline(T + 1, color='gray', linestyle=':', linewidth=1, alpha=0.7,
               label=f'Penalty (T+1={T+1})')

    short_names = [n.replace('Standard ', 'Std.\n').replace('DBO + ', '+').replace(' (Full)', '\n(Full)')
                   for n in names]
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(short_names, fontsize=10)
    ax.set_ylabel('First Hitting Time (iterations)', fontsize=11)
    ax.set_title(
        f'FHT Distribution per Variant\n'
        f'(target fitness = {target_fitness:.4f}, T = {T})',
        fontsize=12, fontweight='bold', pad=10,
    )
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    legend_patches = [
        mpatches.Patch(facecolor=VARIANT_COLORS.get(n, '#94A3B8'), alpha=0.75, label=n)
        for n in names
    ]
    legend_patches.append(
        plt.Line2D([0], [0], marker='D', color='black', markersize=5,
                   linestyle='None', label='Mean')
    )
    ax.legend(handles=legend_patches, loc='upper right', fontsize=8.5,
              framealpha=0.9, ncol=2)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    for fmt in ('png', 'pdf'):
        path = os.path.join(save_dir, f'fht_boxplot.{fmt}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f'  📊 已保存：{path}')
    plt.close(fig)


# ==========================================
# 图2：Nemenyi CD 图（仅 Friedman p<0.05 时调用）
# ==========================================

def plot_cd_diagram(
    names: list[str],
    fht_data: dict[str, np.ndarray],
    alpha: float = 0.05,
    save_dir: str = OUTPUT_DIR,
) -> None:
    """
    Nemenyi Critical Difference Diagram。
    横轴为平均秩（越小越好，从左到右递增）。
    用粗横线连接平均秩差 < CD 的算法组（无显著差异）。
    """
    n_runs = len(next(iter(fht_data.values())))
    k      = len(names)

    # 计算平均秩
    all_vals = np.array([fht_data[n] for n in names])
    ranks    = np.array([rankdata(all_vals[:, i]) for i in range(n_runs)])
    avg_ranks = ranks.mean(axis=0)

    # Nemenyi CD
    q_table  = {2:1.960, 3:2.344, 4:2.569, 5:2.728,
                6:2.850, 7:2.949, 8:3.031, 9:3.102, 10:3.164}
    q_alpha  = q_table.get(k, 3.164)
    CD       = q_alpha * np.sqrt(k * (k + 1) / (6 * n_runs))

    # 按平均秩排序（从小到大，即从左到右）
    order      = np.argsort(avg_ranks)
    names_ord  = [names[i] for i in order]
    ranks_ord  = avg_ranks[order]

    # 找出无显著差异的组（rank_diff < CD）
    no_diff_groups = []
    for i in range(k):
        for j in range(i + 1, k):
            if abs(ranks_ord[i] - ranks_ord[j]) < CD:
                no_diff_groups.append((i, j))

    # 合并相邻的无差异对为连续组
    def merge_groups(pairs, k):
        adj = {i: set() for i in range(k)}
        for a, b in pairs:
            adj[a].add(b); adj[b].add(a)
        visited, groups = set(), []
        for start in range(k):
            if start in visited: continue
            # 仅连续区间作为一条横线
            group = [start]
            cur = start
            while True:
                nexts = [x for x in adj[cur] if x == cur + 1 and x not in visited]
                if not nexts: break
                cur = nexts[0]
                group.append(cur)
            if len(group) > 1:
                groups.append(group)
                visited.update(group)
        return groups

    groups = merge_groups(no_diff_groups, k)

    # ── 绘图 ──
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=300)
    ax.set_xlim(ranks_ord[0] - 0.3, ranks_ord[-1] + 0.3)
    ax.set_ylim(-1.2, 1.5)
    ax.axis('off')

    y_axis = 0.0   # 主横轴 y 坐标

    # 主轴线
    ax.annotate('', xy=(ranks_ord[-1] + 0.2, y_axis),
                xytext=(ranks_ord[0] - 0.2, y_axis),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

    # 各算法竖线 + 标签
    label_y_up   = 0.6
    label_y_down = -0.6
    for idx, (name, rank) in enumerate(zip(names_ord, ranks_ord)):
        is_idbo = 'IDBO' in name and 'Full' in name
        color   = '#EF4444' if is_idbo else 'black'
        lw      = 2.0 if is_idbo else 1.2

        ax.plot([rank, rank], [y_axis, label_y_up if idx % 2 == 0 else label_y_down],
                color=color, lw=lw)

        label_y = label_y_up + 0.15 if idx % 2 == 0 else label_y_down - 0.25
        short   = name.replace('Standard ', 'Std.').replace(' (Full)', '*')
        ax.text(rank, label_y, f'{short}\n({rank:.2f})',
                ha='center', va='bottom' if idx % 2 == 0 else 'top',
                fontsize=8.5, color=color,
                fontweight='bold' if is_idbo else 'normal')

    # 无显著差异横线
    bar_y_levels = np.linspace(-0.35, -0.15, max(len(groups), 1))
    for g_idx, group in enumerate(groups):
        y_bar = bar_y_levels[g_idx % len(bar_y_levels)]
        x_left  = ranks_ord[group[0]]
        x_right = ranks_ord[group[-1]]
        ax.plot([x_left, x_right], [y_bar, y_bar],
                color='#1D4ED8', lw=3.5, solid_capstyle='round')

    # CD 注释
    ax.text(
        (ranks_ord[0] + ranks_ord[-1]) / 2, -0.95,
        f'CD = {CD:.3f}  (Nemenyi, α={alpha}, n={n_runs})\n'
        f'Blue bars connect algorithms with no significant difference',
        ha='center', fontsize=8, color='#374151',
        style='italic',
    )

    ax.set_title(
        'Critical Difference Diagram (FHT, Nemenyi post-hoc test)',
        fontsize=12, fontweight='bold', pad=12,
    )

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    for fmt in ('png', 'pdf'):
        path = os.path.join(save_dir, f'fht_cd_diagram.{fmt}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f'  📊 已保存：{path}')
    plt.close(fig)


# ==========================================
# 主调度
# ==========================================

if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 读取数据
    if not os.path.exists(LOG_PATH):
        print(f'❌ 找不到 {LOG_PATH}，请先运行 ablation_study.py。')
        exit(1)

    with open(LOG_PATH, 'r', encoding='utf-8') as f:
        log = json.load(f)

    if 'Raw_Curves' not in log:
        print('❌ search_log.json 中没有 Raw_Curves，请重新运行 ablation_study.py。')
        exit(1)

    names       = [r['Algorithm'] for r in log['Results']]
    curves_data = log['Raw_Curves']
    T           = len(next(iter(curves_data.values()))[0])

    # 自动计算 FHT 阈值
    target = auto_threshold(curves_data)
    print(f'FHT 阈值自动设定为：{target:.4f}')
    print(f'最大迭代数 T = {T}，未命中惩罚 = {T + 1}\n')

    # 计算各变体 FHT
    fht_data: dict[str, np.ndarray] = {}
    print(f"{'变体':<22s} {'Mean FHT':>10s} {'Std':>8s} {'命中率':>8s}")
    print('─' * 52)
    for name in names:
        fht = compute_fht(curves_data[name], target)
        fht_data[name] = fht
        hit_rate = np.mean(fht <= T)
        marker = ' ←' if 'IDBO' in name and 'Full' in name else ''
        print(f'{name:<22s} {np.mean(fht):10.2f} {np.std(fht):8.2f} {hit_rate:7.0%}{marker}')

    # Friedman 检验决定是否画 CD 图
    groups = [fht_data[n] for n in names]
    fm_stat, fm_p = friedmanchisquare(*groups)
    print(f'\nFriedman 检验：χ² = {fm_stat:.4f},  p = {fm_p:.4f}')

    # 图1：箱线图（始终生成）
    print('\n📊 生成 FHT 箱线图...')
    plot_fht_boxplot(names, fht_data, target, T)

    # 图2：CD 图（仅 Friedman 显著时生成）
    if fm_p < 0.05:
        print('\n✅ Friedman p < 0.05，生成 CD 图...')
        plot_cd_diagram(names, fht_data)
    else:
        print(f'\n⚠️  Friedman p = {fm_p:.4f} ≥ 0.05，跳过 CD 图。')
        print('   论文中使用箱线图展示分布差异，并说明小搜索空间的固有局限。')

    print('\n✅ 完成！')
