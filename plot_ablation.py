"""
plot_ablation.py
=================
消融实验柱状图。

从 ./data/search_log.json 读取 Results 字段，
绘制带误差棒的分组柱状图：
  - 主图：Mean Fitness（越低越好），误差棒为 ±Std
  - 副图：Mean Accuracy（越高越好），误差棒为 ±Std

IDBO (Full) 柱子自动用红色高亮，其余为灰度渐变。

运行：
  python plot_ablation.py

输出：
  output/ablation_barplot.png / .pdf
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams['font.family']    = 'serif'
plt.rcParams['font.serif']     = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['font.size']      = 11
plt.rcParams['axes.linewidth'] = 1.2

LOG_PATH   = './data/search_log.json'
OUTPUT_DIR = './output'

# 各变体颜色
COLORS = {
    'Standard DBO': '#9CA3AF',
    'DBO + Tent':   '#FCD34D',
    'DBO + Weight': '#60A5FA',
    'DBO + OBL':    '#34D399',
    'IDBO (Full)':  '#EF4444',
}


def plot_ablation_bar(save_dir: str = OUTPUT_DIR) -> None:
    if not os.path.exists(LOG_PATH):
        print(f'❌ 找不到 {LOG_PATH}，请先运行 ablation_study.py。')
        return

    with open(LOG_PATH, 'r', encoding='utf-8') as f:
        log = json.load(f)

    results = log['Results']
    names   = [r['Algorithm'] for r in results]
    fit_means = np.array([r['Fitness_Mean']  for r in results])
    fit_stds  = np.array([r['Fitness_Std']   for r in results])
    acc_means = np.array([r['Accuracy_Mean'] for r in results])
    acc_stds  = np.array([r['Accuracy_Std']  for r in results])

    short_names = [
        n.replace('Standard ', 'Std.\n')
         .replace('DBO + ', '+')
         .replace(' (Full)', '\n(Full)')
        for n in names
    ]

    x      = np.arange(len(names))
    width  = 0.55
    colors = [COLORS.get(n, '#94A3B8') for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=300)

    # ── 左图：Fitness（越低越好）──
    bars1 = ax1.bar(x, fit_means, width, yerr=fit_stds,
                    color=colors, alpha=0.85, capsize=5,
                    error_kw=dict(elinewidth=1.5, ecolor='#374151'))

    # IDBO 柱子加红色边框强调
    idbo_idx = names.index('IDBO (Full)') if 'IDBO (Full)' in names else None
    if idbo_idx is not None:
        bars1[idbo_idx].set_edgecolor('#B91C1C')
        bars1[idbo_idx].set_linewidth(2.0)

    # 在每根柱子顶部标注数值
    for i, (mean, std) in enumerate(zip(fit_means, fit_stds)):
        ax1.text(i, mean + std + (fit_means.max() - fit_means.min()) * 0.02,
                 f'{mean:.4f}', ha='center', va='bottom', fontsize=8,
                 fontweight='bold' if i == idbo_idx else 'normal',
                 color='#B91C1C' if i == idbo_idx else '#374151')

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=9.5)
    ax1.set_ylabel('Mean Fitness (↓ lower is better)', fontsize=11)
    ax1.set_title('Ablation Study — Fitness', fontsize=12,
                  fontweight='bold', pad=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)
    # Y 轴范围稍微缩小，放大差异
    y_min = fit_means.min() - fit_stds.max() * 2
    y_max = fit_means.max() + fit_stds.max() * 4
    ax1.set_ylim(y_min, y_max)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # ── 右图：Accuracy（越高越好）──
    bars2 = ax2.bar(x, acc_means, width, yerr=acc_stds,
                    color=colors, alpha=0.85, capsize=5,
                    error_kw=dict(elinewidth=1.5, ecolor='#374151'))

    if idbo_idx is not None:
        bars2[idbo_idx].set_edgecolor('#B91C1C')
        bars2[idbo_idx].set_linewidth(2.0)

    for i, (mean, std) in enumerate(zip(acc_means, acc_stds)):
        ax2.text(i, mean + std + (acc_means.max() - acc_means.min()) * 0.02,
                 f'{mean:.2f}%', ha='center', va='bottom', fontsize=8,
                 fontweight='bold' if i == idbo_idx else 'normal',
                 color='#B91C1C' if i == idbo_idx else '#374151')

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=9.5)
    ax2.set_ylabel('Mean Accuracy (↑ higher is better)', fontsize=11)
    ax2.set_title('Ablation Study — Accuracy', fontsize=12,
                  fontweight='bold', pad=10)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)
    y_min2 = acc_means.min() - acc_stds.max() * 3
    y_max2 = acc_means.max() + acc_stds.max() * 5
    ax2.set_ylim(y_min2, y_max2)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # ── 共享图例 ──
    legend_patches = [
        mpatches.Patch(facecolor=COLORS.get(n, '#94A3B8'), alpha=0.85,
                       edgecolor='#B91C1C' if 'IDBO' in n and 'Full' in n else 'none',
                       linewidth=2 if 'IDBO' in n and 'Full' in n else 0,
                       label=n)
        for n in names
    ]
    fig.legend(handles=legend_patches, loc='lower center',
               ncol=len(names), fontsize=9,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.04))

    plt.suptitle(
        f'Ablation Study on NATS-Bench TSS (ImageNet16-120)',
        fontsize=13, fontweight='bold', y=1.01,
    )
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    for fmt in ('png', 'pdf'):
        path = os.path.join(save_dir, f'ablation_barplot.{fmt}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f'  📊 已保存：{path}')
    plt.close(fig)
    print('✅ 消融实验柱状图生成完毕！')


if __name__ == '__main__':
    plot_ablation_bar()
