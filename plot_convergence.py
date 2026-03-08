import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import os

try:
    from config import MAX_ITER
except ImportError:
    MAX_ITER = 100

# 全局字体设置
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2


# ==========================================
# 算法样式注册表（新增算法只需在此处添加一行）
# ==========================================
ALGO_STYLES = [
    # (文件名前缀,       图例标签,                  颜色,       线型,   marker, 线宽)
    ('rs',    'Random Search (RS)',          '#888888', '--',  None,  2.0),
    ('ga',    'Genetic Algorithm (GA)',      '#FF7F0E', '-.',  's',   2.0),
    ('pso',   'PSO',                         '#9467BD', ':',   'D',   2.0),
    ('dbo',   'Original DBO',               '#1F77B4', '-',   '^',   2.5),
    ('qso',   'QSO (2024)',                  '#EC4899', '--',  'v',   2.0),
    ('swso',  'SWSO (2025)',                 '#8B5CF6', '-.',  'p',   2.0),
    ('idbo',  'Improved DBO (IDBO)',         '#D62728', '-',   'o',   3.0),
]


def load_curves(algo_keys: list[str]) -> dict[str, np.ndarray]:
    """
    按顺序尝试加载各算法的收敛曲线，跳过缺失文件并给出提示。
    返回 {key: curve_array} 字典，只包含成功加载的算法。
    """
    loaded = {}
    for key in algo_keys:
        path = f'./data/{key}_convergence.npy'
        if os.path.exists(path):
            loaded[key] = np.load(path)
            print(f"  ✅ 已加载: {path}")
        else:
            print(f"  ⚠️  跳过（文件不存在）: {path}")
    return loaded


def plot_convergence():
    print("📂 正在加载收敛曲线数据...")
    algo_keys = [s[0] for s in ALGO_STYLES]
    curves = load_curves(algo_keys)

    if len(curves) < 2:
        print("❌ 至少需要 2 条曲线才能生成对比图，请先运行对应算法脚本。")
        return

    # 以最短曲线长度对齐（防止不同 MAX_ITER 导致维度不一致）
    min_len = min(len(c) for c in curves.values())
    iterations = np.arange(1, min_len + 1)
    marker_spacing = max(1, min_len // 10)

    # ==========================================
    # 主画布
    # ==========================================
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)

    for (key, label, color, linestyle, marker, lw) in ALGO_STYLES:
        if key not in curves:
            continue
        curve = curves[key][:min_len]
        ax.plot(
            iterations, curve,
            label=label, color=color, linestyle=linestyle,
            linewidth=lw, marker=marker,
            markevery=marker_spacing, markersize=6,
        )

    ax.set_title(
        'Convergence Analysis on NATS-Bench (ImageNet16-120)',
        fontsize=15, fontweight='bold', pad=15,
    )
    ax.set_xlabel('Iteration', fontsize=13)
    ax.set_ylabel(r'Fitness Value (Error Rate + $\lambda \cdot$ Params)', fontsize=13)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', frameon=True, shadow=True, fontsize=10)
    ax.set_xlim(1, min_len)

    # ==========================================
    # Inset Zoom：聚焦后 30% 迭代段
    # ==========================================
    axins = inset_axes(
        ax, width="38%", height="32%", loc='center right',
        bbox_to_anchor=(0.05, -0.18, 1, 1),
        bbox_transform=ax.transAxes,
    )

    zoom_start = int(min_len * 0.7)
    y_vals_in_zoom = []

    for (key, _, color, linestyle, marker, lw) in ALGO_STYLES:
        if key not in curves:
            continue
        curve = curves[key][:min_len]
        axins.plot(
            iterations[zoom_start:], curve[zoom_start:],
            color=color, linestyle=linestyle, linewidth=lw,
            marker=marker, markevery=max(1, marker_spacing // 2), markersize=5,
        )
        y_vals_in_zoom.extend(curve[zoom_start:].tolist())

    # 动态 Y 轴范围，留 50% 余量防止曲线贴边
    y_min, y_max = min(y_vals_in_zoom), max(y_vals_in_zoom)
    margin = (y_max - y_min) * 0.5 if y_max != y_min else 0.05
    axins.set_xlim(zoom_start + 1, min_len)
    axins.set_ylim(y_min - margin, y_max + margin)
    axins.tick_params(axis='both', labelsize=8)
    axins.grid(True, linestyle=':', alpha=0.5)
    axins.set_title('Zoom (last 30%)', fontsize=8, pad=3)

    mark_inset(ax, axins, loc1=3, loc2=4, fc="none", ec="0.5", linestyle="--")

    # ==========================================
    # 保存
    # ==========================================
    plt.tight_layout()
    os.makedirs('./output', exist_ok=True)
    plt.savefig('./output/convergence_curve.pdf', format='pdf', bbox_inches='tight')
    plt.savefig('./output/convergence_curve.png', format='png', bbox_inches='tight')

    loaded_names = [s[1] for s in ALGO_STYLES if s[0] in curves]
    print(f"\n✅ 收敛曲线图生成完毕！包含算法：{', '.join(loaded_names)}")
    print("💾 已保存至 ./output/convergence_curve.pdf 和 .png")
    plt.show()


if __name__ == '__main__':
    plot_convergence()