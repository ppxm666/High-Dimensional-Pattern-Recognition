import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "results" / "reduction_comparison.csv"
FIGURE_PATH = PROJECT_ROOT / "figures" / "reduction_comparison.png"
METHODS = ("raw", "PCA", "LDA", "known_signal")


def summarize_results(csv_path):
    """先把同一维度、同一种子的四种方法放在一起，再跨种子汇总。"""
    by_dimension = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            dimension = int(row["原始维度"])
            seed = int(row["种子"])
            method = row["方法"]

            group = by_dimension.setdefault(dimension, {})
            run = group.setdefault(seed, {})
            if method in run:
                raise ValueError(f"{dimension} 维的种子 {seed} 有重复的 {method} 结果")
            run[method] = float(row["测试准确率"])

    dimensions = sorted(by_dimension)
    means = []
    standard_deviations = []
    for dimension in dimensions:
        values = []
        for seed, run in sorted(by_dimension[dimension].items()):
            if not all(method in run for method in METHODS):
                raise ValueError(f"{dimension} 维的种子 {seed} 缺少对照方法")
            # 每一行对应一个种子，四列分别为 Raw、PCA、LDA、Known signal。
            values.append([run[method] for method in METHODS])

        values = np.array(values)
        if len(values) < 2:
            raise ValueError(f"{dimension} 维至少需要两个种子才能计算样本标准差")
        means.append(values.mean(axis=0))
        standard_deviations.append(values.std(axis=0, ddof=1))

    return dimensions, np.array(means), np.array(standard_deviations)


def plot_results(dimensions, means, standard_deviations, output):
    """原论文图 2 的左图。比较四种特征表示的 KNN 测试准确率。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import NullLocator, PercentFormatter

    # 原论文采用无衬线字体，服务器没有 Arial 时自动选用其他可用字体。
    plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    font = font_manager.FontProperties().get_name()
    title_size = 9 if font == "DejaVu Sans" else 10.2

    # 左图占原三联图的 181 / 540，高度与实验三保持一致。
    fig = plt.figure(figsize=(181 / 72, 169 / 72))
    ax = fig.add_axes([34 / 181, 34 / 169, 135 / 181, 107 / 169])
    labels = ("Raw", "PCA", "LDA", "Known signal")
    colors = ("#176594", "#B4502A", "#2C7750", "#596974")
    markers = ("o", "s", "^", "none")
    sizes = (2.7, 4.6, 3.3, 0)
    # 对数刻度展开 10、20、50 维附近的区域。刻度仍然标实际维度。
    ax.set_xscale("log")
    ax.set_xticks(dimensions, [str(d) for d in dimensions])
    ax.xaxis.set_minor_locator(NullLocator())
    margin = (dimensions[-1] / dimensions[0]) ** 0.08 if len(dimensions) > 1 else 2
    ax.set_xlim(dimensions[0] / margin, dimensions[-1] * margin)

    # 数据点、误差棒和刻度共用 dimensions，重合的点保留真实位置。
    lines = []
    for i, label in enumerate(labels):
        line, _, _ = ax.errorbar(
            dimensions, means[:, i], yerr=standard_deviations[:, i],
            color=colors[i], marker=markers[i], markersize=sizes[i],
            markerfacecolor="none" if label == "PCA" else colors[i],
            linestyle="--" if label == "Known signal" else "-",
            linewidth=0.95, markeredgewidth=0.7, capsize=1.5,
            elinewidth=0.8, zorder=5-i,
        )
        lines.append(line)

    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("Accuracy by dimension", loc="left", fontsize=title_size, weight="bold", pad=11, color="#172634")
    ax.set_xlabel("Dimension (log scale)", fontsize=8, labelpad=6, color="#526473")
    ax.tick_params(axis="both", which="both", length=0, pad=5, labelsize=7.5, colors="#526473")
    ax.tick_params(axis="x", pad=6.5, labelsize=7)
    ax.grid(axis="x", color="#E3E9ED", linewidth=0.5, linestyle=":")
    ax.grid(axis="y", color="#DCE4E9", linewidth=0.55)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        handles=lines, labels=labels, loc="upper left", bbox_to_anchor=(2 / 135, 46 / 107),
        frameon=False, borderaxespad=0, borderpad=0, labelspacing=0.58,
        handlelength=1.45, handletextpad=0.53, fontsize=7.6, labelcolor="#172634",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=360, facecolor="white")
    plt.close(fig)


def combine_if_ready():
    """实验二、三分别绘图。两张 PNG 都已生成时，按原论文顺序横向合并。"""
    import matplotlib.image as mpimg

    left = FIGURE_PATH.with_name("reduction_comparison.png")
    right = FIGURE_PATH.with_name("noise_variance.png")
    if left.exists() and right.exists():
        output = FIGURE_PATH.with_name("reduction_and_noise.png")
        panels = np.hstack((mpimg.imread(left), mpimg.imread(right)))
        mpimg.imsave(output, panels, dpi=360)
        print(f"已合成 {output.relative_to(PROJECT_ROOT)}")


def main():
    dimensions, means, standard_deviations = summarize_results(CSV_PATH)
    for dimension, mean, sd in zip(dimensions, means, standard_deviations):
        print(f"{dimension:4d}d")
        for i, method in enumerate(METHODS):
            print(f"  {method}: {mean[i]:.2%} ± {100 * sd[i]:.2f} pp")

    plot_results(dimensions, means, standard_deviations, FIGURE_PATH)
    print(f"已保存 {FIGURE_PATH.relative_to(PROJECT_ROOT)}")
    combine_if_ready()


if __name__ == "__main__":
    main()
