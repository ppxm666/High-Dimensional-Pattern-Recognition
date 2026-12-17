# 高维模式识别中的维数灾难与降维方法研究

当有效特征保持不变时，加入越来越多的无关特征，会怎样影响基于欧氏距离的 5 近邻分类器（5-NN）？

本项目通过三个实验研究这一问题。实验一观察样本间距离的相对变化和分类准确率。实验二在相同样本上比较主成分分析（PCA）和线性判别分析（LDA）的降维效果。实验三将总维度固定为 1000，仅改变后 990 个无关特征的噪声方差，分析两种方法对噪声尺度的敏感性。

## 一、复现实验

请在**项目根目录**下运行所有命令。该目录包含 `requirements.txt`、`configs/` 和 `experiments/`。三个实验均可在 CPU 上运行，数据由程序本地生成，无需下载数据集或使用 GPU。

### 1. 配置运行环境

参考环境为 Linux 和 CPython 3.13。项目主要依赖 NumPy、SciPy、scikit-learn、Matplotlib 和 threadpoolctl，具体版本见 [requirements.txt](requirements.txt)。

如果已在当前机器上配置好项目原有的 `ppxm` 虚拟环境，运行 `source ppxm/bin/activate` 即可。使用 VS Code 时，请为项目选择该环境中的 Python 解释器。

如果需要新建环境，请先安装 Python 3.13 和 uv，再执行以下命令。

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. 运行三个实验

三个实验默认在测试集上评估模型。**重新运行会覆盖对应的 CSV 文件**，如需保留旧结果，请先备份。如果已有完整的三个 CSV 文件，只需重新绘图，可直接跳到第 3 步。

```bash
mkdir -p results figures
python -u -m experiments.dimension_sweep
python -u -m experiments.reduction_comparison
python -u -m experiments.noise_variance
```

每个实验的参数保存在 [configs/](configs/) 目录下的同名 Python 文件中。三个实验共生成 190 条记录，以下统计均不含表头。

| 实验及源代码 | `results/` 下的结果文件 | 每条记录对应的条件 | 记录数 |
| --- | --- | --- | ---: |
| [实验一：维度扫描与距离集中](experiments/dimension_sweep.py) | `dimension_sweep.csv` | 随机种子 × 输入维度 | 35 |
| [实验二：降维方法比较](experiments/reduction_comparison.py) | `reduction_comparison.csv` | 随机种子 × 输入维度 × 特征表示方法 | 140 |
| [实验三：噪声方差的影响](experiments/noise_variance.py) | `noise_variance.csv` | 随机种子 × 噪声方差，每行包含三种方法的准确率 | 15 |

### 3. 生成实验图像

绘图脚本直接读取 CSV 文件，无需重新训练模型。按以下顺序执行，可确保三联图使用实验二和实验三的最新结果。

```bash
python -m experiments.plot_dimension_sweep
python -m experiments.plot_reduction_comparison
python -m experiments.plot_noise_variance
```

| `figures/` 下的 PNG 文件 | 图像内容 |
| --- | --- |
| `knn_walkthrough.png` | 不同输入维度下的距离变异系数和 5-NN 测试准确率 |
| `reduction_comparison.png` | 七种输入维度下四种特征表示的分类准确率 |
| `noise_variance.png` | 三种噪声方差下的分类准确率和 PCA 信号坐标权重 |
| `reduction_and_noise.png` | 将实验二的单图与实验三的两幅子图合并得到的三联图 |

Git 默认忽略 `results/`、`figures/` 和本地虚拟环境 `ppxm/`。首次克隆项目后，按上述步骤即可创建输出目录并生成结果。

## 二、实验设计

### 数据生成与划分

[数据生成程序](datasets/synthetic_data.py)生成 10 个类别，每类 500 个样本。前 10 个特征包含类别信息。对类别 `c`（编号 0 至 9），第 `c` 个坐标的均值为 3，其余 9 个坐标的均值为 0，坐标索引从 0 开始。每个坐标都叠加独立的标准正态扰动。随后，程序追加 990 个与类别无关的独立标准正态噪声特征。

程序为信号扰动、噪声特征和数据划分分别使用独立的随机数流。每个类别内部随机打乱后，按下表划分样本。

| 数据集 | 每类样本数 | 总样本数 | 用途 |
| --- | ---: | ---: | --- |
| 训练集 | 300 | 3000 | 学习降维投影并拟合分类器 |
| 验证集 | 100 | 1000 | 开发阶段检查实验流程 |
| 测试集 | 100 | 1000 | 评估最终分类性能 |

验证阶段使用随机种子 42。正式实验使用 **42、43、44、45、46** 五个随机种子。下文报告的分类准确率均来自测试集。

### 分类器与降维方法

三个实验统一使用 scikit-learn 的 5-NN 分类器，以欧氏距离衡量样本间的距离，通过暴力搜索选出最近的 5 个训练样本，再进行等权投票。

PCA 和 LDA 均只在训练集上拟合，再使用同一个投影变换训练集和评价集。LDA 在学习投影时使用训练标签，降维后仍由 5-NN 完成分类。

项目中的 `methods/pca.py`、`methods/lda.py`、`utils/knn.py` 和 `utils/svd.py` 是用于学习算法原理的手写实现。正式对照实验使用库函数完成降维和分类。

### 实验一：维度扫描与距离集中

对每个随机种子，依次取同一数据矩阵的前 10、20、50、100、200、500 和 1000 列。随着输入维度增加，前 10 个信号特征保持不变，增加的特征均为噪声。

从训练集中随机抽取 5000 对样本，每对中的两个样本不同。同一种子下的七个维度共用这批样本对。[距离统计函数](utils/metrics.py)计算样本对的欧氏距离，并用距离的样本标准差除以平均距离，得到变异系数（CV）。CV 越小，表示距离相对于其均值的波动越小。

### 实验二：降维方法比较

在实验一的七个输入维度下，分别使用以下四种特征表示进行分类。

| 方法 | 分类器接收的特征 | 输出维度 |
| --- | --- | ---: |
| 原始特征（`raw`） | 当前维度下的全部特征 | 输入维度 |
| PCA | 使用完整奇异值分解，保留前 9 个主成分，不进行白化 | 9 |
| LDA | 使用 SVD 求解器，保留 9 个判别方向 | 9 |
| 已知信号特征（`known_signal`） | 利用合成数据中已知的信号位置，直接选取前 10 列作为参照 | 10 |

结果文件仅在 PCA 对应的行记录累计方差贡献率。该指标表示前 9 个主成分保留了训练集总方差的多大比例。

### 实验三：噪声方差的影响

固定输入维度为 1000，保持前 10 列不变。将噪声方差 `v` 分别设为 0.1、1 和 10。每次都从原始数据出发，将后 990 列乘以 `sqrt(v)`，并重新拟合 PCA 和 LDA。缩放后不再逐列标准化，以保留不同实验条件之间的噪声尺度差异。

PCA 信号坐标权重衡量主成分方向与已知信号子空间的重合程度。计算时，先对每个单位主轴在前 10 个坐标上的系数求平方和，再对 9 个主轴取平均。

```python
signal_weight = (pca.components_[:, :10] ** 2).sum(axis=1).mean()
```

这一指标描述主成分方向在信号坐标上的权重，不能直接解释为保留的分类信息比例。

## 三、参考结果

CSV 文件采用 `utf-8-sig` 编码和中文列名，准确率与信号权重以 0 到 1 之间的小数保存。下表给出五个随机种子的均值。图中的误差棒表示均值上下各一个样本标准差（`ddof=1`）。距离变异系数没有单位。

### 实验一和实验二（噪声方差为 1）

| 输入维度 | 距离变异系数 | 原始特征 | PCA | LDA | 已知信号特征 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.2207 | 85.90% | 86.06% | 85.90% | 85.90% |
| 20 | 0.1612 | 83.14% | 85.98% | 85.62% | 85.90% |
| 50 | 0.1022 | 73.66% | 84.74% | 85.44% | 85.90% |
| 100 | 0.0719 | 61.72% | 84.26% | 84.70% | 85.90% |
| 200 | 0.0506 | 46.70% | 81.34% | 83.76% | 85.90% |
| 500 | 0.0317 | 30.60% | 71.02% | 78.74% | 85.90% |
| 1000 | 0.0223 | 23.78% | 51.50% | 68.70% | 85.90% |

### 实验三（固定输入维度为 1000）

| 噪声方差 | 原始特征 | PCA | LDA | PCA 信号坐标权重 |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 79.04% | 85.82% | 68.70% | 98.08% |
| 1 | 23.78% | 51.50% | 68.70% | 42.63% |
| 10 | 10.76% | 10.84% | 68.70% | 0.03% |

## 四、检查复现结果

以下检查仅依赖 Python 标准库。程序会核对三个文件的记录数，并在**同一个随机种子下**检查三组对应关系。

1. 实验二的原始特征准确率应与实验一相同维度的准确率一致。
2. 实验二的已知信号特征准确率应与实验一 10 维时的准确率一致。
3. 实验三中噪声方差为 1 时，三种方法的准确率应分别与实验二中 1000 维时的结果一致。

```bash
python - <<'PY'
import csv
from pathlib import Path

def load(name, count):
    with (Path("results") / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count, (name, len(rows), count)
    return rows

a = {(int(r["种子"]), int(r["维度"])): float(r["测试准确率"])
     for r in load("dimension_sweep", 35)}
b = {(int(r["种子"]), int(r["原始维度"]), r["方法"]): float(r["测试准确率"])
     for r in load("reduction_comparison", 140)}
c = {(int(r["种子"]), float(r["噪声方差"])): r for r in load("noise_variance", 15)}
columns = {"raw": "原始特征准确率", "PCA": "pca降维", "LDA": "lda降维"}

for seed in range(42, 47):
    for d in (10, 20, 50, 100, 200, 500, 1000):
        assert a[seed, d] == b[seed, d, "raw"], (seed, d)
        assert a[seed, 10] == b[seed, d, "known_signal"], (seed, d)
        for method in columns:
            assert 0 <= b[seed, d, method] <= 1
    for v in (0.1, 1, 10):
        assert (seed, v) in c, (seed, v)
    for method, column in columns.items():
        assert b[seed, 1000, method] == float(c[seed, 1][column]), (seed, method)
print("检查通过，共 190 条记录，各实验在相同条件下的准确率一致。")
PY
```

如果检查失败，请先确认实验一和实验二的配置均包含七个输入维度，再检查三个结果文件是否使用了相同的随机种子和数据划分。不同系统的字体和渲染方式可能影响图像外观，复现时请优先比较 CSV 中的数值。
