"""PCA、LDA 与原始特征的对照实验配置。"""

# 验证集只跑一个种子。正式实验的种子和 K 值与维度扫描实验保持一致。
VAL_SEED = 42
SEEDS = (42, 43, 44, 45, 46)
DIMENSIONS = (10, 20, 50, 100, 200, 500, 1000)
METHODS = ("raw", "PCA", "LDA", "known_signal")

# PCA 和 LDA 使用相同的目标维度。10 个类别的 LDA 最多有 9 个判别方向。
N_COMPONENTS = 9
PCA_SVD_SOLVER = "full"
PCA_WHITEN = False
LDA_SOLVER = "svd"

# 已知信号组保留数据生成器中最前面的信号列。
SIGNAL_DIM = 10

# 所有对照组共用的 KNN 参数。
K = 5
KNN_WEIGHTS = "uniform"
KNN_ALGORITHM = "brute"
KNN_METRIC = "euclidean"

# 运行与输出
THREAD_LIMIT = 2
OUTPUT_PATH = "results/reduction_comparison.csv"
