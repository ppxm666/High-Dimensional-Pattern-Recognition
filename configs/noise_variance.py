# 随机种子
VAL_SEED = 42
SEEDS = (42, 43, 44, 45, 46)

# 数据维度
DIMENSION = 1000
SIGNAL_DIM = 10

# 噪声方差
NOISE_VARIANCES = (0.1, 1.0, 10.0)

# 降维参数
N_COMPONENTS = 9
PCA_SVD_SOLVER = "full"
PCA_WHITEN = False
LDA_SOLVER = "svd"

# KNN参数
K = 5
KNN_WEIGHTS = "uniform"
KNN_ALGORITHM = "brute"
KNN_METRIC = "euclidean"

# 运行与输出
THREAD_LIMIT = 2
OUTPUT_PATH = "results/noise_variance.csv"