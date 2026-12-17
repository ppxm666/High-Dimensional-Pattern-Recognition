import numpy as np
import csv
from pathlib import Path

from datasets.synthetic_data import generate_experiment_data
from configs import noise_variance as cfg

from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from threadpoolctl import threadpool_limits
def scale_noise(X, variance):
    # 复制原始数据
    X_scaled = X.copy()

    # 调整噪声特征的方差
    X_scaled[:, cfg.SIGNAL_DIM:] *= np.sqrt(variance)

    return X_scaled

def pca_signal_weight(components):

    # 提取所有主成分在信号特征上的系数
    signal_components = components[:, :cfg.SIGNAL_DIM]

    # 计算每个主成分的信号坐标权重
    weights = np.sum(signal_components ** 2, axis=1)

    # 计算所有主成分的平均信号坐标权重
    signal_weight = np.mean(weights)

    return signal_weight

def knn_accuracy(X_train, y_train, X_eval, y_eval):

    # 创建KNN分类器
    knn = KNeighborsClassifier(
        n_neighbors=cfg.K,
        weights=cfg.KNN_WEIGHTS,
        algorithm=cfg.KNN_ALGORITHM,
        metric=cfg.KNN_METRIC
    )

    # 拟合训练数据
    knn.fit(X_train, y_train)

    # 预测类别标签
    y_pred = knn.predict(X_eval)

    # 计算分类准确率
    accuracy = (y_pred == y_eval).mean()

    return accuracy

def run_seed(seed, split):

    records = []

    # 生成实验数据
    X, labels, splits = generate_experiment_data(seed=seed)

    # 获取训练集和评价集索引
    train_rows = splits["train"]
    eval_rows = splits[split]

    # 获取类别标签
    y_train = labels[train_rows]
    y_eval = labels[eval_rows]

    # 遍历不同噪声方差
    for variance in cfg.NOISE_VARIANCES:

        # 调整噪声方差
        X_scaled = scale_noise(X, variance)

        # 获取训练集和评价集特征
        X_train = X_scaled[train_rows, :cfg.DIMENSION]
        X_eval = X_scaled[eval_rows, :cfg.DIMENSION]

        # ==================== Raw ====================

        raw_accuracy = knn_accuracy(
            X_train, y_train,
            X_eval, y_eval
        )

        # ==================== PCA ====================

        # 创建PCA模型
        pca = PCA(
            n_components=cfg.N_COMPONENTS,
            svd_solver=cfg.PCA_SVD_SOLVER,
            whiten=cfg.PCA_WHITEN
        )

        # 使用训练集拟合
        pca.fit(X_train)

        # 对训练集和评价集进行降维
        X_train_pca = pca.transform(X_train)
        X_eval_pca = pca.transform(X_eval)

        # 计算PCA降维后的分类准确率
        pca_accuracy = knn_accuracy(
            X_train_pca, y_train,
            X_eval_pca, y_eval
        )

        # 计算PCA信号坐标权重
        signal_weight = pca_signal_weight(pca.components_)

        # ==================== LDA ====================

        # 创建LDA模型
        lda = LinearDiscriminantAnalysis(
            n_components=cfg.N_COMPONENTS,
            solver=cfg.LDA_SOLVER
        )

        # 使用训练集及其标签拟合
        lda.fit(X_train, y_train)

        # 对训练集和评价集进行降维
        X_train_lda = lda.transform(X_train)
        X_eval_lda = lda.transform(X_eval)

        # 计算LDA降维后的分类准确率
        lda_accuracy = knn_accuracy(
            X_train_lda, y_train,
            X_eval_lda, y_eval
        )

        # ==================== 保存记录 ====================

        record = {
            "种子": seed,
            "噪声方差": variance,
            "原始特征准确率": raw_accuracy,
            "pca降维": pca_accuracy,
            "lda降维": lda_accuracy,
            "pca信号权重": signal_weight
        }

        records.append(record)

        # 打印实验结果
        print(
            f"种子: {seed} | "
            f"噪声方差: {variance} | "
            f"Raw: {raw_accuracy:.2%} | "
            f"PCA: {pca_accuracy:.2%} | "
            f"LDA: {lda_accuracy:.2%} | "
            f"PCA信号权重: {signal_weight:.2%}",
            flush=True
        )

    return records


def val_function():

    # 使用验证集进行单个随机种子的实验
    records = run_seed(cfg.VAL_SEED, "val")

    return records


def test_function():

    records = []

    # 遍历不同随机种子
    for seed in cfg.SEEDS:

        # 使用测试集进行实验
        seed_records = run_seed(seed, "test")

        # 合并当前种子的实验记录
        records.extend(seed_records)

    # 检查实验记录数量
    print("记录数:", len(records))
    print("第一条记录:", records[0])

    # 设置输出路径
    output = Path(cfg.OUTPUT_PATH)

    # 创建结果文件夹
    output.parent.mkdir(parents=True, exist_ok=True)

    # 保存实验结果
    with output.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"已保存 {len(records)} 条记录到 {output}")

    return records

if __name__ == "__main__":

    with threadpool_limits(limits=cfg.THREAD_LIMIT):

        # val_function()

        test_function()