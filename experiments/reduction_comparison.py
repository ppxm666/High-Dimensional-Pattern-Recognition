from datasets.synthetic_data import generate_experiment_data
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from configs import reduction_comparison as cfg
from threadpoolctl import threadpool_limits
import numpy as np
import csv
from pathlib import Path


def create_knn():
    """验证和测试使用同一套分类器参数。"""
    return KNeighborsClassifier(
        n_neighbors=cfg.K,
        weights=cfg.KNN_WEIGHTS,
        algorithm=cfg.KNN_ALGORITHM,
        metric=cfg.KNN_METRIC,
    )


def prepare_features(method, X_train, y_train, X_eval):
    """使用训练集学习投影。X_eval 在验证时是 X_val，在测试时是 X_test。"""
    if method == "raw":
        return X_train, X_eval, None

    if method == "PCA":
        pca = PCA(
            n_components=cfg.N_COMPONENTS,
            svd_solver=cfg.PCA_SVD_SOLVER,
            whiten=cfg.PCA_WHITEN,
        )
        pca.fit(X_train)
        retained_ratio = pca.explained_variance_ratio_.sum()
        return pca.transform(X_train), pca.transform(X_eval), retained_ratio

    if method == "LDA":
        lda = LinearDiscriminantAnalysis(n_components=cfg.N_COMPONENTS, solver=cfg.LDA_SOLVER)
        lda.fit(X_train, y_train)
        return lda.transform(X_train), lda.transform(X_eval), None

    if method == "known_signal":
        return X_train[:, :cfg.SIGNAL_DIM], X_eval[:, :cfg.SIGNAL_DIM], None

    raise ValueError(f"未知方法 {method}")


def val_function():
    """用验证集进行实验，只打印结果。"""
    X, labels, splits = generate_experiment_data(seed=cfg.VAL_SEED)

    # 选取训练样本与验证样本
    train_rows = splits["train"]
    val_rows = splits["val"]

    # 选取不同维度
    for dimension in cfg.DIMENSIONS:
        X_train = X[train_rows, :dimension]
        y_train = labels[train_rows]
        X_val = X[val_rows, :dimension]
        y_val = labels[val_rows]

        # 每个维度分别比较配置中的特征表示
        for method in cfg.METHODS:
            Z_train, Z_val, retained_ratio = prepare_features(
                method, X_train, y_train, X_val
            )

            knn = create_knn()
            knn.fit(Z_train, y_train)
            y_pred = knn.predict(Z_val)
            val_accuracy = (y_pred == y_val).mean()

            print(f"{dimension}维 | {method} | 验证准确率 {val_accuracy:.2%}")
            if method == "PCA":
                print(f"累计方差贡献率 {retained_ratio:.2%}")


def test_function():
    """用测试集进行实验，每个种子、维度、方法对应一条记录。"""
    records = []

    # 选取不同种子
    for seed in cfg.SEEDS:
        X, labels, splits = generate_experiment_data(seed=seed)

        # 选取训练样本与测试样本
        train_rows = splits["train"]
        test_rows = splits["test"]

        # 选取不同维度
        for dimension in cfg.DIMENSIONS:
            X_train = X[train_rows, :dimension]
            y_train = labels[train_rows]
            X_test = X[test_rows, :dimension]
            y_test = labels[test_rows]

            # 保留原始 X_train 和 X_test，各方法从相同的输入出发。
            for method in cfg.METHODS:
                Z_train, Z_test, retained_ratio = prepare_features(
                    method, X_train, y_train, X_test
                )

                knn = create_knn()
                knn.fit(Z_train, y_train)
                y_pred = knn.predict(Z_test)
                test_accuracy = (y_pred == y_test).mean()

                record = {
                    "种子": seed,
                    "原始维度": dimension,
                    "方法": method,
                    "输出维度": Z_train.shape[1],
                    "K": cfg.K,
                    "测试准确率": test_accuracy,
                    "PCA累计方差贡献率": retained_ratio,
                }
                records.append(record)

            print(f"种子 {seed} | {dimension}维 | 已完成 {len(cfg.METHODS)} 组对照", flush=True)

    # 保存实验结果为 CSV 文件
    output = Path(cfg.OUTPUT_PATH)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"已保存 {len(records)} 条记录到 {output}")

    # 按维度和方法汇总各随机种子的测试准确率
    for dimension in cfg.DIMENSIONS:
        for method in cfg.METHODS:
            scores = [r["测试准确率"] for r in records
                      if r["原始维度"] == dimension and r["方法"] == method]
            summary = f"{dimension}维 | {method} | {np.mean(scores):.2%}"
            if len(scores) > 1:
                summary += f" ± {np.std(scores, ddof=1):.2%}"
            print(summary)


if __name__ == "__main__":
    with threadpool_limits(limits=cfg.THREAD_LIMIT):
        # val_function()
        test_function()
