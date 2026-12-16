from datasets.synthetic_data import generate_experiment_data
from sklearn.neighbors import KNeighborsClassifier
from configs import dimension_sweep as cfg
from utils.metrics import pair_distance_stats
import numpy as np
import csv
from pathlib import Path

'''用验证集进行实验'''
def val_function():
    X, labels, splits = generate_experiment_data(seed=42)
    '''选取训练样本与验证样本'''
    train_rows = splits["train"]
    val_rows = splits["val"]
    '''选取样本对-每对索引不能相同'''
    n_train = len(train_rows)
    pair_rng = np.random.default_rng([42,1])
    left = pair_rng.integers(n_train,size=5000)
    offset = pair_rng.integers(1,n_train,size=5000)
    right = (left + offset) % n_train
    '''选取不同维度'''
    for dimension in (10, 100, 1000):
        X_train = X[train_rows, :dimension]
        y_train = labels[train_rows]
        X_val = X[val_rows, :dimension]
        y_val = labels[val_rows]

        knn = KNeighborsClassifier(n_neighbors=5, weights="uniform", algorithm="brute", metric="euclidean")
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_val)
        print(f"验证准确率（{dimension}维）:", (y_pred == y_val).mean())
        mean_distance, cv = pair_distance_stats(X_train,left,right)
        print(f"平均距离（{dimension}维）:", mean_distance)
        print(f"距离方差（{dimension}维）:", cv)

'''用测试集进行实验'''
def test_function():
    records = []
    '''选取不同种子'''
    for seed in cfg.SEEDS:
        X, labels, splits = generate_experiment_data(seed=seed)
        '''选取训练样本与验证样本'''
        train_rows = splits["train"]
        test_rows = splits["test"]
        '''选取样本对-每对索引不能相同'''
        n_train = len(train_rows)
        pair_rng = np.random.default_rng([seed,1])
        left = pair_rng.integers(n_train,size=cfg.N_DISTANCE_PAIRS)
        offset = pair_rng.integers(1,n_train,size=cfg.N_DISTANCE_PAIRS)
        right = (left + offset) % n_train
        '''选取不同维度'''
        for dimension in cfg.DIMENSIONS:
            X_train = X[train_rows, :dimension]
            y_train = labels[train_rows]
            X_test = X[test_rows, :dimension]
            y_test = labels[test_rows]

            knn = KNeighborsClassifier(n_neighbors=cfg.K, weights="uniform", algorithm="brute", metric="euclidean")
            knn.fit(X_train, y_train)
            y_pred = knn.predict(X_test)
            test_accuracy = (y_pred == y_test).mean()
            mean_distance, cv = pair_distance_stats(X_train,left,right)
            record = {
                "种子": seed,
                "维度": dimension,
                "测试准确率": test_accuracy,
                "平均距离": mean_distance,
                "变异系数": cv
            }
            records.append(record)
    # print("记录数", len(records))
    # print("第一条", records[0])
    '''保存实验结果为csv文件'''
    output = Path("results/dimension_sweep.csv")
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"已保存 {len(records)} 条记录到 {output}")

if __name__ == "__main__":
    # val_function()
    test_function()
