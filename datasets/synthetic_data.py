import numpy as np

def generate_toy_data(seed=42):
    '''生成人造数据'''
    rng = np.random.default_rng(seed) #根据种子生成随机数生成器
    class_means = np.array([[3.0,0.0],[0.0,3.0]])  #生成类别均值
    labels = [0,0,0,1,1,1] #生成标签
    sample_means = class_means[labels]  #生成样本均值
    '''添加扰动'''
    perturbation = rng.standard_normal(sample_means.shape)
    X_signal = sample_means + perturbation
    '''添加噪声-无效特征'''
    X_noise = rng.standard_normal((len(labels),3))
    X = np.concatenate([X_signal, X_noise], axis=1)
    labels = np.asarray(labels)
    class_0_rows = np.flatnonzero(labels == 0) #找到类别0的所有索引
    class_1_rows = np.flatnonzero(labels == 1)
    by_class = np.stack([
        rng.permutation(class_0_rows), #打乱顺序
        rng.permutation(class_1_rows)
    ])
    splits = {
        "train": by_class[:,0],
        "val": by_class[:,1],
        "test": by_class[:,2],
    }
    # print(labels[splits["train"]])
    # print(splits["test"].tolist())
    return X, labels, splits
    # print(class_means.shape)

def generate_experiment_data(seed=42):
    '''为有效特征扰动、无关特征、数据划分各交给一个随机数生成器'''
    signal_seed, noise_seed, split_seed = np.random.SeedSequence(seed).spawn(3)
    signal_rng = np.random.default_rng(signal_seed)
    noise_rng = np.random.default_rng(noise_seed)
    split_rng = np.random.default_rng(split_seed)
    '''原始样本数据'''
    class_means = 3.0 * np.eye(10)
    labels = np.repeat(range(10),500)
    # print(labels[499:501])
    sample_means = class_means[labels]
    # print(sample_means.shape)
    '''添加扰动'''
    X_signal = signal_rng.standard_normal(sample_means.shape)
    X = sample_means + X_signal
    # print(X[labels == 0, :2].mean(axis=0))
    # print(X[labels == 1, :2].mean(axis=0))
    '''添加噪声'''
    X_noise = noise_rng.standard_normal((len(labels),990))
    X = np.concatenate([X, X_noise], axis=1)
    '''划分数据'''
    by_class = np.stack([
        split_rng.permutation(np.flatnonzero(labels == i)) 
        for i in range(10)
        ])
    splits = {
        "train": by_class[:,:300].ravel(), #展平
        "val": by_class[:,300:400].ravel(),
        "test": by_class[:,400:].ravel(),        
    }
    return X, labels, splits

def main():
    # generate_toy_data()
    # generate_experiment_data()
    X, labels, splits = generate_experiment_data()

    print("特征矩阵形状", X.shape)
    for name, rows in splits.items():
        print(name, len(rows), np.bincount(labels[rows]))

    all_rows = np.concatenate(list(splits.values()))
    assert np.array_equal(np.sort(all_rows), np.arange(len(labels)))
if __name__ == "__main__":
    main()