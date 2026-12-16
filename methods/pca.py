import numpy as np

'''pca内部操作函数'''
def fit_pca(X_train, n_components): #针对训练数据
    '''数据中心化'''
    X_mean = np.mean(X_train, axis=0)
    X_centered = X_train - X_mean
    '''奇异值分解'''
    U, S, V_T = np.linalg.svd(X_centered,full_matrices=False)
    '''选择前n_components个主成分--转置后就变成降维投影矩阵'''
    components = V_T[:n_components].T
    '''计算主成分的累积方差贡献率'''
    explained_variance_ratio = S**2 / np.sum(S**2)
    retained_ratio = np.sum(explained_variance_ratio[:n_components])
    return X_mean, components, retained_ratio

'''pca变换函数'''
def transform_pca(X, X_mean, components): #X_mean是训练数据的均值，components是训练数据的投影矩阵
    X_centered = X - X_mean
    X_reduced = X_centered @ components
    return X_reduced


if __name__ == "__main__":

    X_train = np.array([
        [0.0, 1.0],
        [2.0, 3.0],
        [4.0, 5.0]
    ])

    X_mean, components = fit_pca(X_train, n_components=1)

    X_reduced = transform_pca(X_train, X_mean, components)

    print("特征均值：\n", X_mean)
    print("投影矩阵：\n", components)
    print("降维后的数据：\n", X_reduced)
    print("降维后的形状：", X_reduced.shape)