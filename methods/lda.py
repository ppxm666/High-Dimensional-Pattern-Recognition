import numpy as np
from utils.svd import jacobi_eigen

def scatter_matrices(X_train, y_train):

    #获取所有类别
    classes = np.unique(y_train)
    #获取特征维度
    n_features = X_train.shape[1]
    #计算总体均值
    X_mean = np.mean(X_train, axis=0)
    #初始化类内散度矩阵
    S_W = np.zeros((n_features, n_features))
    #初始化类间散度矩阵
    S_B = np.zeros((n_features, n_features))
    #保存每个类别的均值
    class_means = []

    for c in classes:
        #获取当前类别的所有样本
        X_class = X_train[y_train == c]
        #计算当前类别的均值
        class_mean = np.mean(X_class, axis=0)
        #添加到类别均值列表
        class_means.append(class_mean)
        #对当前类别的样本进行中心化
        X_centered = X_class - class_mean
        #计算当前类别的类内散度矩阵
        S_class = X_centered.T @ X_centered
        #累加到总的类内散度矩阵
        S_W += S_class
        #获取当前类别的样本数量
        n_class = X_class.shape[0]
        #计算当前类别的类间散度矩阵
        mean_diff = (class_mean - X_mean).reshape(n_features, 1)
        #累加计算类间散度矩阵
        S_B += n_class * (np.outer(mean_diff, mean_diff))


    class_means = np.array(class_means)
    return X_mean, S_W, S_B

def fisher_score(w, S_W, S_B):
    #计算类间散度
    numerator = w.T @ S_B @ w
    #计算类内散度
    denominator = w.T @ S_W @ w
    #计算Fisher得分
    score = numerator / denominator
    return score

def inverse_sqrt_matrix(A):
    #对称矩阵特征值分解
    eigenvalues, V = jacobi_eigen(A)
    #检查矩阵是否正定
    if np.any(eigenvalues <= 0):
        raise ValueError("矩阵不是正定的，无法计算平方根的逆。")
    #计算特征值的逆平方根
    inverse_sqrt = 1 / np.sqrt(eigenvalues)
    #构造逆平方根对角矩阵
    D = np.diag(inverse_sqrt)
    #重构A的逆平方根矩阵
    P = V @ D @ V.T
    return P

def fit_lda(X_train, y_train, n_components):
    X_mean, S_W, S_B = scatter_matrices(X_train, y_train)
    P = inverse_sqrt_matrix(S_W)
    M = P.T @ S_B @ P
    eigenvalues, U = jacobi_eigen(M)
    U_selected = U[:, :n_components]
    components = P @ U_selected
    return X_mean, components

def transform_lda(X, X_mean, components):
    X_centered = X - X_mean
    X_reduced = X_centered @ components
    return X_reduced
