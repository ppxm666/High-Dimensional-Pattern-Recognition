import numpy as np

'''归一化函数'''
def normalize(v):  #v是向量
    norm = np.sqrt(np.sum(v**2))
    return v / norm

'''寻找最大非对角元素函数'''
def find_max_offdiag(B):
    n=B.shape[0]
    rows,cols = np.triu_indices(n, k=1)
    max_index = np.argmax(np.abs(B[rows, cols]))
    p = rows[max_index]
    q = cols[max_index]
    max_value = np.abs(B[p, q])
    return p, q, max_value

'''计算旋转角度函数'''
# def jacobi_angle(B): #B是二维矩阵
#     a = B[0,0]
#     b = B[0,1]
#     d = B[1,1]
#     theta = 1/2 * np.arctan2(2*b, a-d)
#     return theta
def jacobi_angle(B,p,q): #推广B至任意高维度
    a = B[p,p]
    b = B[p,q]
    d = B[q,q]
    theta = 0.5 * np.arctan2(2*b, a-d)
    return theta

'''旋转矩阵生成函数'''
# def rotation_matrix(theta): #二维情况
#     c = np.cos(theta)
#     s = np.sin(theta)
#     J = np.array([[c, -s], [s, c]])
#     return J
def rotation_matrix(n,p,q,theta): #高维情况
    c = np.cos(theta)
    s = np.sin(theta)
    J = np.eye(n)
    J[p,p] = c
    J[p,q] = -s
    J[q,p] = s
    J[q,q] = c
    return J

'''Jacobi函数'''
# def jacobi_eigen_2d(B): #二维
#     theta = jacobi_angle(B)
#     J = rotation_matrix(theta)
#     B_new = J.T @ B @ J
#     eigenvalues = np.diag(B_new)
#     eigenvectors = J
#     return eigenvalues, eigenvectors
def jacobi_eigen(B, tol=1e-10, max_iter=None): #高维
    B = B.astype(float, copy=True)
    n = B.shape[0]
    V = np.eye(n)
    if max_iter is None:
        max_iter = 10 * n**2
    for i in range(max_iter):
        p, q, max_value = find_max_offdiag(B)
        if max_value < tol:
            break
        theta = jacobi_angle(B, p, q)
        J = rotation_matrix(n, p, q, theta)
        B = J.T @ B @ J
        V = V @ J
    else:
        raise RuntimeError("Jacobi算法未在最大迭代次数内收敛")
    eigenvalues = np.diag(B)
    '''排序特征值和特征向量'''
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    V = V[:, order]
    eigenvectors = V
    return eigenvalues, eigenvectors

def svd(A):
    A = np.asarray(A, dtype=np.float64)
    '''构造对称矩阵A_T*A'''
    B = A.T @ A
    '''调用Jacobi函数计算特征值和特征向量'''
    eigenvalues, V = jacobi_eigen(B)
    eigenvalues = np.maximum(eigenvalues, 0)  # 防止数值误差导致的负值
    '''计算奇异值S'''
    S = np.sqrt(eigenvalues)
    if np.any(S < 1e-8):
        raise ValueError("当前SVD实现暂不支持零或接近零的奇异值")
    '''计算U矩阵'''
    U = A @ V / S
    return U, S, V.T






    