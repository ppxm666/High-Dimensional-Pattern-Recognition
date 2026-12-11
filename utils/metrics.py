import numpy as np

'''计算平均距离与变异系数'''
def pair_distance_stats(X, left, right):
    differences = X[left] - X[right]
    distances = np.sqrt(np.sum(differences**2,axis=1))
    mean_distance = np.mean(distances)
    std_distance = np.std(distances, ddof=1)
    cv = std_distance / mean_distance if mean_distance != 0 else np.nan
    return mean_distance, cv


