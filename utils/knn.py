import numpy as np

'''KNN分为三步：计算距离、选择邻居、进行预测'''

'''距离计算-这里选用一般的欧式距离'''
def squared_distance(X_train,x_query):
    differences = X_train - x_query
    return np.sum(differences**2, axis=1) #这里用平方距离，排序相同

'''选择邻居-k近邻就是选k个最近的邻居'''
def nearest_indices(distances, k):
    order = np.argsort(distances,kind="stable") #稳定排序
    return order[:k]

'''进行预测-就是统计k个邻居的类别，哪个最多就预测为哪个'''
def predict(neighbors, y_train):
    neighbor_labels = y_train[neighbors]
    counts = np.bincount(neighbor_labels)
    return np.argmax(counts)


'''一次完整的KNN预测过程'''
def predict_one(X_train, y_train, x_query, k):
    distances = squared_distance(X_train, x_query)
    neighbors = nearest_indices(distances, k)
    return predict(neighbors, y_train)


'''完整KNN预测'''
def knn_predict(X_train, y_train, X_query, k):
    X_train = np.asarray(X_train,dtype=float)
    X_query = np.asarray(X_query,dtype=float)
    y_train = np.asarray(y_train,dtype=int)
    assert 1 <= k <= len(X_train)
    predictions = []
    for x_query in X_query:
        pred = predict_one(X_train, y_train, x_query, k)
        predictions.append(pred)
    return np.asarray(predictions,dtype=int)