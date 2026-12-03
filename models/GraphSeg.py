import math
import numpy as np
import matplotlib.pyplot as plt
# from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from skimage.segmentation import slic,mark_boundaries
from sklearn import preprocessing
import scipy.sparse as sp
from sklearn.decomposition import PCA
import cv2
import maxflow # pip install PyMaxflow

def extract_image_features(img_x):
    """
    提取对变化检测有意义的图像特征，包括纹理、边缘、颜色和梯度特征

    参数:
        img_x: numpy数组，形状为(H, W, C)，值范围0-1

    返回:
        features: numpy数组，形状为(H, W, total_channels)，包含所有特征的拼接
    """
    import cv2
    import numpy as np
    from skimage.feature import hog, local_binary_pattern
    from scipy import ndimage
    
    height, width, channels = img_x.shape
    
    # 1. 原始RGB通道
    original_channels = img_x.copy()
    
    # 2. 转换到不同颜色空间 (HSV和LAB对光照变化敏感，适合变化检测)
    # RGB转HSV
    img_hsv = cv2.cvtColor((img_x * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    img_hsv = img_hsv.astype(np.float32) / 255.0
    
    # RGB转LAB
    img_lab = cv2.cvtColor((img_x * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    img_lab = img_lab.astype(np.float32) / 255.0
    
    # RGB转YUV
    img_yuv = cv2.cvtColor((img_x * 255).astype(np.uint8), cv2.COLOR_RGB2YUV)
    img_yuv = img_yuv.astype(np.float32) / 255.0
    
    # RGB转XYZ
    img_xyz = cv2.cvtColor((img_x * 255).astype(np.uint8), cv2.COLOR_RGB2XYZ)
    img_xyz = img_xyz.astype(np.float32) / 255.0
    
    # RGB转YCrCb
    img_ycrcb = cv2.cvtColor((img_x * 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    img_ycrcb = img_ycrcb.astype(np.float32) / 255.0
    
    
    # 3. 纹理特征 - Local Binary Pattern (LBP)
    lbp_features = []
    for c in range(channels):
        channel = (img_x[:, :, c] * 255).astype(np.uint8)
        # LBP参数设置适合变化检测
        lbp = local_binary_pattern(channel, P=8, R=1, method='uniform')
        lbp_features.append(lbp.astype(np.float32) / 255.0)
    lbp_features = np.stack(lbp_features, axis=-1)
    
    # 4. 梯度特征 (对边缘变化敏感)
    gradient_features = []
    for c in range(channels):
        channel = img_x[:, :, c]
        # 计算x和y方向的梯度
        grad_x = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        gradient_features.extend([grad_x, grad_y, gradient_magnitude])
    gradient_features = np.stack(gradient_features, axis=-1)
    
    # 5. 边缘特征 (使用Canny边缘检测)
    edge_features = []
    for c in range(channels):
        channel = (img_x[:, :, c] * 255).astype(np.uint8)
        edges = cv2.Canny(channel, 50, 150)
        edge_features.append(edges.astype(np.float32) / 255.0)
    edge_features = np.stack(edge_features, axis=-1)
    
    # 6. 角点特征 (Harris角点检测，对结构变化敏感)
    corner_features = []
    for c in range(channels):
        channel = (img_x[:, :, c] * 255).astype(np.uint8)
        # Harris角点检测
        corners = cv2.cornerHarris(channel, blockSize=2, ksize=3, k=0.04)
        # 归一化角点响应
        corners = cv2.normalize(corners, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32) / 255.0
        corner_features.append(corners)
    corner_features = np.stack(corner_features, axis=-1)
    
    # 7. 直方图均衡化特征 (增强对比度)
    hist_features = []
    for c in range(channels):
        channel = (img_x[:, :, c] * 255).astype(np.uint8)
        equalized = cv2.equalizeHist(channel)
        hist_features.append(equalized.astype(np.float32) / 255.0)
    hist_features = np.stack(hist_features, axis=-1)
    
    # 8. 多尺度特征 (不同高斯模糊核)
    multi_scale_features = []
    for c in range(channels):
        channel = img_x[:, :, c]
        # 不同尺度的高斯模糊
        blurred1 = cv2.GaussianBlur(channel, (3, 3), 0)
        blurred2 = cv2.GaussianBlur(channel, (5, 5), 0)
        blurred3 = cv2.GaussianBlur(channel, (7, 7), 0)
        # 差分特征
        diff1 = np.abs(channel - blurred1)
        diff2 = np.abs(blurred1 - blurred2)
        diff3 = np.abs(blurred2 - blurred3)
        multi_scale_features.extend([diff1, diff2, diff3])
    multi_scale_features = np.stack(multi_scale_features, axis=-1)
    
    # 拼接所有特征
    all_features = [
        original_channels,      # 原始颜色信息
        img_hsv,               # HSV颜色空间
        img_lab,               # LAB颜色空间
        img_yuv,                # YUV颜色空间
        img_xyz,                 # XYZ颜色空间
        # lbp_features,          # 纹理特征
        # gradient_features,     # 梯度特征
        # edge_features,         # 边缘特征
        # corner_features,       # 角点特征
        hist_features,         # 直方图均衡化特征
        multi_scale_features   # 多尺度特征
    ]
    
    # 过滤掉空的特征数组
    all_features = [feat for feat in all_features if feat.size > 0]
    
    # 对每个特征按通道进行[0,1]归一化
    normalized_features = []
    for feat in all_features:
        normalized_feat = np.zeros_like(feat)
        for c in range(feat.shape[2]):
            channel = feat[:, :, c]
            channel_min = np.min(channel)
            channel_max = np.max(channel)
            if channel_max > channel_min:  # 避免除零
                normalized_feat[:, :, c] = (channel - channel_min) / (channel_max - channel_min)
            else:
                normalized_feat[:, :, c] = np.zeros_like(channel)
        normalized_features.append(normalized_feat)
    
    # 按通道维度拼接
    features = np.concatenate(normalized_features, axis=-1)
    # features = np.concatenate(all_features, axis=-1)
    
    return features



def LSC_superpixel(I, nseg):
    ratio = 0.075
    size = int(math.sqrt(((I.shape[0] * I.shape[1]) / nseg)))
    superpixelLSC = cv2.ximgproc.createSuperpixelLSC(
        I,
        region_size=size,
        ratio=0.005)
    superpixelLSC.iterate()
    superpixelLSC.enforceLabelConnectivity(min_element_size=10)    #10  一开始25
    segments = superpixelLSC.getLabels()
    return np.array(segments, np.int64)


def SEEDS_superpixel(I, nseg):
    I = np.array(I[:, :, 0:3], np.float32).copy()
    I_new = cv2.cvtColor(I, cv2.COLOR_BGR2HSV)
    # I_new =np.array( I[:,:,0:3],np.float32).copy()
    height, width, channels = I_new.shape
    
    superpixelNum = nseg
    seeds = cv2.ximgproc.createSuperpixelSEEDS(width, height, channels, int(superpixelNum), num_levels=2, prior=1,
                                               histogram_bins=5)
    seeds.iterate(I_new, 4)
    segments = seeds.getLabels()
    # segments=SegmentsLabelProcess(segments) # 排除labels中不连续的情况
    return segments


def SegmentsLabelProcess(labels):
    '''
    对labels做后处理，防止出现label不连续现象
    '''
    labels = np.array(labels, np.int64)
    H, W = labels.shape
    ls = list(set(np.reshape(labels, [-1]).tolist()))
    
    dic = {}
    for i in range(len(ls)):
        dic[ls[i]] = i
    
    new_labels = labels
    for i in range(H):
        for j in range(W):
            new_labels[i, j] = dic[new_labels[i, j]]
    return new_labels

class SLIC(object):
    def __init__(self, X,Y, n_segments=1000, compactness=20, max_iter=20, sigma=0, min_size_factor=0.3,
                 max_size_factor=2):
        self.n_segments = n_segments
        self.compactness = compactness
        self.max_iter = max_iter
        self.min_size_factor = min_size_factor
        self.max_size_factor = max_size_factor
        self.max_iter=20
        self.sigma = sigma
        self.X=X
        self.Y=Y
        data=np.concatenate([X,Y],axis=2)
        # 数据standardization标准化,即提前全局BN
        height, width, bands = data.shape  # 原始高光谱数据的三个维度
        data = np.reshape(data, [height * width, bands])
        # 可替换为PCA
        minMax = preprocessing.StandardScaler()
        # minMax = preprocessing.MinMaxScaler()
        data = minMax.fit_transform(data)
        self.data = np.reshape(data, [height, width, bands])
        
    
    def get_Q_and_S_and_Segments(self):
        # 执行 SLCI 并得到Q(nxm),S(m*b)
        img = self.data#[:,:,:self.data.shape[-1]//2]
        (h, w, d) = img.shape
        # 计算超像素S以及相关系数矩阵Q
        pca = PCA(n_components=3)  # 保留前50个主成分或更少
        img = pca.fit_transform(img.reshape([-1,d])).reshape(([h,w,3]))
        # segments = slic(img, n_segments=self.n_segments, compactness=self.compactness, max_num_iter=self.max_iter,
        #                 convert2lab=True,sigma=self.sigma, enforce_connectivity=True,
        #                 min_size_factor=self.min_size_factor, max_size_factor=self.max_size_factor,slic_zero=False)
        
        # segments = felzenszwalb(img, scale=1,sigma=0.5,min_size=25)
        
        # segments = quickshift(img,ratio=1,kernel_size=5,max_dist=4,sigma=0.8, convert2lab=False)
        
        segments=LSC_superpixel(img,self.n_segments)
        
        # segments=SEEDS_superpixel(img,self.n_segments)
        
        # 确保label 从1开始
        segments = segments +1  if segments.min() == 0 else segments
        self.segments = segments # 超像素分割标签
        superpixel_count = segments.max()
        self.superpixel_count = superpixel_count
        print("superpixel_count", superpixel_count)
        
        # ######################################显示超像素图片
        out = mark_boundaries(img[:,:,[0,1,2]], segments)
        # out = (img[:, :, [0, 1, 2]]-np.min(img[:, :, [0, 1, 2]]))/(np.max(img[:, :, [0, 1, 2]])-np.min(img[:, :, [0, 1, 2]]))
        plt.figure()
        plt.imshow(out)
        plt.show()
        
        segments = np.reshape(segments, [-1])
        # S = np.zeros([superpixel_count, d], dtype=np.float32)
        S_X = np.zeros([superpixel_count, self.X.shape[-1]], dtype=np.float32)
        S_Y = np.zeros([superpixel_count, self.Y.shape[-1]], dtype=np.float32)
        # Q = np.zeros([w * h, superpixel_count], dtype=np.float32)
        # 使用稀疏矩阵存储Q
        rows = []
        cols = []
        data = []
        
        
        # x = np.reshape(img, [-1, d])
        x = np.reshape(self.X, [h* w, -1]) # 存储x的超像素
        y = np.reshape(self.Y, [h * w, -1]) # 存储y的超像素
        
        
        
        
        for i in range(superpixel_count):
            idx = np.where(segments == i+1)[0]
            count = len(idx)
            pixels_x = x[idx]
            pixels_y = y[idx]
            superpixel_x = np.sum(pixels_x, 0) / count
            superpixel_y = np.sum(pixels_y, 0) / count
            # S[i] = superpixel
            S_X[i] = superpixel_x
            S_Y[i] = superpixel_y
            # Q[idx, i] = 1
            # 收集稀疏矩阵的非零元素位置和值
            rows.extend(idx)
            cols.extend([i] * len(idx))
            data.extend([1] * len(idx))
        
        # 创建稀疏矩阵Q (CSR格式适合矩阵运算)
        Q = sp.csr_matrix((data, (rows, cols)), shape=(w * h, superpixel_count))
        
        # self.S = S # 存储超像素
        self.S_X = S_X # 存储超像素
        self.S_Y = S_Y # 存储超像素
        self.Q = Q #存储像素到超像素的映射
        
        return Q, S_X,S_Y , self.segments
    
    def get_A(self, sigma: float):
        '''
         根据 segments 判定邻接矩阵
        :return:
        '''
        A = np.zeros([self.superpixel_count, self.superpixel_count], dtype=np.float32)
        (h, w) = self.segments.shape
        for i in range(h - 2):
            for j in range(w - 2):
                sub = self.segments[i:i + 2, j:j + 2]
                sub_max = np.max(sub).astype(np.int32)-1  # 分割标签从1开始
                sub_min = np.min(sub).astype(np.int32)-1
                # if len(sub_set)>1:
                if sub_max != sub_min:
                    idx1 = sub_max
                    idx2 = sub_min
                    if A[idx1, idx2] != 0:
                        continue
                    
                    pix1 = self.S_X[idx1]
                    pix2 = self.S_X[idx2]
                    diss = np.exp(-np.sum(np.square(pix1 - pix2)) / sigma ** 2)
                    A[idx1, idx2] = A[idx2, idx1] = diss
        
        return A
    def get_A_ST(self, k: int = 5):
        """
        根据自适应结构图构建邻接矩阵 A，参考Matlab实现
        :param k: 每个节点考虑的最近邻数量
        :return: 邻接矩阵 A (superpixel_count x superpixel_count)
        """
        n = self.superpixel_count
        A = np.zeros([n, n], dtype=np.float32)
    
        S_X = self.S_X  # [n, d]
        
        # 计算所有超像素之间的欧氏距离平方
        dist_sq_matrix = np.sum((S_X[:, None, :] - S_X[None, :, :]) ** 2, axis=-1)  # [n, n]
        
        # 为每个节点找到k+1个最近邻（包括自己）
        k_neighbors = k + 1
        
        for i in range(n):
            # 获取第 i 个超像素与其他所有超像素的距离平方
            distances_sq = dist_sq_matrix[i]  # [n]
            
            # 获取前 k+1 个最近邻的索引（升序，包括自己）
            sorted_indices = np.argsort(distances_sq)[:k_neighbors]
            
            # 获取对应的距离值
            sorted_distances = distances_sq[sorted_indices]
            
            # 检查是否有足够的邻居
            if len(sorted_indices) < k_neighbors:
                continue
                
            # 获取第k+1个邻居的距离平方（用于分子）
            dist_k_plus_1_sq = sorted_distances[-1]  # 第k+1个最近邻的距离平方
            
            # 计算分母：k * ||X_i - X_{k+1}||^2 - sum_{h=1}^k ||X_i - X_h||^2
            sum_distances_sq = np.sum(sorted_distances[:-1])  # 前k个邻居的距离平方和
            denominator = k * dist_k_plus_1_sq - sum_distances_sq
            
            # 避免除零
            if abs(denominator) < 1e-8:
                continue
                
            # 对每个前k个邻居计算权重
            for j, idx in enumerate(sorted_indices[:-1]):  # 排除自己（如果是最近的）
                if idx == i:
                    continue
                dist_j_sq = sorted_distances[j]
                numerator = dist_k_plus_1_sq - dist_j_sq
                weight = numerator / denominator
                # 确保权重非负
                A[i, idx] = A[idx, i] = max(weight, 0)
        
        return A


    def get_A_KNN(self, k: int = 5):
        """
        使用KNN构建邻接矩阵A
        :param k: 每个节点的最近邻数量
        :return: 邻接矩阵 A (superpixel_count x superpixel_count)
        """
        n = self.superpixel_count
        A = np.zeros([n, n], dtype=np.float32)
    
        S_X = self.S_X  # [n, d]
        
        # 计算所有超像素之间的欧氏距离平方
        dist_sq_matrix = np.sum((S_X[:, None, :] - S_X[None, :, :]) ** 2, axis=-1)  # [n, n]
    
        for i in range(n):
            # 获取第 i 个超像素与其他所有超像素的距离平方
            distances_sq = dist_sq_matrix[i]  # [n]
            
            # 排除自身，获取前 k 个最近邻的索引
            # sorted_indices = np.argsort(distances_sq)[1:k+1]  # 排除自己
            sorted_indices = np.argsort(distances_sq)[0:k+1]  # 包含自己
            
            # 使用高斯核计算权重
            for idx in sorted_indices:
                if idx == i:
                    continue
                # 计算高斯权重
                dist_sq = distances_sq[idx]
                weight = np.exp(-dist_sq / (2 * 0.1**2))  # 使用sigma=0.1
                A[i, idx] = A[idx, i] = weight
    
        return A


import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import laplacian


def MRFsegmentation(sup_img, alfa, delt):
    """
    基于MRF的图像分割算法

    参数:
    sup_img: numpy数组，超像素分割标签图，形状为(height, width)
    alfa: 超参数，控制数据项和平滑项的权重平衡
    delt: numpy数组，特征矩阵，形状为(d, Ns)，d是特征维度，Ns是超像素数量

    返回:
    CM_map: numpy数组，最终分割结果，形状为(height, width)
    labels: numpy数组，超像素的分类标签，形状为(Ns,)
    """
    # 获取图像尺寸和超像素数量
    h, w = sup_img.shape
    nbr_sp = int(np.max(sup_img))
    
    # 将超像素标签图转换为每个超像素的像素索引列表
    idx_img = []
    for i in range(1, nbr_sp + 1):
        idx_img.append(np.where(sup_img == i))
    
    # 计算每个超像素的中心位置
    location_center = np.zeros((nbr_sp, 2))
    for i in range(nbr_sp):
        indices = idx_img[i]
        location_x = indices[0]
        location_y = indices[1]
        location_center[i, 0] = np.round(np.mean(location_x))
        location_center[i, 1] = np.round(np.mean(location_y))
    
    # 构建邻接矩阵（空间相邻关系）
    adj_mat = np.zeros((nbr_sp, nbr_sp))
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            label = sup_img[i, j]
            if label != sup_img[i + 1, j - 1]:
                adj_mat[label - 1, sup_img[i + 1, j - 1] - 1] = 1
            if label != sup_img[i, j + 1]:
                adj_mat[label - 1, sup_img[i, j + 1] - 1] = 1
            if label != sup_img[i + 1, j]:
                adj_mat[label - 1, sup_img[i + 1, j] - 1] = 1
            if label != sup_img[i + 1, j + 1]:
                adj_mat[label - 1, sup_img[i + 1, j + 1] - 1] = 1
    
    adj_mat_1 = (adj_mat + adj_mat.T) > 0
    adj_mat_1 = adj_mat_1.astype(np.float64)
    
    # 基于距离的邻接矩阵
    R = 2 * np.round(np.sqrt(h * w / nbr_sp))
    adj_mat = np.zeros((nbr_sp, nbr_sp))
    for i in range(nbr_sp):
        for j in range(i, nbr_sp):
            if (location_center[i, 0] - location_center[j, 0]) ** 2 + (
                    location_center[i, 1] - location_center[j, 1]) ** 2 < R ** 2:
                adj_mat[i, j] = 1
    
    adj_mat = (adj_mat + adj_mat.T) > 0
    adj_mat = adj_mat.astype(np.float64)
    adj_mat_2 = adj_mat - np.eye(nbr_sp)
    # 修改为（方案1：转换为布尔型）
    adj_mat = (adj_mat_1 > 0) | (adj_mat_2 > 0)
    adj_mat = adj_mat.astype(np.float64)  # 若后续需要浮点数类型
    
    # 计算边权重
    edges = np.where(adj_mat == 1)
    num_edges = len(edges[0])
    edgeWeights = np.zeros((num_edges, 4))
    edgeWeights[:, 0] = edges[0]  # 节点1的索引
    edgeWeights[:, 1] = edges[1]  # 节点2的索引
    
    Dpq = np.zeros(num_edges)
    dist = np.zeros(num_edges)
    
    for i in range(num_edges):
        index_node_x = int(edgeWeights[i, 0])
        index_node_y = int(edgeWeights[i, 1])
        feature_x = delt[:, index_node_x]
        feature_y = delt[:, index_node_y]
        Dpq[i] = np.linalg.norm(feature_x - feature_y, 2) ** 2
        dist[i] = max(np.linalg.norm(location_center[index_node_x, :] - location_center[index_node_y, :], 2), 1)
    
    sigma = np.mean(Dpq)
    Vpq = np.exp(-Dpq / (2 * sigma))
    Vpq = Vpq / dist
    edgeWeights[:, 2] = (1 - alfa) * Vpq  # 节点1到节点2的权重（修正原代码索引错误）
    edgeWeights[:, 3] = (1 - alfa) * Vpq  # 节点2到节点1的权重（修正原代码索引错误）
    
    # 计算W
    W_temp = np.zeros(nbr_sp)
    for i in range(nbr_sp):
        idx = np.where(edges[1] == i)[0]
        W_temp[i] = np.sum(Vpq[idx])
    
    W = np.max(W_temp) + np.log(2)
    
    # 计算节点权重
    Ic = np.sum(delt ** 2, axis=0)
    Ic = remove_outlier(Ic)
    Ic = Ic / np.max(Ic) if np.max(Ic) != 0 else Ic  # 避免除零错误
    T_theory = graythresh(Ic)
    
    termWeights = np.zeros((nbr_sp, 2))
    # 处理可能的除零和对数定义域问题
    with np.errstate(divide='ignore', invalid='ignore'):
        termWeights_sp = alfa * (-np.log(Ic / (2 * T_theory)))
    termWeights_sp[Ic > 2 * T_theory] = 0
    termWeights_sp[np.isnan(termWeights_sp) | np.isinf(termWeights_sp)] = 0  # 修正异常值
    
    with np.errstate(divide='ignore', invalid='ignore'):
        termWeights_tp = alfa * (-np.log(1 - Ic / (2 * T_theory)))
    termWeights_tp[Ic > 2 * T_theory] = W
    termWeights_tp[np.isnan(termWeights_tp) | np.isinf(termWeights_tp)] = W  # 修正异常值
    
    termWeights[:, 0] = np.real(termWeights_sp)
    termWeights[:, 1] = np.real(termWeights_tp)
    
    # 图割优化
    labels = graph_cut(termWeights, edgeWeights)
    
    # 将超像素标签映射回像素级别
    CM_map = np.zeros_like(sup_img)
    for i in range(nbr_sp):
        indices = idx_img[i]
        CM_map[indices] = labels[i]
    
    return CM_map, labels


def remove_outlier(y):
    """移除异常值（超过均值+3*标准差的值）"""
    x = y.copy()
    mean_val = np.mean(y)
    std_val = np.std(y)
    outliers = y - mean_val > 3 * std_val
    if np.any(~outliers):  # 避免所有值都是异常值的情况
        x[outliers] = np.max(x[~outliers])
    return x


def graythresh(I):
    """使用Otsu方法计算全局阈值"""
    if len(I) == 0:
        return 0.5  # 空输入默认阈值
    # 计算直方图
    hist, bins = np.histogram(I, bins=256, range=[0, 1])
    hist = hist.astype(float)
    
    # 归一化直方图
    hist_norm = hist / np.sum(hist) if np.sum(hist) != 0 else hist
    
    # 计算累积分布函数
    cdf = hist_norm.cumsum()
    
    # 计算累积均值
    bins_center = (bins[:-1] + bins[1:]) / 2
    cum_mean = np.cumsum(bins_center * hist_norm)
    
    # 总均值
    total_mean = cum_mean[-1] if len(cum_mean) > 0 else 0
    
    # 计算类间方差（添加微小值避免除零）
    between_var = (total_mean * cdf - cum_mean) ** 2 / (cdf * (1 - cdf) + 1e-10)
    
    # 找到最大类间方差对应的阈值
    max_idx = np.argmax(between_var) if len(between_var) > 0 else 128
    threshold = bins_center[max_idx]
    
    return threshold


# def graph_cut(termWeights, edgeWeights):
#     """
#     简化版图割实现，使用拉普拉斯矩阵特征分解进行二值分割
#     """
#     Ns = termWeights.shape[0]
#     if Ns == 0:
#         return np.array([])
#
#     # 构建稀疏邻接矩阵
#     rows = edgeWeights[:, 0].astype(int)
#     cols = edgeWeights[:, 1].astype(int)
#     data = edgeWeights[:, 2]  # 使用修正后的索引
#     adj_matrix = coo_matrix((data, (rows, cols)), shape=(Ns, Ns)).toarray()
#
#     # 确保邻接矩阵对称
#     adj_matrix = (adj_matrix + adj_matrix.T) / 2
#
#     # 构建拉普拉斯矩阵
#     L = laplacian(adj_matrix, normed=False)
#
#     # 构建数据项对角矩阵（数据项差异）
#     D_data = np.diag(termWeights[:, 0] - termWeights[:, 1])
#
#     # 组合矩阵（总能量矩阵）
#     A = L + D_data
#
#     # 特征分解（取第二小特征值对应的特征向量）
#     try:
#         eigenvalues, eigenvectors = np.linalg.eigh(A)
#         fiedler_vector = eigenvectors[:, np.argsort(eigenvalues)[1]]  # 第二小特征值对应的向量
#         labels = (fiedler_vector > 0).astype(int)
#     except:
#         # 处理数值计算异常，返回默认标签
#         labels = np.zeros(Ns, dtype=int)
#
#     return labels





def graph_cut(termWeights, edgeWeights):
    # 创建浮点型图
    g = maxflow.GraphFloat()
    # g = maxflow.Graph[float]()

    # 添加节点
    nodes = g.add_nodes(termWeights.shape[0])

    # 添加一元项（数据项）
    for i in range(termWeights.shape[0]):
        g.add_tedge(nodes[i], termWeights[i, 1], termWeights[i, 0])

    # 添加二元项（平滑项）
    for i in range(edgeWeights.shape[0]):
        node_x = int(edgeWeights[i, 0])
        node_y = int(edgeWeights[i, 1])
        weight = edgeWeights[i, 2]
        g.add_edge(node_x, node_y, weight, weight)

    # 计算最大流并获取分割结果
    flow = g.maxflow()
    labels = np.array([g.get_segment(i) for i in nodes])
    return labels



# 测试代码
if __name__ == "__main__":
    # 1. 生成模拟超像素标签图（20x20图像，5个超像素）
    h, w = 20, 20
    sup_img = np.zeros((h, w), dtype=int)
    sup_img[:10, :10] = 1  # 左上角超像素
    sup_img[:10, 10:] = 2  # 右上角超像素
    sup_img[10:, :10] = 3  # 左下角超像素
    sup_img[10:15, 10:15] = 4  # 中间超像素
    sup_img[10:, 15:] = 5  # 右下角超像素
    
    # 2. 设置超参数
    alfa = 0.05  # 超参数
    
    # 3. 生成特征矩阵delt（特征维度d=3，超像素数量Ns=5）
    np.random.seed(42)  # 固定随机种子，确保结果可复现
    d = 3
    Ns = 5
    delt = np.random.randn(d, Ns)  # 随机特征矩阵
    # 为了让分割效果更明显，手动调整特征（使1/2类、3/4/5类特征差异大）
    delt[:, 0:2] += 2.0  # 前两个超像素特征偏移
    delt[:, 2:5] -= 1.0  # 后三个超像素特征偏移
    
    # 4. 运行MRF分割
    CM_map, labels = MRFsegmentation(sup_img, alfa, delt)
    
    # 5. 打印结果
    print("超像素分割标签:", labels)
    print("超像素数量:", Ns)
    print("分割结果尺寸:", CM_map.shape)
    
    # 6. 可视化结果
    plt.figure(figsize=(12, 5))
    
    # 原始超像素图
    plt.subplot(121)
    plt.imshow(sup_img, cmap='tab10')
    plt.title('原始超像素标签图')
    plt.axis('off')
    
    # 分割结果图
    plt.subplot(122)
    plt.imshow(CM_map, cmap='gray')
    plt.title('MRF分割结果（二值化）')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
