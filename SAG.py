import os
os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib
matplotlib.use('Agg', force=True)
matplotlib.rcParams['font.sans-serif'] = [
    'DejaVu Sans', 'Arial', 'Liberation Sans', 'SimHei'
]
matplotlib.rcParams['axes.unicode_minus'] = False

import torch
import numpy as np
from user_tool.dataload import getRGBData
from models.ImageRegressionMulti import ImageRegression, ImageRegressionMulti
from user_tool.evaluate import select_eva, evaluate, metric
import xlwt
import matplotlib.pyplot as plt
import random
from PIL import Image
import cv2
from models.GraphSeg import *
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def save_matrix_heatmap_visual(similar_distance_map,save_change_map_dir):

    from matplotlib import cm
    cmap = cm.get_cmap('jet', 30)
    plt.set_cmap(cmap)
    plt.imsave(save_change_map_dir,similar_distance_map)

def showresult(data):  # 将0-1数值转化为二值化图像（可视化过程）
    data = np.expand_dims(data, -1)
    result = np.concatenate([data, data, data], -1)
    return result

def check_dir(dir):
    if not os.path.exists(dir):
        os.mkdir(dir)
def data_Norm(data, norm=True):
    if norm:
        min = np.amin(data)
        max = np.amax(data)
        result = (data - min) / (max - min)
    return result

def setup_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.deterministic = True

def main():
    Regression = 'ST'
    try:
        epochs = int(os.environ.get('SAG_EPOCHS', '300'))
    except ValueError as exc:
        raise ValueError('SAG_EPOCHS must be a positive integer') from exc
    if epochs < 1:
        raise ValueError('SAG_EPOCHS must be a positive integer')

    all_datasets = ['#4Gloucester', 'Tianhe', 'ShuguangVillage2', 'Italy']
    datasets_env = os.environ.get('SAG_DATASETS', '').strip()
    requested_datasets = (
        [dataset.strip() for dataset in datasets_env.split(',') if dataset.strip()]
        if datasets_env else all_datasets
    )
    invalid_datasets = sorted(set(requested_datasets) - set(all_datasets))
    if invalid_datasets:
        raise ValueError('Unknown SAG_DATASETS value(s): {}'.format(', '.join(invalid_datasets)))

    for dataset in requested_datasets:
        if dataset == 'Tianhe':
            setup_seed(2025)
            img1_path = 'dataset/Tianhe/im1.bmp'
            img2_path = 'dataset/Tianhe/im2.bmp'
            ref_path = 'dataset/Tianhe/im3.bmp'
            lambda_p = [0.4]  # 0.3-0.4 Tianhe=0.6

        elif dataset == 'ShuguangVillage2':
            setup_seed(2021)
            img1_path = 'dataset/ShuguangVillage2/im1.png'
            img2_path = 'dataset/ShuguangVillage2/im2.png'
            ref_path = 'dataset/ShuguangVillage2/im3.png'
            lambda_p = [0.9]  #[0.7,0.8,0.9]
        elif dataset == '#4Gloucester':
            setup_seed(2019)
            img1_path = 'dataset/#4Gloucester/im1.jpg'
            img2_path = 'dataset/#4Gloucester/im2.jpg'
            ref_path = 'dataset/#4Gloucester/im3.jpg'
            lambda_p = [0.9]  #[0.7,0.8,0.9]
        elif dataset == 'Italy':
            setup_seed(2022)
            img1_path = 'dataset/Italy/im1.bmp'
            img2_path = 'dataset/Italy/im2.bmp'
            ref_path = 'dataset/Italy/im3.bmp'
            lambda_p = [0.9]  #[0.6,0.7,0.8,0.9]

        result_path = os.path.join('step1_' + Regression, dataset)
        os.makedirs(result_path, exist_ok=True)

        img1_data = getRGBData(img1_path)
        img2_data = getRGBData(img2_path)
        ref_data = cv2.imread(ref_path)[..., 0]

        #######################基于图结构计算Z和Δ###########################
        img_x = np.array(Image.open(img1_path), dtype=np.float32) / 255.0
        img_y = np.array(Image.open(img2_path), dtype=np.float32) / 255.0
        img_GT = np.array(Image.open(ref_path), dtype=np.float32) / 255.0

        img_x_fea = extract_image_features(img_x)
        img_y = extract_image_features(img_y)

        height, width, channels = img_x.shape[:3]

        graph_seg = SLIC(img_x_fea, img_y, n_segments=height * width / 50)   #50
        Q, X_v, Y_v, sp_segments = graph_seg.get_Q_and_S_and_Segments()
        A = graph_seg.get_A_ST(int(np.sqrt(X_v.shape[0])))
        D = np.sum(A, axis=1)
        D = np.diag(D)

        L = D - (A + A.T) / 2
        Ns = sp_segments.max()

        X_v = torch.from_numpy(X_v).to(device)
        Y_v = torch.from_numpy(Y_v).to(device)
        L = torch.from_numpy(L).to(device)
        A = torch.from_numpy(A).to(device)

        li = 1
        wk = xlwt.Workbook()
        ws = wk.add_sheet('analysis')
        ws.write(0, 0, "epoch")
        ws.write(0, 1, "lambda_p")
        ws.write(0, 2, "FP")
        ws.write(0, 3, "FN")
        ws.write(0, 4, "OE")
        ws.write(0, 5, "PCC")
        ws.write(0, 6, "Kappa")
        ws.write(0, 7, "F")

        ws.write(0, 9, "acc_un")
        ws.write(0, 10, "acc_chg")
        ws.write(0, 11, "acc_all")
        ws.write(0, 12, "acc_tp")
        # 训练参数

        best_loss = 1e9
        best_Z_v_list = None

        # 定义模型
        model = ImageRegressionMulti(X_v.shape[0], X_v.shape[1], Y_v.shape[1], len(lambda_p)).to(device)
        MSE_loss = torch.nn.MSELoss().to(device)
        optimizer = torch.optim.Adamax(model.parameters(), 0.001)  # weight_decay=0

        model.train()
        for epoch in range(epochs):
            Z_v_list = model(X_v)
            loss_total = 0
            for i in range(len(lambda_p)):

                # # 计算 Z_v - Y_v 的 2,1 范数
                l21_norm = torch.sum(torch.norm(Z_v_list[i] - Y_v, p=2, dim=1))  # 2,1 范数
                loss = lambda_p[i] * (Z_v_list[i].T @ L @ Z_v_list[i]).trace() + (1 - lambda_p[i]) * l21_norm

                loss_total = loss_total + loss  # + 10*loss_A

            print('Epoch: {}, Loss: {}'.format(epoch, loss_total / len(lambda_p)))
            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()

            if best_loss > loss_total:
                best_loss = loss_total
                best_Z_v_list = Z_v_list
                print('\tsave best results....')

        # 测试 - 处理多个Z_v并在一个窗口中显示所有结果
        num_models = len(best_Z_v_list)

        # 收集所有结果数据
        img_Z_list = []
        delt_sup_img_list = []
        CM_map_list = []

        for i in range(num_models):
            Z_v = best_Z_v_list[i]
            delta = Z_v - Y_v  # 节点级别的差异

            # Z_v 反映射回像素
            Z_v_cpu = Z_v.cpu().detach().numpy()
            img_Z = np.reshape(Q @ Z_v_cpu, [height, width, -1])
            img_Z_list.append(img_Z)

            # 计算变化结果
            delt = np.abs(Z_v_cpu - Y_v.cpu().detach().numpy())  # [n, d]
            delt_sup_img = np.reshape(Q @ delt, [height, width, Y_v.shape[-1]])
            delt_sup_img_list.append(delt_sup_img.sum(-1))

            # 2. 设置超参数
            alfa = 0.05  # 超参数

            CM_map, labels = MRFsegmentation(sp_segments, alfa, delt.T)
            CM_map = 1 - CM_map
            CM_map_list.append(CM_map)

            # 打印结果
            print(f"模型 {i} (lambda_p={lambda_p[i]}) 超像素分割标签:", labels)
            print("超像素数量:", Ns)
            print("分割结果尺寸:", CM_map.shape)

        # 创建一个绘图窗口显示所有结果
        # fig, axes = plt.subplots(num_models + 1, 3, figsize=(15, 5 * (num_models + 1)))
        #
        # # 如果只有一个模型，需要调整axes的结构
        # if num_models == 0:
        #     axes = [axes]
        # elif num_models == 1:
        #     axes = [axes] if isinstance(axes[0], plt.Axes) else axes

        # # 第一行显示原始图像
        # # 第一张图：原始图像img_x
        # axes[0][0].imshow(img_x)
        # axes[0][0].set_title('Original Image X')
        # axes[0][0].axis('off')
        #
        # # 第二张图：原始图像img_y
        # axes[0][1].imshow(img_y[:, :, :3])
        # axes[0][1].set_title('Original Image Y')
        # axes[0][1].axis('off')
        #
        # # 第三张图：Ground Truth图像
        # try:
        #     img_gt = np.array(Image.open(ref_path), dtype=np.float32) / 255.0
        #     axes[0][2].imshow(img_gt, cmap='gray')
        #     axes[0][2].set_title('Ground Truth')
        # except:
        #     axes[0][2].text(0.5, 0.5, 'No GT Image', ha='center', va='center', transform=axes[0][2].transAxes)
        #     axes[0][2].set_title('Ground Truth')
        # axes[0][2].axis('off')
        #
        # # 为每个模型显示三张图
        # for i in range(num_models):
        #     # 第一张图：生成的img_Z
        #     axes[i + 1][0].imshow(img_Z_list[i][:, :, :3])  # ,cmap='tab10'
        #     axes[i + 1][0].set_title(f'Image Z (Model {i}, λ={lambda_p[i]})')
        #     axes[i + 1][0].axis('off')
        #
        #     # 第二张图：delt_sup_img
        #     axes[i + 1][1].imshow(delt_sup_img_list[i], cmap='jet')  #
        #     axes[i + 1][1].set_title(f'Delta Superpixel (Model {i}, λ={lambda_p[i]})')
        #     axes[i + 1][1].axis('off')
        #
        #     # 第三张图：分割结果CM_map
        #     axes[i + 1][2].imshow(CM_map_list[i], cmap='gray')
        #     axes[i + 1][2].set_title(f'MRF Segmentation (Model {i}, λ={lambda_p[i]})')
        #     axes[i + 1][2].axis('off')
        #
        # Image.fromarray((img_x * 255).astype(np.uint8)).save(os.path.join(result_path, 'original_X.jpg'))
        # Image.fromarray((img_y[:, :, :3] * 255).astype(np.uint8)).save(os.path.join(result_path, 'original_Y.jpg'))

        # # 尝试保存Ground Truth图像
        # try:
        #     img_gt = np.array(Image.open(ref_path), dtype=np.float32) / 255.0
        #     Image.fromarray((img_gt * 255).astype(np.uint8)).save(os.path.join(result_path, 'ground_truth.jpg'))
        # except:
        #     print("无法保存Ground Truth图像")

        # 保存每个模型的结果
        for i in range(num_models):
            # 保存生成的img_Z
            Image.fromarray((img_Z_list[i][:, :, :3] * 255).astype(np.uint8)).save(
                os.path.join(result_path, f'Z_model_{i}_lambda_{lambda_p[i]}.jpg')
            )

            # 保存Difference_img
            delta_normalized = ((delt_sup_img_list[i] - delt_sup_img_list[i].min()) /
                                (delt_sup_img_list[i].max() - delt_sup_img_list[i].min()) * 255).astype(np.uint8)
            Image.fromarray(delta_normalized, mode='L').save(
                os.path.join(result_path, f'D_model_{i}_lambda_{lambda_p[i]}.jpg')
            )

            # 保存分割结果CM_map
            cm_normalized = (CM_map_list[i] * 255).astype(np.uint8)
            Image.fromarray(cm_normalized, mode='L').save(
                os.path.join(result_path, f'P_model_{i}_lambda_{lambda_p[i]}.jpg')
            )

            # 计算评估指标并添加错误处理
            try:
                FP, FN, OE, FPR, FNR, OER, PCC, Kappa, F = evaluate(CM_map_list[i] * 255, ref_data)
                acc_un, acc_chg, acc_all, acc_tp = metric(CM_map_list[i] * 255, ref_data)
            except ZeroDivisionError:
                FP, FN, OE, FPR, FNR, OER, PCC, Kappa, F = 0, 0, 0, 0, 0, 0, 0, 0, 0
                print(f"警告: 模型 {i} 计算评估指标时出现除零错误，已设置默认值")

            ws.write(li, 0, epoch)
            ws.write(li, 1, lambda_p[i])
            ws.write(li, 2, FP)
            ws.write(li, 3, FN)
            ws.write(li, 4, OE)
            ws.write(li, 5, PCC)
            ws.write(li, 6, Kappa)
            ws.write(li, 7, F)

            ws.write(li, 9, acc_un)
            ws.write(li, 10, acc_chg)
            ws.write(li, 11, acc_all)
            ws.write(li, 12, acc_tp)
            li += 1
        wk.save(os.path.join(result_path, dataset + '_Eval.xls'))

if __name__ == '__main__':
    import time
    T1 = time.perf_counter()
    main()
    T2 = time.perf_counter()
    Sum_times = (T2 - T1)
    print("Sum_times:", Sum_times)
