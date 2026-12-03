import copy
import math
import torch
import numpy as np
from user_tool.dataload import getSARData, getRGBData, getP0Data, getSARData0, liu_showresult, getRGBData0
from models.MCAE import MCAE, clNet
from user_tool.utils import save_img_ch1, save_img_ch3, minmaxscaler, otsu,save_matrix_heatmap_visual
from skimage.restoration import denoise_tv_chambolle
import cv2
import torch.nn as nn
import torch.nn.functional as F
from user_tool.evaluate import select_eva, evaluate, metric
import itertools
import torch.nn as nn
from models.loss import ContrastiveLoss, Smooth_contrastive
import xlwt
import os
import matplotlib.pyplot as plt
import random
import datetime

EPS = 1e-12


def normalize_features(features):
    return F.normalize(features, p=2, dim=1, eps=EPS)


def stable_diff(f1, f2, branch=None):
    f1 = normalize_features(f1)
    f2 = normalize_features(f2)
    # fixed_xchg_asym: branch 1 keeps F2 active (F1 detached); branch 2 keeps F1 active (F2 detached).
    if branch == 1:
        f1 = f1.detach()
    elif branch == 2:
        f2 = f2.detach()
    return torch.sqrt(torch.mean((f1 - f2) ** 2, dim=1) + EPS)


def finite_or_raise(name, *values):
    for value in values:
        if not torch.isfinite(value).all().item():
            raise FloatingPointError('non-finite {}'.format(name))

def showresult(data):
    data = np.expand_dims(data, -1)
    result = np.concatenate([data, data, data], -1)
    return result

def data_Norm(data, norm=True):
    if norm:
        min = np.amin(data)
        max = np.amax(data)
        result = (data - min) / (max - min)
    return result

def check_dir(dir):
    if not os.path.exists(dir):
        os.mkdir(dir)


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
    try:
        grad_clip = float(os.environ.get('SG_GRAD_CLIP', '1.0'))
    except ValueError as exc:
        raise ValueError('SG_GRAD_CLIP must be a finite float >= 0') from exc
    if not math.isfinite(grad_clip) or grad_clip < 0.0:
        raise ValueError('SG_GRAD_CLIP must be a finite float >= 0')
    try:
        coteach = int(os.environ.get('SG_COTEACH', '1'))
        asym = int(os.environ.get('SG_ASYM', '1'))
    except ValueError as exc:
        raise ValueError('SG_COTEACH and SG_ASYM must be 0 or 1') from exc
    if coteach not in {0, 1}:
        raise ValueError('SG_COTEACH must be 0 or 1')
    if asym not in {0, 1}:
        raise ValueError('SG_ASYM must be 0 or 1')
    try:
        branch_noise = float(os.environ.get('SG_BRANCH_NOISE', '0.05'))
    except ValueError as exc:
        raise ValueError('SG_BRANCH_NOISE must be a finite float in [0.0, 1.0]') from exc
    if not math.isfinite(branch_noise) or not 0.0 <= branch_noise <= 1.0:
        raise ValueError('SG_BRANCH_NOISE must be a finite float in [0.0, 1.0]')
    seed_env = os.environ.get('SG_SEED', '0').strip()
    seed_map = {}
    seed_override = 0
    if '=' in seed_env:
        # per-dataset form: SG_SEED=ShuguangVillage2=1,Italy=13
        for part in seed_env.split(','):
            key, _, val = part.partition('=')
            seed_map[key.strip()] = int(val.strip())
    else:
        try:
            seed_override = int(seed_env)
        except ValueError as exc:
            raise ValueError("SG_SEED must be an integer (0 = per-dataset default) or a Dataset=seed map") from exc
    datasets_env = os.environ.get('SG_DATASETS', '').strip()
    dataset_filter = {d.strip() for d in datasets_env.split(',') if d.strip()} if datasets_env else None
    print(f'ABLATION_CONFIG coteach={coteach} asym={asym} branch_noise={branch_noise} seed={seed_map or seed_override} datasets={dataset_filter}')

    Recon_type='CrossRecon_fixbrand'
    fea_type='Fea_Con'
    try:
        epochs = int(os.environ.get('SG_EPOCHS', '50'))
        iters = int(os.environ.get('SG_ITERS', '100'))
    except ValueError as exc:
        raise ValueError('SG_EPOCHS and SG_ITERS must be positive integers') from exc
    if epochs < 1 or iters < 1:
        raise ValueError('SG_EPOCHS and SG_ITERS must be positive integers')
    for dataset in ['ShuguangVillage2', 'Italy', 'Tianhe', '#4Gloucester']:
        if dataset_filter is not None and dataset not in dataset_filter:
            continue
        if dataset == 'Tianhe':
            ds_seed = seed_map.get(dataset, seed_override) or 2021
            setup_seed(ds_seed)
            img1_path = 'step1_ST/Tianhe/Z_model_0_lambda_0.4.jpg'
            img2_path = 'dataset/Tianhe/im2.bmp'
            ref_path = 'dataset/Tianhe/im3.bmp'
            pse_path = 'step1_ST/Tianhe/P_model_0_lambda_0.4.jpg'
            m = 0.2
        elif dataset == 'ShuguangVillage2':
            ds_seed = seed_map.get(dataset, seed_override) or 1
            setup_seed(ds_seed)
            img1_path = 'step1_ST/ShuguangVillage2/Z_model_0_lambda_0.9.jpg'
            img2_path = 'dataset/ShuguangVillage2/im2.png'
            ref_path = 'dataset/ShuguangVillage2/im3.png'
            pse_path = 'step1_ST/ShuguangVillage2/P_model_0_lambda_0.9.jpg'
            m = 0.1

        elif dataset == 'Italy':
            ds_seed = seed_map.get(dataset, seed_override) or 13
            setup_seed(ds_seed)
            img1_path = 'step1_ST/Italy/Z_model_0_lambda_0.9.jpg'
            img2_path = 'dataset/Italy/im2.bmp'
            ref_path = 'dataset/Italy/im3.bmp'
            pse_path = 'step1_ST/Italy/P_model_0_lambda_0.9.jpg'
            m = 0.1

        elif dataset == '#4Gloucester':
            ds_seed = seed_map.get(dataset, seed_override) or 2022
            setup_seed(ds_seed)
            img1_path = 'step1_ST/#4Gloucester/Z_model_0_lambda_0.9.jpg'
            img2_path = 'dataset/#4Gloucester/im2.jpg'
            ref_path = 'dataset/#4Gloucester/im3.jpg'
            pse_path = 'step1_ST/#4Gloucester/P_model_0_lambda_0.9.jpg'
            m = 0.1

        result_suffix = ''
        if coteach == 0:
            result_suffix += '_noCT'
        if asym == 0:
            result_suffix += '_noSG'
        if branch_noise > 0.0:
            result_suffix += '_bn' + str(branch_noise).replace('.', 'p')
        default_seeds = {'Tianhe': 2021, 'ShuguangVillage2': 1, 'Italy': 13, '#4Gloucester': 2022}
        if ds_seed != default_seeds[dataset]:
            result_suffix += '_s' + str(ds_seed)
        result_suffix += '_probe'
        result_path0 = 'result_SGBCTN_release/' + dataset + '_' + str(m) + "_" + fea_type + result_suffix + "/"
        result_path = os.path.join(result_path0)
        if os.path.exists(result_path):
            raise FileExistsError('Probe result directory already exists; refusing to overwrite: {}'.format(result_path))
        if not os.path.exists(result_path):
            os.makedirs(result_path)
        check_dir(result_path)

        Channels = 20

        img1_data = getRGBData(img1_path)
        img2_data = getRGBData(img2_path)
        cva_ref_data = cv2.imread(pse_path)[..., 0]
        ref_data = cv2.imread(ref_path)[..., 0]
        # GT binarized before metrics (JPEG edge artifacts)
        ref_data = ((ref_data > 127).astype(np.uint8)) * 255
        sz_img1 = img1_data.shape
        sz_img2 = img2_data.shape

        N = sz_img1[1] * sz_img1[2] * sz_img1[3]
        img1_data = img1_data.cuda()
        img2_data = img2_data.cuda()
        # pse_data = pse_data.cuda()

        # Randomly initializing
        pcx_2 = torch.rand(sz_img1[1], sz_img1[2], sz_img1[3]).cuda()
        pcx_1 = torch.rand(sz_img1[1], sz_img1[2], sz_img1[3]).cuda()
        print('Randomly initializing Pc: {}'.format(torch.sum(pcx_1) / pcx_1.numel()))

        model_1 = MCAE(sz_img1[1], Channels, sz_img2[1], Channels).cuda()
        model_2 = MCAE(sz_img1[1], Channels, sz_img2[1], Channels).cuda()

        net_1 = clNet(2 * Channels, 1).cuda()
        net_2 = clNet(2 * Channels, 1).cuda()
        BCE = torch.nn.MSELoss().cuda()
        SCL = Smooth_contrastive().cuda()
        CL = ContrastiveLoss().cuda()
        ReconstructionLoss = torch.nn.MSELoss().cuda()

        '''双分类器'''
        optimizer1 = torch.optim.RMSprop([{'params': model_1.parameters(), 'lr': 0.001},
                                          {'params': model_2.parameters(), 'lr': 0.001},
                                          {'params': net_1.parameters(), 'lr': 0.001},
                                          {'params': net_2.parameters(), 'lr': 0.001}
                                          ])  # weight_decay=0
        params = [param for group in optimizer1.param_groups for param in group['params']]


        i = 1
        wk = xlwt.Workbook()
        ws = wk.add_sheet('analysis')
        ws.write(0, 0, "epoch")
        ws.write(0, 1, "m")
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

        GlobalMask = torch.ones(img1_data.shape[-2:]).cuda()
        last_pse_data_1 = torch.zeros_like(getP0Data(pse_path).unsqueeze(0)).cuda()
        last_pse_data_2 = torch.zeros_like(getP0Data(pse_path).unsqueeze(0)).cuda()
        for epoch in range(epochs):
            if epoch == 0:
                pse_path_1 = pse_path
                pse_path_2 = pse_path
                pse_data_1 = getP0Data(pse_path).unsqueeze(0).cuda()
                pse_data_2 = getP0Data(pse_path).unsqueeze(0).cuda()
                pse_data_c = getP0Data(pse_path).unsqueeze(0).cuda()
            else:
                pse_path_1 = result_path + str(epoch - 1) + '_' + 'bestresult_1.jpg'
                pse_path_2 = result_path + str(epoch - 1) + '_' + 'bestresult_2.jpg'
                pse_data_1 = getP0Data(pse_path_1).unsqueeze(0).cuda()
                pse_data_2 = getP0Data(pse_path_2).unsqueeze(0).cuda()
                pse_path = result_path + str(epoch - 1) + '_' + 'bestresult.jpg'
                pse_path_c = result_path + str(epoch - 1) + '_' + 'bestresult.jpg'
                pse_data_c = getP0Data(pse_path).unsqueeze(0).cuda()

            # co-teaching
            if epoch % 1 == 0 and coteach == 1:
                pse_data_1, pse_data_2 = pse_data_2, pse_data_1   #CO-teaching
                # pse_data_1, pse_data_2 = pse_data_1, pse_data_2  #without CO-teaching
            loss_best = 9999999
            model_1.train()
            model_2.train()
            for iter in range(iters):
                if branch_noise > 0.0:
                    img2_b1 = img2_data + torch.randn_like(img2_data) * branch_noise
                    img2_b2 = img2_data + torch.randn_like(img2_data) * branch_noise
                else:
                    img2_b1 = img2_data
                    img2_b2 = img2_data
                iteration_state = {
                    'model_1': copy.deepcopy(model_1.state_dict()),
                    'model_2': copy.deepcopy(model_2.state_dict()),
                    'net_1': copy.deepcopy(net_1.state_dict()),
                    'net_2': copy.deepcopy(net_2.state_dict()),
                    'optimizer': copy.deepcopy(optimizer1.state_dict()),
                }
                if 'model_1':
                    F1_brand1, F2_brand1, x1_recon_brand1, x2_recon_brand1 = model_1(img1_data, img2_b1)
                    if Recon_type == 'CrossRecon_fixbrand':
                        reconLoss_1 = ReconstructionLoss(x1_recon_brand1, img2_b1)
                        reconLoss_2 = ReconstructionLoss(x2_recon_brand1, img1_data)
                    else:
                        reconLoss_1 = ReconstructionLoss(x1_recon_brand1, img1_data)
                        reconLoss_2 = ReconstructionLoss(x2_recon_brand1, img2_b1)
                    Loss_Reconstruct_1 = (reconLoss_1 + reconLoss_2) / 2

                    diff_1 = stable_diff(F1_brand1, F2_brand1, branch=(1 if asym else None))

                    unchanged_weithts = pse_data_1.sum() / (sz_img1[2] * sz_img1[3])
                    changed_weithts = 1 - unchanged_weithts
                    weight = pse_data_2 * 1 + (1 - pse_data_2) * m

                    Loss_CL_1 = CL(diff_1, pcx_1, unchanged_weithts)
                    pos_fea_1 = torch.cat([F1_brand1, F2_brand1], dim=1)
                    pre_data_1 = net_1(pos_fea_1)
                    Loss_Classify_1 = torch.mean((pre_data_1 - pse_data_c) ** 2 * weight)


                if 'model_2':
                    F1_brand2, F2_brand2, x1_recon_brand2, x2_recon_brand2 = model_2(img1_data, img2_b2)

                    if Recon_type == 'CrossRecon_fixbrand':
                        reconLoss_1 = ReconstructionLoss(x1_recon_brand2, img2_b2)
                        reconLoss_2 = ReconstructionLoss(x2_recon_brand2, img1_data)
                    else:
                        reconLoss_1 = ReconstructionLoss(x1_recon_brand2, img1_data)
                        reconLoss_2 = ReconstructionLoss(x2_recon_brand2, img2_b2)
                    Loss_Reconstruct_2 = (reconLoss_1 + reconLoss_2) / 2

                    diff_2 = stable_diff(F1_brand2, F2_brand2, branch=(2 if asym else None))
                    
                    unchanged_weithts = pse_data_2.sum() / (sz_img1[2] * sz_img1[3])
                    changed_weithts = 1 - unchanged_weithts
                    weight = pse_data_2 * 1 + (1 - pse_data_2) * m
                    Loss_CL_2 = CL(diff_2, pcx_2, unchanged_weithts)

                    pos_fea_2 = torch.cat([F1_brand2, F2_brand2], dim=1)
                    pre_data_2 = net_2(pos_fea_2)

                    Loss_Classify_2 = torch.mean((pre_data_2 - pse_data_c) ** 2 * weight)


                if iter <= 20:
                    loss = 1000 + Loss_Reconstruct_1 + Loss_Classify_1 + Loss_Reconstruct_2 + Loss_Classify_2
                else:
                    loss = Loss_Reconstruct_1 + Loss_Reconstruct_2 + 3 * (
                                Loss_CL_1 + Loss_CL_2) + Loss_Classify_1 + Loss_Classify_2

                try:
                    finite_or_raise('loss components', loss, Loss_CL_1, Loss_CL_2,
                                    Loss_Classify_1, Loss_Classify_2,
                                    Loss_Reconstruct_1, Loss_Reconstruct_2)
                except FloatingPointError:
                    model_1.load_state_dict(iteration_state['model_1'])
                    model_2.load_state_dict(iteration_state['model_2'])
                    net_1.load_state_dict(iteration_state['net_1'])
                    net_2.load_state_dict(iteration_state['net_2'])
                    optimizer1.load_state_dict(iteration_state['optimizer'])
                    optimizer1.zero_grad()
                    print('SKIP_NONFINITE iter={}'.format(iter))
                    continue

                optimizer1.zero_grad()
                loss.backward(retain_graph=False)
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip)
                optimizer1.step()

                info = ''
                if torch.isfinite(loss).all().item() and loss_best > loss:
                    loss_best = loss
                    pre_data_best_1 = pre_data_1
                    pre_data_best_2 = pre_data_2
                    diff_best_1 = diff_1
                    diff_best_2 = diff_2
                    pos1_fea_best = pos_fea_1
                    pos2_fea_best = pos_fea_2
                    x1_recon_best_1 = x1_recon_brand1
                    x1_recon_best_2 = x1_recon_brand2
                    x2_recon_best_1 = x2_recon_brand1
                    x2_recon_best_2 = x2_recon_brand2
                    info = '\tsave best results....'
                else:
                    info = ''

                if iter % 10 == 0 or len(info) > 0:
                    print(
                        'epoch:{},iter: {}, diff:{:.8f}-{:.8f}, pcx:{:.8f}-{:.8f},  CL:{:.8f}-{:.8f}, classify:{:.8f}-{:.8f}, reconstruct:{:.8f}-{:.8f}, total_loss: {}, {}'.
                        format(epoch, iter,
                               torch.sum(diff_best_1) / diff_best_1.numel(),
                               torch.sum(diff_best_2) / diff_best_2.numel(),
                               torch.sum(pcx_1) / pcx_1.numel(), torch.sum(pcx_2) / pcx_2.numel(),
                               Loss_CL_1, Loss_CL_2,
                               Loss_Classify_1, Loss_Classify_2,
                               Loss_Reconstruct_1, Loss_Reconstruct_2,
                               loss,
                               info))
            '''第一路生成差异图'''
            pre_data_1 = pre_data_best_1.squeeze(0).detach()
            pcx_1 = pre_data_1
            img1_1 = diff_best_1.squeeze().cpu().detach().numpy()
            img2_1_raw = pcx_1.squeeze().cpu().detach().numpy()
            np.save(result_path + str(epoch) + '_rawpcx_1.npy', img2_1_raw)
            img2_1 = pcx_1.squeeze().cpu().detach().numpy()
            last_pcx_1 = pcx_1 if epoch == 0 else last_pcx_1 + pcx_1
            img2_1 = (last_pcx_1 / (epoch + 1)).squeeze().detach().cpu().numpy()

            last_pc = cv2.imread(pse_path_1)[..., 0]

            Fbefore = 0
            thresh = np.array(list(range(80, 250))) / 255
            best_th = 0
            for th in thresh:
                seclect_result = np.where(img2_1 > th, 255, 0)
                F0 = 1 / np.mean((seclect_result - last_pc) ** 2 + 1e-15)
                if F0 > Fbefore:
                    cv2.imwrite(result_path + str(epoch) + '_' + 'bestresult_1.jpg', showresult(seclect_result))
                    Fbefore = F0
                    best_th = th
            print('\nbest_th=======================', best_th)
            bestresult_1 = cv2.imread(result_path + str(epoch) + '_' + 'bestresult_1.jpg')[..., 0]

            '''第二路生成差异图'''
            pre_data_2 = pre_data_best_2.squeeze(0).detach()
            pcx_2 = pre_data_2
            img1_2 = diff_best_2.squeeze().cpu().detach().numpy()
            img2_2_raw = pcx_2.squeeze().cpu().detach().numpy()
            np.save(result_path + str(epoch) + '_rawpcx_2.npy', img2_2_raw)
            img2_2 = pcx_2.squeeze().cpu().detach().numpy()

            last_pcx_2 = pcx_2 if epoch == 0 else last_pcx_2 + pcx_2
            img2_2 = (last_pcx_2 / (epoch + 1)).squeeze().detach().cpu().numpy()
            fused_avg = 0.5 * (img2_1 + img2_2)
            np.save(result_path + str(epoch) + '_fused_avg.npy', fused_avg.astype(np.float32))

            last_pc = cv2.imread(pse_path_2)[..., 0]
            Fbefore = 0
            thresh = np.array(list(range(80, 250))) / 255

            best_th = 0
            for th in thresh:
                seclect_result = np.where(img2_2 > th, 255, 0)

                F0 = 1 / np.mean((seclect_result - last_pc) ** 2 + 1e-15)
                if F0 > Fbefore:
                    cv2.imwrite(result_path + str(epoch) + '_' + 'bestresult_2.jpg', showresult(seclect_result))
                    Fbefore = F0
                    best_th = th
            print('\nbest_th=======================', best_th)
            bestresult_2 = cv2.imread(result_path + str(epoch) + '_' + 'bestresult_2.jpg')[..., 0]

            '''融合策略'''
            bestresult = 0.5*bestresult_1 + 0.5*bestresult_2

            GlobalMask = np.where(bestresult_1 == bestresult_2, 1, 0)
            GlobalMask = torch.from_numpy(GlobalMask).float().cuda()
            GlobalMask = np.where(bestresult_1 == bestresult_2, 1, 0)

            GlobalMask = torch.from_numpy(GlobalMask).float().cuda()

            cv2.imwrite(result_path + str(epoch) + '_' + 'bestresult.jpg', showresult(bestresult))

        FP, FN, OE, FPR, FNR, OER, PCC, Kappa, F = evaluate(bestresult, ref_data)
        acc_un, acc_chg, acc_all, acc_tp = metric(bestresult, ref_data)

        ws.write(i, 0, epoch)
        ws.write(i, 1, m)
        ws.write(i, 2, FP)
        ws.write(i, 3, FN)
        ws.write(i, 4, OE)
        ws.write(i, 5, PCC)
        ws.write(i, 6, Kappa)
        ws.write(i, 7, F)

        ws.write(i, 9, acc_un)
        ws.write(i, 10, acc_chg)
        ws.write(i, 11, acc_all)
        ws.write(i, 12, acc_tp)

        i += 1

        wk.save(result_path + dataset + str(m) + '_Eval.xls')


if __name__ == '__main__':
    import time

    T1 = time.perf_counter()
    main()
    T2 = time.perf_counter()
    Sum_times = (T2 - T1)
    print("Sum_times:", Sum_times)
