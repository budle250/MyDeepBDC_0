import numpy as np
import torch
import torch.nn as nn
import torch.optim
import time
import os
import argparse
import torchvision.transforms as transforms

# 假设你已经把刚才修改好的 dataset.py 放到了 data 文件夹下
# 如果你的 dataset.py 改名为 radar_dataset.py，请相应修改 import
from data.dataset import SimpleDataset, SetDataset
from methods.template import BaselineTrain
from utils import *


def get_radar_transforms(image_size):
    # 雷达时频图的预处理
    # 注意：雷达图通常不需要随机裁剪(RandomResizedCrop)，因为截断可能会丢失时频特征
    # 这里使用 Resize + CenterCrop 保证尺寸一致，或者直接 Resize
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),  # 某些干扰(如噪声)可以翻转，某些(如拖引)翻转可能改变物理含义，需根据实际情况调整
        transforms.ToTensor(),
        # 归一化参数建议重新计算你的雷达数据集的 mean 和 std
        # 这里暂时沿用 ImageNet 的参数以防止冷启动困难
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def train(params, base_loader, val_loader, model, stop_epoch):
    trlog = {}
    trlog['args'] = vars(params)
    trlog['train_loss'] = []
    trlog['val_loss'] = []
    trlog['train_acc'] = []
    trlog['val_acc'] = []
    trlog['max_acc'] = 0.0
    trlog['max_acc_epoch'] = 0

    # 优化器配置
    if params.method in ['stl_deepbdc', 'meta_deepbdc']:
        # DeepBDC 特有的优化策略，分别优化骨干网络和协方差温度参数
        bas_params = filter(lambda p: id(p) != id(model.dcov.temperature), model.parameters())
        optimizer = torch.optim.SGD([
            {'params': bas_params},
            {'params': model.dcov.temperature, 'lr': params.t_lr}],
            lr=params.lr, weight_decay=params.wd, nesterov=True, momentum=0.9)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=params.lr, weight_decay=params.wd, nesterov=True,
                                    momentum=0.9)

    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=params.milestones,
                                                        gamma=params.gamma)

    if not os.path.isdir(params.checkpoint_dir):
        os.makedirs(params.checkpoint_dir)

    print(f"Start training for {stop_epoch} epochs...")

    for epoch in range(0, stop_epoch):
        start = time.time()
        model.train()

        # 训练一个 epoch
        trainObj, top1 = model.train_loop(epoch, base_loader, optimizer)

        # 验证逻辑
        model.eval()
        if params.val == 'meta' and val_loader is not None:
            # Few-shot 验证
            valObj, acc = model.meta_test_loop(val_loader)
            trlog['val_loss'].append(valObj)
            trlog['val_acc'].append(acc)

            # 保存最佳模型
            if acc > trlog['max_acc']:
                print(f"--> Best model found at epoch {epoch}! Acc: {acc:.2f}")
                trlog['max_acc'] = acc
                trlog['max_acc_epoch'] = epoch
                outfile = os.path.join(params.checkpoint_dir, 'best_model.tar')
                torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile)

        # 定期保存
        if epoch % params.save_freq == 0:
            outfile = os.path.join(params.checkpoint_dir, '{:d}.tar'.format(epoch))
            torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile)

        # 保存最后一个 epoch
        if epoch == stop_epoch - 1:
            outfile = os.path.join(params.checkpoint_dir, 'last_model.tar')
            torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile)

        trlog['train_loss'].append(trainObj)
        trlog['train_acc'].append(top1)

        # 保存日志
        torch.save(trlog, os.path.join(params.checkpoint_dir, 'trlog'))
        lr_scheduler.step()

        # 安全获取验证集精度：如果列表为空，显示 0.00
        current_val_acc = trlog['val_acc'][-1] if len(trlog['val_acc']) > 0 else 0.0
        print(
            f"Epoch {epoch} | Time: {(time.time() - start) / 60:.2f}m | Train Loss: {trainObj:.2f} | Train Acc: {top1:.2f} | Val Acc: {current_val_acc:.2f}")
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Radar Jamming Recognition Training Pipeline')

    # --- 核心数据参数 ---
    # 这里的 default 就是你要修改的地方！
    # 建议使用绝对路径，例如: r'D:\Datasets\Radar_Jamming_Spectrograms'
    # 加上 r，直接复制你的文件夹路径
    parser.add_argument('--data_root', default=r'D:\Signal Jamming Recognition\a_new\dataset\combined_all_snr', type=str,
                        help='path to radar dataset root')
    parser.add_argument('--image_size', default=224, type=int,
                        help='Radar spectrogram input size (224 is standard for ResNet)')

    # --- 训练参数 ---
    parser.add_argument('--batch_size', default=64, type=int, help='batch size')
    parser.add_argument('--lr', type=float, default=0.05, help='initial learning rate')
    parser.add_argument('--wd', type=float, default=5e-4, help='weight decay')
    parser.add_argument('--t_lr', type=float, default=0.05, help='temperature learning rate for DeepBDC')
    parser.add_argument('--gamma', type=float, default=0.1, help='learning rate decay factor')
    parser.add_argument('--milestones', nargs='+', type=int, default=[50, 80], help='milestones for scheduler')
    parser.add_argument('--epoch', default=100, type=int, help='total epochs')
    parser.add_argument('--gpu', default='0', help='gpu id')
    parser.add_argument('--seed', default=1, type=int, help='random seed')

    # --- 模型参数 ---
    parser.add_argument('--model', default='ResNet18', choices=['ResNet12', 'ResNet18'], help='Backbone model')
    parser.add_argument('--method', default='stl_deepbdc', choices=['meta_deepbdc', 'stl_deepbdc', 'protonet'],
                        help='Algorithm')
    parser.add_argument('--reduce_dim', default=640, type=int, help='BDC dimension reduction')
    parser.add_argument('--dropout_rate', default=0.5, type=float, help='dropout rate')

    # --- 验证参数 (Few-shot setting) ---
    parser.add_argument('--val', default='meta', choices=['meta', 'none'], help='validation type')
    parser.add_argument('--val_n_episode', default=200, type=int, help='number of episodes for validation')
    parser.add_argument('--val_n_way', default=5, type=int, help='N-way classification')
    parser.add_argument('--n_shot', default=1, type=int, help='K-shot support')
    parser.add_argument('--n_query', default=15, type=int, help='Q-query samples')
    parser.add_argument('--save_freq', default=10, type=int, help='save frequency')
    # 在 parser 定义区域添加这一行
    parser.add_argument('--num_workers', default=4, type=int, help='number of data loading workers')
    params = parser.parse_args()

    # 设置环境
    num_gpu = set_gpu(params)
    set_seed(params.seed)

    # 路径检查
    if not os.path.exists(params.data_root):
        raise FileNotFoundError(f"Data root not found: {params.data_root}. Please check --data_root argument.")

    # ---------------------------------------------------------
    # 自动推断类别数量 (Critical for Custom Radar Dataset)
    # ---------------------------------------------------------
    # 假设 data_root 下面每个文件夹是一个类别
    subfolders = [d for d in os.listdir(params.data_root) if os.path.isdir(os.path.join(params.data_root, d))]
    params.num_classes = len(subfolders)
    print(f"Detected {params.num_classes} classes in {params.data_root}: {subfolders}")

    if params.num_classes < params.val_n_way:
        print(
            f"Warning: Total classes ({params.num_classes}) < N-way ({params.val_n_way}). Reducing N-way to {params.num_classes}.")
        params.val_n_way = params.num_classes

    # ---------------------------------------------------------
    # 构建 DataLoaders
    # ---------------------------------------------------------
    transform = get_radar_transforms(params.image_size)

    # 1. Base Loader (用于常规预训练)
    # 使用我们在 dataset.py 中定义的 SimpleDataset
    # 注意：这里我们传入 data_file_list=None，让 Dataset 自动扫描 data_root
    train_dataset = SimpleDataset(data_path=params.data_root, data_file_list=None, transform=transform)

    base_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=params.batch_size,
        shuffle=True,
        num_workers=params.num_workers,  # <--- 改成这就对了
        pin_memory=True
    )

    # 2. Val Loader (用于 Meta Validation)
    # 如果你想在预训练阶段监控 Few-shot 性能
    val_loader = None
    if params.val == 'meta':
        # 注意：这里 SetDataset 需要一种逻辑来从 data_root 中切分出验证集
        # 为了简化，这里暂时使用全部数据进行采样模拟 (Warning: Data Leakage if not careful)
        # 正规做法是将 data_root 分为 train_folder 和 val_folder
        # 这里假设 data_root 包含了所有数据，我们仅做简单的运行测试
        print("Initializing Meta-Validation Loader...")

        # 如果你有专门的验证集文件夹，请修改这里
        # val_data_root = os.path.join(os.path.dirname(params.data_root), 'val')
        val_data_root = params.data_root

        # 这里的 data_file_list 传 None 或空字符串，依赖 SetDataset 的自动扫描
        val_dataset = SetDataset(data_path=val_data_root, data_file_list="", batch_size=params.val_n_way,
                                 transform=transform)

        # 包装成 Episodic Sampler
        # 注意：SetDataset 返回的是一个 DataLoader 列表，DeepBDC 原版逻辑比较绕
        # 这里我们使用 DeepBDC 原版逻辑兼容的 EpisodicBatchSampler 如果需要，
        # 但 SetDataset 的 __getitem__ 已经返回了一个 episode 的数据

        # 由于 dataset.py 中的 SetDataset 比较特殊，它是一个 DataLoader 的集合
        # 这里的 val_loader 其实是一个迭代器或者简单的 loader
        # 为了匹配 model.meta_test_loop，我们需要遵循原版接口
        val_loader = val_dataset  # SetDataset 自身实现了 __getitem__ 返回 batch

    # ---------------------------------------------------------
    # 模型初始化与训练
    # ---------------------------------------------------------
    # 加载 DeepBDC 模型
    model = BaselineTrain(params, model_dict[params.model], params.num_classes)
    model = model.cuda()

    params.checkpoint_dir = f'./checkpoints/radar/{params.model}_{params.method}_pretrain'

    # 开始训练
    model = train(params, base_loader, val_loader, model, params.epoch)