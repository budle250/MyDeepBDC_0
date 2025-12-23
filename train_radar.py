import torch
import torch.optim as optim
import os
import json
import argparse
from data.radar_loader import RadarDataManager
from methods.multimodal_bdc import MultiModalDeepBDC


def parse_args():
    parser = argparse.ArgumentParser(description='Radar Jamming Recognition Training')
    # n_way 设为 None，稍后自动从数据中检测
    parser.add_argument('--n_way', default=None, type=int, help='训练时的类别数 (会自动覆盖)')
    parser.add_argument('--n_support', default=1, type=int, help='(仅用于Meta逻辑，此处保留占位)')
    parser.add_argument('--n_query', default=15, type=int, help='(仅用于Meta逻辑，此处保留占位)')

    parser.add_argument('--train_file', default='data/radar_train.json', help='训练数据索引')
    parser.add_argument('--val_file', default='data/radar_val.json', help='验证数据索引')
    parser.add_argument('--feature_file', default='data/radar_features.npy', help='特征文件')
    parser.add_argument('--epochs', default=100, type=int, help='训练轮数')
    parser.add_argument('--lr', default=0.001, type=float, help='学习率')
    return parser.parse_args()


def get_class_count(json_file):
    """辅助函数：读取JSON获取真实的类别数量"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    return len(data.keys())


def train(args):
    # 0. 自动检测 n_way (防止 4类数据 用 5类模型 的情况)
    real_n_way = get_class_count(args.train_file)
    print(f"Detected {real_n_way} classes in training set. Setting n_way={real_n_way}.")
    args.n_way = real_n_way

    # 1. 数据加载器 (Standard Batch Loader)
    # 注意：radar_loader 里硬编码了 batch_size=32，这里直接用
    print("Initializing Data Loaders...")
    base_datamgr = RadarDataManager(84, args.n_way, args.n_support, args.n_query, args.feature_file)
    base_loader = base_datamgr.get_data_loader(args.train_file, aug=True)

    val_datamgr = RadarDataManager(84, args.n_way, args.n_support, args.n_query, args.feature_file)
    val_loader = val_datamgr.get_data_loader(args.val_file, aug=False)

    # 2. 模型初始化
    print(f"Initializing MultiModalDeepBDC with n_way={args.n_way}...")

    # 构建一个临时对象传参
    class MockParams:
        n_way = args.n_way

    model = MultiModalDeepBDC(MockParams(), args.n_way, args.n_support)
    model = model.cuda()

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    # 学习率调整策略
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = torch.nn.CrossEntropyLoss()

    # 3. 训练循环
    print("Start Training Loop...")
    best_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for i, (x, feat, y) in enumerate(base_loader):
            # x: [32, 3, 84, 84], feat: [32, 7], y: [32]
            x = x.cuda()
            feat = feat.cuda()
            y = y.cuda().long()  # 确保标签是 Long 类型

            optimizer.zero_grad()

            # 前向传播
            scores = model(x, feat)  # output: [32, n_way]

            # --- 关键修复 ---
            # 直接使用 DataLoader 提供的真实标签 y
            loss = criterion(scores, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # 计算训练准确率
            _, predicted = torch.max(scores.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()

        scheduler.step()
        train_acc = 100 * correct / total
        avg_loss = total_loss / len(base_loader)

        print(f"Epoch {epoch + 1}/{args.epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}%")

        # 简单的验证逻辑 (每个 Epoch 跑一次)
        if (epoch + 1) % 5 == 0:
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for vx, vfeat, vy in val_loader:
                    vx, vfeat, vy = vx.cuda(), vfeat.cuda(), vy.cuda().long()
                    vscores = model(vx, vfeat)
                    _, vpred = torch.max(vscores.data, 1)
                    val_total += vy.size(0)
                    val_correct += (vpred == vy).sum().item()

            val_acc = 100 * val_correct / (val_total + 1e-8)
            print(f"   >>> Validation Acc: {val_acc:.2f}%")

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), 'best_radar_model.pth')
                print(f"   >>> Best Model Saved (Acc: {best_acc:.2f}%)")


if __name__ == '__main__':
    args = parse_args()
    train(args)