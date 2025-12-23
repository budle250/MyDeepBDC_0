import torch
import numpy as np
import os
import argparse
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import tqdm
from data.dataset import SetDataset
from methods.template import BaselineTrain
from methods.stl_deepbdc import STLDeepBDC
from utils import model_dict, set_gpu, set_seed


# ==========================================
# 1. 必要的辅助函数
# ==========================================
def get_radar_transforms(image_size):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


# ==========================================
# 2. 单次评估函数
# ==========================================
def evaluate_one_db(params, current_db_root, novel_classes):
    transform = get_radar_transforms(params.image_size)

    # 过滤 Novel 类
    novel_class_str = ",".join(novel_classes)

    try:
        # data_file_list 指定只读取 novel classes 的文件夹
        test_dataset = SetDataset(data_path=current_db_root,
                                  data_file_list=novel_class_str,
                                  batch_size=50,
                                  transform=transform)
    except Exception as e:
        print(f"  [Warning] Error loading {current_db_root}: {e}")
        return None

    # 检查数据是否足够
    if len(test_dataset) < params.n_way:
        print(f"  [Skip] Found {len(test_dataset)} classes, need {params.n_way}.")
        return None

    # 加载预训练骨架
    pretrained_model = BaselineTrain(params, model_dict[params.model], params.num_classes)
    checkpoint_path = os.path.join(params.model_path, 'last_model.tar')
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(params.model_path, 'best_model.tar')

    if os.path.exists(checkpoint_path):
        tmp = torch.load(checkpoint_path)
        pretrained_model.load_state_dict(tmp['state'])
    else:
        print(f"  [Error] Checkpoint not found at {params.model_path}")
        return None

    # 构建 STLDeepBDC
    few_shot_model = STLDeepBDC(params, model_dict[params.model], params.n_way, params.n_shot)
    # 移植参数
    few_shot_model.feature = pretrained_model.feature
    few_shot_model.dcov = pretrained_model.dcov

    few_shot_model.cuda()
    few_shot_model.eval()

    acc_list = []
    # 每个 dB 跑 100 轮测试
    episodes = 100

    for episode in range(episodes):
        # 随机采样
        selected_classes = np.random.choice(len(test_dataset), params.n_way, replace=False)
        support_images = []
        query_images = []
        valid_episode = True

        for i, class_idx in enumerate(selected_classes):
            imgs, _ = test_dataset[class_idx]
            if imgs.size(0) < (params.n_shot + params.n_query):
                valid_episode = False
                break
            imgs = imgs.cuda()
            s_imgs = imgs[:params.n_shot]
            q_imgs = imgs[params.n_shot: params.n_shot + params.n_query]
            support_images.append(s_imgs)
            query_images.append(q_imgs)

        if not valid_episode: continue

        # 构造输入 [Way, S+Q, C, H, W]
        input_tensor_list = []
        for i in range(params.n_way):
            class_imgs = torch.cat([support_images[i], query_images[i]], 0)
            input_tensor_list.append(class_imgs.unsqueeze(0))
        input_tensor = torch.cat(input_tensor_list, 0)

        with torch.no_grad():
            scores = few_shot_model.set_forward(input_tensor, is_feature=False)

        q_labels_real = np.array([i for i in range(params.n_way) for _ in range(params.n_query)])
        acc = np.mean(scores == q_labels_real) * 100
        acc_list.append(acc)

    if len(acc_list) > 0:
        return np.mean(acc_list)
    else:
        return None


# ==========================================
# 3. 主循环
# ==========================================
def run_all_dbs(params):
    set_seed(params.seed)
    set_gpu(params)

    raw_root = params.raw_test_root
    if not os.path.exists(raw_root):
        print(f"Error: Raw root {raw_root} not found.")
        return

    # 获取 dB 文件夹并排序
    db_folders = [d for d in os.listdir(raw_root) if os.path.isdir(os.path.join(raw_root, d))]
    try:
        # 提取 'dB' 前面的数字进行排序 (支持负数)
        db_folders.sort(key=lambda x: int(x.lower().replace('db', '')))
    except:
        db_folders.sort()

    print(f"Found dB folders: {db_folders}")

    # 这里的 Novel 类名必须和你文件夹里的名字一致
    target_novel_classes = ['NP', 'SMSP', 'MT']
    print(f"Targeting Novel Classes: {target_novel_classes}")

    results_db = []
    results_acc = []

    print("\nStarting per-dB evaluation...")
    print("-" * 40)

    for db in tqdm.tqdm(db_folders):
        current_path = os.path.join(raw_root, db)
        print(f"\nTesting on {db}...")

        acc = evaluate_one_db(params, current_path, target_novel_classes)

        if acc is not None:
            print(f"  -> Accuracy: {acc:.2f}%")
            results_db.append(db)
            results_acc.append(acc)
        else:
            print(f"  -> Failed or skipped.")

    # 绘图
    if len(results_acc) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(results_db, results_acc, marker='o', linewidth=2, linestyle='-', color='b')

        for i, txt in enumerate(results_acc):
            plt.annotate(f"{txt:.1f}", (results_db[i], results_acc[i]),
                         textcoords="offset points", xytext=(0, 10), ha='center')

        plt.title('Few-Shot Recognition Accuracy vs. SNR', fontsize=14)
        plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=12)
        plt.ylabel('Accuracy (%)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.ylim(0, 105)

        save_path = 'accuracy_vs_snr.png'
        plt.savefig(save_path, dpi=300)
        print(f"\n✅ Curve plot saved to {save_path}")
        # plt.show() # 如果是在服务器上跑，建议注释掉这一行
    else:
        print("No results to plot.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 路径参数
    parser.add_argument('--raw_test_root', default=r"D:\Signal Jamming Recognition\a_new\dataset\test",
                        help='Original path with dB subfolders')
    parser.add_argument('--model_path', default=r"./checkpoints/radar/ResNet18_stl_deepbdc_pretrain")

    # 模型与训练参数
    parser.add_argument('--image_size', default=224, type=int)
    parser.add_argument('--model', default='ResNet18')
    parser.add_argument('--method', default='stl_deepbdc', choices=['meta_deepbdc', 'stl_deepbdc', 'protonet'])
    parser.add_argument('--num_classes', default=5, type=int)
    parser.add_argument('--reduce_dim', default=640, type=int)
    parser.add_argument('--dropout_rate', default=0.5, type=float)

    # 【核心修复】补上了 penalty_C
    parser.add_argument('--penalty_C', default=0.1, type=float, help='Logistic Regression Penalty')

    # 测试参数
    parser.add_argument('--n_way', default=3, type=int)
    parser.add_argument('--n_shot', default=5, type=int)
    parser.add_argument('--n_query', default=15, type=int)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--seed', default=1, type=int)

    params = parser.parse_args()
    run_all_dbs(params)