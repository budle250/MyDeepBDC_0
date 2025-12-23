import torch
import torch.nn as nn
import numpy as np
import os
import argparse
import torchvision.transforms as transforms
import tqdm
from data.dataset import SetDataset
from methods.template import BaselineTrain
from methods.stl_deepbdc import STLDeepBDC
from utils import model_dict, set_gpu, set_seed


def get_radar_transforms(image_size):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def evaluate(params):
    # 1. 环境设置
    set_seed(params.seed)
    num_gpu = set_gpu(params)

    # 2. 准备数据
    print(f"Loading Novel Set from: {params.test_root}")
    transform = get_radar_transforms(params.image_size)
    target_classes = "NP,SMSP,MT"

    # batch_size=200 保证一次取够数据
    test_dataset = SetDataset(data_path=params.test_root,
                              data_file_list=target_classes,
                              batch_size=200,
                              transform=transform)

    # 3. 加载预训练的“底座”模型 (BaselineTrain)
    print(f"Loading model architecture: {params.model}...")
    pretrained_model = BaselineTrain(params, model_dict[params.model], params.num_classes)

    checkpoint_path = os.path.join(params.model_path, 'last_model.tar')
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(params.model_path, 'best_model.tar')

    if os.path.exists(checkpoint_path):
        print(f"Restoring weights from {checkpoint_path}...")
        tmp = torch.load(checkpoint_path)
        pretrained_model.load_state_dict(tmp['state'])
    else:
        raise FileNotFoundError(f"No checkpoint found at {params.model_path}")

    # 4. 构建 Few-Shot 测试模型 (STLDeepBDC)
    few_shot_model = STLDeepBDC(params, model_dict[params.model], params.n_way, params.n_shot)

    # 【核心修复】：直接移植部件，不要加包装类！
    # 把预训练好的 ResNet 骨干给它
    few_shot_model.feature = pretrained_model.feature
    # 把预训练好的 BDC 协方差模块给它
    few_shot_model.dcov = pretrained_model.dcov

    few_shot_model.cuda()
    few_shot_model.eval()

    # 5. 开始测试循环
    acc_list = []
    print(f"Start testing {params.n_way}-way {params.n_shot}-shot ({params.val_n_episode} episodes)...")

    for episode in tqdm.tqdm(range(params.val_n_episode)):
        # 检查类别数
        if len(test_dataset) < params.n_way:
            print(f"Error: Not enough classes. Need {params.n_way}, found {len(test_dataset)}")
            break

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

        if not valid_episode:
            continue

        # 【核心修复】：构造严格的 5D 张量 [Way, S+Q, C, H, W]
        input_tensor_list = []
        for i in range(params.n_way):
            s = support_images[i]
            q = query_images[i]
            # 拼接该类的 S 和 Q -> [20, 3, 224, 224]
            class_imgs = torch.cat([s, q], 0)
            # 增加维度 -> [1, 20, 3, 224, 224]
            input_tensor_list.append(class_imgs.unsqueeze(0))

        # 在第0维拼接 -> [3, 20, 3, 224, 224]
        input_tensor = torch.cat(input_tensor_list, 0)

        # 推理
        with torch.no_grad():
            # is_feature=False: 告诉模型这是图片，需要它自己提取特征
            scores = few_shot_model.set_forward(input_tensor, is_feature=False)

            # 计算精度
        q_labels_real = []
        for i in range(params.n_way):
            q_labels_real.extend([i] * params.n_query)
        q_labels_real = np.array(q_labels_real)

        acc = np.mean(scores == q_labels_real) * 100
        acc_list.append(acc)

    if len(acc_list) > 0:
        avg_acc = np.mean(acc_list)
        std_acc = np.std(acc_list) * 1.96 / np.sqrt(len(acc_list))
        print("\n" + "=" * 30)
        print(f"Final Result: {avg_acc:.2f}% ± {std_acc:.2f}%")
        print("=" * 30 + "\n")
    else:
        print("No valid episodes found.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 路径参数
    parser.add_argument('--test_root', default=r"D:\Signal Jamming Recognition\a_new\dataset\split_novel",
                        help='Path to novel classes')
    parser.add_argument('--model_path', default=r"./checkpoints/radar/ResNet18_stl_deepbdc_pretrain",
                        help='Path to saved checkpoint folder')

    # 实验设置
    parser.add_argument('--n_way', default=2, type=int)
    parser.add_argument('--n_shot', default=5, type=int)
    parser.add_argument('--n_query', default=15, type=int)
    parser.add_argument('--val_n_episode', default=600, type=int)

    # 模型参数 (必须补全，防止报错)
    parser.add_argument('--image_size', default=224, type=int)
    parser.add_argument('--model', default='ResNet18')
    parser.add_argument('--method', default='stl_deepbdc', choices=['meta_deepbdc', 'stl_deepbdc', 'protonet'])
    parser.add_argument('--num_classes', default=5, type=int)
    parser.add_argument('--reduce_dim', default=640, type=int)
    parser.add_argument('--dropout_rate', default=0.5, type=float)
    parser.add_argument('--penalty_C', default=0.1, type=float)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--seed', default=1, type=int)

    params = parser.parse_args()
    evaluate(params)