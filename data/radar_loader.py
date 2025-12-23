import torch
import os
import json
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset


class RadarDataset(Dataset):
    """
    支持多模态输入的雷达数据集加载器 (适配 JSON 格式)
    返回: (image_tensor, signal_feature_vector, label)
    """

    def __init__(self, data_file, feature_dict_path, transform=None):
        # data_file: 我们的 radar_train.json
        # feature_dict_path: radar_features.npy

        # 1. 读取 JSON 数据列表
        with open(data_file, 'r') as f:
            raw_data = json.load(f)

        # 2. 读取特征索引
        if feature_dict_path and os.path.exists(feature_dict_path):
            self.feature_map = np.load(feature_dict_path, allow_pickle=True).item()
        else:
            print(f"Warning: Feature file {feature_dict_path} not found! Using dummy features.")
            self.feature_map = None

        self.transform = transform
        self.img_paths = []
        self.labels = []

        # 3. 自动构建标签映射 (ClassName -> 0, 1, 2...)
        # 对类别名排序，保证训练/测试时映射一致
        self.class_names = sorted(list(raw_data.keys()))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.class_names)}

        print(f"Loading data from {data_file}")
        print(f"Class Mapping: {self.class_to_idx}")

        # 4. 展平数据结构
        for cls_name, paths in raw_data.items():
            label = self.class_to_idx[cls_name]
            for path in paths:
                self.img_paths.append(path)
                self.labels.append(label)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        path = self.img_paths[i]
        label = self.labels[i]

        # 1. 加载图像
        try:
            image = Image.open(path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            image = Image.new('RGB', (84, 84))

        if self.transform:
            image = self.transform(image)

        # 2. 加载对应的1D特征
        # 注意：这里需要处理路径匹配问题
        # 我们的特征索引里存的是绝对路径，这里 path 也是绝对路径，应该能直接匹配
        # 为了稳健，也可以尝试只匹配文件名

        signal_feat = np.zeros(7, dtype=np.float32)  # 默认 7维 零向量

        if self.feature_map is not None:
            if path in self.feature_map:
                signal_feat = self.feature_map[path]
            else:
                # 尝试用文件名匹配 (以防路径分隔符差异)
                # print(f"Warning: Feature not found for {path}, check path consistency.")
                pass

        signal_feat = torch.from_numpy(signal_feat).float()

        return image, signal_feat, label


class RadarDataManager:
    def __init__(self, image_size, n_way, n_support, n_query, feature_path=None):
        super(RadarDataManager, self).__init__()
        self.image_size = image_size
        self.n_way = n_way
        self.feature_path = feature_path
        self.trans_loader = TransformLoader(image_size)

    def get_data_loader(self, data_file, aug=False):
        transform = self.trans_loader.get_composed_transform(aug)
        dataset = RadarDataset(data_file, self.feature_path, transform)

        loader = torch.utils.data.DataLoader(
            dataset, batch_size=32, shuffle=True, num_workers=0, drop_last=True
        )
        return loader


class TransformLoader:
    def __init__(self, image_size,
                 normalize_param=dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                 jitter_param=dict(Brightness=0.4, Contrast=0.4, Color=0.4)):
        self.image_size = image_size
        self.normalize_param = normalize_param
        self.jitter_param = jitter_param

    def get_composed_transform(self, aug=False):
        if aug:
            transform = transforms.Compose([
                transforms.RandomResizedCrop(self.image_size, scale=(0.8, 1.0)),
                transforms.ColorJitter(0.4, 0.4, 0.4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(**self.normalize_param)
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize(int(self.image_size * 1.15)),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(**self.normalize_param)
            ])
        return transform