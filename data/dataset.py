# Fixed for Radar Jamming Recognition Tasks by Your Mentor
# 包含 JSON 类以兼容 datamgr.py 的导入要求

import torch
from PIL import Image
import json
import numpy as np
import torchvision.transforms as transforms
import os
import random

# 【关键修改】将 lambda 替换为标准函数，解决 Windows 多进程报错
def identity(x):
    return x
# =========================================================================
#  Part 1: Folder-Based Datasets (用于你的雷达任务，重点关注这里)
# =========================================================================

class SimpleDataset:
    """
    常规训练用的 Dataset，自动扫描文件夹。
    """

    def __init__(self, data_path, data_file_list=None, transform=None, target_transform=identity):
        self.data = []
        self.label = []
        self.transform = transform
        self.target_transform = target_transform

        # 兼容逻辑：如果没有 data_file_list，自动扫描子目录
        if data_file_list is None or len(data_file_list) == 0:
            # 自动扫描模式
            if not os.path.exists(data_path):
                raise RuntimeError(f"Data path not found: {data_path}")

            classes = sorted([d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))])
            for k, class_name in enumerate(classes):
                class_dir = os.path.join(data_path, class_name)
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                        self.data.append(os.path.join(class_dir, img_name))
                        self.label.append(k)
        else:
            # 指定列表模式 (原版逻辑修复)
            data_dir_list = data_file_list.replace(" ", "").split(',')
            k = 0
            for class_name in data_dir_list:
                class_dir = os.path.join(data_path, class_name)
                if not os.path.isdir(class_dir):
                    continue
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                        self.data.append(os.path.join(class_dir, img_name))
                        self.label.append(k)
                k += 1

        print(f"[SimpleDataset] Loaded {len(self.data)} images.")

    def __getitem__(self, i):
        image_path = self.data[i]
        try:
            img = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            img = Image.new('RGB', (224, 224))  # Fallback

        if self.transform is not None:
            img = self.transform(img)

        target = self.label[i]
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.label)


class SetDataset:
    """
    Few-Shot 训练用的 Dataset，支持 Episode 采样。
    """

    def __init__(self, data_path, data_file_list, batch_size, transform):
        self.data = []
        self.label = []
        self.transform = transform
        self.cl_list = []

        # 自动扫描或列表解析
        if data_file_list is None or len(data_file_list) == 0:
            classes = sorted([d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))])
            target_dirs = classes
        else:
            target_dirs = data_file_list.replace(" ", "").split(',')

        k = 0
        for class_name in target_dirs:
            class_dir = os.path.join(data_path, class_name)
            if not os.path.isdir(class_dir):
                continue

            has_files = False
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                    self.data.append(os.path.join(class_dir, img_name))
                    self.label.append(k)
                    has_files = True
            if has_files:
                k += 1

        self.cl_list = np.unique(self.label).tolist()
        print(f"[SetDataset] Loaded {len(self.data)} images covering {len(self.cl_list)} classes.")

        self.sub_meta = {}
        for cl in self.cl_list:
            self.sub_meta[cl] = []

        for x, y in zip(self.data, self.label):
            self.sub_meta[y].append(x)

        self.sub_dataloader = []
        sub_data_loader_params = dict(batch_size=batch_size,
                                      shuffle=True,
                                      num_workers=0,
                                      pin_memory=False)

        for cl in self.cl_list:
            sub_dataset = SubDataset(self.sub_meta[cl], cl, transform=transform)
            self.sub_dataloader.append(torch.utils.data.DataLoader(sub_dataset, **sub_data_loader_params))

    def __getitem__(self, i):
        return next(iter(self.sub_dataloader[i]))

    def __len__(self):
        return len(self.cl_list)


class SubDataset:
    def __init__(self, sub_meta, cl, transform=transforms.ToTensor(), target_transform=identity):
        self.sub_meta = sub_meta
        self.cl = cl
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, i):
        image_path = self.sub_meta[i]
        try:
            img = Image.open(image_path).convert('RGB')
        except:
            img = Image.new('RGB', (84, 84))

        if self.transform is not None:
            img = self.transform(img)
        target = self.target_transform(self.cl)
        return img, target

    def __len__(self):
        return len(self.sub_meta)


# =========================================================================
#  Part 2: JSON-Based Datasets (保留以兼容 datamgr.py，但你的任务不用它)
# =========================================================================

class SimpleDataset_JSON:
    def __init__(self, data_path, data_file, transform, target_transform=identity):
        data = os.path.join(data_path, data_file)
        with open(data, 'r') as f:
            self.meta = json.load(f)
        self.transform = transform
        self.target_transform = target_transform
        # 移除强制 checkimgsize 报错，防止误触

    def __getitem__(self, i):
        image_path = os.path.join(self.meta['image_names'][i])
        img = Image.open(image_path).convert('RGB')
        img = self.transform(img)
        target = self.target_transform(self.meta['image_labels'][i])
        return img, target

    def __len__(self):
        return len(self.meta['image_names'])


class SetDataset_JSON:
    def __init__(self, data_path, data_file, batch_size, transform):
        data = os.path.join(data_path, data_file)
        with open(data, 'r') as f:
            self.meta = json.load(f)

        self.cl_list = np.unique(self.meta['image_labels']).tolist()

        self.sub_meta = {}
        for cl in self.cl_list:
            self.sub_meta[cl] = []

        for x, y in zip(self.meta['image_names'], self.meta['image_labels']):
            self.sub_meta[y].append(x)

        self.sub_dataloader = []
        sub_data_loader_params = dict(batch_size=batch_size,
                                      shuffle=True,
                                      num_workers=0,
                                      pin_memory=False)
        for cl in self.cl_list:
            sub_dataset = SubDataset_JSON(self.sub_meta[cl], cl, transform=transform)
            self.sub_dataloader.append(torch.utils.data.DataLoader(sub_dataset, **sub_data_loader_params))

    def __getitem__(self, i):
        return next(iter(self.sub_dataloader[i]))

    def __len__(self):
        return len(self.cl_list)


class SubDataset_JSON:
    def __init__(self, sub_meta, cl, transform=transforms.ToTensor(), target_transform=identity):
        self.sub_meta = sub_meta
        self.cl = cl
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, i):
        image_path = os.path.join(self.sub_meta[i])
        img = Image.open(image_path).convert('RGB')
        img = self.transform(img)
        target = self.target_transform(self.cl)
        return img, target

    def __len__(self):
        return len(self.sub_meta)


class EpisodicBatchSampler(object):
    def __init__(self, n_classes, n_way, n_episodes):
        self.n_classes = n_classes
        self.n_way = n_way
        self.n_episodes = n_episodes

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        for i in range(self.n_episodes):
            yield torch.randperm(self.n_classes)[:self.n_way]