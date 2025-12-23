import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. 引用我们在 network/resnet_ca.py 里定义的网络
#请确保 network/resnet_ca.py 已经创建好了！
from network.resnet_ca import resnet12_ca

# 2. 引用 DeepBDC 的核心计算模块
from methods.bdc_module import BDC


class SignalFeatureEncoder(nn.Module):
    """
    处理一维雷达信号特征（如熵、峭度、偏度等）
    """

    def __init__(self, input_dim, output_dim):
        super(SignalFeatureEncoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.Sigmoid()  # 输出作为 Gate 注意力门控
        )

    def forward(self, x):
        return self.fc(x)


class MultiModalRadarNet(nn.Module):
    """
    适配 Two-Stage Pipeline 的多模态网络
    包含：ResNet+CA (图像) + MLP (信号) + BDC (度量)
    """

    def __init__(self, num_classes=64, use_coordinate_attn=True):
        super(MultiModalRadarNet, self).__init__()

        # --- 1. 图像分支 (Backbone) ---
        # 使用我们特制的 ResNet12_CA
        # input_channels=3 (如果是灰度图记得改成1)
        self.image_encoder = resnet12_ca(num_classes=num_classes, input_channels=3)

        # 移除原 ResNet 自带的 FC (因为我们要自己接 BDC)
        if hasattr(self.image_encoder, 'fc'):
            self.image_encoder.fc = nn.Identity()

        self.feat_dim = 640  # ResNet12 默认输出通道

        # --- 2. 信号特征分支 ---
        self.signal_input_dim = 7  # 假设7维手工特征
        self.signal_encoder = SignalFeatureEncoder(self.signal_input_dim, self.feat_dim)

        # --- 3. BDC 模块 ---
        # input_dim=[通道数, 高, 宽] -> ResNet12输出是 640x5x5
        self.bdc_pool = BDC(is_vec=True, input_dim=[self.feat_dim, 5, 5], dimension_reduction=None)

        # --- 4. 分类器 (Stage 1 预训练专用) ---
        # BDC 输出维度 d*(d+1)/2
        self.fc = nn.Linear(int(self.feat_dim * (self.feat_dim + 1) / 2), num_classes)

    def forward(self, x, feature_only=False):
        """
        x: 可能是 Tensor (仅图像) 或 Tuple (图像, 手工特征)
        feature_only: True 时返回空间特征图 [B, C, H, W]，用于 Meta-Stage
        """

        # --- A. 数据解包与鲁棒处理 ---
        if isinstance(x, (list, tuple)):
            x_img, x_handcrafted = x
        else:
            # 如果 DataLoader 只返回了图片，我们造一个全0的信号特征防止报错
            x_img = x
            batch_size = x_img.size(0)
            x_handcrafted = torch.zeros(batch_size, self.signal_input_dim).to(x_img.device)

        # --- B. 提取特征 ---
        # 1. 图像特征 [B, 640, 5, 5]
        # 注意：resnet12_ca 的 forward 返回的就是 feature map
        f_map = self.image_encoder(x_img)

        # 2. 信号特征 [B, 640]
        f_gate = self.signal_encoder(x_handcrafted)

        # --- C. 多模态融合 (Feature Rectification) ---
        # 利用信号特征给图像特征加权
        # [B, 640, 5, 5] * [B, 640, 1, 1]
        f_fused = f_map * f_gate.unsqueeze(-1).unsqueeze(-1)

        # --- D. 输出控制 ---

        # 🟢 Meta-Training / 验证阶段
        # 返回空间特征图，供外部 MetaDeepBDC 计算距离
        if feature_only:
            return f_fused

            # 🔴 Pre-Training 训练阶段
        # 走完 BDC + FC，输出分类 Logits
        x_bdc = self.bdc_pool(f_fused)  # [B, Dim]
        logits = self.fc(x_bdc)  # [B, Num_Classes]

        return logits