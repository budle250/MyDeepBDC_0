import torch
import torch.nn as nn
import torch.nn.functional as F

# 确保引用路径正确，根据你的实际文件结构调整
#from network.resnet import resnet12

from network.resnet_ca import resnet12_ca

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
    修正版：适配 Two-Stage Pipeline 的多模态网络
    """

    def __init__(self, num_classes=64, use_coordinate_attn=True):
        super(MultiModalRadarNet, self).__init__()

        # 1. 图像分支 (Backbone)
        # 假设 resnet12 内部已经集成了 use_coordinate_attn 参数的处理
        # 如果没有，你需要手动修改 ResNet 的定义，或者在这里硬编码
        self.image_encoder = resnet12_ca(num_classes=num_classes)
        # 移除原 ResNet 自带的 FC (因为我们要自己接 BDC)
        if hasattr(self.image_encoder, 'fc'):
            self.image_encoder.fc = nn.Identity()

        self.feat_dim = 640  # ResNet12 默认输出通道

        # 2. 信号特征分支
        self.signal_input_dim = 7  # 假设7维手工特征
        self.signal_encoder = SignalFeatureEncoder(self.signal_input_dim, self.feat_dim)

        # 3. BDC 模块 (仅在 Stage 1 或特定模式下使用)
        # 注意：DeepBDC 也就是 BDC Pool
        self.bdc_pool = BDC(is_vec=True, input_dim=[self.feat_dim, 5, 5], dimension_reduction=None)

        # 4. 分类器 (Stage 1 预训练用的)
        # BDC 输出维度 d*(d+1)/2
        self.fc = nn.Linear(int(self.feat_dim * (self.feat_dim + 1) / 2), num_classes)

    def forward(self, x, feature_only=False):
        """
        x: 可以是 Tensor (仅图像) 或 Tuple (图像, 手工特征)
        feature_only: 如果为 True，返回空间特征图 [B, C, H, W]，用于 Meta-Stage
        """

        # --- 1. 数据解包逻辑 ---
        # 这里的逻辑是为了兼容 DataManager 可能返回的不同格式
        if isinstance(x, (list, tuple)):
            x_img, x_handcrafted = x
        else:
            # 如果 dataloader 只返回了图像 (比如在验证阶段或者为了跑通代码)
            # 我们必须造一个假的或者全0的手工特征，防止报错 (鲁棒性设计)
            x_img = x
            # 创建全0特征作为 fallback，或者报错
            # 这里建议先跑通图像流，多模态数据加载需要修改 dataset.py
            batch_size = x_img.size(0)
            x_handcrafted = torch.zeros(batch_size, self.signal_input_dim).to(x_img.device)

        # --- 2. 图像路径 ---
        # 注意：我们需要 ResNet 返回 feature map 而不是 logits
        # 许多 ResNet 实现的 forward 直接过 FC。我们需要访问它的 feature 提取部分
        # 假设 image_encoder 有 layer1...layer4
        # 更安全的做法是直接调用 image_encoder(x) 但要确保它被修改过不跑 FC
        # 或者我们在这里手动写 ResNet 的 forward 流程（如果 self.image_encoder 是完整网络）

        # 假设 self.image_encoder 是标准的 ResNet12，它的 forward 输出的是 features (因为我上面把 fc 设为了 Identity)
        # 但标准的 ResNet12 forward 包含 avgpool。我们需要 spatial features。
        # 最稳妥的方法：假设 resnet 提供了获取 pre-pool 特征的方法，或者我们只用它的层
        # 这里假设 x_img 进去出来的是 [B, 640, 5, 5] (需要确认你的ResNet代码)
        if hasattr(self.image_encoder, 'forward_features'):
            f_map = self.image_encoder.forward_features(x_img)
        else:
            # 这是一个赌博，取决于你的 resnet.py 怎么写的
            # 如果是 DeepBDC 官方的 resnet.py，forward 最后是 avgpool + flatten
            # 所以你需要去改 resnet.py 增加 forward_features
            # 暂时假设你已经改好了
            f_map = self.image_encoder(x_img)
            # 如果出来的是 [B, 640]，说明被池化了，这就糟了。DeepBDC 需要 spatial。
            # 务必检查 ResNet 输出维度！

        # --- 3. 信号路径 ---
        f_gate = self.signal_encoder(x_handcrafted)  # [B, 640]

        # --- 4. 多模态融合 (Feature Rectification) ---
        # [B, 640, 5, 5] * [B, 640, 1, 1]
        # 这里的 unsqueeze 是关键，把 vector 变成 spatial gate
        if f_map.dim() == 4:
            f_fused = f_map * f_gate.unsqueeze(-1).unsqueeze(-1)
        else:
            # 如果 f_map 已经被池化成向量了，就直接乘
            f_fused = f_map * f_gate

        # ==========================================
        # 关键分支：决定输出什么
        # ==========================================

        # 🟢 情况 A：Meta-Training 阶段 / Few-Shot 验证
        # 外部的 MetaDeepBDC 需要拿空间特征去算 Support/Query 的联合分布
        if feature_only:
            return f_fused  # 返回 [B, 640, 5, 5]

        # 情况 B：Pre-Training 阶段 (计算 CrossEntropy)
        # 需要走完 BDC + FC 输出 Logits
        x_bdc = self.bdc_pool(f_fused)  # 变成向量 [B, Dim]
        logits = self.fc(x_bdc)  # 变成分类分数 [B, Num_Classes]

        return logits