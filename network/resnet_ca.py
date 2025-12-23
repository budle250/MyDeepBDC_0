import torch.nn as nn
import torch
import torch.nn.functional as F


# ==========================================
# 1. 核心创新：Coordinate Attention (保持不变，你的写得很好)
# ==========================================
class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        # 针对雷达图：分别对高度(频率)和宽度(时间)进行池化
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()  # 高效激活函数

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        # 特征分解
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        # 拼接与变换
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        # 特征分割与重组
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        # 生成注意力图
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        # 加权
        out = identity * a_w * a_h
        return out


# ==========================================
# 2. 基础卷积块 (3x3 Conv)
# ==========================================
def conv3x3(in_planes, out_planes):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, padding=1, bias=False)


# ==========================================
# 3. 修正后的 ResNet Block (包含 Shortcut)
# ==========================================
class Block(nn.Module):
    def __init__(self, in_planes, planes, stride=1, drop_rate=0.0):
        super(Block, self).__init__()
        # ResNet12 的典型结构：3个卷积层
        self.conv1 = conv3x3(in_planes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv3x3(planes, planes)
        self.bn3 = nn.BatchNorm2d(planes)

        self.pool = nn.MaxPool2d(2)
        self.stride = stride
        self.drop_rate = drop_rate

        # 嵌入 Coordinate Attention
        self.ca = CoordAtt(planes, planes)

        # 🚨 关键修正：定义残差连接 (Shortcut)
        # 如果输入通道 != 输出通道，或者 stride != 1，需要用 1x1 卷积调整维度
        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        # 计算残差路径 (Identity)
        residual = x
        if self.downsample is not None:
            residual = self.downsample(x)

        # 主路径
        out = F.leaky_relu(self.bn1(self.conv1(x)), negative_slope=0.1)
        out = F.leaky_relu(self.bn2(self.conv2(out)), negative_slope=0.1)
        out = self.bn3(self.conv3(out))

        # 🚨 关键修正：加入残差 (在 Attention 之前还是之后有争议，但在 FSL 中通常是加完残差再做后续处理)
        # 这里我们采用 DeepBDC/DeepEMD 的常见做法：
        # Conv -> Add Residual -> Activation -> Pooling
        # 但既然我们嵌入了 CA，建议顺序：Conv -> CA -> Add Residual -> Relu -> Pool

        # 1. 应用注意力 (增强特征)
        out = self.ca(out)

        # 2. 加残差 (ResNet 核心)
        out += residual

        # 3. 最后的激活与池化
        out = F.leaky_relu(out, negative_slope=0.1)
        out = self.pool(out)

        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        return out


# ==========================================
# 4. ResNet12 主体
# ==========================================
class ResNet12CA(nn.Module):
    def __init__(self, avg_pool=False, drop_rate=0.0, dropblock_size=5, num_classes=64, input_channels=3):
        """
        Args:
            input_channels: 默认为3。如果你的雷达图是单通道灰度图，请在初始化时传入 1。
        """
        super(ResNet12CA, self).__init__()
        self.inplanes = input_channels

        # 通道配置 [64, 160, 320, 640] (DeepBDC 标准)
        self.layer1 = Block(input_channels, 64, drop_rate=drop_rate)
        self.layer2 = Block(64, 160, drop_rate=drop_rate)
        self.layer3 = Block(160, 320, drop_rate=drop_rate)
        self.layer4 = Block(320, 640, drop_rate=drop_rate)

        self.num_features = 640

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 增加鲁棒性：如果输入是单通道但模型期望3通道（反之亦然），可以在这里处理
        # 但最好的方式是在 dataloader 里处理好。

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # 输出 [B, 640, 5, 5] (假设输入 84x84)
        return x


def resnet12_ca(**kwargs):
    return ResNet12CA(**kwargs)