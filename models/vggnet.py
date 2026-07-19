"""
手写 VGG16 卷积神经网络（完整复刻原论文结构）
论文: Very Deep Convolutional Networks for Large-Scale Image Recognition (Simonyan 2014)

VGG16 结构特点：
  - 全部使用 3x3 小卷积核 + 2x2 最大池化
  - 通过堆叠更多卷积层来增加网络深度
  - 共 13 个卷积层 + 3 个全连接层 = 16 层
"""
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class VGG16(nn.Module):
    """
    VGG16 完整实现（标准配置 D）

    Args:
        num_classes: 分类数（ImageNet=1000）
        dropout: Dropout 概率
    """
    def __init__(self, num_classes: int = 1000, dropout: float = 0.5) -> None:
        super().__init__()

        # ----- 卷积特征提取器（13个卷积层）-----
        # block1: 2 × Conv(64) → MaxPool
        # block2: 2 × Conv(128) → MaxPool
        # block3: 3 × Conv(256) → MaxPool
        # block4: 3 × Conv(512) → MaxPool
        # block5: 3 × Conv(512) → MaxPool
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 5
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ----- 自适应池化 → 固定 7x7 -----
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        # ----- 全连接分类头（3层）-----
        # 注意：顺序必须与 torchvision 官方 VGG16 权重一致
        # classifier.0 = Linear, classifier.1 = ReLU, classifier.2 = Dropout, ...
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
