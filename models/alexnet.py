"""
手写 AlexNet 卷积神经网络（完整复刻原论文结构）
论文: ImageNet Classification with Deep Convolutional Neural Networks (Krizhevsky 2012)
"""
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class AlexNet(nn.Module):
    """
    AlexNet 完整实现

    Args:
        num_classes: 分类数（ImageNet=1000）
        dropout: Dropout 概率
    """
    def __init__(self, num_classes: int = 1000, dropout: float = 0.5) -> None:
        super().__init__()

        # ----- 卷积特征提取器 -----
        self.features = nn.Sequential(
            # Conv1: 3→64, 11x11, s4, p2
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv2: 64→192, 5x5, p2
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv3: 192→384, 3x3, p1
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Conv4: 384→256, 3x3, p1
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Conv5: 256→256, 3x3, p1
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        # ----- 自适应池化 → 固定 6x6 -----
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        # ----- 全连接分类头 -----
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
