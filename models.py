import torch
from config import Config
import torch.nn as nn
from config import Config

import torch
import torch.nn as nn
from config import Config


class DepthwiseSeparableConv1d(nn.Module):
    """深度可分离卷积的1D实现（保持特征图长度）"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        padding = (kernel_size - 1) // 2  # 保持长度不变
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels
        )
        self.pointwise = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class MobileNet1D(nn.Module):
    """改进的时序MobileNet结构"""

    def __init__(self):
        super().__init__()

        # 初始下采样层
        self.features = nn.Sequential(
            nn.Conv1d(Config.input_channels, 32, 3, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )

        # 构建深度可分离卷积模块
        self.features.extend(self._make_layer(32, 64, stride=1))
        self.features.extend(self._make_layer(64, 128, stride=2))
        self.features.extend(self._make_layer(128, 128, stride=1))
        self.features.extend(self._make_layer(128, 256, stride=2))
        self.features.extend(self._make_layer(256, 256, stride=1))

        # 全局平均池化替代自适应池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def _make_layer(self, in_channels, out_channels, stride):
        """构建带下采样的深度可分离卷积模块"""
        layers = []
        # 深度可分离卷积
        layers.append(
            DepthwiseSeparableConv1d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride
            )
        )
        # 需要下采样时添加最大池化
        if stride == 2:
            layers.append(nn.MaxPool1d(3, stride=2, padding=1))
        return layers

    def forward(self, x):
        x = self.features(x)
        return self.global_pool(x)


class EEGCNN1(nn.Module):
    def __init__(self):
        super().__init__()

        self.feature_extractor = MobileNet1D()

        # 动态计算分类器输入维度
        with torch.no_grad():
            dummy = torch.randn(1, Config.input_channels, Config.seq_length)
            out_features = self.feature_extractor(dummy).view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(out_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        return self.classifier(features)


class EEGCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            # 输入形状: (batch, 22, 1000)
            nn.Conv1d(Config.input_channels, Config.base_channels, 15, padding=7),
            nn.BatchNorm1d(Config.base_channels),
            nn.ReLU(),
            nn.MaxPool1d(4),  # 输出长度 1000//4=250

            nn.Conv1d(Config.base_channels, Config.base_channels * 2, 7, padding=3),
            nn.BatchNorm1d(Config.base_channels * 2),
            nn.ReLU(),
            nn.MaxPool1d(5),  # 250//5=50

            nn.Conv1d(Config.base_channels * 2, Config.base_channels * 4, 5, padding=2),
            nn.BatchNorm1d(Config.base_channels * 4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(10)  # 确保50能被10整除
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(Config.base_channels * 4 * 10, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 22)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        return self.classifier(features)
