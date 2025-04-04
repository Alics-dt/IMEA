import torch
import torch.nn as nn
import torch.nn.functional as F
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


class GatingNetwork(nn.Module):
    """门控网络，用于动态选择专家"""

    def __init__(self, input_size, num_experts):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, num_experts)
        self.softmax = nn.Softmax(dim=-1)  # 归一化为概率分布

    def forward(self, x):
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)
        gate_weights = self.softmax(logits)
        return gate_weights


class MoEEEGCNN(nn.Module):
    """Mixture of Experts EEG CNN 模型"""

    def __init__(self, num_experts=4):
        super().__init__()

        # 定义多个专家（MobileNet1D 或 EEGCNN）
        self.experts = nn.ModuleList([MobileNet1D() for _ in range(num_experts)])

        # 定义门控网络
        input_size = Config.input_channels * Config.seq_length  # 假设输入的形状为 (batch, channels, length)
        self.gating_network = GatingNetwork(input_size, num_experts)

        # 分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 22)
        )

    def forward(self, x):
        # 获取门控网络的权重
        gate_weights = self.gating_network(x.view(x.size(0), -1))  # (batch_size, num_experts)

        # 获取每个专家的输出，并将其堆叠成 (batch_size, num_experts, feature_dim)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # (batch_size, num_experts, feature_dim)

        # 根据门控网络的权重加权每个专家的输出
        gate_weights = gate_weights.unsqueeze(-1)  # (batch_size, num_experts, 1)
        # print("gate_weights:", gate_weights)
        # 移除 expert_outputs 的最后一个维度 (1) 得到 (batch_size, num_experts, feature_dim)
        expert_outputs = expert_outputs.squeeze(-1)  # (batch_size, num_experts, feature_dim)

        # 逐元素相乘并按专家维度求和
        weighted_output = torch.sum(expert_outputs * gate_weights, dim=1)  # (batch_size, feature_dim)

        # 使用分类器处理加权后的输出
        output = self.classifier(weighted_output)
        return output