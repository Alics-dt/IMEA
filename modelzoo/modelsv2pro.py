import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from config import Config


class DepthwiseSeparableConv1d(nn.Module):
    """深度可分离卷积的1D实现（保持特征图长度）"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        padding = (kernel_size - 1) // 2  # 保持长度不变
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class MobileNet1D(nn.Module):
    """支持多级特征拼接的时序MobileNet"""

    def __init__(self, input_channels=None, output_features=256):
        super().__init__()
        in_channels = input_channels or Config.input_channels

        # 初始下采样层
        self.initial_layer = nn.Sequential(
            nn.Conv1d(in_channels, 32, 3, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True)
        )

        # 分层管理的中间层
        self.middle_blocks = nn.ModuleList([
            self._make_layer(32, 64, stride=1),  # Block 0
            self._make_layer(64, 128, stride=2),  # Block 1
            self._make_layer(128, 128, stride=1),  # Block 2
            self._make_layer(128, 256, stride=2),  # Block 3
            self._make_layer(256, 256, stride=1)  # Block 4
        ])

        # 特征融合层（可选）
        self.feature_fusion = nn.Sequential(
            nn.Conv1d(320, output_features, 1),  # 64+256=320 → output_features
            nn.BatchNorm1d(output_features),
            nn.ReLU(inplace=True)
        )

        # 自适应池化层
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def _make_layer(self, in_channels, out_channels, stride):
        """构建可分离卷积模块"""
        layers = [
            DepthwiseSeparableConv1d(in_channels, out_channels, 3, stride),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if stride == 2:
            layers.append(nn.MaxPool1d(3, stride=2, padding=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        # 初始特征 [B, C, L] → [B, 32, L/2]
        x = self.initial_layer(x)

        # 存储需要拼接的特征
        concat_features = []

        # 处理每个中间块
        for i, block in enumerate(self.middle_blocks):
            x = block(x)
            if i == 0:  # 第一个中间块输出 [B, 64, L/2]
                concat_features.append(self.global_pool(x))  # [B, 64, 1]
            elif i == 4:  # 最后一个中间块输出 [B, 256, L/8]
                concat_features.append(self.global_pool(x))  # [B, 256, 1]

        # 拼接特征 [B, 320, 1]
        fused = torch.cat(concat_features, dim=1)

        # 通道压缩 [B, 320, 1] → [B, output_features, 1]
        if hasattr(self, 'feature_fusion'):
            fused = self.feature_fusion(fused)

        return fused.squeeze(-1)  # [B, output_features]


class TransformerGatingNetwork(nn.Module):
    """基于 Transformer 注意力的门控网络"""

    def __init__(self, input_size, num_experts, num_heads=2, hidden_dim=128):
        super().__init__()

        # 多头自注意力（关注不同时间步的 EEG 特征）
        self.attention = nn.MultiheadAttention(embed_dim=input_size, num_heads=num_heads, batch_first=True)

        # MLP 层
        self.fc1 = nn.Linear(input_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_experts)

        # 门控归一化
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        x: shape [B, T, C] -> [batch_size, 时间步, 通道数]
        """
        x = x.permute(0, 2, 1)  # 变换为 (batch_size, 1000, 22) 适配 MultiheadAttention
        attn_output, attn_weights = self.attention(x, x, x)  # (B, T, C), (B, T, T)
        pooled = attn_output.mean(dim=1)  # 时间维度池化

        x = F.gelu(self.fc1(pooled))  # 使用 GELU 代替 ReLU
        logits = self.fc2(x)
        gate_weights = self.softmax(logits)  # 归一化专家权重

        return gate_weights, attn_weights  # 输出专家权重 & 注意力矩阵


class MoEEEGCNN(nn.Module):
    """Mixture of Experts EEG CNN 模型"""

    def __init__(self, num_experts=4):
        super().__init__()

        # 定义多个专家（MobileNet1D 或 EEGCNN）
        self.experts = nn.ModuleList([MobileNet1D() for _ in range(num_experts)])

        # 定义门控网络
        self.gating_network = TransformerGatingNetwork(input_size=Config.input_channels, num_experts=num_experts)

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
        gate_weights, attn_weights = self.gating_network(x)  # (batch_size, num_experts)

        # 获取每个专家的输出
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # (batch_size, num_experts, feature_dim)
        # print(expert_outputs.shape)
        # 逐元素相乘并按专家维度求和
        gate_weights = gate_weights.unsqueeze(-1)  # (batch_size, num_experts, 1)
        expert_outputs = expert_outputs.squeeze(-1)  # (batch_size, num_experts, feature_dim)
        weighted_output = torch.sum(expert_outputs * gate_weights, dim=1)  # (batch_size, feature_dim)

        # 使用分类器处理加权后的输出
        output = self.classifier(weighted_output)
        return output #, gate_weights, attn_weights  # 返回分类结果 + 可解释性信息


# def visualize_attention(attn_weights, title="Attention Heatmap"):
#     """
#     可视化注意力热图
#     :param attn_weights: shape [T, T]，时间步之间的注意力关系
#     """
#     attn_weights = attn_weights.detach().cpu().numpy()
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(attn_weights, cmap="coolwarm", annot=False, fmt=".2f")
#     plt.title(title)
#     plt.xlabel("Time Step")
#     plt.ylabel("Time Step")
#     plt.show()
#
#
# def visualize_expert_weights(gate_weights, title="Expert Selection Weights"):
#     """
#     可视化专家选择权重
#     :param gate_weights: shape [num_experts]，不同专家的选择概率
#     """
#     gate_weights = gate_weights.detach().cpu().numpy()
#     plt.figure(figsize=(6, 4))
#     plt.bar(range(len(gate_weights)), gate_weights, color="royalblue")
#     plt.xlabel("Expert Index")
#     plt.ylabel("Weight")
#     plt.title(title)
#     plt.show()
#
model = MoEEEGCNN(num_experts=4)
print(model)
# x = torch.randn(8, 22, 250)  # EEG 输入 (batch=1, time=250, channels=22)
#
# output, gate_weights, attn_weights = model(x)
#
# # 可视化注意力热图
# visualize_attention(attn_weights[0])  # 绘制注意力
#
# # 可视化专家选择
# visualize_expert_weights(gate_weights[0])