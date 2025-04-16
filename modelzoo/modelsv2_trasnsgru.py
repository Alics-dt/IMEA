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
        layers = [DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size=3, stride=stride)]
        if stride == 2:
            layers.append(nn.MaxPool1d(3, stride=2, padding=1))
        return layers

    def forward(self, x):
        x = self.features(x)
        return self.global_pool(x)


class TransformerGRUGatingNetwork(nn.Module):
    """
    Transformer + GRU 融合的门控网络
    输入：x shape [B, T, C]（batch_size, 时间步, 通道数）
    输出：专家权重 gate_weights: [B, num_experts]
          注意力权重 attn_weights: [B, T, T]
    """

    def __init__(self, input_size, num_experts, num_heads=2, hidden_dim=128, gru_hidden=64):
        super().__init__()

        # Transformer部分
        self.attention = nn.MultiheadAttention(embed_dim=input_size, num_heads=num_heads, batch_first=True)

        # GRU部分
        self.gru = nn.GRU(input_size=input_size, hidden_size=gru_hidden, batch_first=True, bidirectional=True)

        # 融合 & MLP门控
        self.fc1 = nn.Linear(input_size + gru_hidden * 2, hidden_dim)  # concat后输入
        self.fc2 = nn.Linear(hidden_dim, num_experts)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        x: [B, T, C]
        """
        # === Transformer 注意力 ===
        attn_output, attn_weights = self.attention(x, x, x)  # (B, T, C)

        # === GRU 循环结构 ===
        gru_out, _ = self.gru(x)  # (B, T, gru_hidden * 2)

        # === 融合：拼接最后时间步的GRU + 平均后的Attention ===
        attn_pooled = attn_output.mean(dim=1)  # (B, C)
        gru_last = gru_out[:, -1, :]  # (B, gru_hidden*2)
        fusion = torch.cat([attn_pooled, gru_last], dim=-1)  # (B, C + H*2)

        # === 门控权重 ===
        x = F.gelu(self.fc1(fusion))
        logits = self.fc2(x)
        gate_weights = self.softmax(logits)  # (B, num_experts)

        return gate_weights, attn_weights


class MoEEEGCNN(nn.Module):
    """Mixture of Experts EEG CNN 模型"""

    def __init__(self, num_experts=4):
        super().__init__()

        # 定义多个专家（MobileNet1D 或 EEGCNN）
        self.experts = nn.ModuleList([MobileNet1D() for _ in range(num_experts)])

        # 定义门控网络
        self.gating_network = TransformerGRUGatingNetwork(input_size=Config.input_channels, num_experts=num_experts)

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
# model = MoEEEGCNN(num_experts=4)
# print(model)
# x = torch.randn(8, 22, 250)  # EEG 输入 (batch=1, time=250, channels=22)
#
# output, gate_weights, attn_weights = model(x)
#
# # 可视化注意力热图
# visualize_attention(attn_weights[0])  # 绘制注意力
#
# # 可视化专家选择
# visualize_expert_weights(gate_weights[0])