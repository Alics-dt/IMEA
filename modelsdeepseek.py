import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGSubExpert(nn.Module):
    """EEG专用子专家模块（含时序特征提取）"""

    def __init__(self, in_channels=22, seq_len=1000, hidden_dim=128):
        super().__init__()
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.MaxPool1d(4),
            nn.Dropout(0.3)
        )
        self.attention = nn.Sequential(
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * (seq_len // 4), hidden_dim),
            nn.ELU(),
            nn.Dropout(0.4)
        )

    def forward(self, x):
        x = self.temporal_conv(x)  # [batch, 64, 250]
        attn = self.attention(x)  # [batch, 1, 250]
        x = x * attn
        x = x.flatten(1)
        return self.fc(x)  # [batch, hidden_dim]


class EEGExpertLayer(nn.Module):
    """带负载均衡的专家层"""

    def __init__(self, num_subexperts=4, in_channels=22, seq_len=1000):
        super().__init__()
        self.subexperts = nn.ModuleList([
            EEGSubExpert(in_channels, seq_len, 128)
            for _ in range(num_subexperts)
        ])

        # 改进的路由网络
        self.router = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=50, stride=10),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(16, num_subexperts)
        )

    def forward(self, x):
        # 计算子专家权重
        route_weights = F.softmax(self.router(x), dim=-1)  # [batch, num_subexperts]

        # 获取子专家输出
        expert_outputs = torch.stack([expert(x) for expert in self.subexperts], dim=1)

        # 加权组合
        output = torch.einsum('bse,bs->be', expert_outputs, route_weights)

        # 计算子专家均衡损失
        sub_balance_loss = self._compute_balance_loss(route_weights)

        return output, sub_balance_loss

    def _compute_balance_loss(self, weights):
        # 鼓励子专家均衡使用
        avg_weight = weights.mean(dim=0)
        entropy = -torch.sum(avg_weight * torch.log(avg_weight + 1e-9))
        return -entropy  # 最大化熵


class DeepSeekEEGMoE(nn.Module):
    """带双重负载均衡的EEG-MoE模型"""

    def __init__(self,
                 num_classes=22,
                 num_experts=8,
                 num_subexperts=4,
                 in_channels=22,
                 seq_len=1000):
        super().__init__()

        # 主专家层
        self.experts = nn.ModuleList([
            EEGExpertLayer(num_subexperts, in_channels, seq_len)
            for _ in range(num_experts)
        ])

        # 门控网络
        self.gate = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=100),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, num_experts)
        )

        # 修正后的分类头
        self.classifier = nn.Sequential(
            nn.Linear(128, 256),  # 输入维度与专家层输出匹配
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)  # 直接输出22个通道的预测
        )

    def forward(self, x):
        # 输入形状: (batch, 22, 1000)

        # 计算主门控权重
        gate_weights = F.softmax(self.gate(x), dim=-1)  # [batch, num_experts]

        # 获取专家输出及子专家均衡损失
        expert_outputs = []
        sub_losses = []
        for expert in self.experts:
            out, loss = expert(x)
            expert_outputs.append(out)
            sub_losses.append(loss)

        # 主专家组合
        expert_stack = torch.stack(expert_outputs, dim=1)  # [batch, num_experts, 128]
        moe_output = torch.einsum('bne,bn->be', expert_stack, gate_weights)  # [batch, 128]

        # 计算主专家均衡损失
        main_balance_loss = self._compute_balance_loss(gate_weights)

        # 总均衡损失
        total_balance_loss = main_balance_loss + torch.stack(sub_losses).mean()

        # 修正后的分类输出
        outputs = self.classifier(moe_output)  # [batch, 22]

        return outputs, total_balance_loss

    def _compute_balance_loss(self, weights):
        avg_weight = weights.mean(dim=0)
        entropy = -torch.sum(avg_weight * torch.log(avg_weight + 1e-9))
        return -entropy  # 最大化熵
