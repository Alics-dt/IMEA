import os
import time
import torch
import logging
import matplotlib
import seaborn as sns
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from config import Config  # 配置文件模块
from modelzoo.modelsv2 import MoEEEGCNN  # 自定义模型类
from data_loader import get_dataloaders  # 数据加载器函数
import warnings

# 忽略所有警告信息（如 DeprecationWarning 等），避免干扰日志输出
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib.pyplot as plt

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号


class ActivationMaximization:
    def __init__(self, model, target_layer, target_channel=None, device='cuda'):
        """
        Args:
            model: 目标神经网络模型
            target_layer: 要最大化的目标层（nn.Module）
            target_channel: 要最大化的通道索引（None表示整个层的激活）
            device: 计算设备
        """
        self.model = model.to(device)
        self.target_layer = target_layer
        self.target_channel = target_channel
        self.device = device

        # 注册钩子获取目标层激活
        self.activation = None
        self.hook = target_layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        """钩子函数，保存目标层的激活"""
        self.activation = output

    def __del__(self):
        self.hook.remove()  # 移除钩子

    def generate(self, input_shape=(22, 1000), steps=300, lr=0.1, l2_decay=1e-3, blur_every=50, blur_sigma=1):
        """
        生成最大化激活的输入模式

        Args:
            input_shape: 输入形状 (channels, time_steps)
            steps: 优化步数
            lr: 学习率
            l2_decay: L2正则化系数
            blur_every: 每多少步应用高斯模糊
            blur_sigma: 高斯模糊sigma参数
        """
        # 初始化随机输入
        optimized_input = torch.randn(1, *input_shape, requires_grad=True, device=self.device)

        # 优化过程
        optimizer = torch.optim.Adam([optimized_input], lr=lr)

        for i in tqdm(range(steps)):
            optimizer.zero_grad()

            # 前向传播获取激活
            self.model(optimized_input)

            if self.activation is None:
                raise ValueError("未捕获到目标层激活")

            # 计算损失（负激活 + L2正则化）
            if self.target_channel is not None:
                loss = -self.activation[:, self.target_channel].mean()
            else:
                loss = -self.activation.mean()

            loss = loss + l2_decay * torch.norm(optimized_input)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 周期性应用高斯模糊
            if blur_every > 0 and i % blur_every == 0:
                optimized_input.data = self._gaussian_blur(optimized_input.data, sigma=blur_sigma)

        return optimized_input.detach().cpu().squeeze(0)

    def _gaussian_blur(self, tensor, sigma=1):
        """应用高斯模糊（平滑优化结果）"""
        if sigma == 0:
            return tensor

        # 创建1D高斯核
        kernel_size = int(2 * np.ceil(2 * sigma) + 1)
        channels = tensor.shape[1]

        # 生成高斯核
        x = torch.arange(kernel_size).float() - (kernel_size - 1) / 2
        kernel = torch.exp(-x ** 2 / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, -1).repeat(channels, 1, 1).to(self.device)

        # 应用卷积实现模糊
        padding = (kernel_size - 1) // 2
        blurred = torch.nn.functional.conv1d(
            tensor,
            kernel,
            padding=padding,
            groups=channels
        )
        return blurred

    @staticmethod
    def visualize_pattern(pattern, channel_labels, fs=250, title="EEG Activation Pattern"):
        plt.figure(figsize=(18, 9))

        # --------------------------
        # 主热力图（通道名称按脑区着色）
        # --------------------------
        ax_main = plt.subplot2grid((4, 4), (0, 0), rowspan=3, colspan=3)

        # 定义脑区与颜色（与之前一致）
        brain_regions = {
            'Frontal（额叶）': ['FP1-F7', 'FP2-F8', 'FP1-F3', 'FP2-F4'],
            'Central（中央区）': ['C3-Cz', 'Cz-C4', 'F3-C3', 'F4-C4', 'T3-C3', 'C4-T4'],
            'Temporal（颞叶）': ['F7-T3', 'T3-T5', 'F8-T4', 'T4-T6', 'A1-T3', 'T4-A2'],
            'Parietal（顶叶）': ['C3-P3', 'P3-O1', 'C4-P4', 'P4-O2'],
            'Occipital（枕叶）': ['T5-O1', 'T6-O2']
        }

        colors = {
            'Frontal（额叶）': '#ff9999',  # 粉色
            'Central（中央区）': '#66b3ff',  # 蓝色
            'Temporal（颞叶）': '#99ff99',  # 绿色
            'Parietal（顶叶）': '#ffcc99',  # 橙色
            'Occipital（枕叶）': '#c2c2f0'  # 淡紫色
        }

        # 为通道标签设置颜色
        label_colors = []
        for label in channel_labels:
            for region, channels in brain_regions.items():
                if label in channels:
                    label_colors.append(colors[region])
                    break

        # 绘制主热力图
        sns.heatmap(
            pattern.numpy(),
            cmap="RdBu_r",
            yticklabels=channel_labels,
            cbar_kws={"label": "Activation Strength"},
            ax=ax_main
        )

        # 设置通道标签颜色
        for ytick, color in zip(ax_main.get_yticklabels(), label_colors):
            ytick.set_color(color)
            ytick.set_fontweight('bold')

        ax_main.set_title(title, fontsize=14)
        ax_main.set_xlabel("Time (samples)", fontsize=12)
        ax_main.set_ylabel("Channels (Color-Coded by Brain Region)", fontsize=12)

        # --------------------------
        # 辅助分析面板（右侧图例 + 时间序列 + 功率谱）
        # --------------------------

        # (A) 脑区颜色图例
        ax_brain = plt.subplot2grid((4, 4), (0, 3), rowspan=1)
        for region, color in colors.items():
            ax_brain.barh(region, 0, color=color, label=region)
        ax_brain.legend(title="Brain Regions", loc='center', fontsize=10)
        ax_brain.axis('off')

        # (B) 时间序列（示例通道：C3-Cz）
        ax_time = plt.subplot2grid((4, 4), (3, 0), colspan=4)
        sample_points = np.arange(pattern.shape[1])
        channel_idx = channel_labels.index('T3-C3')  # 确保通道存在
        ax_time.plot(sample_points, pattern[channel_idx], color='#2c7bb6', linewidth=1)
        ax_time.set_xlabel(f"Time (samples) @ {fs} Hz → 0-{fs // 2} Hz", fontsize=10)
        ax_time.set_ylabel("Amplitude (T3-C3)", fontsize=10)
        ax_time.grid(alpha=0.3)

        # (C) 功率谱分析
        ax_spectrum = plt.subplot2grid((4, 4), (1, 3), rowspan=2)
        from scipy.signal import welch
        f, Pxx = welch(pattern[channel_idx], fs=fs, nperseg=250)
        ax_spectrum.plot(f, Pxx, color='#d7191c', linewidth=1)
        ax_spectrum.set_xlim(0, 30)  # 聚焦 0-30 Hz
        ax_spectrum.set_xlabel('Frequency (Hz)', fontsize=8)
        ax_spectrum.set_ylabel('Power', fontsize=8)
        ax_spectrum.set_title('T3-C3 Power Spectrum', fontsize=9)
        ax_spectrum.grid(alpha=0.3)

        # 保存图片
        plt.savefig('am_plot.png', dpi=600, bbox_inches='tight')  # 高分辨率保存
        # 参数说明：
        # - 'high_resolution_plot.png': 图片文件名
        # - dpi=300: 分辨率设置为300 DPI，适合用于论文
        # - bbox_inches='tight': 自动裁剪图片周围的空白区域
        plt.tight_layout()
        plt.show()


device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else
                      "cpu")
print("Using device:", device)
# 假设 model 是你的 MoEEEGCNN 实例
model = MoEEEGCNN(num_experts=4).eval()
model.load_state_dict(torch.load("../best_fold1.pth", map_location=device))  # 加载预训练权重

# 选择目标层（例如第一个专家的最后一个卷积层）
target_layer = model.experts[0].features[3].pointwise
# target_layer = model.gating_network.fc1
# target_layer = model.classifier[4]

# 创建Activation Maximization实例
am = ActivationMaximization(model, target_layer, target_channel=0)  # 最大化第0个通道

# 假设生成的模式形状为 (22, 1000)
CHANNEL_LABELS = [
    'FP1-F7', 'F7-T3', 'T3-T5', 'T5-O1', 'FP2-F8', 'F8-T4', 'T4-T6', 'T6-O2',
    'A1-T3', 'T3-C3', 'C3-Cz', 'Cz-C4', 'C4-T4', 'T4-A2', 'FP1-F3', 'F3-C3',
    'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2'
]
# 生成模式（示例）
pattern = am.generate(input_shape=(22, 1000))

# 可视化结果
ActivationMaximization.visualize_pattern(
    pattern,
    CHANNEL_LABELS,
    fs=250,  # 假设采样率250Hz
    title="Expert 0 - Max Activation Pattern with Interpretable Guides"
)
