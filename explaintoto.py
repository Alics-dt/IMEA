# -*- coding: utf-8 -*-
"""
Enhanced Interpretable Epilepsy Detection with AM-dPLV Fusion
"""
import os
import time
import torch
import logging
import numpy as np
import matplotlib
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from scipy.signal import hilbert, butter, filtfilt, welch
from tqdm import tqdm
from modelzoo.modelsv2 import MoEEEGCNN  # 自定义模型类

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# ==================== 核心算法模块 ====================
class PhaseAnalysis:
    """相位同步分析工具箱"""

    @staticmethod
    def compute_dPLV(signal, fs, freq_band=(3, 30), direction_window=5):
        """
        计算定向相位锁定值(dPLV)

        参数:
            signal (np.array): 形状为(channels, time_points)的EEG信号
            fs (int): 采样率
            freq_band (tuple): 目标频段(Hz)
            direction_window (int): 方向性检测的时间窗(ms)

        返回:
            dPLV_matrix (np.array): 定向相位耦合矩阵 (channels x channels)
            freq_avg_phase_diff (np.array): 平均相位差矩阵 (channels x channels)
        """
        # 数据标准化
        signal = (signal - signal.mean(axis=1, keepdims=True)) / signal.std(axis=1, keepdims=True)

        # 带通滤波
        b, a = butter(4, [freq_band[0]/(fs/2), freq_band[1]/(fs/2)], btype='band')
        filtered = filtfilt(b, a, signal)

        # Hilbert变换提取相位
        analytic_signal = hilbert(filtered)
        phase = np.angle(analytic_signal)

        # 方向性时间窗转换到样本点数
        win_samples = int(direction_window * fs / 1000)

        n_channels = signal.shape[0]
        dPLV_matrix = np.zeros((n_channels, n_channels))
        freq_avg_phase_diff = np.zeros((n_channels, n_channels))

        for i in range(n_channels):
            for j in range(n_channels):
                if i != j:
                    # 计算瞬时相位差
                    phase_diff = phase[i] - phase[j]

                    # 方向性指标：相位差的符号变化率
                    sign_changes = np.abs(np.diff(np.sign(phase_diff))) > 0
                    directionality = np.convolve(sign_changes,
                                                 np.ones(win_samples)/win_samples,
                                                 mode='same')

                    # 加权相位锁定值
                    plv = np.abs(np.mean(np.exp(1j * phase_diff)))
                    dPLV = plv * (1 - 2*directionality.mean())

                    dPLV_matrix[i,j] = dPLV
                    freq_avg_phase_diff[i,j] = np.angle(np.mean(np.exp(1j*phase_diff)))

        return dPLV_matrix, freq_avg_phase_diff


class ActivationMaximization:
    """基础AM生成器"""

    def __init__(self, model, target_layer, target_channel=None, device='cuda'):
        self.model = model.to(device)
        self.target_layer = target_layer
        self.target_channel = target_channel
        self.device = device
        self.activation = None
        self.hook = target_layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        self.activation = output

    def __del__(self):
        self.hook.remove()

    def generate(self, input_shape=(22, 1000), steps=300, lr=0.1,
                 l2_decay=1e-3, blur_every=50, blur_sigma=1):
        optimized_input = torch.randn(1, *input_shape, requires_grad=True, device=self.device)
        optimizer = torch.optim.Adam([optimized_input], lr=lr)

        for i in tqdm(range(steps)):
            optimizer.zero_grad()
            self.model(optimized_input)

            if self.target_channel is not None:
                loss = -self.activation[:, self.target_channel].mean()
            else:
                loss = -self.activation.mean()
            loss += l2_decay * torch.norm(optimized_input)

            loss.backward()
            optimizer.step()

            if blur_every > 0 and i % blur_every == 0:
                optimized_input.data = self._gaussian_blur(optimized_input.data, blur_sigma)

        return optimized_input.detach().cpu().squeeze(0)

    def _gaussian_blur(self, tensor, sigma=1):
        if sigma == 0: return tensor
        kernel_size = int(2 * np.ceil(2 * sigma) + 1)
        channels = tensor.shape[1]
        x = torch.arange(kernel_size).float() - (kernel_size - 1)/2
        kernel = torch.exp(-x**2/(2*sigma**2))
        kernel = kernel/kernel.sum()
        kernel = kernel.view(1,1,-1).repeat(channels,1,1).to(self.device)
        padding = (kernel_size-1)//2
        return torch.nn.functional.conv1d(tensor, kernel, padding=padding, groups=channels)


class EnhancedActivationMaximization(ActivationMaximization):
    """增强版AM分析（整合相位同步）"""

    def analyze_phase_sync(self, pattern, fs=250):
        pattern_np = pattern.numpy()
        dPLV_matrix, avg_phase_diff = PhaseAnalysis.compute_dPLV(pattern_np, fs=fs)
        return dPLV_matrix, avg_phase_diff

    def visualize(self, pattern, dPLV_matrix, channel_labels, fs=250, title="Enhanced Activation Pattern"):
        plt.figure(figsize=(24, 12))

        # 主热力图
        ax_main = plt.subplot2grid((5,5), (0,0), rowspan=3, colspan=3)
        sns.heatmap(pattern.numpy(), cmap="RdBu_r", yticklabels=channel_labels,
                    cbar_kws={"label":"Activation Strength"}, ax=ax_main)
        ax_main.set_title(title, fontsize=14)
        ax_main.set_xlabel("Time (samples)", fontsize=12)

        # dPLV矩阵
        ax_dplv = plt.subplot2grid((5,5), (0,3), rowspan=2, colspan=2)
        sns.heatmap(dPLV_matrix, cmap="coolwarm", xticklabels=channel_labels,
                    yticklabels=channel_labels, ax=ax_dplv, vmin=-1, vmax=1,
                    cbar_kws={"label":"Directed PLV"})
        ax_dplv.set_title("Directed Phase Locking Matrix", fontsize=10)
        plt.setp(ax_dplv.get_xticklabels(), rotation=45, ha='right', fontsize=6)

        # 相位传播网络
        ax_net = plt.subplot2grid((5,5), (2,3), rowspan=2, colspan=2)
        self._plot_phase_network(dPLV_matrix, channel_labels, ax_net)

        plt.tight_layout()
        plt.show()

    def _plot_phase_network(self, dPLV_matrix, labels, ax):
        threshold = 0.4
        pos = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
        node_pos = {label: (np.cos(angle), np.sin(angle))
                    for label, angle in zip(labels, pos)}

        for i in range(dPLV_matrix.shape[0]):
            for j in range(dPLV_matrix.shape[1]):
                if dPLV_matrix[i,j] > threshold:
                    x1, y1 = node_pos[labels[i]]
                    x2, y2 = node_pos[labels[j]]
                    ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                                arrowprops=dict(arrowstyle="->", lw=1.5*dPLV_matrix[i,j],
                                                color=plt.cm.coolwarm(dPLV_matrix[i,j])))

        for label, (x,y) in node_pos.items():
            ax.scatter(x, y, c='white', edgecolor='black', s=200, zorder=3)
            ax.text(x, y, label, ha='center', va='center', fontsize=8)

        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.axis('off')
        ax.set_title("Phase Coupling Network (dPLV > 0.6)", fontsize=10)


# ==================== 执行示例 ====================
if __name__ == "__main__":
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 模型加载
    model = MoEEEGCNN(num_experts=4).eval().to(device)
    model.load_state_dict(torch.load("best_fold0.pth", map_location=device))
    # target_layer = model.experts[3].features[-1].pointwise
    target_layer = model.gating_network.fc2
    # 通道标签
    CHANNEL_LABELS = [
        'FP1-F7', 'F7-T3', 'T3-T5', 'T5-O1', 'FP2-F8', 'F8-T4', 'T4-T6', 'T6-O2',
        'A1-T3', 'T3-C3', 'C3-Cz', 'Cz-C4', 'C4-T4', 'T4-A2', 'FP1-F3', 'F3-C3',
        'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2'
    ]

    # 执行增强分析
    enhanced_am = EnhancedActivationMaximization(
        model,
        target_layer=target_layer,  # 选择目标层
        target_channel=1,
        device=device
    )

    # 生成AM模式
    pattern = enhanced_am.generate(input_shape=(22, 1000))

    # 相位分析
    dPLV_matrix, _ = enhanced_am.analyze_phase_sync(pattern, fs=250)

    # 可视化
    enhanced_am.visualize(
        pattern=pattern,
        dPLV_matrix=dPLV_matrix,
        channel_labels=CHANNEL_LABELS,
        title="Expert 0 - Activation Pattern with Phase Synchrony"
    )
