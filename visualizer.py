import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import shap
from captum.attr import LayerGradCam
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix
from config import Config
import os
# Enable MPS fallback (if needed)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="shap")

class Visualizer:
    def __init__(self):
        self.train_loss = []
        self.valid_loss = []
        self.train_acc = []
        self.valid_acc = []

    def update_metrics(self, train_loss, valid_loss, train_acc, valid_acc):
        self.train_loss.append(train_loss)
        self.valid_loss.append(valid_loss)
        self.train_acc.append(train_acc)
        self.valid_acc.append(valid_acc)

    def plot_training_dashboard(self):
        plt.figure(figsize=(12, 10))

        # 损失曲线
        plt.subplot(2, 2, 1)
        plt.plot(self.train_loss, label='Train')
        plt.plot(self.valid_loss, label='Validation')
        plt.title('Learning Curve')
        plt.xlabel('Epoch')
        plt.ylabel('BCE Loss')
        plt.legend()

        # 准确率曲线
        plt.subplot(2, 2, 2)
        plt.plot(self.train_acc, label='Train')
        plt.plot(self.valid_acc, label='Validation')
        plt.title('Accuracy Progression')
        plt.xlabel('Epoch')
        plt.ylabel('Exact Match Ratio')
        plt.legend()

        plt.tight_layout()
        plt.savefig(f'{Config.log_dir}/training_dashboard.pdf', dpi=300)
        plt.close()

    def plot_confusion_matrices(self, y_true, y_pred):
        cm = multilabel_confusion_matrix(y_true, y_pred)
        for i in range(len(Config.channel_names)):
            plt.figure()
            sns.heatmap(cm[i], annot=True, fmt='d', cmap='Blues',
                        xticklabels=['Neg', 'Pos'],
                        yticklabels=['Neg', 'Pos'])
            plt.title(f'Confusion Matrix - {Config.channel_names[i]}')
            plt.savefig(f'{Config.log_dir}/cm_ch{i}.png', dpi=300)
            plt.close()

    def visualize_gradcam_all_channels(self, model, sample_input):
        # 获取特征提取层
        target_layer = model.experts[1].features[-3]

        # 遍历所有通道
        for channel_idx in range(len(Config.channel_names)):
            # 定义Grad-CAM
            gradcam = LayerGradCam(model, target_layer)

            # 计算属性
            attributions = gradcam.attribute(
                sample_input,
                target=channel_idx  # 指定目标通道
            )

            # 可视化
            plt.figure(figsize=(15, 8))
            plt.imshow(attributions[0].detach().cpu().numpy(),
                       cmap='viridis', aspect='auto')
            plt.colorbar(label='Activation Intensity')
            plt.xlabel('Time Points')
            plt.ylabel('Channels')
            plt.title(f'Spatio-Temporal Activation Patterns (Channel {Config.channel_names[channel_idx]})')
            plt.savefig(f'{Config.log_dir}/gradcam_ch{channel_idx}.pdf', dpi=300)
            plt.close()

    def plot_shap_summary(self, model, sample_data):
        # 将数据转移到CPU
        sample_data = sample_data.cpu()
        model = model.cpu()

        explainer = shap.DeepExplainer(model, sample_data)
        shap_values = explainer.shap_values(sample_data)

        plt.figure()
        shap.summary_plot(shap_values, sample_data,
                          feature_names=Config.channel_names,
                          plot_type='bar',
                          show=False)
        plt.title('Channel Importance Ranking')
        plt.savefig(f'{Config.log_dir}/shap_summary.pdf', bbox_inches='tight')
        plt.close()

        # 将模型移回原设备
        model.to(Config.device)
