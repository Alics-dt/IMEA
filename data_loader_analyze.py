from config import Config
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat
from pathlib import Path
import json
from matplotlib import rcParams
import matplotlib.font_manager as fm

# 配置全局字体
try:
    # 通用学术图表配置
    rcParams.update({
        'font.family': 'serif',  # 主字体类型
        'font.serif': ['Times New Roman', 'SimSun'],  # 优先英文
        'font.size': 10,  # 基础字号
        'axes.titlesize': 12,  # 标题字号
        'axes.labelsize': 10,  # 坐标轴标签
        'xtick.labelsize': 8,  # X轴刻度
        'ytick.labelsize': 8,  # Y轴刻度
        'legend.fontsize': 9,  # 图例
        'figure.dpi': 300,  # 输出分辨率
        'savefig.format': 'pdf',  # 默认保存格式
        'savefig.bbox': 'tight'  # 去除白边
    })
except:
    # Windows系统备选方案
    try:
        rcParams['font.sans-serif'] = ['SimHei']
        rcParams['axes.unicode_minus'] = False
    except:
        # Linux系统备选方案
        font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
        prop = fm.FontProperties(fname=font_path)
        rcParams['font.family'] = prop.get_name()

class NumpyEncoder(json.JSONEncoder):
    """ 处理NumPy数据类型的JSON编码器 """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NumpyEncoder, self).default(obj)


class EEGDataset(Dataset):
    def __init__(self, mat_files, mode="train"):
        self.samples = []
        self.labels = []

        # 初始化统计数据结构
        self.analysis = {
            "total_files": len(mat_files),
            "total_windows": 0,
            "per_file_stats": [],
            "channel_stats": {
                f"ch{i}": {"positive": 0, "negative": 0}
                for i in range(22)
            },
            "global_stats": {"positive": 0, "negative": 0}
        }

        # 加载所有MAT文件并统计
        for mat_path in mat_files:
            file_stats = self._load_and_analyze(mat_path)
            self.analysis["per_file_stats"].append(file_stats)

            mat_data = loadmat(mat_path)
            data = mat_data['data']  # (n, 1000, 22)
            labels = mat_data['labels']  # (n, 22)

            # 转换维度为 (channels, sequence)
            data = np.transpose(data, (0, 2, 1))  # (n, 22, 1000)

            self.samples.append(data)
            self.labels.append(labels)

        self.samples = np.concatenate(self.samples, axis=0)
        self.labels = np.concatenate(self.labels, axis=0)

        # 数据集划分
        n_total = len(self.samples)
        indices = np.random.permutation(n_total)
        print(indices)
        split = int(n_total * (1 - Config.valid_ratio))

        print(split)
        if mode == "train":
            self.samples = self.samples[indices[:split]]
            self.labels = self.labels[indices[:split]]
        else:
            self.samples = self.samples[indices[split:]]
            self.labels = self.labels[indices[split:]]

        # 生成统计报告
        self._generate_report()

    def _load_and_analyze(self, mat_path):
        """加载单个MAT文件并进行统计分析"""
        mat_data = loadmat(mat_path)
        data = mat_data['data']  # (n, 1000, 22)
        labels = mat_data['labels']  # (n, 22)

        # 转换维度为 (n, 22, 1000)
        data = np.transpose(data, (0, 2, 1))

        # 统计当前文件
        n_windows = data.shape[0]
        file_stats = {
            "file_name": Path(mat_path).name,
            "total_windows": n_windows,
            "positive_windows": 0,
            "channel_details": []
        }

        # 窗口级统计
        positive_windows = 0
        for win_idx in range(n_windows):
            win_labels = labels[win_idx]
            has_positive = np.any(win_labels == 1)
            if has_positive:
                positive_windows += 1
        file_stats["positive_windows"] = positive_windows

        # 通道级统计
        for ch in range(22):
            ch_pos = np.sum(labels[:, ch] == 1)
            ch_neg = n_windows - ch_pos
            file_stats["channel_details"].append({
                "channel": ch,
                "positive": int(ch_pos),
                "negative": int(ch_neg)
            })
            self.analysis["channel_stats"][f"ch{ch}"]["positive"] += ch_pos
            self.analysis["channel_stats"][f"ch{ch}"]["negative"] += ch_neg
            self.analysis["global_stats"]["positive"] += ch_pos
            self.analysis["global_stats"]["negative"] += ch_neg

        # 更新全局统计
        self.analysis["total_windows"] += n_windows
        self.samples.append(data)
        self.labels.append(labels)

        return file_stats

    def _generate_report(self):
        """生成可视化统计报告"""
        # 计算全局比例
        total = self.analysis["global_stats"]["positive"] + self.analysis["global_stats"]["negative"]
        self.analysis["global_stats"]["positive_ratio"] = \
            self.analysis["global_stats"]["positive"] / total
        self.analysis["global_stats"]["negative_ratio"] = \
            self.analysis["global_stats"]["negative"] / total

        # 通道级比例计算
        for ch in range(22):
            ch_total = self.analysis["channel_stats"][f"ch{ch}"]["positive"] + \
                       self.analysis["channel_stats"][f"ch{ch}"]["negative"]
            self.analysis["channel_stats"][f"ch{ch}"]["positive_ratio"] = \
                self.analysis["channel_stats"][f"ch{ch}"]["positive"] / ch_total
            self.analysis["channel_stats"][f"ch{ch}"]["negative_ratio"] = \
                self.analysis["channel_stats"][f"ch{ch}"]["negative"] / ch_total

        # 打印摘要报告
        print("\n=== 数据统计分析报告 ===")
        print(f"总文件数: {self.analysis['total_files']}")
        print(f"总时间窗口数: {self.analysis['total_windows']}")
        print(f"全局正样本比例: {self.analysis['global_stats']['positive_ratio']:.2%}")
        print(f"各通道正样本比例:")
        for ch in range(22):
            ratio = self.analysis['channel_stats'][f'ch{ch}']['positive_ratio']
            print(f"  {Config.channel_names[ch]}: {ratio:.2%}")

        with open(f"{Config.log_dir}/data_analysis.json", 'w') as f:
            json.dump(self.analysis, f, indent=2, cls=NumpyEncoder)  # 指定编码器

        # 生成可视化图表
        self._plot_distribution()

    def _plot_distribution(self):
        """绘制数据分布图"""
        plt.figure(figsize=(12, 6))

        # 通道正样本比例
        ratios = [self.analysis['channel_stats'][f'ch{ch}']['positive_ratio']
                  for ch in range(22)]
        plt.bar(Config.channel_names, ratios)
        plt.axhline(y=self.analysis['global_stats']['positive_ratio'],
                    color='r', linestyle='--')
        plt.title('各通道正样本比例')
        plt.xticks(rotation=45)
        plt.ylabel('正样本比例')
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(f"{Config.log_dir}/channel_distribution.png", dpi=300)
        plt.close()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = torch.FloatTensor(self.samples[idx])
        y = torch.FloatTensor(self.labels[idx])
        return x, y

def get_dataloaders():
    mat_files = list(Path(Config.data_root).glob("*.mat"))

    full_dataset = EEGDataset(mat_files)
    train_size = int(len(full_dataset) * (1 - Config.valid_ratio))
    valid_size = len(full_dataset) - train_size

    train_dataset, valid_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, valid_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=Config.num_workers
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=Config.num_workers
    )

    return train_loader, valid_loader