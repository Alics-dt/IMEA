import torch
import platform

# 判断系统类型
system_type = platform.system()

class Config:
    # 数据配置
    if system_type == "Darwin":
        data_root = r'/Users/jiangtinghao/Downloads/Data/tuh_eeg_seizure/labeltuhto'
        num_workers = 4
    elif system_type == "Linux":
        data_root = r'/hy-tmp/labeltuhto'
        num_workers = 4
    else:
        data_root = r'G:/labeltuhto'
        num_workers = 0
    batch_size = 32
    valid_ratio = 0.3

    # 模型参数
    input_channels = 22  # EEG通道数
    seq_length = 1000  # 时间点数量
    base_channels = 64  # 基础通道数
    pool1_stride = 4  # 第一层池化步长
    pool2_stride = 5  # 第二层池化步长
    final_pool_size = 10  # 最终自适应池化尺寸

    # 训练参数
    epochs = 100
    lr = 1e-3
    weight_decay = 1e-4
    min_lr = 1e-6  # 最小学习率
    # 设备检测（MPS 或 CPU）
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else
                          "cpu")
    # 日志配置
    log_dir = "./logs"
    model_save_path = "./best_model.pth"
    plot_freq = 5        # 每5个epoch生成可视化
    channel_names = [
    'FP1-F7', 'F7-T3', 'T3-T5', 'T5-O1', 'FP2-F8', 'F8-T4', 'T4-T6', 'T6-O2',
    'A1-T3', 'T3-C3', 'C3-Cz', 'Cz-C4', 'C4-T4', 'T4-A2', 'FP1-F3', 'F3-C3',
    'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2'
]
