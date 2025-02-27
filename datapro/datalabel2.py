import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import random
from scipy.io import savemat

# 配置参数
WINDOW_SIZE = 1000  # 时间窗口大小
OVERLAP_RATE = 0.5  # 正样本重叠率
RANDOM_SEED = 42  # 随机种子

random.seed(RANDOM_SEED)

def load_csv_pair(eeg_path, label_path):
    """加载配对的EEG和标签CSV文件"""
    eeg_df = pd.read_csv(eeg_path, header=0)
    eeg_data = eeg_df.values.astype(np.float32)  # [n_samples, 22]

    label_df = pd.read_csv(label_path, header=None)
    label_data = label_df.values.astype(np.int8)  # [n_samples, 22]

    assert eeg_data.shape[0] == label_data.shape[0], f"EEG与标签数据长度不一致: {eeg_path}"
    assert eeg_data.shape[1] == 22 and label_data.shape[1] == 22, f"通道数必须为22: {eeg_path}"

    return eeg_data, label_data


def validate_window(label_window):
    """验证窗口内各通道标签一致性"""
    channel_flags = []
    for c in range(22):
        unique_vals = np.unique(label_window[:, c])
        if len(unique_vals) > 1:
            return None  # 标签不一致，丢弃该窗口
        channel_flags.append(unique_vals[0])
    return channel_flags


def process_file_pair(eeg_data, label_data):
    """处理单个文件对"""
    class1_windows = []  # 正样本窗口
    class1_labels = []  # 正样本标签
    class0_windows = []  # 负样本窗口
    class0_labels = []  # 负样本标签

    total_length = eeg_data.shape[0]

    # 处理正样本窗口（50%重叠）
    start = 0
    while start + WINDOW_SIZE <= total_length:
        end = start + WINDOW_SIZE
        window_labels = label_data[start:end]
        flags = validate_window(window_labels)
        if flags is not None and 1 in flags:
            window_eeg = eeg_data[start:end]  # [WINDOW_SIZE, 22]
            class1_windows.append(window_eeg)
            class1_labels.append(flags)
            start += int(WINDOW_SIZE * (1 - OVERLAP_RATE))  # 按重叠率移动窗口
        else:
            start += WINDOW_SIZE  # 非正样本窗口不重叠

    # 处理负样本窗口（无重叠）
    start = 0
    while start + WINDOW_SIZE <= total_length:
        end = start + WINDOW_SIZE
        window_labels = label_data[start:end]
        flags = validate_window(window_labels)
        if flags is not None and all(f == 0 for f in flags):
            window_eeg = eeg_data[start:end]  # [WINDOW_SIZE, 22]
            class0_windows.append(window_eeg)
            class0_labels.append(flags)
        start += WINDOW_SIZE  # 负样本窗口无重叠

    return class1_windows, class1_labels, class0_windows, class0_labels


def balance_data(class1_windows, class1_labels, class0_windows, class0_labels):
    """平衡正负样本数据"""
    num_class1 = len(class1_windows)
    num_class0 = len(class0_windows)

    print(f"正样本数量: {num_class1}, 负样本数量: {num_class0}")

    if num_class1 == 0:
        return [], [], [], []  # 如果没有正样本，直接返回空

    # 计算正样本的结束时间索引，避免负样本靠得太近
    class1_end_times = [WINDOW_SIZE + i * int(WINDOW_SIZE * (1 - OVERLAP_RATE)) for i in range(num_class1)]

    # 排除正样本附近的负样本
    valid_negative_indices = []
    for i in range(num_class0):
        valid = True
        for end_time in class1_end_times:
            # 如果负样本的开始和正样本的结束时间有重叠，则排除
            if abs(i * WINDOW_SIZE - end_time) < WINDOW_SIZE:
                valid = False
                break
        if valid:
            valid_negative_indices.append(i)

    # 如果没有有效负样本，则直接返回空
    if not valid_negative_indices:
        return [], [], [], []

    # 如果有效负样本数量小于正样本数量，则使用所有有效的负样本
    if len(valid_negative_indices) < num_class1:
        selected_c0_windows = [class0_windows[i] for i in valid_negative_indices]
        selected_c0_labels = [class0_labels[i] for i in valid_negative_indices]
    else:
        # 随机采样负样本以匹配正样本数量
        selected_indices = random.sample(valid_negative_indices, num_class1)
        selected_c0_windows = [class0_windows[i] for i in selected_indices]
        selected_c0_labels = [class0_labels[i] for i in selected_indices]

    # 合并平衡后的数据
    balanced_windows = class1_windows + selected_c0_windows
    balanced_labels = class1_labels + selected_c0_labels

    # 打乱顺序
    combined = list(zip(balanced_windows, balanced_labels))
    random.shuffle(combined)
    final_windows, final_labels = zip(*combined)

    return final_windows, final_labels


def save_as_mat(data, labels, output_dir, prefix):
    """将数据保存为MAT文件"""
    os.makedirs(output_dir, exist_ok=True)

    # 数据保存为 [n_windows, WINDOW_SIZE, 22] 的格式
    data_array = np.array(data)  # 形状为 (n_windows, 1000, 22)
    labels_array = np.array(labels)  # 形状为 (n_windows, 22)

    # 创建 summary_labels：如果任何一个通道的标签为 1，则为 1，否则为 0
    summary_labels = np.any(labels_array == 1, axis=1).astype(np.int8)  # 形状为 (n_windows,)

    # 保存数据和标签
    mat_data = {
        'data': data_array,  # EEG 数据
        'labels': labels_array,  # 标签数据
        'summary_labels': summary_labels  # 汇总标签
    }
    savemat(os.path.join(output_dir, f"{prefix}_data.mat"), mat_data)

    print(f"Saved {prefix}_data.mat")


def main(input_dir=r'/Users/jiangtinghao/Downloads/Data/tuh_eeg_seizure/labeltuh',
         output_dir=r'/Users/jiangtinghao/Downloads/Data/tuh_eeg_seizure/labeltuhto'):
    """主函数"""
    # 获取所有文件对
    file_pairs = []
    for f in os.listdir(input_dir):
        if "_eeg.csv" in f:
            base_name = f.split("_eeg.csv")[0]
            label_file = f"{base_name}_labels.csv"
            if os.path.exists(os.path.join(input_dir, label_file)):
                file_pairs.append((f, label_file))

    # 处理每个文件对并单独保存
    for eeg_file, label_file in tqdm(file_pairs, desc="Processing files"):
        eeg_path = os.path.join(input_dir, eeg_file)
        label_path = os.path.join(input_dir, label_file)

        try:
            eeg_data, label_data = load_csv_pair(eeg_path, label_path)
        except AssertionError as e:
            print(f"Error loading {eeg_file}: {e}")
            continue

        # 处理文件对
        c1_w, c1_l, c0_w, c0_l = process_file_pair(eeg_data, label_data)

        # 数据平衡
        num_class1 = len(c1_w)
        num_class2 = len(c0_w)
        if num_class1 == 0 or num_class2 == 0:
            print(f"No valid data found in {eeg_file}. Skipping...")
            continue

        final_windows, final_labels = balance_data(c1_w, c1_l, c0_w, c0_l)

        # 文件命名前缀
        base_prefix = eeg_file.split("_eeg.csv")[0]  # 使用 EEG 文件名的前缀作为保存前缀

        # 保存正样本和负样本
        save_as_mat(final_windows, final_labels, output_dir, f"{base_prefix}")

    print("处理完成！所有文件对单独生成完毕")


if __name__ == "__main__":
    main()