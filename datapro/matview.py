import scipy.io
import numpy as np
import matplotlib.pyplot as plt

# 加载 .mat 文件
mat_file_path = r'/Users/jiangtinghao/Downloads/Data/tuh_eeg_seizure/labeltuhto/aaaaakbz_s001_t000_data.mat'  # 替换为你的 .mat 文件路径
mat_data = scipy.io.loadmat(mat_file_path)

# 提取 data 和 labels
data_array = mat_data['data']  # EEG 数据，形状为 (n_windows, 1000, 22)
labels_array = mat_data['labels']  # 标签数据，形状为 (n_windows, 22)
summary_labels = mat_data.get('summary_labels', None)  # 提取 summary_labels，如果没有则为 None

# 打印数据信息
print("Data shape:", data_array.shape)  # 打印 EEG 数据的形状
print("Labels shape:", labels_array.shape)  # 打印标签数据的形状

# 查看 labels 数据
print("Labels data:")
print(labels_array)  # 打印标签数据

# 可视化部分数据
n_windows, window_size, n_channels = data_array.shape
print(f"Number of windows: {n_windows}")
print(f"Window size: {window_size}")
print(f"Number of channels: {n_channels}")

# 可视化第一个窗口的 EEG 数据
plt.figure(figsize=(12, 6))
for channel in range(n_channels):
    plt.plot(data_array[0, :, channel], label=f"Channel {channel}")

plt.title("EEG Data of the First Window")
plt.xlabel("Time Points")
plt.ylabel("Amplitude")
plt.legend()
plt.show()

# 可视化 labels 数据
plt.figure(figsize=(12, 6))
for channel in range(n_channels):
    plt.plot(labels_array[:, channel], label=f"Channel {channel}")

plt.title("Labels Data")
plt.xlabel("Windows")
plt.ylabel("Label")
plt.legend()
plt.show()

# 提取 labels 数据
labels_array = mat_data['labels']  # 标签数据，形状为 (n_windows, 22)

# 统计标签为 1 的数量
num_windows, num_channels = labels_array.shape
total_ones = np.sum(labels_array == 1)  # 统计所有通道中标签为 1 的总数

# 统计每个通道中标签为 1 的数量
ones_per_channel = np.sum(labels_array == 1, axis=0)  # 按通道统计

# 统计每个窗口中标签为 1 的数量
ones_per_window = np.sum(labels_array == 1, axis=1)  # 按窗口统计

# 统计全为 0 的标签数量
all_zeros = np.all(labels_array == 0, axis=1)  # 检查每个窗口是否所有通道都为 0
total_zeros = np.sum(all_zeros)  # 统计全为 0 的窗口数量

# 打印统计结果
print(f"Total number of windows: {num_windows}")
print(f"Total number of channels: {num_channels}")
print(f"Total number of labels with value 1: {total_ones}")
print(f"Number of labels with value 1 per channel: {ones_per_channel}")
print(f"Number of labels with value 1 per window: {ones_per_window}")
print(f"Total number of labels with all zeros: {total_zeros}")

# 如果存在 summary_labels，提取并统计
if summary_labels is not None:
    print("Summary labels data:")
    print(summary_labels)  # 打印 summary_labels 数据

    # 统计 summary_labels 为 1 的数量
    total_summary_ones = np.sum(summary_labels == 1)
    total_summary_zeros = np.sum(summary_labels == 0)

    print(f"Total number of summary labels with value 1: {total_summary_ones}")
    print(f"Total number of summary labels with value 0: {total_summary_zeros}")

    # 可视化 summary_labels 数据
    plt.figure(figsize=(12, 6))
    plt.plot(summary_labels, label="Summary Label")
    plt.title("Summary Labels Data")
    plt.xlabel("Windows")
    plt.ylabel("Summary Label")
    plt.legend()
    plt.show()
else:
    print("Summary labels not found in the .mat file.")