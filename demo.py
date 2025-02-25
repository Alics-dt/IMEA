import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader

# 设备检测（MPS 或 CPU）
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)


# EEG 数据集
class EEGDataset(Dataset):
    def __init__(self, num_samples=1000, num_channels=22, seq_len=1024):
        self.data = np.random.randn(num_samples, num_channels, seq_len).astype(np.float32)
        self.labels = np.random.randint(0, 2, size=(num_samples,))  # 二分类

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.labels[idx], dtype=torch.long)  # 确保标签是 long 类型


# 1D CNN 模型
class EEG_CNN_1D(nn.Module):
    def __init__(self):
        super(EEG_CNN_1D, self).__init__()

        # 1D 卷积层
        self.conv1 = nn.Conv1d(in_channels=22, out_channels=64, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, stride=1, padding=2)

        # 1D 池化层
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)  # 时间序列减半

        # 计算 Flatten 之后的维度 (1024 -> 512 -> 256 -> 128)
        self.flatten_dim = 256 * (1024 // 8)  # 经过 3 次池化

        # 全连接层
        self.fc1 = nn.Linear(self.flatten_dim, 128)
        self.fc2 = nn.Linear(128, 2)  # 二分类任务

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)  # (batch, 64, 512)

        x = F.relu(self.conv2(x))
        x = self.pool(x)  # (batch, 128, 256)

        x = F.relu(self.conv3(x))
        x = self.pool(x)  # (batch, 256, 128)

        x = torch.flatten(x, start_dim=1)  # 展平成 (batch_size, 256 * 128)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 训练函数
def train():
    dataset = EEGDataset()
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)

    model = EEG_CNN_1D().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):
        total_loss = 0
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}, Loss: {total_loss / len(loader):.4f}")


if __name__ == "__main__":
    train()