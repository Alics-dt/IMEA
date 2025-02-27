from config import Config
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat
from pathlib import Path

class EEGDataset(Dataset):
    def __init__(self, mat_files, mode="train"):
        self.samples = []
        self.labels = []
        self.summary_labels = []

        # Load all MAT files
        for mat_path in mat_files:
            mat_data = loadmat(mat_path)
            data = mat_data['data']  # (n, 1000, 22)
            labels = mat_data['labels']  # (n, 22)
            summary_labels = mat_data['summary_labels'].T  # (n, 2)
            # Transpose to (n, 22, 1000)
            data = np.transpose(data, (0, 2, 1))  # (n, 22, 1000)

            self.samples.append(data)
            self.labels.append(labels)
            self.summary_labels.append(summary_labels)

        # Concatenate all data
        self.samples = np.concatenate(self.samples, axis=0)
        self.labels = np.concatenate(self.labels, axis=0)
        self.summary_labels = np.concatenate(self.summary_labels, axis=0)

        # Fastest normalization: in-place global z-score normalization
        self.samples -= np.mean(self.samples)  # Subtract mean in-place
        self.samples /= np.std(self.samples)   # Divide by std in-place

        # Dataset split
        n_total = len(self.samples)
        indices = np.random.permutation(n_total)
        split = int(n_total * (1 - Config.valid_ratio))

        if mode == "train":
            self.samples = self.samples[indices[:split]]
            self.labels = self.labels[indices[:split]]
            self.summary_labels = self.summary_labels[indices[:split]]
        else:
            self.samples = self.samples[indices[split:]]
            self.labels = self.labels[indices[split:]]
            self.summary_labels = self.summary_labels[indices[:split]]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = torch.FloatTensor(self.samples[idx])
        y = torch.FloatTensor(self.labels[idx])
        z = torch.FloatTensor(self.summary_labels[idx])
        return x, y, z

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

    return train_loader, valid_loader, full_dataset
