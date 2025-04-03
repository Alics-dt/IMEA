from data_loader import get_dataloaders
from modelsv2 import MoEEEGCNN
from modelsdeepseek import DeepSeekEEGMoE
from trainer import Trainer
from config import Config
import torch
import platform
from sklearn.model_selection import KFold
from torch.utils.data import Subset, DataLoader
import csv

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else
                          "cpu")
    print("Using device:", device)

    system_type = platform.system()
    if system_type == "Darwin":print(f"System type: macOS")
    elif system_type == "Windows":print(f"System type: Windows")
    elif system_type == "Linux":print(f"System type: Linux")
    else:print(f"Unknown system type: {system_type}")

    # 初始化CSV文件并写入标题
    with open('training_metrics.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'fold', 'epoch', 'train_loss', 'train_acc',
            'valid_loss', 'valid_acc', 'sensitivity',
            'specificity', 'auc', 'lr'
        ])
    # 初始化系统
    train_loader, valid_loader, full = get_dataloaders()
    # model = MoEEEGCNN()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, valid_idx) in enumerate(kf.split(full)):
        # model = DeepSeekEEGMoE()
        # 打印模型结构
        model = MoEEEGCNN()
        print(model)
        # 创建子集
        train_subset = Subset(full, train_idx)
        valid_subset = Subset(full, valid_idx)
        # 创建DataLoader
        train_loader = DataLoader(
            train_subset,
            batch_size=Config.batch_size,
            shuffle=True,
            num_workers=Config.num_workers
        )
        valid_loader = DataLoader(
            valid_subset,
            batch_size=Config.batch_size,
            shuffle=False,
            num_workers=Config.num_workers
        )

        # 训练流程
        trainer = Trainer(model, train_loader, valid_loader, fold)
        trainer.train(Config.epochs)
        print('----------------------------------------------------')
    # trainer = Trainer(model, train_loader, valid_loader)
    # trainer.train(Config.epochs)
if __name__ == "__main__":
    main()
