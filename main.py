from data_loader import get_dataloaders
from models import EEGCNN
from trainer import Trainer
from config import Config
import torch
import os

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)
    # 初始化系统
    train_loader, valid_loader = get_dataloaders()
    model = EEGCNN()

    # 打印模型结构
    print(model)

    # 训练流程
    trainer = Trainer(model, train_loader, valid_loader)
    trainer.train(Config.epochs)

if __name__ == "__main__":
    main()
