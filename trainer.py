import torch
from config import Config
import torch.nn as nn
from visualizer import Visualizer
from torch.optim.lr_scheduler import CosineAnnealingLR


class Trainer:
    def __init__(self, model, train_loader, valid_loader):
        self.model = model.to(Config.device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.visualizer = Visualizer()

        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=Config.lr,
            weight_decay=Config.weight_decay
        )

        # 添加余弦退火学习率调度器
        # T_max 可以设置为训练的总epoch数
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=Config.epochs,  # 一个周期的长度，通常设置为总epoch数
            eta_min=Config.min_lr if hasattr(Config, 'min_lr') else 1e-6  # 最小学习率
        )

        self.best_valid_loss = float('inf')

    def _train_epoch(self):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels, summary in self.train_loader:
            inputs = inputs.to(Config.device)
            labels = labels.to(Config.device)

            self.optimizer.zero_grad()

            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)

            loss.backward()
            self.optimizer.step()

            # 计算指标
            total_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()

            correct += (preds == labels).all(dim=1).sum().item()
            total += inputs.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    def _valid_epoch(self):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels, summary in self.valid_loader:
                inputs = inputs.to(Config.device)
                labels = labels.to(Config.device)
                summary = summary.to(Config.device)

                outputs = self.model(inputs)

                loss = self.criterion(outputs, labels)

                total_loss += loss.item() * inputs.size(0)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                # correct += (preds == labels).all(dim=1).sum().item()

                # 判断逻辑
                # 计算 final_prediction
                final_prediction = (preds != 0).any(dim=1).int().unsqueeze(1)
                # 将 final_prediction 与 labels 比较，并更新 correct
                correct += (final_prediction == summary).sum().item()

                total += inputs.size(0)
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())

        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, accuracy, torch.cat(all_preds), torch.cat(all_labels)

    def train(self, epochs):
        for epoch in range(epochs):
            train_loss, train_acc = self._train_epoch()
            valid_loss, valid_acc, val_preds, val_labels = self._valid_epoch()

            # 在每个epoch结束后更新学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()  # 更新学习率

            # 更新可视化数据
            # self.visualizer.update_metrics(train_loss, valid_loss, train_acc, valid_acc)

            # 定期生成可视化
            # if epoch % Config.plot_freq == 0:
            # self.visualizer.plot_training_dashboard()
            # self.visualizer.plot_confusion_matrices(val_labels.numpy(), val_preds.numpy())

            # 使用验证集第一个样本进行解释
            # sample = next(iter(self.valid_loader))[0][0:1].to(Config.device)

            # 如果需要可视化所有通道
            # self.visualizer.visualize_gradcam_all_channels(self.model, sample)

            # SHAP解释
            # self.visualizer.plot_shap_summary(self.model, sample)

            # 保存最佳模型
            if valid_loss < self.best_valid_loss:
                self.best_valid_loss = valid_loss
                torch.save(self.model.state_dict(), Config.model_save_path)

            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.2%}")
            print(f"Valid Loss: {valid_loss:.4f} | Acc: {valid_acc:.2%}")
            print(f"Learning Rate: {current_lr:.6f}\n")  # 添加学习率打印
