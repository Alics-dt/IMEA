import torch
from config import Config
import torch.nn as nn
from visualizer import Visualizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score
import csv



class Trainer:
    def __init__(self, model, train_loader, valid_loader, fold):
        self.model = model.to(Config.device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.visualizer = Visualizer()
        self.fold = fold  # 保存fold索引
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

        self.best_auc = 0

    def _train_epoch(self):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels, summary in self.train_loader:
            inputs = inputs.to(Config.device)
            # labels = labels.to(Config.device)
            summary = summary.to(Config.device)
            labels = summary
            self.optimizer.zero_grad()

            # outputs, balance_loss = self.model(inputs)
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
        all_probs = []  # 保存原始概率输出
        all_summaries = []  # 保存summary标签
        all_final_preds = []  # 保存最终预测结果

        with torch.no_grad():
            for inputs, labels, summary in self.valid_loader:
                inputs = inputs.to(Config.device)
                # labels = labels.to(Config.device)
                summary = summary.to(Config.device)
                labels = summary
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item() * inputs.size(0)

                # 获取概率和预测结果
                sigmoid_outputs = torch.sigmoid(outputs)
                preds = (sigmoid_outputs > 0.5).float()
                # correct += (preds == labels).all(dim=1).sum().item()

                # 生成最终预测（是否存在至少一个阳性）
                final_prediction = (preds != 0).any(dim=1).int().unsqueeze(1)
                # 计算正确数
                correct += (final_prediction == summary).sum().item()

                total += inputs.size(0)
                # 收集数据
                all_probs.append(sigmoid_outputs.max(dim=1)[0].cpu())  # 取最大概率作为综合概率
                all_summaries.append(summary.cpu())
                all_final_preds.append(final_prediction.cpu())
                # print(final_prediction.cpu(),summary.cpu())

        # 基础指标计算
        avg_loss = total_loss / total
        accuracy = correct / total

        # 转换为numpy数组
        final_preds = torch.cat(all_final_preds).numpy()
        summaries = torch.cat(all_summaries).numpy()
        combined_probs = torch.cat(all_probs).numpy().flatten()
        # print("final_preds shape:", final_preds.shape)
        # print("summaries shape:", torch.cat(all_summaries).numpy().shape)

        # 计算敏感度和特异度
        TP = ((final_preds == 1) & (summaries == 1)).sum()
        TN = ((final_preds == 0) & (summaries == 0)).sum()
        FP = ((final_preds == 1) & (summaries == 0)).sum()
        FN = ((final_preds == 0) & (summaries == 1)).sum()

        sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0

        # 计算AUC
        try:
            auc = roc_auc_score(summaries, final_preds)
        except ValueError:
            auc = 0.0  # 处理单一类别情况

        return {
            "val_loss": avg_loss,
            "accuracy": accuracy,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "auc": auc,
            "predictions": final_preds,
            "combined_probs": combined_probs,
            "targets": summaries
        }

    def train(self, epochs):
        for epoch in range(epochs):
            train_loss, train_acc = self._train_epoch()
            valid_metrics = self._valid_epoch()
            valid_loss = valid_metrics["val_loss"]
            valid_acc = valid_metrics["accuracy"]
            valid_sensitivity = valid_metrics["sensitivity"]
            valid_specificity = valid_metrics["specificity"]
            valid_auc = valid_metrics["auc"]
            current_lr = self.optimizer.param_groups[0]['lr']

            # 写入CSV
            with open('training_metrics.csv', 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.fold,
                    epoch + 1,
                    train_loss,
                    train_acc,
                    valid_loss,
                    valid_acc,
                    valid_sensitivity,
                    valid_specificity,
                    valid_auc,
                    current_lr
                ])

            # 其余代码（如打印、保存模型等）
            self.scheduler.step()

            if valid_auc > self.best_auc:
                self.best_auc = valid_auc
                save_path = f"best_model_fold{self.fold}.pth"  # 动态生成路径
                torch.save(self.model.state_dict(), save_path)
                print(f"Saved best model for fold {self.fold} at {save_path}")

            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.2%}")
            print(f"Valid Loss: {valid_loss:.4f} | Acc: {valid_acc:.2%}")
            print(
                f"Valid Sensitivity: {valid_sensitivity:.4f} | Specificity: {valid_specificity:.4f} | AUC: {valid_auc:.4f}")
            print(f"Learning Rate: {current_lr:.6f}\n")