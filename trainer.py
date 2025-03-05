import torch
from config import Config
import torch.nn as nn
from visualizer import Visualizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score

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

        self.best_auc = float('inf')

    def _train_epoch(self):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels, summary in self.train_loader:
            inputs = inputs.to(Config.device)
            labels = labels.to(Config.device)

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
                labels = labels.to(Config.device)
                summary = summary.to(Config.device)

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

            # 在每个epoch结束后更新学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()  # 更新学习率

            # 更新可视化数据
            self.visualizer.update_metrics(train_loss, valid_loss, train_acc, valid_acc)

            # 定期生成可视化
            if epoch % Config.plot_freq == 0:
                 self.visualizer.plot_training_dashboard()
            # self.visualizer.plot_confusion_matrices(val_labels.numpy(), val_preds.numpy())

            # 使用验证集第一个样本进行解释
            # sample = next(iter(self.valid_loader))[0][0:1].to(Config.device)

            # 如果需要可视化所有通道
            # self.visualizer.visualize_gradcam_all_channels(self.model, sample)

            # SHAP解释
            # self.visualizer.plot_shap_summary(self.model, sample)

            # 保存最佳模型
            if valid_metrics["auc"] > self.best_auc:
                self.best_auc = valid_metrics["auc"]
                torch.save(self.model.state_dict(), Config.model_save_path)

            # 打印训练和验证指标
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.2%}")
            print(f"Valid Loss: {valid_loss:.4f} | Acc: {valid_acc:.2%}")
            print(
                f"Valid Sensitivity: {valid_sensitivity:.4f} | Specificity: {valid_specificity:.4f} | AUC: {valid_auc:.4f}")
            print(f"Learning Rate: {current_lr:.6f}\n")  # 添加学习率打印
