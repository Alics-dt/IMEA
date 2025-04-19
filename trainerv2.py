import torch
from config import Config
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, accuracy_score
import csv
import numpy as np
import logging
import os


class Trainer:
    def __init__(self, model, train_loader, valid_loader, fold):
        self.model = model.to(Config.device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.fold = fold
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=Config.lr,
            weight_decay=Config.weight_decay
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=Config.epochs,
            eta_min=getattr(Config, 'min_lr', 1e-6)
        )
        self.best_auc = 0
        self._init_logger()
        self._check_channel_distribution()  # 新增数据分布检查

    def _init_logger(self):
        """Initialize logger with file and console handlers"""
        self.logger = logging.getLogger(f'Trainer_Fold{self.fold}')
        self.logger.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)

        # File handler
        file_handler = logging.FileHandler(
            os.path.join(Config.log_dir, f'training_fold{self.fold}.log'))
        file_handler.setFormatter(formatter)

        self.logger.addHandler(console_handler)
        self.logger.addHandler(file_handler)

    def _check_channel_distribution(self):
        """检查各通道的标签分布"""
        self.logger.info("\n=== 数据分布检查 ===")

        def _get_distribution(loader, name):
            """获取指定数据集的通道分布"""
            channel_counts = {ch: {"0": 0, "1": 0} for ch in range(Config.input_channels)}
            for _, labels, _ in loader:
                labels = labels.numpy()
                for ch in range(Config.input_channels):
                    unique, counts = np.unique(labels[:, ch], return_counts=True)
                    for u, c in zip(unique, counts):
                        channel_counts[ch][str(int(u))] += c
            return channel_counts

        # 检查训练集和验证集
        train_dist = _get_distribution(self.train_loader, "训练集")
        valid_dist = _get_distribution(self.valid_loader, "验证集")

        # 记录分布信息
        self.logger.info("\n通道标签分布统计:")
        header = f"{'通道':<6}{'训练集 0/1':<12}{'验证集 0/1':<12}{'状态':<10}"
        self.logger.info(header)

        problematic_channels = []
        for ch in range(Config.input_channels):
            train_0 = train_dist[ch]["0"]
            train_1 = train_dist[ch]["1"]
            valid_0 = valid_dist[ch]["0"]
            valid_1 = valid_dist[ch]["1"]

            # 判断问题通道
            issues = []
            if train_0 + train_1 == 0:
                issues.append("训练集无数据")
            if valid_0 + valid_1 == 0:
                issues.append("验证集无数据")
            if train_1 == 0 and valid_1 == 0:
                issues.append("全阴性")
            elif train_0 == 0 and valid_0 == 0:
                issues.append("全阳性")

            status = "正常" if not issues else "警告：" + ", ".join(issues)
            if issues:
                problematic_channels.append(ch)

            self.logger.info(
                f"{ch:<6}"
                f"{train_0}/{train_1:<12}"
                f"{valid_0}/{valid_1:<12}"
                f"{status:<10}"
            )

        # 记录问题通道警告
        if problematic_channels:
            self.logger.warning(
                f"\n发现潜在问题通道: {problematic_channels}\n"
                f"可能影响指标计算的通道将被标记为N/A，建议：\n"
                f"1. 检查数据标注\n"
                f"2. 使用通道屏蔽功能\n"
                f"3. 进行数据增强"
            )
        else:
            self.logger.info("\n所有通道数据分布正常")

    def _tensor_to_numpy(self, tensor):
        """Safely convert tensor to numpy array"""
        return tensor.detach().cpu().numpy()

    def _calculate_metrics(self, y_true, y_pred, y_prob):
        """Calculate metrics with numpy inputs"""
        # Convert tensors to numpy if needed
        if isinstance(y_true, torch.Tensor):
            y_true = self._tensor_to_numpy(y_true)
        if isinstance(y_pred, torch.Tensor):
            y_pred = self._tensor_to_numpy(y_pred)
        if isinstance(y_prob, torch.Tensor):
            y_prob = self._tensor_to_numpy(y_prob)

        TP = np.sum((y_pred == 1) & (y_true == 1))
        TN = np.sum((y_pred == 0) & (y_true == 0))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        FN = np.sum((y_pred == 0) & (y_true == 1))

        sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        acc = (TP + TN) / (TP + TN + FP + FN)

        # Handle AUC calculation
        if len(np.unique(y_true)) >= 2:
            try:
                auc = roc_auc_score(y_true, y_prob)
            except ValueError:
                auc = np.nan
        else:
            auc = np.nan

        return {
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "accuracy": acc,
            "auc": auc,
            "support": len(y_true)
        }

    def _process_epoch(self, loader, is_train=True):
        """Process one epoch with proper gradient handling"""
        self.model.train() if is_train else self.model.eval()
        total_loss = 0.0
        all_probs = []
        all_labels = []

        with torch.set_grad_enabled(is_train):
            for inputs, labels, _ in loader:
                inputs = inputs.to(Config.device)
                labels = labels.to(Config.device).float()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                if is_train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                # Detach tensors before converting to numpy
                probs = torch.sigmoid(outputs).detach().cpu()
                all_probs.append(probs)
                all_labels.append(labels.detach().cpu())

                total_loss += loss.item() * inputs.size(0)

        # Convert to numpy arrays
        probs = torch.cat(all_probs).numpy()
        labels_all = torch.cat(all_labels).numpy()
        preds_all = (probs > 0.3).astype(int)

        # Calculate metrics
        global_acc = accuracy_score(labels_all.flatten(), preds_all.flatten())
        try:
            global_auc = roc_auc_score(labels_all.flatten(), probs.flatten())
        except ValueError:
            global_auc = np.nan

        # Channel-wise metrics
        channel_metrics = {}
        for ch in range(labels_all.shape[1]):
            metrics = self._calculate_metrics(
                labels_all[:, ch],
                preds_all[:, ch],
                probs[:, ch]
            )
            channel_metrics[ch] = metrics

        # Macro metrics (ignore nan)
        macro_metrics = {
            "sensitivity": np.nanmean([m["sensitivity"] for m in channel_metrics.values()]),
            "specificity": np.nanmean([m["specificity"] for m in channel_metrics.values()]),
            "precision": np.nanmean([m["precision"] for m in channel_metrics.values()]),
            "auc": np.nanmean([m["auc"] for m in channel_metrics.values()]),
            "accuracy": global_acc
        }

        return {
            "loss": total_loss / len(loader.dataset),
            "global_metrics": macro_metrics,
            "channel_metrics": channel_metrics,
            "probs": probs,
            "labels": labels_all
        }

    def _log_metrics(self, results, prefix):
        """Unified logging method with enhanced warnings"""
        # Global metrics
        self.logger.info(f"\n{prefix} Results:")
        self.logger.info(f"Loss: {results['loss']:.4f}")
        self.logger.info(f"Accuracy: {results['global_metrics']['accuracy']:.4f}")
        self.logger.info(f"AUC: {results['global_metrics']['auc']:.4f}")
        self.logger.info(f"Sensitivity: {results['global_metrics']['sensitivity']:.4f}")
        self.logger.info(f"Specificity: {results['global_metrics']['specificity']:.4f}")

        # Channel metrics
        self.logger.info(f"\n{prefix} Channel Metrics:")
        header = f"{'Ch':<4}{'AUC':<8}{'Sens':<8}{'Spec':<8}{'Acc':<8}{'Prec':<8}"
        self.logger.info(header)

        for ch, metrics in results['channel_metrics'].items():
            auc_str = f"{metrics['auc']:.3f}" if not np.isnan(metrics['auc']) else "N/A"
            line = f"{ch:<4}{auc_str:<8}{metrics['sensitivity']:.3f}  {metrics['specificity']:.3f}  " \
                   f"{metrics['accuracy']:.3f}  {metrics['precision']:.3f}"

            # 添加异常指标警告
            warning_msg = []
            if np.isnan(metrics['auc']):
                warning_msg.append("无效AUC（可能全阳性/全阴性）")
            if metrics['sensitivity'] == 0 and metrics['precision'] == 0:
                warning_msg.append("检测到零阳性预测")

            if warning_msg:
                line += f" ⚠️{' '.join(warning_msg)}"

            self.logger.info(line)

    def train(self, epochs):
        """Main training loop with CSV logging"""
        # Initialize CSV
        csv_path = os.path.join(Config.log_dir, f'training_metrics_fold{self.fold}.csv')
        with open(csv_path, 'w') as f:
            writer = csv.writer(f)
            writer.writerow([
                'epoch', 'train_loss', 'train_auc',
                'valid_loss', 'valid_auc', 'lr', 'best_auc'
            ])

        best_auc = 0
        for epoch in range(epochs):
            # Train phase
            train_results = self._process_epoch(self.train_loader, is_train=True)
            self._log_metrics(train_results, "Train")

            # Validation phase
            valid_results = self._process_epoch(self.valid_loader, is_train=False)
            self._log_metrics(valid_results, "Validation")

            # Update learning rate
            self.scheduler.step()

            # Model saving
            current_auc = valid_results['global_metrics']['auc']
            if current_auc > best_auc and not np.isnan(current_auc):
                best_auc = current_auc
                save_path = os.path.join(Config.model_save_path, f'best_fold{self.fold}.pth')
                torch.save(self.model.state_dict(), save_path)
                self.logger.info(f"Saved best model with AUC {current_auc:.4f}")

            # CSV logging
            with open(csv_path, 'a') as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch + 1,
                    train_results['loss'],
                    train_results['global_metrics']['auc'],
                    valid_results['loss'],
                    valid_results['global_metrics']['auc'],
                    self.optimizer.param_groups[0]['lr'],
                    best_auc
                ])

            # Progress logging
            self.logger.info(
                f"\nEpoch {epoch + 1}/{epochs} | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.6f} | "
                f"Best AUC: {best_auc:.4f}"
            )