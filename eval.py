import torch
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.inspection import partial_dependence, PartialDependenceDisplay
from models import MoEEEGCNN
from config import Config
from sklearn.model_selection import KFold
from torch.utils.data import Subset, DataLoader
from data_loader import get_dataloaders
import os

from sklearn.base import BaseEstimator, ClassifierMixin
import torch

class SklearnWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()  # 进入评估模式

    def predict(self, X):
        """提供 predict 方法，使其符合 sklearn API"""
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probs = torch.sigmoid(outputs)  # 归一化到 [0,1]
            preds = (probs > 0.5).cpu().numpy()  # 转 numpy
        return preds

    def predict_proba(self, X):
        """提供 predict_proba 方法"""
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probs = torch.sigmoid(outputs).cpu().numpy()  # 概率输出
        return np.hstack([1 - probs, probs])  # 二分类：返回 [p(0), p(1)]

    def fit(self, X, y):
        """Sklearn 需要 fit 方法，但我们不训练，因此直接 pass"""
        pass


# **创建结果保存目录**
os.makedirs("results", exist_ok=True)


# **评估函数**
def evaluate_model(model, valid_loader):
    model.eval()
    correct, total = 0, 0
    all_probs, all_summaries, all_final_preds = [], [], []

    with torch.no_grad():
        for inputs, labels, summary in valid_loader:
            inputs, labels, summary = inputs.to(Config.device), labels.to(Config.device), summary.to(Config.device)
            outputs = model(inputs)
            sigmoid_outputs = torch.sigmoid(outputs)
            preds = (sigmoid_outputs > 0.5).float()
            final_prediction = (preds != 0).any(dim=1).int().unsqueeze(1)

            correct += (final_prediction == summary).sum().item()
            total += inputs.size(0)
            all_probs.append(sigmoid_outputs.max(dim=1)[0].cpu())
            all_summaries.append(summary.cpu())
            all_final_preds.append(final_prediction.cpu())

    accuracy = correct / total
    final_preds = torch.cat(all_final_preds).numpy()
    summaries = torch.cat(all_summaries).numpy()
    combined_probs = torch.cat(all_probs).numpy().flatten()

    TP = ((final_preds == 1) & (summaries == 1)).sum()
    TN = ((final_preds == 0) & (summaries == 0)).sum()
    FP = ((final_preds == 1) & (summaries == 0)).sum()
    FN = ((final_preds == 0) & (summaries == 1)).sum()

    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0

    try:
        auc = roc_auc_score(summaries, final_preds)
    except ValueError:
        auc = 0.0

    return {
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auc": auc,
        "predictions": final_preds,
        "combined_probs": combined_probs,
        "targets": summaries
    }


# **PDP 分析**
def plot_pdp(model, dataset, feature_idx, feature_name):
    X = np.array([data[0].numpy() for data in dataset])
    pd_results = partial_dependence(model, X, features=[feature_idx])

    fig, ax = plt.subplots()
    PartialDependenceDisplay(pd_results, [feature_idx]).plot(ax=ax)
    plt.xlabel(feature_name)
    plt.ylabel("Partial Dependence")
    plt.title(f"PDP for {feature_name}")
    plt.savefig(f"results/pdp_{feature_name}.png")  # 保存 PDP 图
    plt.close()


# **SHAP 分析**
def compute_shap_values(model, dataset, num_samples=50):
    print("Computing SHAP values...")
    model.eval()

    # **获取数据**
    X = torch.stack([data[0] for data in dataset[:num_samples]]).to(Config.device)
    explainer = shap.Explainer(model, X)

    # **计算 SHAP 值**
    shap_values = explainer(X)

    # **全局特征重要性**
    shap.summary_plot(shap_values, feature_names=[f"Feature {i}" for i in range(X.shape[1])], show=False)
    plt.savefig("results/shap_importance.png")
    plt.close()

    # **单个样本 SHAP 瀑布图**
    for i in range(min(5, num_samples)):  # 仅保存前 5 个样本的 SHAP 瀑布图
        shap.plots.waterfall(shap_values[i], show=False)
        plt.savefig(f"results/shap_waterfall_{i}.png")
        plt.close()


# **主程序**
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else
                          "cpu")
    print("Using device:", device)

    model = MoEEEGCNN()
    model.load_state_dict(torch.load("best_model_fold0.pth", map_location=device))
    model.to(device)
    wrapped_model = SklearnWrapper(model)

    train_loader, valid_loader, full = get_dataloaders()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, valid_idx) in enumerate(kf.split(full)):
        print(f"Evaluating Fold {fold}...")

        train_subset = Subset(full, train_idx)
        valid_subset = Subset(full, valid_idx)
        train_loader = DataLoader(train_subset, batch_size=Config.batch_size, shuffle=True, num_workers=Config.num_workers)
        valid_loader = DataLoader(valid_subset, batch_size=Config.batch_size, shuffle=False, num_workers=Config.num_workers)

        results = evaluate_model(model, valid_loader)
        print(f"Fold {fold} Results: {results}")

        plot_pdp(wrapped_model, full, feature_idx=0, feature_name="Feature 1")
        compute_shap_values(model, full)

        print("----------------------------------------------------")