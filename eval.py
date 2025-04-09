import shap
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
from modelzoo.modelsv2 import MoEEEGCNN
from config import Config
from sklearn.model_selection import KFold
from torch.utils.data import Subset, DataLoader
from data_loader import get_dataloaders
import os
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin
import torch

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
            outputs, gate_weights, attn_weights = model(inputs)
            visualize_attention(attn_weights[0])
            visualize_expert_weights(gate_weights[0])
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


def visualize_attention(attn_weights, title="Attention Heatmap"):
    """
    可视化注意力热图
    :param attn_weights: shape [T, T]，时间步之间的注意力关系
    """
    attn_weights = attn_weights.detach().cpu().numpy()
    plt.figure(figsize=(8, 6))
    sns.heatmap(attn_weights, cmap="coolwarm", annot=False, fmt=".2f")
    plt.title(title)
    plt.xlabel("Time Step")
    plt.ylabel("Time Step")
    plt.show()


def visualize_expert_weights(gate_weights, title="Expert Selection Weights"):
    """
    可视化专家选择权重
    :param gate_weights: shape [num_experts]，不同专家的选择概率
    """
    gate_weights = gate_weights.detach().cpu().numpy()
    plt.figure(figsize=(6, 4))
    plt.bar(range(len(gate_weights)), gate_weights, color="royalblue")
    plt.xlabel("Expert Index")
    plt.ylabel("Weight")
    plt.title(title)
    plt.show()


# **主程序**
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else
                          "cpu")
    print("Using device:", device)

    model = MoEEEGCNN()
    model.load_state_dict(torch.load("best_model_fold0.pth", map_location=device))
    model.to(device)

    train_loader, valid_loader, full = get_dataloaders()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, valid_idx) in enumerate(kf.split(full)):
        print(f"Evaluating Fold {fold}...")

        train_subset = Subset(full, train_idx)
        valid_subset = Subset(full, valid_idx)
        train_loader = DataLoader(train_subset, batch_size=Config.batch_size, shuffle=True, num_workers=Config.num_workers)
        valid_loader = DataLoader(valid_subset, batch_size=1, shuffle=False, num_workers=Config.num_workers)

        results = evaluate_model(model, valid_loader)
        print(f"Fold {fold} Results: {results}")

        print("----------------------------------------------------")