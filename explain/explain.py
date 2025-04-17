import os
import time
import torch
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from config import Config  # 配置文件模块
from modelzoo.modelsv2 import MoEEEGCNN  # 自定义模型类
from data_loader import get_dataloaders  # 数据加载器函数
import warnings

# 忽略所有警告信息（如 DeprecationWarning 等），避免干扰日志输出
warnings.filterwarnings("ignore")

# 日志记录器设置
def setup_logger(log_path):
    """
    初始化日志记录器，将日志写入指定路径。
    参数:
        log_path (str): 日志文件保存路径
    """
    logging.basicConfig(
        filename=log_path,  # 日志文件名
        filemode='w',       # 写模式，每次运行清空日志
        format='%(asctime)s - %(levelname)s - %(message)s',  # 日志格式
        level=logging.INFO   # 设置日志级别为 INFO
    )

# 自动创建结果目录
def create_result_dir(fold):
    """
    根据当前时间和折数创建结果目录。
    参数:
        fold (int): 当前的交叉验证折数
    返回:
        save_dir (str): 创建的结果目录路径
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")  # 获取当前时间戳
    save_dir = f"results/fold_{fold}_{timestamp}"  # 拼接结果目录路径
    os.makedirs(save_dir, exist_ok=True)  # 创建目录，若已存在则不报错
    os.makedirs("../logs", exist_ok=True)  # 确保日志目录存在
    return save_dir

# 统一保存图片
def save_figure(plt, save_path):
    """
    保存 Matplotlib 图形到指定路径。
    参数:
        plt: Matplotlib 的绘图对象
        save_path (str): 图片保存路径
    """
    plt.tight_layout()  # 自动调整布局，防止内容被裁剪
    plt.savefig(save_path)  # 保存图片
    plt.close()  # 关闭图形，释放内存

# 多指标计算
def calculate_metrics(y_true, y_pred):
    """
    计算分类任务的多个评估指标。
    参数:
        y_true (list): 真实标签列表
        y_pred (list): 预测标签列表
    返回:
        metrics (dict): 包含多种指标的字典
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),  # 准确率
        "Sensitivity": recall_score(y_true, y_pred),  # 敏感性（召回率）
        "Specificity": recall_score(y_true, y_pred, pos_label=0),  # 特异性
        "Precision": precision_score(y_true, y_pred),  # 精确率
        "F1-score": f1_score(y_true, y_pred)  # F1 分数
    }
    return metrics

# 热力图绘制
def plot_heatmap(data, title, save_path):
    """
    绘制热力图并保存。
    参数:
        data: 输入数据，通常是一个矩阵
        title (str): 图表标题
        save_path (str): 图片保存路径
    """
    plt.figure(figsize=(8, 6))  # 设置画布大小
    sns.heatmap(data.detach().cpu().numpy(), cmap="coolwarm", annot=False)  # 绘制热力图
    plt.title(title)  # 设置标题
    save_figure(plt, save_path)  # 保存图片

# 柱状图绘制
def plot_bars(data, title, save_path):
    """
    绘制柱状图并保存。
    参数:
        data: 输入数据，通常是一维数组
        title (str): 图表标题
        save_path (str): 图片保存路径
    """
    data = data.flatten().cpu().numpy()  # 将数据展平并转换为 NumPy 数组
    plt.figure(figsize=(6, 4))  # 设置画布大小
    plt.bar(range(len(data)), data, color="royalblue")  # 绘制柱状图
    plt.title(title)  # 设置标题
    save_figure(plt, save_path)  # 保存图片

# 时间步重要性分析
def analyze_temporal(attn_list, save_path):
    """
    分析注意力机制中的时间步重要性。
    参数:
        attn_list (list): 注意力权重列表
        save_path (str): 图片保存路径
    """
    # 对每个注意力矩阵提取对角线元素，并计算其平均值
    sum_diag = torch.stack([aw.diagonal(dim1=1, dim2=2).sum(0) for aw in attn_list]).sum(0)
    avg_diag = (sum_diag / len(attn_list)).numpy()
    plt.figure(figsize=(10, 4))  # 设置画布大小
    plt.plot(avg_diag, marker='o', linestyle='--')  # 绘制时间步重要性曲线
    plt.title("时间步重要性分析")  # 设置标题
    plt.xlabel("Time Step")  # x 轴标签
    plt.ylabel("Average Importance")  # y 轴标签
    save_figure(plt, save_path)  # 保存图片

# 专家激活分析
def analyze_experts(gate_list, save_path):
    """
    分析门控机制中各专家的激活分布。
    参数:
        gate_list (list): 门控权重列表
        save_path (str): 图片保存路径
    """
    # 提取每个样本的专家选择结果
    choices = torch.stack(gate_list).argmax(2).flatten().numpy()
    num_experts = gate_list[0].shape[1]  # 专家数量
    plt.figure(figsize=(8, 5))  # 设置画布大小
    plt.hist(choices, bins=num_experts, edgecolor='black', alpha=0.7)  # 绘制直方图
    plt.title("专家激活分布")  # 设置标题
    plt.xlabel("Expert Index")  # x 轴标签
    plt.ylabel("Count")  # y 轴标签
    save_figure(plt, save_path)  # 保存图片

# 计算通道重要性
def calculate_channel_importance(attn_list):
    """
    基于注意力权重计算每个通道的重要性。
    参数:
        attn_list (list): 注意力权重列表，包含每个样本的注意力矩阵
    返回:
        channel_importance (tensor): 每个通道的重要性分数
    """
    # 提取每个样本的注意力权重并计算每个通道的平均权重
    channel_importance = []
    for attn in attn_list:
        # 计算每个通道的平均注意力权重
        avg_attention = attn.mean(dim=[0, 2]).cpu().detach().numpy()  # 对每个通道在所有时间步的注意力权重求平均
        channel_importance.append(avg_attention)

    # 计算所有样本的平均通道重要性
    channel_importance = torch.tensor(channel_importance).mean(dim=0)
    return channel_importance

# 评估流程
def evaluate(model, loader, save_dir, max_samples=3):
    """
    对模型进行评估，并生成可视化报告。
    参数:
        model: 模型实例
        loader: 数据加载器
        save_dir (str): 结果保存目录
        max_samples (int): 最大分析样本数
    """
    model.eval()  # 切换到评估模式
    gates, attns, y_true, y_pred = [], [], [], []  # 初始化存储数据的列表

    with torch.no_grad():  # 不计算梯度
        for i, (x, _, label) in enumerate(loader):
            if i >= max_samples:
                break  # 限制最大分析样本数
            x = x.to(device)  # 将输入数据移动到设备上
            label = label.to(device)  # 将标签移动到设备上
            output, g, a = model(x)  # 前向传播，获取输出、门控权重和注意力权重
            sigmoid_outputs = torch.sigmoid(output)  # 对输出应用 Sigmoid 激活函数
            preds = (sigmoid_outputs > 0.5).float()  # 二值化预测结果
            pred = (preds != 0).any(dim=1).int().unsqueeze(1)  # 转换为最终预测标签

            # 保存注意力热图和专家权重柱状图
            plot_heatmap(a[0], f"样本{i}注意力热图", f"{save_dir}/attn_sample{i}.png")
            plot_bars(g[0], f"样本{i}专家权重", f"{save_dir}/gate_sample{i}.png")

            # 收集数据
            gates.append(g.cpu())
            attns.append(a.cpu())
            y_true.append(label.item())
            y_pred.append(pred.item())

            del x, g, a, output  # 删除临时变量以释放显存
            torch.mps.empty_cache() if device.type == 'mps' else torch.cuda.empty_cache()

    # 分析时间步重要性和专家激活分布
    analyze_temporal(attns, f"{save_dir}/analyze_temporal.png")
    analyze_experts(gates, f"{save_dir}/analyze_experts.png")
    # 计算通道重要性
    channel_importance = calculate_channel_importance(attns)

    # 写入分析报告
    report_path = f"{save_dir}/report.txt"
    avg_g = torch.stack(gates).mean(0)  # 计算专家权重的平均值
    std_g = torch.stack(gates).std(0)  # 计算专家权重的标准差
    with open(report_path, "w") as f:
        f.write("模型分析报告\n" + "=" * 30 + "\n")
        for i in range(avg_g.shape[1]):  # 遍历每个专家
            f.write(f"专家{i}: 平均权重 {avg_g[0, i].item():.4f} (±{std_g[0, i].item():.4f})\n")

    # 打印评估指标
    metrics = calculate_metrics(y_true, y_pred)
    for k, v in metrics.items():
        logging.info(f"{k}: {v:.4f}")

    logging.info(f"结果保存至 {save_dir}")
    for idx, imp in enumerate(channel_importance):
        logging.info(f"通道 {idx}: {imp:.4f}")
# 主程序入口
if __name__ == "__main__":
    # 检测可用设备（优先使用 MPS 或 CUDA，否则使用 CPU）
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)

    # 加载模型
    model = MoEEEGCNN().to(device)  # 实例化模型并移动到设备上
    model.load_state_dict(torch.load("../best_fold1.pth", map_location=device))  # 加载预训练权重

    # 获取数据集
    _, _, dataset = get_dataloaders()  # 加载训练集、验证集和测试集
    kf = KFold(n_splits=5)  # 使用 5 折交叉验证

    # 开始评估
    for fold, (_, val_idx) in enumerate(kf.split(dataset)):
        save_dir = create_result_dir(fold)  # 创建结果目录
        log_path = f"logs/eval_fold{fold}.log"  # 定义日志文件路径
        setup_logger(log_path)  # 初始化日志记录器

        logging.info(f"Start Evaluation Fold {fold}")  # 记录日志
        val_loader = DataLoader(Subset(dataset, val_idx), batch_size=1)  # 创建验证集数据加载器

        evaluate(model, val_loader, save_dir=save_dir)  # 执行评估

        logging.info(f"Fold {fold} Evaluation Finished\n")  # 记录日志