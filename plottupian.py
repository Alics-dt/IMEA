import pandas as pd
import matplotlib.pyplot as plt

# 读取CSV文件
df = pd.read_csv('training_metrics.csv')  # 请替换为实际文件路径

# 定义要绘制的指标列表（排除lr）
metrics = ['train_loss', 'train_acc', 'valid_loss', 'valid_acc',
           'sensitivity', 'specificity', 'auc']

# 设置绘图风格
# 在绘图代码前添加以下配置
plt.rcParams.update({
    'figure.dpi': 200,
    'savefig.bbox': 'tight',
    'font.family': 'Arial',
    'axes.spines.right': False,
    'axes.spines.top': False
})

# 为每个指标创建独立的图表
for metric in metrics:
    plt.figure(figsize=(10, 6))

    # 绘制每个fold的曲线
    for fold in range(5):
        # 筛选当前fold的数据
        fold_data = df[df['fold'] == fold]

        # 按epoch排序
        fold_data = fold_data.sort_values('epoch')

        # 绘制曲线
        plt.plot(fold_data['epoch'], fold_data[metric],
                 label=f'Fold {fold}', alpha=0.8, linewidth=2)

    # 添加图表元素
    plt.title(f'{metric.upper()} Curve', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(metric.replace('_', ' ').title(), fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # 保存图表
    plt.savefig(f'{metric}_curves.png', dpi=300)
    plt.close()

print("所有图表已生成完毕！")