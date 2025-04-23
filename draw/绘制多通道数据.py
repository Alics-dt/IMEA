import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 数据准备
data = {
    "通道": list(range(22)),
    "acc平均": [0.9644, 0.9664, 0.9548, 0.9542, 0.9680, 0.9592, 0.9606, 0.9492, 0.9570, 0.9474,
               1.0000, 1.0000, 0.9488, 0.9602, 0.9604, 0.9606, 0.9550, 0.9556, 0.9598, 0.9498, 0.9470, 0.9390],
    "sen平均": [0.9236, 0.9248, 0.9190, 0.9190, 0.9288, 0.9286, 0.9380, 0.9068, 0.9144, 0.9222,
               0.0000, 0.0000, 0.9320, 0.9262, 0.9116, 0.9228, 0.9240, 0.9344, 0.9214, 0.9148, 0.9154, 0.9158],
    "spe平均": [0.9878, 0.9914, 0.9858, 0.9838, 0.9912, 0.9860, 0.9828, 0.9808, 0.9858, 0.9742,
               1.0000, 1.0000, 0.9702, 0.9834, 0.9874, 0.9876, 0.9832, 0.9782, 0.9844, 0.9804, 0.9788, 0.9680],
    "auc平均": [0.9940, 0.9950, 0.9926, 0.9910, 0.9960, 0.9944, 0.9950, 0.9924, 0.9910, 0.9894,
               np.nan, np.nan, 0.9912, 0.9940, 0.9932, 0.9932, 0.9908, 0.9914, 0.9942, 0.9922, 0.9912, 0.9888],
}

df = pd.DataFrame(data)

# 设置图像风格
# plt.style.use('seaborn-whitegrid')
fig, ax = plt.subplots(figsize=(14, 6))

bar_width = 0.2
index = np.arange(len(df))

# 绘制每一组
colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']
labels = ['Accuracy', 'Sensitivity', 'Specificity', 'AUC']

bars1 = ax.bar(index - 1.5*bar_width, df['acc平均'], bar_width, label=labels[0], color=colors[0])
bars2 = ax.bar(index - 0.5*bar_width, df['sen平均'], bar_width, label=labels[1], color=colors[1])
bars3 = ax.bar(index + 0.5*bar_width, df['spe平均'], bar_width, label=labels[2], color=colors[2])
bars4 = ax.bar(index + 1.5*bar_width, df['auc平均'], bar_width, label=labels[3], color=colors[3])

# 添加标签
ax.set_xlabel('通道编号', fontsize=12)
ax.set_ylabel('值', fontsize=12)
ax.set_title('各通道四项指标对比', fontsize=14)
ax.set_xticks(index)
ax.set_xticklabels(df['通道'], rotation=0)
ax.set_ylim(0.8, 1.01)
ax.legend(fontsize=10)
ax.grid(True, linestyle='--', linewidth=0.5)

# 自动加标签（可选）
def autolabel(bars):
    for bar in bars:
        height = bar.get_height()
        if not np.isnan(height):
            ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

# 加标签可选开启
# for bars in [bars1, bars2, bars3, bars4]:
#     autolabel(bars)

# 保存图片
plt.tight_layout()
plt.savefig("通道性能分组柱状图.png", dpi=300)
plt.savefig("通道性能分组柱状图.pdf")
plt.show()