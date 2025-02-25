import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from lime.lime_tabular import LimeTabularExplainer

# 加载数据
data = load_iris()
X = data.data
y = data.target

# 选择一个二分类问题（只使用前两个类别）
X = X[y != 2]
y = y[y != 2]

# 数据分割
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练逻辑回归模型
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 选择一个测试样本
test_sample = X_test[0].reshape(1, -1)

# 使用LIME解释模型
explainer = LimeTabularExplainer(X_train, training_labels=y_train, mode="classification")
explanation = explainer.explain_instance(test_sample[0], model.predict_proba)

# 展示LIME解释结果
explanation.show_in_notebook(show_table=True, show_all=False)

# 绘制局部决策边界图
fig = explanation.as_pyplot_figure()
plt.show()