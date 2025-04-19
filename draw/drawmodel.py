from torchviz import make_dot
from modelzoo.modelsv2 import MoEEEGCNN
import torch

# 创建示例输入
model = MoEEEGCNN(num_experts=4)
x = torch.randn(1, 22, 1000)  # 示例输入 (batch=1, channels=22, time=250)

# 生成计算图
output = model(x)
dot = make_dot(output, params=dict(model.named_parameters()))

# 保存为图片
dot.format = 'png'
dot.render('eeg_moe_model', view=False)
