import numpy as np

# 定义AND门数据集
# 输入 (X) （为方便后续处理而包含了一个偏置项）
# 但为清晰起见，我们将在下面的代码中单独处理偏置。
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
# 输出 (y)
y = np.array([0, 0, 0, 1])

# 初始化权重和偏置
# 两个输入，因此两个权重。设置为小的随机值。
np.random.seed(42) # 用于结果可复现
weights = np.random.rand(2) * 0.1 # 例如，[0.037, 0.095]
bias = np.random.rand(1) * 0.1    # 例如，[0.073]

# 定义阶跃激活函数
def step_function(z):
  return np.where(z >= 0, 1, 0)

# 设置学习参数
learning_rate = 0.1
epochs = 50 # 遍历整个数据集的次数

print(f"初始权重: {weights}, 初始偏置: {bias[0]:.3f}")
print("-" * 30)

# 训练循环
for epoch in range(epochs):
    errors = 0
    for i in range(len(X)):
        # 获取当前输入样本和目标
        inputs = X[i]
        target = y[i]

        # 1. 计算加权和（激活值）
        z = np.dot(inputs, weights) + bias

        # 2. 进行预测
        prediction = step_function(z)

        # 3. 计算误差
        error = target - prediction

        # 4. 如果误差不为零，更新权重和偏置
        if error != 0:
            errors += 1
            weights += learning_rate * error * inputs
            bias += learning_rate * error

    # 打印进度（可选）
    if (epoch + 1) % 10 == 0:
      print(f"迭代 {epoch+1}/{epochs}, 误差: {errors}, 权重: [{weights[0]:.3f}, {weights[1]:.3f}], 偏置: {bias[0]:.3f}")

    # 检查收敛性（一个迭代中没有误差）
    if errors == 0 and epoch > 0:
        print(f"\n模型在迭代 {epoch+1} 达到收敛。")
        break

print("-" * 30)
print(f"最终权重: [{weights[0]:.3f}, {weights[1]:.3f}]")
print(f"最终偏置: {bias[0]:.3f}")

# 测试训练好的感知器
print("\n测试训练好的感知器:")
for i in range(len(X)):
    inputs = X[i]
    target = y[i]
    z = np.dot(inputs, weights) + bias
    prediction = step_function(z)
    print(f"输入: {inputs}, 目标: {target}, 预测: {prediction[0]}")
