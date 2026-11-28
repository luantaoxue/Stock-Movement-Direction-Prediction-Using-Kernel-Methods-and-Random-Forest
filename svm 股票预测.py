

# 机器学习库
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 数据处理库
import pandas as pd
import numpy as np

# 绘图库
import matplotlib.pyplot as plt

# 忽略警告
import warnings

warnings.filterwarnings("ignore")

# 读取CSV文件
df = pd.read_csv('output.csv')

# 将日期列设置为索引
df.index = pd.to_datetime(df['date'])

# 删除原始的日期列
df = df.drop(['date'], axis='columns')

# 创建预测变量
df['open-close'] = df.open - df.close
df['high-low'] = df.high - df.low

# 存储所有预测变量
X = df[['open-close', 'high-low']]

# 目标变量：如果下一天的收盘价高于今天的收盘价，则为1，否则为0
y = np.where(df['close'].shift(-1) > df['close'], 1, 0)

# 将数据分为训练集和测试集
split_percentage = 0.8
split = int(split_percentage * len(df))

# 训练数据集
X_train = X[:split]
y_train = y[:split]

# 测试数据集
X_test = X[split:]
y_test = y[split:]

# 支持向量分类器
cls = SVC().fit(X_train, y_train)

# 计算训练集和测试集的准确率
train_accuracy = accuracy_score(y_train, cls.predict(X_train))
test_accuracy = accuracy_score(y_test, cls.predict(X_test))
# 训练集准确率,测试集准确率
print("The data was split into training and testing sets using an 80/20 split.")
print(f"Training Accuracy: {train_accuracy}")
print(f"Testing Accuracy: {test_accuracy}")

# 评估不同核函数
kernels = ['linear', 'poly', 'rbf', 'sigmoid']
for kernel in kernels:
    # 训练模型
    cls_kernel = SVC(kernel=kernel).fit(X_train, y_train)

    # 预测并评估
    y_pred_kernel = cls_kernel.predict(X_test)
    accuracy_kernel = accuracy_score(y_test, y_pred_kernel)
    print(f"{kernel.capitalize()} 核函数的准确率: {accuracy_kernel}")

# 使用表现最好的模型进行预测
best_kernel = 'rbf'  # 假设RBF核函数表现最好
cls_best = SVC(kernel=best_kernel).fit(X_train, y_train)
df['Predicted_Signal'] = cls_best.predict(X)

# 计算每日收益率
df['Return'] = df.close.pct_change() * 100

# 计算策略收益
df['Strategy_Return'] = df.Return * df.Predicted_Signal.shift(1)

# 计算累积收益
df['Cum_Ret'] = df['Return'].cumsum()
df['Cum_Strategy'] = df['Strategy_Return'].cumsum()

# 绘制策略累积收益
plt.figure(figsize=(10, 6))
plt.plot(df['Cum_Ret'], color='red', label='Buy and Hold')
plt.plot(df['Cum_Strategy'], color='blue', label='SVM Strategy')
plt.title('Cumulative Returns')
plt.xlabel('Date')
plt.ylabel('Cumulative Returns (%)')  # 更新Y轴标签以反映新的单位
plt.legend()
plt.show()



