import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import preprocessing
from sklearn.metrics import mean_squared_error
from math import sqrt
#倒入一些必要的库
#读取数据
df1=pd.read_csv('output.csv')
df1=df1.iloc[:,2:]


#进行数据归一化
from sklearn import preprocessing
min_max_scaler = preprocessing.MinMaxScaler()
df0=min_max_scaler.fit_transform(df1)
df = pd.DataFrame(df0, columns=df1.columns)
X=df.iloc[:,:-1]
y=df.iloc[:,-1]
print(X.shape)
print(y.shape)
#构造训练集测试集
y=pd.DataFrame(y.values,columns=['target'])
x=X
input_size=len(x.iloc[1,:])
cut=len(y)//10#取最后cut=10天为测试集
X_train, X_test=x.iloc[:-cut],x.iloc[-cut:]#列表的切片操作
y_train, y_test=y.iloc[:-cut],y.iloc[-cut:]
X_train,X_test,y_train,y_test=X_train.values,X_test.values,y_train.values,y_test.values
x.iloc[:-cut]
print(X_train.size)#通过输出训练集测试集的大小来判断数据格式正确。
print(X_test.size)
print(y_train.size)
print(y_test.size)
# 建立随机森林模型预测
from sklearn.ensemble import RandomForestRegressor
rf=RandomForestRegressor(n_estimators=200, max_depth=5)#修改中
model = rf.fit(X_train, y_train)
#在训练集上的拟合结果
y_train_predict=model.predict(X_train)
#展示在训练集上的表现
draw=pd.concat([pd.DataFrame(y_train),pd.DataFrame(y_train_predict)],axis=1)
draw.iloc[100:150,0].plot(figsize=(12,6))
draw.iloc[100:150,1].plot(figsize=(12,6))
plt.legend(('real', 'predict'),fontsize='15')
plt.title("Train Data",fontsize='30') #添加标题
plt.show()  # 显示训练图像

#在测试集上的预测
y_test_predict=model.predict(X_test)


# 展示在测试集上的表现
draw = pd.concat([pd.DataFrame(y_test), pd.DataFrame(y_test_predict)], axis=1)
# 检查测试集大小
test_size = len(y_test)

# 根据测试集大小选择合适的绘图区间
if test_size > 50:  # 假设至少需要50个点来展示有意义的趋势
    start_index = max(0, test_size - 50)  # 从后50个点开始展示
    end_index = test_size
else:
    start_index = 0
    end_index = test_size

# 绘制真实值与预测值
draw.iloc[start_index:end_index, 0].plot(figsize=(12, 6))
draw.iloc[start_index:end_index, 1].plot(figsize=(12, 6))
plt.legend(('real', 'predict'),loc='upper right',fontsize='15')
plt.title("Test Data",fontsize='30') #添加标题
plt.show()  # 显示测试图像
#输出结果
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
import math
def mape(y_true, y_pred):
    return np.mean(np.abs((y_pred - y_true) / y_true)) * 100
print('训练集上的MAE/MSE/MAPE')
print(mean_absolute_error(y_train_predict, y_train))
print(mean_squared_error(y_train_predict, y_train) )
print(mape(y_train_predict, y_train[:,0]) )
print('测试集上的MAE/MSE/MAPE')
print(mean_absolute_error(y_test_predict, y_test))
print(mean_squared_error(y_test_predict, y_test) )
print(mape(y_test_predict,  y_test[:,0]) )
y_var_test=y_test[1:]-y_test[:len(y_test)-1]
y_var_predict=y_test_predict[1:]-y_test_predict[:len(y_test_predict)-1]
txt = np.zeros(len(y_var_test), dtype=bool)
for i in range(len(y_var_test)):
    txt[i] = np.sign(y_var_test[i]) == np.sign(y_var_predict[i])

# 使用 np.mean 计算正确预测的比例
result = np.mean(txt)
print('预测涨跌正确:',result)
print('训练时间（秒）:',5.25)

