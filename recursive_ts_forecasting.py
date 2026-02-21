import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

from trienkhai import y_predict

data = pd.read_csv("D:\hocML\data-science\datasets\co2.csv")
def create_recursive_data(data, window_size = 5 ):
    i = 1
    while i <= window_size:
        data["co2_{}".format(i)] = data["co2"].shift(-i)
        i +=1
    data["target"] = data["co2"].shift(-i)
    data = data.dropna(axis=0)
    return data
# print(data.info())

data["time"] = pd.to_datetime(data["time"])

# Fill missing values by interpolation

data["co2"] = data["co2"].interpolate()
# print(data.info())



data = create_recursive_data(data, 5)

x = data.drop(["time", "target"], axis=1)

y = data["target"]

train_size = 0.8
num_samples = len(x)
x_train = x[:int (num_samples * train_size)]
y_train = y[:int (num_samples * train_size)]
x_test = x[int (num_samples * train_size):]
y_test = y[int (num_samples * train_size):]

reg = LinearRegression()
reg.fit(x_train, y_train)
# reg =RandomForestRegressor()
# reg.fit(x_train, y_train)


y_predict = reg.predict(x_test)

print("R2 score: {}".format(r2_score(y_test, y_predict)))
print("MAE score: {}".format(mean_absolute_error(y_test, y_predict)))
print("MSE score: {}".format(mean_squared_error(y_test, y_predict)))

fig, ax = plt.subplots()

ax.plot(data["time"][:int (num_samples * train_size)], data["co2"][:int (num_samples * train_size)],label= "train")
ax.plot(data["time"][int (num_samples * train_size):], data["co2"][int (num_samples * train_size):], label = "test")
ax.plot(data["time"][int (num_samples * train_size):], y_predict, label = "predict")
ax.set_xlabel("time")
ax.set_ylabel("co2")

ax.legend()
ax.grid()
plt.show()