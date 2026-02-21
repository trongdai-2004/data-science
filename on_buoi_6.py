import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sn

data = pd.read_csv("D:\hocML\data-science\WineQT.csv")
# result = data.corr()
# sn.heatmap(result, annot=True,cmap='coolwarm')
# plt.show()
# plt.figure(figsize=(12, 9))
# sn.histplot(data['quality'])
# plt.title("phân laoij rượu")
# plt.savefig("phanloairuou.jpg")

target = data["quality"]
x = data.drop(["quality", "Id"], axis=1)
y = data["quality"]

x_train, x_test, y_train, y_test = train_test_split(x,y, train_size = 0.8,random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

cls = SVC()
cls.fit(x_train,y_train)

y_predict = cls.predict(x_test)

# for i , j in zip(y_predict, y_test):
#     print("Actual {} pridist {}".format(i, j))
#
# print(classification_report(y_test, y_predict))

cm_array = confusion_matrix(y_test, y_predict)
labels = np.unique(y_test)
df_cm = pd.DataFrame(cm_array, index=labels, columns=labels)

plt.figure(figsize=(10, 7))
sn.heatmap(df_cm, annot=True, fmt="d", cmap="YlGnBu") # fmt="d" để hiện số nguyên
plt.xlabel("Máy đoán")
plt.ylabel("Thực tế")
plt.title("Ma trận nhầm lẫn - Phân loại Rượu")
plt.show()

