import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sn
from sklearn.model_selection import GridSearchCV


data = pd.read_csv("D:\hocML\data-science\datasets\diabetes.csv")
# result = data.corr()
# plt.figure(figsize=(8,8))
#
# sn.histplot(data['Outcome'])
#
# plt.title("Distribution of Outcome")
# plt.savefig("disbates.jpg")
# set features and target

target = "Outcome"
x = data.drop(["Outcome"], axis=1)
y = data['Outcome']

# split data

x_train, x_test, y_train, y_test = train_test_split(x,y,train_size = 0.8, random_state= 42)
# print(len(x_train), len(y_train))
# print(len(x_test), len(y_test))
scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)

x_test = scaler.transform(x_test)


# cls = RandomForestClassifier(n_estimators=100, criterion="entropy")
params = {
    "n_estimators": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    "criterion": ["gini", "entropy", "log_loss"]
}
cls = GridSearchCV(RandomForestClassifier(),param_grid=params,scoring="f1", cv=4 , verbose=2)
cls.fit(x_train, y_train)
cls.fit(x_train, y_train)

y_predict = cls.predict(x_test)
print(cls.best_score_)
print(cls.best_params_)
# for i, j in zip(y_test, y_predict):
#     print("Actual {} Prediced {}".format(i, j))
#
# # print(classification_report(y_test, y_predict))
# cm = np.array(confusion_matrix(y_test, y_predict, labels=[0, 1]))
#
# confusion_matrix = pd.DataFrame(cm, index = ["not Diabetic", "Diabetic"], columns=["Not Diabetic", "Diabetic"])
# sn.heatmap(confusion_matrix, annot=True, fmt="g")
#
# plt.savefig("Diabetes_prediction.png")
print(classification_report(y_test, y_predict))
#

