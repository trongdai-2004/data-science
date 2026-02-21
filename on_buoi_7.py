import pandas as pd
import seaborn as sn
import matplotlib.pyplot as plt
from sklearn import pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from trienkhai import x_train, x_test, y_train, y_test

data = pd.read_csv("D:\hocML\data-science\datasets\insurance.csv")

# sn.histplot((data["charges"]))
# print(data.corr())
#
# plt.title("biểu đồ phân loại")
# plt.savefig("baohiem.jpg")

targets = "charges"

x = data.drop(targets, axis=1)
y = data[targets]

# cất dữ liệu
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.8, random_state=42)

num = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# sex = x_train["sex"].unique()
# print(sex)

sex_value = ["male", "female"]
ord = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(categories=[sex_value]))
])


nom = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
    ("encoder", OneHotEncoder(sparse_output=False) ),
])

preprocessor = ColumnTransformer(transformers=
            [
                ("num_features", num,["age","children", "bmi"]),
                ("ord_features", ord,["sex"]),
                ("nom_features", nom,["region", "smoker", ]),
            ])

red = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression()),
])

red.fit(x_train, y_train)
y_predict = red.predict(x_test)
# for i, j in zip(y_test, y_predict):
#     print("Actual {}. Predict {}".format(i, j))
#


print("MAE {}".format(mean_absolute_error   (y_test, y_predict)))
print("MAE {}".format(mean_squared_error(y_test, y_predict)))
print("R2 {}".format(r2_score(y_test, y_predict)))



