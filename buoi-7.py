import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sn

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from lazypredict.Supervised import LazyClassifier
from lazypredict.Supervised import LazyRegressor

data = pd.read_csv("D:\hocML\data-science\datasets\StudentScore.xls")
# sn.histplot(data['math score'])
# print(data.corr())

# plt.title("Math Score distribution")
# plt.savefig("Math Score distribution.png")

target = "math score"

x = data.drop(target,axis=1)
y = data[target]





# split data

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.8, random_state=42)
# print(x["gender"].unique())
#
# imputer = SimpleImputer( strategy="mean")
#
# x["reading score"] = imputer.fit_transform(x[["reading score"]])
#
# scaler = StandardScaler()
#
# x["reading score"] = scaler.fit_transform(x[["reading score"]])
#
# print(x["reading score"])

num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
# print(x["parental level of education"].unique())
education_value = ["some high school", "high school", "some college", "associate's degree", "bachelor's degree", "master's degree"]
gender_value = ["male", "female"]
lunch_value = x_train["lunch"].unique()
test_value = x_train["test preparation course"].unique()

ord_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(categories=[education_value,gender_value,lunch_value,test_value]))
])
# result = num_transformer.fit_transform(x_train[["reading score"]])

# result = ord_transformer.fit_transform(x_train[["parental level of education"]])
#
# for i, j in zip(x_train["parental level of education"], result):
#     print("before {} after {}".format(i, j))
#
nom_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
    ('encoder',OneHotEncoder(sparse_output=False) )
])

# result = nom_transformer.fit_transform(x_train[["race/ethnicity"]])
#
# for i, j in zip(x_train["race/ethnicity"], result):
#     print("before {} after {}".format(i, j))

preprocessor = ColumnTransformer(transformers=[
    ("num_features", num_transformer, ["reading score", "writing score"]),
    ("ordinal_features", ord_transformer, ["parental level of education","gender","lunch","test preparation course"]),
    ("nominal_features", nom_transformer, ["race/ethnicity"]),
])

red = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression()),
])

# x_train = red.fit_transform(x_train)
# x_test = red.transform(x_test)
reg = LazyRegressor(verbose=0,ignore_warnings=False, custom_metric=None )
models,predictions = reg.fit(x_train, x_test, y_train, y_test)
print(predictions)
# red.fit(x_train, y_train)
#
#
# y_predict = red.predict(x_test)
#
# # for i , j in zip(y_test,y_predict):
# #     print("Actual {}. Predict {}".format(i,j))
#
# print("MAE {}".format(mean_absolute_error   (y_test, y_predict)))
# print("MAE {}".format(mean_squared_error(y_test, y_predict)))
# print("R2 {}".format(r2_score(y_test, y_predict)))

