import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from sklearn.tree import DecisionTreeClassifier

from trienkhai import y_predict

path = "D:\hocML\data-science\datasets\mnist.npz"
with np.load(path) as f:
    x_train = (f['x_train'])
    y_train = f['y_train']
    x_test = (f['x_test'])
    y_test = f['y_test']

num_training_sample = x_train.shape[0]

num_test_sample = x_test.shape[0]
#
# print(num_training_sample)
# print(num_test_sample)

x_train = np.reshape(x_train, (num_training_sample, -1))
x_test = np.reshape(x_test, (num_test_sample, -1))

# print(x_train.shape)
# print(x_test.shape)

# print(x_train.shape, len(y_train))
# print(x_test.shape, len(y_test))
# print(y_train[48000])
# cv2.imshow("image", x_train[48000])
# cv2.waitKey(0)

cls = DecisionTreeClassifier()
cls.fit(x_train, y_train)
y_predicted = cls.predict(x_test)
print(classification_report(y_test, y_predicted))

