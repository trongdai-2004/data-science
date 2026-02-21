import pandas as pd
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTEN
from sklearn.feature_selection import SelectKBest, chi2, SelectPercentile

from trienkhai import y_predict


def my_func(loc):
    if pd.isna(loc): return ""
    result = re.findall(r" [A-Z]{2}$", loc)
    if len(result) == 1:
        return result[0][1:]
    else:
        return loc

# 1. Đọc dữ liệu
data = pd.read_excel(r"D:\hocML\data-science\datasets\final_project.ods", engine="odf", dtype=str)

# 2. Tiền xử lý dữ liệu
target = "career_level"
# Xóa khoảng trắng thừa để khớp hoàn toàn với sampling_strategy
data[target] = data[target].str.strip()
data["location"] = data["location"].apply(my_func)
data = data.fillna("")

x = data.drop(target, axis=1)
y = data[target]

# 3. Chia tập dữ liệu (stratify giúp giữ nguyên tỉ lệ các lớp)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# --- IN RA TRƯỚC KHI SMOTEN (Như hình bạn muốn) ---
print("Trước khi SMOTEN:")
print(y_train.value_counts())
print("-" * 30)

# 4. Cân bằng dữ liệu bằng SMOTEN
# Đảm bảo các key trong dict này khớp 100% với tên trong cột career_level
strategy = {
    "director_business_unit_leader": 500,
    "specialist": 500,
    "managing_director_small_medium_company": 500
}

ros = SMOTEN(random_state=42, k_neighbors=2, sampling_strategy=strategy)
x_train_res, y_train_res = ros.fit_resample(x_train, y_train)

# --- IN RA SAU KHI SMOTEN (Như hình bạn muốn) ---
print("Sau khi SMOTEN:")
print(y_train_res.value_counts())
print("=" * 30)

# 5. Định nghĩa bộ tiền xử lý (Preprocessing)
preprocessor = ColumnTransformer(transformers=[
    ("title", TfidfVectorizer(stop_words="english"), "title"),
    ("location", OneHotEncoder(handle_unknown="ignore"), ["location"]),
    ("description", TfidfVectorizer(stop_words="english", min_df=1, max_df=0.95), "description"),
    ("function", OneHotEncoder(handle_unknown="ignore"), ["function"]),
    ("industry", OneHotEncoder(handle_unknown="ignore"), ["industry"]),
])

# 6. Pipeline hoàn chỉnh
cls = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("feature_selection", SelectPercentile(chi2, percentile=10)),
    ("classifier", RandomForestClassifier(random_state=42)),
])

cls.fit(x_train, y_train)
y_predict = cls.predict(x_test)
print(classification_report(y_test, y_predict))