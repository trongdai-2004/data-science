import joblib
import pandas as pd
import numpy as np

# 1. Load model và scaler (Đảm bảo file đã tồn tại trong thư mục)
try:
    model = joblib.load('model_svm_diabetes.pkl')
    scaler = joblib.load('scaler_diabetes.pkl')

    # 2. Tạo dữ liệu dự đoán (Thay đổi số ở đây để test)
    # Giả sử đây là các con số bạn muốn dự đoán
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
               'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

    # Thử thay đổi Glucose thành 190 và BMI thành 40 để thấy kết quả Diabetic
    test_values = [1, 85, 66, 29, 0, 26.6, 0.35, 4]

    # Chuyển thành DataFrame để mất cảnh báo "feature names"
    df_input = pd.DataFrame([test_values], columns=columns)

    # 3. Chuẩn hóa và Dự đoán
    df_input_scaled = scaler.transform(df_input)
    prediction = model.predict(df_input_scaled)

    # 4. In kết quả
    print("-" * 30)
    print(f"Thông số nhập vào: {test_values}")
    if prediction[0] == 1:
        print("KẾT QUẢ: Diabetic (Có nguy cơ tiểu đường)")
    else:
        print("KẾT QUẢ: Not Diabetic (Bình thường)")
    print("-" * 30)

except FileNotFoundError:
    print("LỖI: Thiếu file .pkl! Hãy chạy file train trước.")
except Exception as e:
    print(f"Có lỗi xảy ra: {e}")