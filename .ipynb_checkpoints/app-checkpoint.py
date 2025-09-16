import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("heart_disease_model.pkl")

# Giao diện
st.title("💓 Dự Đoán Bệnh Tim")
st.write("Nhập các thông số bên dưới để dự đoán nguy cơ mắc bệnh tim.")

# Input người dùng
age = st.number_input("Tuổi", min_value=1, max_value=120, value=50)
sex = st.selectbox("Giới tính", options=[1, 0], format_func=lambda x: "Nam" if x == 1 else "Nữ")
cp = st.selectbox("Kiểu đau ngực (cp)", [0, 1, 2, 3])
trestbps = st.number_input("Huyết áp lúc nghỉ (trestbps)", value=120)
chol = st.number_input("Cholesterol (chol)", value=200)
fbs = st.selectbox("Đường huyết > 120 mg/dl (fbs)", [0, 1])
restecg = st.selectbox("Kết quả điện tâm đồ nghỉ (restecg)", [0, 1, 2])
thalach = st.number_input("Nhịp tim tối đa (thalach)", value=150)
exang = st.selectbox("Đau thắt ngực khi gắng sức (exang)", [0, 1])
oldpeak = st.number_input("Chênh ST sau gắng sức (oldpeak)", value=1.0)
slope = st.selectbox("Độ dốc đoạn ST (slope)", [0, 1, 2])
ca = st.selectbox("Số lượng mạch chính (ca)", [0, 1, 2, 3])
thal = st.selectbox("Thal", [0, 1, 2, 3])

# Dự đoán
if st.button("Dự đoán"):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Nguy cơ mắc bệnh tim! (Xác suất: {prob:.2%})")
    else:
        st.success(f"✅ Không có dấu hiệu mắc bệnh tim. (Xác suất: {prob:.2%})")
