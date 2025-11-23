from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# 🔹 1️⃣ 모델 불러오기
mlp_cl = joblib.load("mlp_cl.joblib")       # Cl 예측 모델
xgb_cd = joblib.load("xgb_cd.joblib")       # Cd 예측 모델
x_scaler = joblib.load("x_scaler.joblib")   # 입력 스케일러
y_scaler = joblib.load("y_cl_scaler.joblib") # 출력 스케일러

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        aoa = float(request.form['aoa'])  # AOA 입력 받기
        X_input = np.array([[aoa]])

        # 입력값 스케일링
        X_scaled = x_scaler.transform(X_input)

        # 예측
        cl_pred = mlp_cl.predict(X_scaled)
        cd_pred = xgb_cd.predict(X_scaled)

        # 스케일링 복원
        cl_pred_rescaled = y_scaler.inverse_transform(cl_pred.reshape(-1, 1))

        result = {
            "AOA": aoa,
            "Cl": round(float(cl_pred_rescaled[0]), 4),
            "Cd": round(float(cd_pred[0]), 4)
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
