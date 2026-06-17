"""
中文垃圾短信分类器 - Flask Web 应用
提供网页界面和 API 接口
"""

import os
import sys
import io
import json
import jieba
import joblib
from flask import Flask, render_template, request, jsonify

# 修复 Windows 终端编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

app = Flask(__name__)

# ============ 加载模型 ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "sms_model.pkl")
VEC_PATH = os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl")
INFO_PATH = os.path.join(BASE_DIR, "model", "model_info.json")

model = None
vectorizer = None
model_info = None


def load_model():
    """加载训练好的模型和向量化器"""
    global model, vectorizer, model_info
    if model is None:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VEC_PATH)
        with open(INFO_PATH, "r", encoding="utf-8") as f:
            model_info = json.load(f)
        print(f"✅ 模型加载成功: {model_info['model_name']} (准确率: {model_info['accuracy']})")


def predict_sms(text):
    """预测短信类别"""
    # 分词
    segmented = " ".join(jieba.cut(text))
    # TF-IDF 特征
    X = vectorizer.transform([segmented])
    # 预测
    label = int(model.predict(X)[0])

    # 获取概率（朴素贝叶斯/逻辑回归支持predict_proba，SVM不支持）
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        confidence = float(max(proba))
        proba_dict = {
            "正常短信": round(float(proba[0]), 4),
            "垃圾短信": round(float(proba[1]), 4),
        }
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X)[0]
        # 将decision_function的分数转换为0-1的概率
        import numpy as np
        proba = np.exp([0, score]) / np.exp([0, score]).sum()
        confidence = float(max(proba))
        proba_dict = {
            "正常短信": round(float(proba[0]), 4),
            "垃圾短信": round(float(proba[1]), 4),
        }
    else:
        confidence = 1.0
        proba_dict = {"正常短信": 0.0, "垃圾短信": 0.0}
        proba_dict["正常短信" if label == 0 else "垃圾短信"] = 1.0

    return {
        "label": label,
        "label_name": "垃圾短信" if label == 1 else "正常短信",
        "confidence": round(confidence, 4),
        "probabilities": proba_dict,
    }


# ============ 路由 ============


@app.route("/")
def index():
    """首页"""
    load_model()
    return render_template("index.html", model_info=model_info)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """预测API"""
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "请输入短信内容"}), 400

    result = predict_sms(text)
    return jsonify(result)


@app.route("/api/model_info")
def api_model_info():
    """模型信息API"""
    load_model()
    return jsonify(model_info)


# ============ 启动 ============
if __name__ == "__main__":
    load_model()
    print("\n🚀 中文垃圾短信分类器 Web 应用启动中...")
    print("📱 打开浏览器访问: http://localhost:5001")
    app.run(host="0.0.0.0", port=5001, debug=False)
