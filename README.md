# 中文垃圾短信分类器

基于 NLP 的中文垃圾短信智能识别系统，输入短信内容即可判断是否为垃圾短信。

## 功能特点

- 🔍 **实时识别**：输入短信内容，一键判断正常/垃圾
- 📊 **概率可视化**：展示分类置信度和概率分布
- 🧠 **多模型对比**：朴素贝叶斯、逻辑回归、线性SVM 自动选优
- ✂️ **中文分词**：基于 jieba 的中文文本预处理
- 📐 **TF-IDF + Bigram**：结合词频和上下文信息提取特征

## 技术栈

| 组件 | 技术 |
|------|------|
| 分词 | jieba |
| 特征提取 | TF-IDF (scikit-learn) |
| 分类模型 | MultinomialNB / LogisticRegression / LinearSVC |
| Web 框架 | Flask |
| 前端 | HTML5 + CSS3 + JavaScript |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
cd model
python train.py
```

### 3. 启动 Web 应用

```bash
python app.py
```

浏览器打开 http://localhost:5001 即可使用。

## 项目结构

```
sms-classifier/
├── model/
│   ├── train.py              # 训练脚本
│   ├── sms_model.pkl         # 训练好的模型
│   ├── tfidf_vectorizer.pkl  # TF-IDF 向量化器
│   └── model_info.json       # 模型信息
├── templates/
│   └── index.html            # Web 前端
├── app.py                    # Flask 后端
├── requirements.txt          # 依赖列表
└── README.md
```

## 模型说明

- 数据集：80条中文短信标注样例（40条正常 + 40条垃圾）
- 特征：TF-IDF + Bigram，最大特征数 5000
- 模型选择：5折交叉验证对比三个模型，选准确率最高者
- 评估指标：准确率、精确率、召回率、F1

## 作者

范思远 - 泉州信息工程学院 - 人工智能专业

GitHub: https://github.com/FanSiyuan-AI
