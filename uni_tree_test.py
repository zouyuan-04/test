
import pandas as pd
import numpy as np
import joblib
from sklearn import tree


import joblib

model_path = r'C:\Users\86182\Desktop\机器学习+深度学习\random_forest_model.pkl'
le_path = r'C:\Users\86182\Desktop\机器学习+深度学习\label_encoder.pkl'
cols_path = r'C:\Users\86182\Desktop\机器学习+深度学习\train_columns.pkl'

clf = joblib.load(model_path)
le = joblib.load(le_path)
train_columns = joblib.load(cols_path)



print("模型加载成功！")
print("训练特征列名",train_columns)

def predict_new_samples(model,encoder,new_data,train_columns):
    new_encoded=pd.get_dummies(new_data)
    new_encoded=new_encoded.reindex(columns=train_columns,fill_value=0)
    pred_numeric=model.predict(new_encoded)
    pred_labels=encoder.inverse_transform(pred_numeric)
    return pred_labels
new_samples = pd.DataFrame({
    'outlook': ['sunny', 'overcast', 'rainy'],
    'temperature': ['hot', 'cool', 'mild'],
    'humidity': ['high', 'normal', 'high'],
    'windy': [False, True, False]
})

print("\n待预测的新数据：")
print(new_samples)

predictions = predict_new_samples(clf, le, new_samples, train_columns)
print(predictions)
