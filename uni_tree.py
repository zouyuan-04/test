from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score,classification_report
import pandas as pd
import numpy as np
import joblib
import os
df=pd.read_csv(r'C:\Users\86182\Desktop\决策树.csv')
X = df.drop('play',axis=1)
y = df['play']
X_encoded=pd.get_dummies(X)
print(X_encoded.columns)
le = LabelEncoder()
y_encoded = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_encoded, test_size = 0.2,random_state=0,stratify=y_encoded)
clf = RandomForestClassifier(
    n_estimators =1000,
    max_depth=3,
    random_state = 0,
    class_weight='balanced'
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print(y_pred)

accuracy = accuracy_score(y_test, y_pred)
print(f"测试集准确率: {accuracy:.2f}")

print("\n测试集准确率: {:.2f}".format(np.mean(y_pred == y_test)))
print("分类报告:\n", classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

# 交叉验证（可选）
cv_scores = cross_val_score(clf, X_encoded, y_encoded, cv=4)
print("\n交叉验证准确率: {:.2f} (+/- {:.2f})".format(cv_scores.mean(), cv_scores.std() * 2))
# 打印详细的分类报告
print("分类报告:\n", classification_report(y_test, y_pred, target_names=le.classes_ if 'le' in dir() else None))

# 7. 保存模型、编码器和列名到当前文件夹
joblib.dump(clf, 'random_forest_model.pkl')
joblib.dump(le, 'label_encoder.pkl')
joblib.dump(X_encoded.columns.tolist(), 'train_columns.pkl')

print("模型已保存到当前文件夹：", os.getcwd())
