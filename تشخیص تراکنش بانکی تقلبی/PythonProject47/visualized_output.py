# fraud_detection_xgb_presentation.py
# -*- coding: utf-8 -*-
"""
خروجی‌های بصری برای ارائه پروژه تشخیص تقلب
- ماتریس درهم‌ریختگی
- نمودار Precision-Recall
- نمودار Feature Importance
- جدول خلاصه شاخص‌های کلیدی کلاس تقلب
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve, average_precision_score
import joblib

# -----------------------------------------------------------
# 1) بارگذاری مدل و دیتاست تست
# -----------------------------------------------------------
model = joblib.load("xgb_fraud_detector_final.joblib")
df = pd.read_csv(r"C:\Users\Ali\PycharmProjects\PythonProject47\creditcard.csv")

X = df.drop(columns=['Class'])
y = df['Class']

# فرض: داده تست همان 20٪ آخر است
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------------------------------------
# 2) پیش‌بینی با مدل
# -----------------------------------------------------------
y_proba = model.predict_proba(X_test)[:,1]
y_pred = model.predict(X_test)

# -----------------------------------------------------------
# 3) ماتریس درهم‌ریختگی (Confusion Matrix)
# -----------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# -----------------------------------------------------------
# 4) نمودار Precision-Recall
# -----------------------------------------------------------
precision, recall, _ = precision_recall_curve(y_test, y_proba)
ap = average_precision_score(y_test, y_proba)

plt.figure(figsize=(6,5))
plt.plot(recall, precision, marker='.', label=f'AP={ap:.3f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.grid(True)
plt.legend()
plt.show()

# -----------------------------------------------------------
# 5) جدول خلاصه شاخص‌های کلاس تقلب
# -----------------------------------------------------------
report = classification_report(y_test, y_pred, output_dict=True)
fraud_metrics = report['1']  # کلاس 1 = تقلب

summary_df = pd.DataFrame({
    'Metric': ['Precision', 'Recall', 'F1-score'],
    'Value': [fraud_metrics['precision'], fraud_metrics['recall'], fraud_metrics['f1-score']]
})

print("\nخلاصه شاخص‌های کلاس تقلب:")
print(summary_df)

# -----------------------------------------------------------
# 6) نمودار Feature Importance
# -----------------------------------------------------------
importances = model.feature_importances_
features = X_train.columns

plt.figure(figsize=(10,6))
plt.barh(features, importances, color='skyblue')
plt.xlabel("Feature Importance")
plt.title("XGBoost Feature Importance")
plt.show()