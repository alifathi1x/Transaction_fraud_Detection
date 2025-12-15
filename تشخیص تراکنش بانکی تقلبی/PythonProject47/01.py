# fraud_detection_xgb_smote_final.py
# -*- coding: utf-8 -*-
"""
پروژه تشخیص تقلب در تراکنش‌های کارت اعتباری
سازگار با:
- imbalanced-learn 0.14.0
- XGBoost نسخه جدید (که fit() فقط پارامترهای کلاسیک را می‌پذیرد)
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import joblib

# -----------------------------------------------------------
# 1) بارگذاری دیتاست
# -----------------------------------------------------------
df = pd.read_csv(r"C:\Users\Ali\PycharmProjects\PythonProject47\creditcard.csv")  # فایل باید در همان پوشه باشد
print("Shape:", df.shape)
print("Class ratio:")
print(df['Class'].value_counts(normalize=True))

# -----------------------------------------------------------
# 2) آماده‌سازی داده
# -----------------------------------------------------------
X = df.drop(columns=['Class'])
y = df['Class']

# استانداردسازی ستون Amount
scaler = StandardScaler()
X[['Amount']] = scaler.fit_transform(X[['Amount']])

# -----------------------------------------------------------
# 3) تقسیم آموزش و تست
# -----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train:", X_train.shape, "Test:", X_test.shape)

# -----------------------------------------------------------
# 4) رفع عدم تعادل با SMOTE
# -----------------------------------------------------------
print("Before SMOTE:", np.bincount(y_train))

sm = SMOTE(
    sampling_strategy='auto',
    random_state=42,
    k_neighbors=5
)

X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print("After SMOTE:", np.bincount(y_train_res))

# -----------------------------------------------------------
# 5) تعریف مدل XGBoost
# -----------------------------------------------------------
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    eval_metric="auc",
    random_state=42,
    n_jobs=-1
)

# -----------------------------------------------------------
# 6) آموزش مدل بدون Early Stopping (سازگار با نسخه XGBoost تو)
# -----------------------------------------------------------
model.fit(X_train_res, y_train_res)

# -----------------------------------------------------------
# 7) پیش‌بینی و ارزیابی مدل
# -----------------------------------------------------------
y_proba = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

roc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

print(f"\nROC AUC: {roc:.4f}")
print(f"PR AUC:  {pr_auc:.4f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, digits=4))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------------------------------------
# 8) رسم نمودار ROC و Precision-Recall
# -----------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_proba)
precision, recall, _ = precision_recall_curve(y_test, y_proba)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve (AUC = {roc:.4f})")

plt.subplot(1, 2, 2)
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Precision-Recall Curve (AP = {pr_auc:.4f})")

plt.tight_layout()
plt.show()

# -----------------------------------------------------------
# 9) ذخیره مدل آموزش‌دیده
# -----------------------------------------------------------
joblib.dump(model, "xgb_fraud_detector_final.joblib")
print("\nModel saved as xgb_fraud_detector_final.joblib")