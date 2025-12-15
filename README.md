# Transaction_fraud_Detection

CreditGuard – Credit Card Transaction Fraud Detection

📌 Project Overview

CreditGuard is a machine learning project designed to detect fraudulent financial transactions.
This model works on transaction-level numerical data and does NOT analyze receipts, transfer slips, or images.
The goal is to accurately identify fraudulent transactions while minimizing missed fraud cases in highly imbalanced data.



📊 Dataset Description
	•	Total transactions: 56,834
	•	Features:
	•	V1 – V28: PCA-transformed anonymized features
	•	Amount: Transaction amount
	•	Time: Time elapsed between transactions
	•	Target variable:
	•	Class = 0 → Legitimate transaction
	•	Class = 1 → Fraudulent transaction
	•	The dataset is highly imbalanced, with fraud transactions representing a very small portion of the data.


🛠 Data Preprocessing
	•	Standardization applied to the Amount feature
	•	Dataset split into 80% training and 20% testing using stratified sampling
	•	Class imbalance handled using SMOTE (Synthetic Minority Over-sampling Technique) to improve fraud detection performance



🤖 Model
	•	Algorithm: XGBoost (Extreme Gradient Boosting)
	•	Key parameters:
	•	n_estimators = 500
	•	max_depth = 6
	•	learning_rate = 0.05
	•	subsample = 0.8
	•	colsample_bytree = 0.8
	•	XGBoost was selected due to its strong performance on structured and imbalanced datasets.



📈 Model Performance

Overall Accuracy: 99.93%

Fraud Class (Class = 1) Metrics:
	•	Precision: 0.746
	•	Recall: 0.867
	•	F1-score: 0.802

Detection Results:
	•	Fraudulent transactions correctly detected: 85 out of 98
	•	Legitimate transactions correctly detected: 11,264 out of 11,269

The high recall value indicates that most fraudulent transactions are successfully identified, which is critical in financial risk management systems.



📊 Evaluation Outputs

The project generates multiple presentation-ready outputs:
	•	Confusion Matrix
	•	Precision–Recall Curve
	•	Feature Importance Visualization

These outputs provide both technical insight and business interpretability.



🧠 Key Insights
	•	SMOTE significantly improves fraud recall on the minority class
	•	Feature importance analysis shows that certain PCA components and transaction amount play a major role in fraud detection
	•	The model balances high detection accuracy with acceptable false-positive rates



🚀 Conclusion

CreditGuard demonstrates an effective and practical approach to detecting fraudulent transactions using machine learning.
With high accuracy and strong recall on fraud cases, the model is suitable for real-world financial monitoring systems and academic projects.



📂 Technologies Used
	•	Python
	•	XGBoost
	•	Scikit-learn
	•	Imbalanced-learn (SMOTE)
	•	Pandas, NumPy, Matplotlib
