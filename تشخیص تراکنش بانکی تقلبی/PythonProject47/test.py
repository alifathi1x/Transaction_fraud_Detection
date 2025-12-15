import imblearn
import imblearn.over_sampling as os
import inspect
print("imbalanced-learn version:", imblearn.__version__)
print("SMOTE object:", os.SMOTE)
print("SMOTE __init__ signature:", inspect.signature(os.SMOTE.__init__))
