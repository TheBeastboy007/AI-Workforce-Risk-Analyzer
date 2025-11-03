# scripts/train_models_improved.py
import os, joblib, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import xgboost as xgb

FEAT_DIR = "data/processed/features"
X = np.load(os.path.join(FEAT_DIR,"X_full.npy"))
y = np.load(os.path.join(FEAT_DIR,"y_full.npy"))

# filter out unknown labels if any
mask = (y >= 0)
X = X[mask]; y = y[mask]

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
print("Train rows:", X_train.shape[0], "Test rows:", X_test.shape[0])

# 1) HistGradientBoosting (fast)
hgb = HistGradientBoostingClassifier(random_state=42)
hgb.fit(X_train, y_train)
yp = hgb.predict(X_test)
print("HGB report:")
print(classification_report(y_test, yp, target_names=["Low","Moderate","High"]))
print("Confusion:\n", confusion_matrix(y_test, yp))

# 2) RandomForest (compare)
rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)
rf.fit(X_train, y_train)
yp2 = rf.predict(X_test)
print("RF report:")
print(classification_report(y_test, yp2, target_names=["Low","Moderate","High"]))
print("Confusion:\n", confusion_matrix(y_test, yp2))

# 3) Optional: XGBoost (if installed) — faster with cpu
try:
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)
    params = {"objective":"multi:softmax","num_class":3,"eval_metric":"mlogloss","seed":42, "verbosity":0}
    model = xgb.train(params, dtrain, num_boost_round=200)
    yp3 = model.predict(dtest).astype(int)
    print("XGBoost report:")
    from sklearn.metrics import classification_report
    print(classification_report(y_test, yp3, target_names=["Low","Moderate","High"]))
    # Save model
    model.save_model("models/xgb_model.json")
except Exception as e:
    print("XGBoost not run:", e)

# Save fitted models and test split for later explanation
os.makedirs("models", exist_ok=True)
joblib.dump(hgb, "models/hgb_model.joblib")
joblib.dump(rf, "models/rf_model.joblib")
np.save("models/X_test.npy", X_test)
np.save("models/y_test.npy", y_test)
print("Saved models to models/")