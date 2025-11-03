# scripts/train_models_embeddings.py (Improved Accuracy Version)
import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
import lightgbm as lgb
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# CONFIG
# =========================
DATA_DIR = "data/processed/embeddings_features"
OUT_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"📂 Loading features from: {DATA_DIR}")
X = np.load(os.path.join(DATA_DIR, "X_embeddings.npy"))
y = np.load(os.path.join(DATA_DIR, "y_embeddings.npy"))

print("Feature shape:", X.shape, "| Label shape:", y.shape)

# =========================
# Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# =========================
# Preprocessing (scale + PCA)
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

pca = PCA(n_components=120, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)
print("✅ Applied StandardScaler + PCA →", X_train_pca.shape)

# =========================
# Handle Class Imbalance
# =========================
classes = np.unique(y_train)
class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
weights = {cls: w for cls, w in zip(classes, class_weights)}
print("⚖️ Class Weights:", weights)

# =========================
# Model Training
# =========================
def evaluate_model(model, name):
    y_pred = model.predict(X_test_pca)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Low", "Moderate", "High"]))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Low", "Moderate", "High"],
                yticklabels=["Low", "Moderate", "High"])
    plt.title(f"{name} Confusion Matrix")
    plt.savefig(os.path.join(OUT_DIR, f"cm_{name.lower().replace(' ', '_')}.png"))
    plt.close()
    return acc

# 1️⃣ Random Forest
rf = RandomForestClassifier(
    n_estimators=400, max_depth=25, class_weight=weights,
    n_jobs=-1, random_state=42
)
rf.fit(X_train_pca, y_train)
acc_rf = evaluate_model(rf, "Random Forest")

# 2️⃣ HistGradientBoosting
hgb = HistGradientBoostingClassifier(
    learning_rate=0.07, max_depth=15, random_state=42
)
hgb.fit(X_train_pca, y_train)
acc_hgb = evaluate_model(hgb, "HistGradientBoosting")

# 3️⃣ XGBoost
xgb = XGBClassifier(
    n_estimators=600, learning_rate=0.08, max_depth=12,
    subsample=0.9, colsample_bytree=0.9, scale_pos_weight=1,
    random_state=42, n_jobs=-1
)
xgb.fit(X_train_pca, y_train)
acc_xgb = evaluate_model(xgb, "XGBoost")

# 4️⃣ LightGBM
lgbm = lgb.LGBMClassifier(
    n_estimators=600, learning_rate=0.07, max_depth=14,
    subsample=0.9, colsample_bytree=0.9, class_weight=weights,
    random_state=42
)
lgbm.fit(X_train_pca, y_train)
acc_lgbm = evaluate_model(lgbm, "LightGBM")

# 5️⃣ Ensemble Voting Classifier (meta learner)
ensemble = VotingClassifier(
    estimators=[
        ('rf', rf), ('xgb', xgb), ('lgbm', lgbm)
    ],
    voting='soft'
)
ensemble.fit(X_train_pca, y_train)
acc_ens = evaluate_model(ensemble, "Ensemble (RF + XGB + LGBM)")

# =========================
# Save Models
# =========================
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler_embeddings.joblib"))
joblib.dump(pca, os.path.join(OUT_DIR, "pca_embeddings.joblib"))
joblib.dump({
    "rf": rf,
    "hgb": hgb,
    "xgb": xgb,
    "lgbm": lgbm,
    "ensemble": ensemble
}, os.path.join(OUT_DIR, "all_models_embeddings.joblib"))

print("\n✅ Training complete. Accuracy summary:")
print(f"RandomForest: {acc_rf:.3f}")
print(f"HistGradientBoosting: {acc_hgb:.3f}")
print(f"XGBoost: {acc_xgb:.3f}")
print(f"LightGBM: {acc_lgbm:.3f}")
print(f"Ensemble: {acc_ens:.3f}")
