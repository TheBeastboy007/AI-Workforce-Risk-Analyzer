import json
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
import warnings


def load_data(base_dir: Path) -> Tuple[pd.Series, pd.Series]:
    # Prefer the updated dataset
    preferred = base_dir / "data" / "processed" / "updated_whole_dataset.csv"
    fallback1 = base_dir / "data" / "processed" / "final_dataset.csv"
    fallback2 = base_dir / "data" / "processed" / "master_final_balanced.csv"
    
    data_path = preferred if preferred.exists() else (fallback1 if fallback1.exists() else fallback2)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset: {data_path}")
    df = pd.read_csv(data_path)
    print(f"✅ Loaded dataset from: {data_path}")

    # Map flexible column names from known variants in your dataset
    title_col = None
    for c in ["job_title", "Job Title"]:
        if c in df.columns:
            title_col = c
            break

    skills_col = None
    for c in [
        "skills_list_cleaned",
        "skills_parsed",
        "Skills List",
        "Skills",
        "skills",
    ]:
        if c in df.columns:
            skills_col = c
            break

    edu_col = None
    for c in ["Required Education", "Education", "Education Level"]:
        if c in df.columns:
            edu_col = c
            break

    if title_col is None and skills_col is None and edu_col is None:
        raise ValueError("No text columns found. Expected job title, skills, or education")

    # Parse skills if it's a string representation of a list
    import ast
    def parse_skills(skills_str):
        if pd.isna(skills_str):
            return ""
        try:
            skills_list = ast.literal_eval(str(skills_str))
            if isinstance(skills_list, list):
                return ", ".join([str(s).strip() for s in skills_list if s])
            return str(skills_str)
        except (ValueError, SyntaxError):
            return str(skills_str)
    
    # If skills column exists and needs parsing, do it
    if skills_col == "skills":
        df['skills_parsed'] = df['skills'].apply(parse_skills)
        skills_col = 'skills_parsed'

    def row_to_text(row) -> str:
        parts = []
        if title_col:
            t = str(row.get(title_col, "")).strip()
            if t and t.lower() != "nan":
                parts.append(f"Job: {t}")
        if skills_col:
            s = str(row.get(skills_col, "")).strip()
            if s and s.lower() != "nan" and s:
                parts.append(f"Skills: {s}")
        if edu_col:
            e = str(row.get(edu_col, "")).strip()
            if e and e.lower() != "nan":
                parts.append(f"Education: {e}")
        return ". ".join(parts)

    X_text = df.apply(row_to_text, axis=1)

    if "AI Impact Level" in df.columns:
        y_raw = df["AI Impact Level"].astype(str)
    elif "impact_level" in df.columns:
        y_raw = df["impact_level"].astype(str)
    else:
        raise ValueError("Missing target column 'AI Impact Level' or 'impact_level'")

    label_to_id = {"Low": 0, "Moderate": 1, "High": 2}
    if not set(y_raw.unique()).issubset(set(label_to_id.keys())):
        raise ValueError(f"Unexpected labels: {sorted(y_raw.unique())}")
    y = y_raw.map(label_to_id)
    return X_text, y


def build_embeddings(encoder, texts: pd.Series) -> np.ndarray:
    print("🧠 Encoding texts into embeddings (this may take a while for large datasets)...")
    embeddings = encoder.encode(
        texts.tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    if isinstance(embeddings, list):
        embeddings = np.asarray(embeddings)
    print(f"✅ Embeddings shape: {embeddings.shape}")
    return embeddings


def cross_validate_model(model, X: np.ndarray, y: np.ndarray, cv_splits: int = 3) -> float:
    """Use fewer CV splits for faster training on large datasets"""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    scores = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_tr, y_tr)
            acc = accuracy_score(y_va, model.predict(X_va))
            scores.append(acc)
            print(f"  Fold {fold}/{cv_splits}: {acc:.4f}", end="  ")
    print()
    return float(np.mean(scores))


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    encoder_path = base_dir / "data" / "processed" / "embeddings_features" / "text_encoder.joblib"
    embeddings_path = base_dir / "data" / "processed" / "embeddings_features" / "X_embeddings.npy"
    y_path = base_dir / "data" / "processed" / "embeddings_features" / "y_embeddings.npy"
    model_out = base_dir / "models" / "embeddings_weighted.joblib"
    meta_out = base_dir / "models" / "embeddings_weighted_meta.json"

    # Try to load pre-computed embeddings first (much faster!)
    if embeddings_path.exists() and y_path.exists():
        print("✅ Loading pre-computed embeddings from build_embeddings_features.py...")
        X = np.load(str(embeddings_path))
        y = np.load(str(y_path)).astype(int)
        
        # Filter out invalid labels
        mask = (y >= 0) & (y <= 2)
        X = X[mask]
        y = y[mask]
        
        print(f"✅ Loaded {len(X)} samples with {X.shape[1]} features")
        # Still load encoder for later use in predictions
        encoder = joblib.load(str(encoder_path))
    else:
        print("⚠️  Pre-computed embeddings not found. Computing embeddings from scratch...")
        X_text, y = load_data(base_dir)
        encoder = joblib.load(str(encoder_path))
        X = build_embeddings(encoder, X_text)
        
        # Filter out invalid labels
        mask = (y >= 0) & (y <= 2)
        X = X[mask]
        y = y[mask]

    # Candidate models + quick hyperparameter grids
    candidates = []

    # Logistic Regression variants (fast, good baseline)
    for c in [2.0, 4.0]:
        logreg = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            C=c,
            solver="lbfgs",
            multi_class="multinomial",
            n_jobs=4,
            random_state=42,
        )
        candidates.append((f"logreg_C{c}", logreg))

    # Random Forest (good for handling non-linear relationships)
    from sklearn.ensemble import RandomForestClassifier
    for n_est in [200]:
        rf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=25,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
            min_samples_split=5,
            min_samples_leaf=2,
        )
        candidates.append((f"rf_{n_est}est", rf))

    # XGBoost (excellent for imbalanced data)
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(
            n_estimators=400,
            learning_rate=0.08,
            max_depth=12,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=3,
            random_state=42,
            n_jobs=-1,
            scale_pos_weight=1,
            eval_metric="mlogloss",
        )
        candidates.append(("xgb_default", xgb))
    except Exception as e:
        print(f"XGBoost not available: {e}")

    # LightGBM (fast and accurate)
    try:
        import lightgbm as lgb  # type: ignore
        lgbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            class_weight="balanced",
            n_estimators=500,
            learning_rate=0.07,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        candidates.append(("lgbm_tuned", lgbm))
    except Exception as e:
        print(f"LightGBM not available: {e}")

    # Linear SVC (calibrated for probabilities) - skip for speed, focus on tree-based models
    # for c in [1.0, 2.0]:
    #     linsvc = CalibratedClassifierCV(
    #         estimator=LinearSVC(class_weight="balanced", C=c, max_iter=3000, random_state=42),
    #         method="sigmoid",
    #         cv=3,
    #     )
    #     candidates.append((f"linear_svc_calibrated_C{c}", linsvc))

    best_name = None
    best_model = None
    best_score = -1.0

    for name, model in candidates:
        score = cross_validate_model(model, X, y)
        print(f"CV accuracy {name}: {score:.4f}")
        if score > best_score:
            best_score = score
            best_name = name
            best_model = model

    # Fit best on full data
    best_model.fit(X, y)

    # Quick train accuracy diagnostics (not for reporting)
    y_pred = best_model.predict(X)
    train_acc = accuracy_score(y, y_pred)
    print("\n" + "="*60)
    print(f"✅ Best Model: {best_name}")
    print(f"✅ Cross-Validation Accuracy: {best_score:.4f}")
    print(f"✅ Train Accuracy: {train_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y, y_pred, target_names=["Low", "Moderate", "High"], digits=4))
    print("="*60)
    
    # Check for class distribution in predictions
    label_map = {0: "Low", 1: "Moderate", 2: "High"}
    unique, counts = np.unique(y_pred, return_counts=True)
    print("\nPrediction distribution:")
    for label_id, count in zip(unique, counts):
        print(f"  {label_map.get(label_id, 'Unknown')}: {count} ({count/len(y_pred)*100:.2f}%)")
    print()

    # Save model + metadata
    joblib.dump(best_model, str(model_out))
    meta = {
        "model_name": best_name,
        "cv_accuracy": best_score,
        "train_accuracy": float(train_acc),
        "embedding_dim": int(X.shape[1]),
    }
    meta_out.write_text(json.dumps(meta, indent=2))
    print(f"Saved: {model_out}")
    print(f"Meta: {meta_out}")


if __name__ == "__main__":
    main()


