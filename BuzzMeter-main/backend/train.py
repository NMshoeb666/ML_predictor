"""
train.py — Full ML Training Pipeline
=====================================
Concept: This file takes the clean features.csv and trains, evaluates,
and compares 5 different models, then tunes the best one and saves it.

Pipeline order:
  1. Load features.csv
  2. Split into train/test (stratified so viral ratio is balanced)
  3. Scale numeric features (fit ONLY on train)
  4. Apply SMOTE to fix class imbalance (ONLY on train)
  5. Train 5 models and compare AUC-ROC
  6. Tune RandomForest with Optuna (20 trials)
  7. Build Stacked Ensemble (RF + SVM + LR)
  8. Full evaluation: AUC-ROC, F1, Precision, Recall, Confusion Matrix
  9. Save best model + scaler
"""

import os
import warnings
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (works on servers without display)
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# --- Sklearn ---
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, classification_report
)
from sklearn.dummy import DummyClassifier

# --- Imbalanced-learn ---
from imblearn.over_sampling import SMOTE

# --- Optuna (hyperparameter tuning) ---
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)  # Suppress trial logs

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MDL_DIR  = os.path.join(BASE_DIR, "backend", "models")
os.makedirs(MDL_DIR, exist_ok=True)

# These are the ONLY columns the scaler will touch
SCALE_COLS = [
    "follower_count",
    "word_count",
    "hashtag_count",
    "sentiment_score",
    "vader_compound",
    "subjectivity",
]

FEATURE_COLS = [
    "sentiment_score", "subjectivity", "vader_compound",
    "word_count", "has_question", "has_exclamation",
    "hashtag_count", "hour_sin", "hour_cos",
    "day_sin", "day_cos", "platform", "content_type",
    "follower_count", "cluster_id",
    # 5 Image Predictor Features
    "image_engagement_score", "image_has_faces", "image_brightness",
    "image_colorfulness", "image_text_overlay"
]

TARGET_COL = "viral"


# ============================================================
# STEP 1 — LOAD DATA
# ============================================================

def load_features() -> tuple[np.ndarray, np.ndarray]:
    path = os.path.join(PROC_DIR, "features.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run preprocess.py first! File not found: {path}")

    df = pd.read_csv(path)
    print(f"\n📂 Loaded features.csv: {df.shape}")
    print(f"   Viral rate: {df[TARGET_COL].mean()*100:.1f}%")

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    return X, y, df[FEATURE_COLS].columns.tolist()


# ============================================================
# STEP 2 — TRAIN/TEST SPLIT
# ============================================================

def split_data(X, y):
    print("\n✂️  STEP 2: Train/Test Split (80/20, stratified)...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y  # Ensures same viral % in train and test
    )

    print(f"   Train: {X_train.shape[0]} rows ({y_train.mean()*100:.1f}% viral)")
    print(f"   Test:  {X_test.shape[0]} rows  ({y_test.mean()*100:.1f}% viral)")
    return X_train, X_test, y_train, y_test


# ============================================================
# STEP 3 — FEATURE SCALING
# ============================================================

def scale_features(X_train, X_test, feature_names: list):
    print("\n📏 STEP 3: Scaling features...")

    scale_indices = [feature_names.index(c) for c in SCALE_COLS if c in feature_names]
    scaler = StandardScaler()

    X_train_scaled = X_train.copy()
    X_train_scaled[:, scale_indices] = scaler.fit_transform(X_train[:, scale_indices])

    X_test_scaled = X_test.copy()
    X_test_scaled[:, scale_indices] = scaler.transform(X_test[:, scale_indices])

    joblib.dump(scaler, os.path.join(MDL_DIR, "scaler.pkl"))
    joblib.dump(scale_indices, os.path.join(MDL_DIR, "scale_indices.pkl"))

    print(f"   Scaled {len(scale_indices)} columns: {SCALE_COLS}")
    print(f"   Scaler saved.")
    return X_train_scaled, X_test_scaled, scaler


# ============================================================
# STEP 4 — SMOTE (Fix Class Imbalance)
# ============================================================

def apply_smote(X_train_scaled, y_train):
    print("\n⚖️  STEP 4: Applying SMOTE to balance classes...")
    print(f"   Before SMOTE — Viral: {y_train.sum()}, Not-viral: {(y_train==0).sum()}")

    smote = SMOTE(sampling_strategy=0.3, random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train_scaled, y_train)

    print(f"   After  SMOTE — Viral: {y_resampled.sum()}, Not-viral: {(y_resampled==0).sum()}")
    print(f"   New training size: {len(y_resampled)} rows")
    return X_resampled, y_resampled


# ============================================================
# STEP 5 — TRAIN 5 MODELS
# ============================================================

def train_all_models(X_train, y_train, X_test, y_test):
    print("\n🤖 STEP 5: Training 5 models and comparing AUC-ROC...")

    models = {
        "LogisticRegression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance"
        ),
        "SVM": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        auc   = roc_auc_score(y_test, y_prob)
        f1    = f1_score(y_test, y_pred, average="macro", zero_division=0)
        prec  = precision_score(y_test, y_pred, zero_division=0)
        rec   = recall_score(y_test, y_pred, zero_division=0)

        results[name]       = {"AUC-ROC": auc, "F1": f1, "Precision": prec, "Recall": rec}
        trained_models[name] = model
        print(f"   {name}: AUC={auc:.4f} | F1={f1:.4f} | Prec={prec:.4f} | Rec={rec:.4f}")

    dummy = DummyClassifier(strategy="most_frequent", random_state=42)
    dummy.fit(X_train, y_train)
    y_dummy_prob = dummy.predict_proba(X_test)[:, 1]
    dummy_auc = roc_auc_score(y_test, y_dummy_prob)
    results["Baseline (Dummy)"] = {"AUC-ROC": dummy_auc, "F1": 0, "Precision": 0, "Recall": 0}

    print("\n" + "=" * 65)
    print(f"  {'Model':<25} {'AUC-ROC':>8} {'F1':>8} {'Precision':>10} {'Recall':>8}")
    print("-" * 65)
    for name, m in results.items():
        print(f"  {name:<25} {m['AUC-ROC']:>8.4f} {m['F1']:>8.4f} {m['Precision']:>10.4f} {m['Recall']:>8.4f}")
    print("=" * 65)

    best_name = max(
        {k: v for k, v in results.items() if k != "Baseline (Dummy)"},
        key=lambda k: results[k]["AUC-ROC"]
    )
    print(f"\n  Best model: {best_name} (AUC = {results[best_name]['AUC-ROC']:.4f})")

    return trained_models, results, best_name


# ============================================================
# STEP 6 — OPTUNA HYPERPARAMETER TUNING (RandomForest)
# ============================================================

def tune_rf_with_optuna(X_train, y_train, n_trials=20):
    print(f"\n🎯 STEP 6: Tuning RandomForest with Optuna ({n_trials} trials)...")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 4, 15),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1
        }
        model = RandomForestClassifier(**params)
        scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc")
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_auc    = study.best_value
    print(f"   Best Optuna AUC-ROC: {best_auc:.4f}")
    print(f"   Best params: {best_params}")

    best_rf = RandomForestClassifier(**best_params, class_weight="balanced", random_state=42, n_jobs=-1)
    best_rf.fit(X_train, y_train)
    return best_rf


# ============================================================
# STEP 7 — STACKING ENSEMBLE
# ============================================================

def build_stacking_ensemble(best_rf, X_train, y_train):
    print("\n🏗️  STEP 7: Building Stacked Ensemble...")

    svm = SVC(
        kernel="rbf", C=5, gamma="scale",
        probability=True,
        class_weight="balanced",
        random_state=42
    )

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        random_state=42
    )

    stack = StackingClassifier(
        estimators=[
            ("rf", best_rf),
            ("svm", svm),
            ("mlp", mlp)
        ],
        final_estimator=LogisticRegression(max_iter=500, random_state=42),
        cv=5,
        n_jobs=-1
    )

    print("   Training stacked ensemble (this takes a while) ...")
    stack.fit(X_train, y_train)
    print("   Stacking complete!")
    return stack


# ============================================================
# STEP 8 — FULL EVALUATION
# ============================================================

def evaluate_model(model, X_test, y_test, model_name="Best Model"):
    print(f"\n📊 STEP 8: Evaluating {model_name}...")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    auc  = roc_auc_score(y_test, y_prob)
    f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n   AUC-ROC  : {auc:.4f}  (target > 0.80)")
    print(f"   F1 Macro : {f1:.4f}")
    print(f"   Precision: {prec:.4f}")
    print(f"   Recall   : {rec:.4f}")
    print(f"\n   Confusion Matrix:")
    print(f"   {cm}")
    print(f"\n   Full Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Viral", "Viral"], zero_division=0))

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Viral Content Predictor")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(MDL_DIR, "roc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"   ROC curve saved: {roc_path}")

    return {"auc": auc, "f1": f1, "precision": prec, "recall": rec}


# ============================================================
# STEP 9 — SAVE EVERYTHING
# ============================================================

def save_artifacts(model, scaler, metrics, feature_names):
    joblib.dump(model, os.path.join(MDL_DIR, "best_model.pkl"))
    joblib.dump(feature_names, os.path.join(MDL_DIR, "feature_names.pkl"))

    metrics_path = os.path.join(MDL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Saved:")
    print(f"   best_model.pkl    → {MDL_DIR}")
    print(f"   scaler.pkl        → {MDL_DIR}")
    print(f"   feature_names.pkl → {MDL_DIR}")
    print(f"   metrics.json      → {metrics_path}")


# ============================================================
# MAIN
# ============================================================

def run_training():
    print("=" * 65)
    print("   VIRAL CONTENT PREDICTOR — TRAINING PIPELINE")
    print("=" * 65)

    X, y, feature_names = load_features()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, feature_names)
    X_train_res, y_train_res = apply_smote(X_train_scaled, y_train)
    
    trained_models, results, best_name = train_all_models(X_train_res, y_train_res, X_test_scaled, y_test)
    best_rf = tune_rf_with_optuna(X_train_res, y_train_res, n_trials=20)
    
    rf_prob = best_rf.predict_proba(X_test_scaled)[:, 1]
    tuned_auc = roc_auc_score(y_test, rf_prob)
    print(f"\n   Tuned RandomForest AUC on test set: {tuned_auc:.4f}")

    stack_model = build_stacking_ensemble(best_rf, X_train_res, y_train_res)
    metrics = evaluate_model(stack_model, X_test_scaled, y_test, "Stacked Ensemble")
    
    save_artifacts(stack_model, scaler, metrics, feature_names)

    print("\n" + "=" * 65)
    print("   TRAINING COMPLETE!")
    print(f"   Final AUC-ROC: {metrics['auc']:.4f}")
    print("   Run: uvicorn main:app --reload to start the API")
    print("=" * 65)

    return stack_model, scaler, metrics


if __name__ == "__main__":
    run_training()
