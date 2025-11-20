# =============================================================
# FINAL TRAINING SCRIPT (Balanced Dataset Version)
# RF + ANN Ensemble + Safe/Risk Features + SHAP
# =============================================================

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import shap
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras
np.random.seed(42)
tf.random.set_seed(42)

# =============================================================
# PATHS
# =============================================================
DATA_PATH = r"C:\Users\bhunu\OneDrive\Desktop\ecommerceproject\ecommerce.csv"
OUT_DIR = Path("models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nLoading dataset:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

# Drop CustomerID
if "CustomerID" in df.columns:
    df = df.drop(columns=["CustomerID"])

# Normalize Churn column
df["Churn"] = df["Churn"].astype(str).str.lower().str.strip().map(
    lambda x: 1 if x in ("1", "yes", "true", "y") else 0
)

print("\nDataset size:", len(df))
print(df["Churn"].value_counts())

# =============================================================
# SAFETY FIX: Fill missing numeric values
# =============================================================
num_cols_to_fix = [
    "Tenure", "DaySinceLastOrder", "HourSpendOnApp",
    "NumberOfDeviceRegistered", "CouponUsed", "OrderCount",
    "CashbackAmount", "WarehouseToHome"
]
for c in num_cols_to_fix:
    if c in df.columns:
        df[c] = df[c].fillna(0).astype(float)

df["Complain"] = df["Complain"].fillna(0).astype(int)

# =============================================================
# ENGINEERED FEATURES + SAFE/RISK SCORES
# =============================================================
def compute_features(df):
    df = df.copy()

    df["InactivityScore"] = df["DaySinceLastOrder"] / (df["Tenure"] + 1)
    df["LoyaltyScore"] = df["OrderCount"] / (df["Tenure"] + 1)
    df["DiscountDependence"] = df["CouponUsed"] / (df["OrderCount"] + 1)
    df["Engagement"] = df["HourSpendOnApp"] * df["NumberOfDeviceRegistered"]

    def sr_row(r):
        Tenure = r["Tenure"]
        SatisfactionScore = r.get("SatisfactionScore", 0)
        HourSpendOnApp = r["HourSpendOnApp"]
        OrderCount = r["OrderCount"]
        DaySinceLastOrder = r["DaySinceLastOrder"]
        CashbackAmount = r["CashbackAmount"]
        CouponUsed = r["CouponUsed"]
        NumberOfDeviceRegistered = r["NumberOfDeviceRegistered"]
        Engagement = r["Engagement"]
        InactivityScore = r["InactivityScore"]
        LoyaltyScore = r["LoyaltyScore"]
        Complain = int(r["Complain"])
        WarehouseToHome = r.get("WarehouseToHome", 0)

        # RISK RULES
        risk = 0
        risk += int(Tenure <= 6)
        risk += int(SatisfactionScore <= 2)
        risk += int(WarehouseToHome >= 20)
        risk += int(HourSpendOnApp <= 2)
        risk += int(OrderCount <= 3)
        risk += int(DaySinceLastOrder >= 30)
        risk += int(CashbackAmount <= 100)
        risk += int(Complain == 1)
        risk += int(NumberOfDeviceRegistered <= 1)
        risk += int(InactivityScore >= 3)
        risk += int(LoyaltyScore <= 0.3)
        risk += int(r["DiscountDependence"] >= 1.0)
        risk += int(Engagement <= 10)

        # SAFE RULES
        safe = 0
        safe += int(Tenure >= 12)
        safe += int(SatisfactionScore >= 4)
        safe += int(HourSpendOnApp >= 8)
        safe += int(OrderCount >= 10)
        safe += int(DaySinceLastOrder <= 10)
        safe += int(CashbackAmount >= 200)
        safe += int(Complain == 0)
        safe += int(NumberOfDeviceRegistered >= 3)
        safe += int(Engagement >= 40)
        safe += int(LoyaltyScore >= 1.0)

        return pd.Series({
            "SafeScore": safe,
            "RiskScore": risk,
            "IsVerySafe": int(safe >= 6),
            "IsVeryRisky": int(risk >= 6)
        })

    sr = df.apply(sr_row, axis=1)
    return pd.concat([df, sr], axis=1)

df = compute_features(df)

# =============================================================
# PREPARE X, y
# =============================================================
X = df.drop(columns=["Churn"])
y = df["Churn"]

numeric_cols = X.select_dtypes(include=["float", "int"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

print("\nNumeric cols:", numeric_cols)
print("Categorical cols:", categorical_cols)

# =============================================================
# PREPROCESSOR
# =============================================================
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", ohe)
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# =============================================================
# TRAIN / TEST SPLIT
# =============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Fit preprocessor
print("\nFitting preprocessor...")
X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)

# Extract transformed feature names
try:
    feature_names_transformed = list(preprocessor.get_feature_names_out())
except:
    feature_names_transformed = numeric_cols + categorical_cols

# =============================================================
# (NO SMOTE/ADASYN) — DATASET IS ALREADY BALANCED
# =============================================================
print("\nBalanced dataset — skipping SMOTE/ADASYN")
X_bal, y_bal = X_train_prep, y_train
print("Balanced counts:", np.bincount(y_bal))

# =============================================================
# RANDOM FOREST
# =============================================================
print("\nTraining RandomForest...")
rf = RandomForestClassifier(
    n_estimators=400,
    max_depth=20,
    class_weight={0:1, 1:1},  # no bias needed
    random_state=42,
    n_jobs=-1
)
rf.fit(X_bal, y_bal)
rf_probs_test = rf.predict_proba(X_test_prep)[:, 1]
print("RF ROC-AUC:", roc_auc_score(y_test, rf_probs_test))

# =============================================================
# ANN MODEL
# =============================================================
print("\nTraining ANN...")

def build_ann(input_dim):
    m = keras.Sequential([
        keras.layers.InputLayer(input_shape=(input_dim,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid")
    ])
    m.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC()]
    )
    return m

ann = build_ann(X_bal.shape[1])
es = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=8, restore_best_weights=True)

ann.fit(
    X_bal, y_bal,
    validation_split=0.15,
    epochs=80,
    batch_size=256,
    callbacks=[es],
    verbose=2
)

ann_probs_test = ann.predict(X_test_prep).flatten()
print("ANN ROC-AUC:", roc_auc_score(y_test, ann_probs_test))

# =============================================================
# ENSEMBLE
# =============================================================
ensemble_probs = (rf_probs_test + ann_probs_test) / 2
print("\nEnsemble ROC-AUC:", roc_auc_score(y_test, ensemble_probs))
print(classification_report(y_test, (ensemble_probs >= 0.5).astype(int)))

# =============================================================
# SAVE ARTIFACTS
# =============================================================
print("\nSaving models...")
joblib.dump(preprocessor, OUT_DIR / "preprocessor.joblib")
joblib.dump(rf, OUT_DIR / "rf_model.joblib")
ann.save(OUT_DIR / "ann_model.h5")

meta = {
    "model_type": "RF + ANN ensemble",
    "numeric_features": numeric_cols,
    "categorical_features": categorical_cols,
    "feature_names_transformed": feature_names_transformed,
    "roc_auc": float(roc_auc_score(y_test, ensemble_probs)),
    "n_train_samples": len(X_bal)
}

with open(OUT_DIR / "model_metadata.json", "w") as f:
    json.dump(meta, f, indent=2)

# =============================================================
# GLOBAL SHAP SUMMARY
# =============================================================
print("\nGenerating SHAP summary...")
explainer = shap.TreeExplainer(rf)

sample = X_bal[:200]
shap_vals = explainer.shap_values(sample)
shap_arr = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

plt.figure(figsize=(8,6))
shap.summary_plot(shap_arr, sample, feature_names=feature_names_transformed, show=False)
plt.tight_layout()
plt.savefig(OUT_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nTraining complete! Models saved in:", OUT_DIR.resolve())