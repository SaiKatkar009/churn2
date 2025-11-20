# =============================================================
# APP.PY — Streamlit Frontend for RF + ANN Ensemble
# Works with train_model.py (balanced version)
# =============================================================

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings("ignore")

# Try TensorFlow / Keras
try:
    from tensorflow.keras.models import load_model
except:
    from keras.models import load_model

# =============================================================
# PATHS
# =============================================================
MODEL_DIR = Path(r"C:\Users\bhunu\OneDrive\Desktop\ecommerceproject\models")

PREPROC_FILE = MODEL_DIR / "preprocessor.joblib"
RF_FILE = MODEL_DIR / "rf_model.joblib"
ANN_FILE = MODEL_DIR / "ann_model.h5"
META_FILE = MODEL_DIR / "model_metadata.json"
SHAP_PNG = MODEL_DIR / "shap_summary.png"

# =============================================================
# UI CONFIG
# =============================================================
st.set_page_config(page_title="E-commerce Churn Prediction",
                   layout="wide",
                   page_icon="🛍")

st.title("🛍 E-commerce Churn Prediction — RF + ANN Ensemble")
st.caption("Fully ML-driven • Explainability enabled • Balanced dataset")

# =============================================================
# LOAD MODELS + PREPROCESSOR
# =============================================================
if not MODEL_DIR.exists():
    st.error(f"⚠ Models folder not found at: {MODEL_DIR}")
    st.stop()

try:
    preprocessor = joblib.load(PREPROC_FILE)
except Exception as e:
    st.error("❌ Cannot load preprocessor: " + str(e))
    st.stop()

try:
    rf_model = joblib.load(RF_FILE)
except Exception as e:
    st.error("❌ Cannot load RandomForest model: " + str(e))
    st.stop()

try:
    ann_model = load_model(str(ANN_FILE), compile=False)
except Exception as e:
    st.error("❌ Cannot load ANN model: " + str(e))
    st.stop()

meta = {}
if META_FILE.exists():
    with open(META_FILE, "r") as f:
        meta = json.load(f)

# =============================================================
# ENGINEERED FEATURES
# =============================================================
def add_engineered(df):
    df = df.copy()
    df["InactivityScore"] = df["DaySinceLastOrder"] / (df["Tenure"] + 1)
    df["LoyaltyScore"] = df["OrderCount"] / (df["Tenure"] + 1)
    df["DiscountDependence"] = df["CouponUsed"] / (df["OrderCount"] + 1)
    df["Engagement"] = df["HourSpendOnApp"] * df["NumberOfDeviceRegistered"]

    # Safe/Risk scoring
    def sr_row(r):
        Tenure = r["Tenure"]
        SatisfactionScore = r["SatisfactionScore"]
        WarehouseToHome = r["WarehouseToHome"]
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

# =============================================================
# NAVIGATION
# =============================================================
page = st.sidebar.radio("Navigation", ["Predict", "Insights"])
threshold = st.sidebar.slider("Decision Threshold", 0.05, 0.9, 0.50, 0.01)
debug = st.sidebar.checkbox("Debug Mode", False)

# =============================================================
# PREDICTION PAGE
# =============================================================
if page == "Predict":
    st.header("Predict Churn For a Customer")

    with st.form("inp"):
        c1, c2, c3 = st.columns(3)

        with c1:
            Tenure = st.number_input("Tenure", 0, 360, 12)
            CityTier = st.selectbox("City Tier", [1, 2, 3])
            WarehouseToHome = st.number_input("Warehouse to Home (km)", 0.0, 200.0, 10.0)
            HourSpendOnApp = st.number_input("Hours Spent on App", 0.0, 24.0, 3.0)
            NumberOfDeviceRegistered = st.number_input("Devices Registered", 1, 10, 2)

        with c2:
            SatisfactionScore = st.slider("Satisfaction Score", 1, 5, 3)
            OrderAmountHikeFromlastYear = st.number_input("Order Amount Hike (%)", 0.0, 300.0, 10.0)
            CouponUsed = st.number_input("Coupons Used", 0, 100, 1)
            OrderCount = st.number_input("Order Count", 0, 200, 5)
            DaySinceLastOrder = st.number_input("Days Since Last Order", 0, 365, 10)

        with c3:
            CashbackAmount = st.number_input("Cashback Amount", 0.0, 10000.0, 150.0)
            PreferredLoginDevice = st.selectbox("Preferred Login Device", ["Mobile Phone", "Phone", "Computer"])
            PreferredPaymentMode = st.selectbox("Preferred Payment Mode", ["Debit Card", "Credit Card", "UPI", "Other"])
            Gender = st.selectbox("Gender", ["Male", "Female"])
            PreferedOrderCat = st.selectbox("Preferred Order Category", ["Mobile", "Laptop & Accessory", "Fashion", "Grocery", "Other"])
            MaritalStatus = st.selectbox("Marital Status", ["Single", "Married"])
            Complain = st.selectbox("Any Complaints?", [0, 1])
            NumberOfAddress = st.number_input("Number Of Addresses", 1, 10, 3)

        submit = st.form_submit_button("Predict")

    if submit:
        X = pd.DataFrame([{
            "Tenure": Tenure,
            "CityTier": CityTier,
            "WarehouseToHome": WarehouseToHome,
            "PreferredLoginDevice": PreferredLoginDevice,
            "PreferredPaymentMode": PreferredPaymentMode,
            "Gender": Gender,
            "HourSpendOnApp": HourSpendOnApp,
            "NumberOfDeviceRegistered": NumberOfDeviceRegistered,
            "PreferedOrderCat": PreferedOrderCat,
            "SatisfactionScore": SatisfactionScore,
            "MaritalStatus": MaritalStatus,
            "NumberOfAddress": NumberOfAddress,
            "Complain": Complain,
            "OrderAmountHikeFromlastYear": OrderAmountHikeFromlastYear,
            "CouponUsed": CouponUsed,
            "OrderCount": OrderCount,
            "DaySinceLastOrder": DaySinceLastOrder,
            "CashbackAmount": CashbackAmount
        }])

        X = add_engineered(X)

        try:
            Xp = preprocessor.transform(X)
        except Exception as e:
            st.error("❌ Preprocessor error: " + str(e))
            st.stop()

        rf_p = float(rf_model.predict_proba(Xp)[0][1])
        ann_p = float(ann_model.predict(Xp, verbose=0)[0][0])
        final_prob = (rf_p + ann_p) / 2

        st.markdown(f"### 🔮 Final Churn Probability: {final_prob*100:.1f}%")
        label = "❌ Likely to Churn" if final_prob >= threshold else "✅ Likely to Stay"
        st.markdown(f"### Decision: {label}")

        fig, ax = plt.subplots(figsize=(4,3))
        ax.pie([1-final_prob, final_prob],
               labels=[f"Stay {(1-final_prob)*100:.1f}%",
                       f"Churn {final_prob*100:.1f}%"],
               autopct="%1.1f%%",
               colors=["#4CAF50", "#FF6F61"])
        ax.axis("equal")
        st.pyplot(fig)

        st.progress(final_prob)

        # ========== SHAP EXPLANATION ==========
with st.expander("Why this prediction? (SHAP explanation)"):
    try:
        # 1. Convert sparse / pipeline output → dense numpy array (2D)
        if hasattr(Xp, "toarray"):
            # Ensure it's a 2D array of (1, n_features)
            X_dense = Xp.toarray().reshape(1, -1)
        else:
            # Ensure it's a 2D array of (1, n_features)
            X_dense = np.array(Xp, dtype=float).reshape(1, -1)

        # 2. Extract the single 1-dimensional sample array for SHAP
        # This is the crucial step to satisfy the '1-dimensional' requirement.
        X_sample_numpy = X_dense[0] 
        
        # 3. SHAP TreeExplainer
        explainer = shap.TreeExplainer(rf_model)

        # 4. Pass the 1-dimensional sample array to shap_values
        # Note: Some versions/models require the input to be 2D even for one sample.
        # If the 1D array fails, revert to passing X_dense (the original 2D (1, n) array)
        # but let's stick to the 1D fix first.
        shap_vals = explainer.shap_values(X_sample_numpy)

        # 5. Get feature names
        try:
            feat_names = preprocessor.get_feature_names_out()
        except:
            # Fallback (keep original logic)
            feat_names = meta.get("feature_names_transformed", [])

        # 6. Extract positive class SHAP
        if isinstance(shap_vals, list):
            # For a single sample, shap_vals[1] is the array of impacts (1D)
            impacts = shap_vals[1] 
        else:
            # For regression or single-class output, it's the impact array (1D)
            impacts = shap_vals

        # 7. Build SHAP table
        df_shap = (
            pd.DataFrame({
                "feature": feat_names[:len(impacts)],
                "impact": impacts
            })
            .sort_values("impact", key=lambda x: x.abs(), ascending=False)
        )

        st.table(df_shap.head(10))

    except Exception as e:
        st.error(f"SHAP failed: {e}")

# =============================================================
# INSIGHTS PAGE
# =============================================================
if page == "Insights":

    st.header("Model Insights & Metadata")

    st.subheader("Model Metadata")
    st.json(meta)

    st.subheader("Files in models/")
    st.write([p.name for p in MODEL_DIR.iterdir()])

    st.subheader("Global SHAP Summary")
    if SHAP_PNG.exists():
        st.image(str(SHAP_PNG), use_column_width=True)
    else:
        st.info("Global SHAP summary not generated.")

st.markdown("---")
st.caption("E-commerce Churn ML Dashboard — RF + ANN — by Mrudula Rewatkar")