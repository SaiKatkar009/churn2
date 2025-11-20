# synth_dataset.py
"""
Generate a hybrid synthetic ecommerce dataset:
- 5631 rows
- 50% churn (balanced)
- realistic distributions but enforces churn/stay logic per user rules
Outputs: ecommerce.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
import random

RND = 42
np.random.seed(RND)
random.seed(RND)

OUT = Path("ecommerce.csv")
N = 5631
n_churn = N // 2
n_stay = N - n_churn

# helper draws
def draw_tenure(churn):
    # churn -> low tenure; stay -> higher tenure
    if churn:
        return int(abs(np.random.normal(6, 6)))  # many low values
    else:
        return int(abs(np.random.normal(30, 18)))  # larger

def draw_satisfaction(churn):
    if churn:
        return int(np.clip(round(np.random.normal(2.0, 0.9)), 1, 5))
    else:
        return int(np.clip(round(np.random.normal(4.0, 0.7)), 1, 5))

def draw_warehouse(churn):
    if churn:
        return float(np.clip(np.random.normal(28, 12), 0, 150))
    else:
        return float(np.clip(np.random.normal(8, 5), 0, 150))

def draw_hours(churn):
    if churn:
        return float(max(0, np.random.normal(2.0, 1.5)))
    else:
        return float(max(0, np.random.normal(12.0, 6.0)))

def draw_ordercount(churn):
    if churn:
        return int(max(0, np.random.poisson(2)))
    else:
        return int(max(1, np.random.poisson(12)))

def draw_days_since(churn):
    if churn:
        return int(np.clip(int(np.random.normal(60, 40)), 0, 3650))
    else:
        return int(np.clip(int(np.random.normal(7, 6)), 0, 3650))

def draw_cashback(churn):
    if churn:
        return float(np.clip(np.random.normal(80, 60), 0, 5000))
    else:
        return float(np.clip(np.random.normal(400, 300), 0, 5000))

def draw_coupon(churn):
    if churn:
        return int(max(0, np.random.poisson(1)))
    else:
        return int(max(0, np.random.poisson(6)))

def draw_devices(churn):
    if churn:
        return int(np.clip(int(np.random.choice([1,1,1,2,3])), 1, 10))
    else:
        return int(np.clip(int(np.random.choice([2,3,3,4,5])), 1, 10))

# choices for categorical fields (keep realistic variety)
login_choices = ["Mobile Phone", "Phone", "Computer"]
payment_choices = ["Debit Card", "Credit Card", "UPI", "CC", "E wallet", "Cash on Delivery", "COD"]
gender_choices = ["Male", "Female", "Other"]
order_cat_choices = ["Mobile", "Laptop & Accessory", "Fashion", "Grocery", "Others"]
marital_choices = ["Single", "Married", "Divorced"]

rows = []
cust_id_start = 50001

def make_row(customer_id, churn_flag):
    Tenure = draw_tenure(churn_flag)
    PreferredLoginDevice = random.choice(login_choices)
    CityTier = int(np.random.choice([1,2,3], p=[0.5,0.3,0.2]))
    WarehouseToHome = draw_warehouse(churn_flag)
    PreferredPaymentMode = random.choice(payment_choices)
    Gender = random.choice(gender_choices)
    HourSpendOnApp = round(draw_hours(churn_flag), 2)
    NumberOfDeviceRegistered = draw_devices(churn_flag)
    PreferedOrderCat = random.choice(order_cat_choices)
    SatisfactionScore = draw_satisfaction(churn_flag)
    MaritalStatus = random.choice(marital_choices)
    NumberOfAddress = int(np.clip(int(np.random.poisson(2)), 1, 6))
    Complain = int(np.random.choice([0,1], p=[0.85,0.15]) if not churn_flag else np.random.choice([0,1], p=[0.6,0.4]))
    OrderAmountHikeFromlastYear = round(float(np.clip(np.random.normal(10 if not churn_flag else 3, 20), -50, 500)),2)
    CouponUsed = draw_coupon(churn_flag)
    OrderCount = draw_ordercount(churn_flag)
    DaySinceLastOrder = draw_days_since(churn_flag)
    CashbackAmount = round(draw_cashback(churn_flag),2)

    return {
        "CustomerID": customer_id,
        "Churn": int(churn_flag),
        "Tenure": Tenure,
        "PreferredLoginDevice": PreferredLoginDevice,
        "CityTier": CityTier,
        "WarehouseToHome": round(WarehouseToHome,2),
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
    }

# Create churn rows (enforce churn rules)
cid = cust_id_start
for _ in range(n_churn):
    # start with churn True, but ensure at least one strong churn factor
    r = make_row(cid, True)
    # sometimes tweak to ensure churn rules satisfied (hybrid)
    # If after initial generation none of the critical churn flags triggered, force one
    critical = (
        (r["Tenure"] <= 6) or (r["SatisfactionScore"] <= 2) or (r["WarehouseToHome"] >= 20) or
        (r["HourSpendOnApp"] <= 2) or (r["OrderCount"] <= 3) or (r["DaySinceLastOrder"] >= 30) or
        (r["CashbackAmount"] <= 100) or (r["Complain"] == 1)
    )
    if not critical:
        # force an attribute to push into churn
        choice = random.choice(["Tenure", "SatisfactionScore", "WarehouseToHome", "HourSpendOnApp", "OrderCount", "DaySinceLastOrder", "CashbackAmount", "Complain"])
        if choice == "Tenure":
            r["Tenure"] = int(np.random.randint(0,5))
        elif choice == "SatisfactionScore":
            r["SatisfactionScore"] = int(np.random.randint(1,3))
        elif choice == "WarehouseToHome":
            r["WarehouseToHome"] = float(np.random.randint(20,80))
        elif choice == "HourSpendOnApp":
            r["HourSpendOnApp"] = round(float(np.random.uniform(0,2)),2)
        elif choice == "OrderCount":
            r["OrderCount"] = int(np.random.randint(0,3))
        elif choice == "DaySinceLastOrder":
            r["DaySinceLastOrder"] = int(np.random.randint(30,180))
        elif choice == "CashbackAmount":
            r["CashbackAmount"] = float(np.random.randint(0,100))
        elif choice == "Complain":
            r["Complain"] = 1
    rows.append(r)
    cid += 1

# Create stay rows (ensure stay rules)
for _ in range(n_stay):
    r = make_row(cid, False)
    # enforce stay strong signals if not already present
    safe_cond = (
        (r["Tenure"] >= 12) or (r["SatisfactionScore"] >= 4) or (r["HourSpendOnApp"] >= 8) or
        (r["OrderCount"] >= 10) or (r["DaySinceLastOrder"] <= 10) or (r["CashbackAmount"] >= 200)
    )
    if not safe_cond:
        choice = random.choice(["Tenure","SatisfactionScore","HourSpendOnApp","OrderCount","DaySinceLastOrder","CashbackAmount"])
        if choice == "Tenure":
            r["Tenure"] = int(np.random.randint(12,80))
        elif choice == "SatisfactionScore":
            r["SatisfactionScore"] = int(np.random.randint(4,6))
        elif choice == "HourSpendOnApp":
            r["HourSpendOnApp"] = round(float(np.random.uniform(8,30)),2)
        elif choice == "OrderCount":
            r["OrderCount"] = int(np.random.randint(10,60))
        elif choice == "DaySinceLastOrder":
            r["DaySinceLastOrder"] = int(np.random.randint(0,10))
        elif choice == "CashbackAmount":
            r["CashbackAmount"] = float(np.random.randint(200,800))
    rows.append(r)
    cid += 1

df = pd.DataFrame(rows)
# Shuffle rows
df = df.sample(frac=1, random_state=RND).reset_index(drop=True)

# final sanity: ensure column order matches prior projects
cols = ["CustomerID","Churn","Tenure","PreferredLoginDevice","CityTier","WarehouseToHome",
        "PreferredPaymentMode","Gender","HourSpendOnApp","NumberOfDeviceRegistered","PreferedOrderCat",
        "SatisfactionScore","MaritalStatus","NumberOfAddress","Complain","OrderAmountHikeFromlastYear",
        "CouponUsed","OrderCount","DaySinceLastOrder","CashbackAmount"]
df = df[cols]

# Save
df.to_csv(OUT, index=False)
print(f"Wrote {len(df)} rows to {OUT.resolve()}")
print("Churn distribution:\n", df["Churn"].value_counts(normalize=False))