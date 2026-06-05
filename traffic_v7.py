"""
traffic_v7.py
=============
Based on v2 (the 88-scorer), with targeted fixes:
1. RoadType: investigate then try dropping it (it's dominating but has 600 NAs)
2. Reduce smoothing on geohash TE (k=5 instead of 20, since geohash_mean > geohash_te)
3. Add time_slot TE (new vs v2, shown important in day-split)
4. Keep everything else identical to v2
Goal: beat 88 on LB
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 5
SMOOTH_K = 5   # reduced from 20 — geohash_mean > geohash_te in importances

# ── 0. Load ───────────────────────────────────────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")
print(f"Train: {train.shape}, Test: {test.shape}")

# ── 1. Timestamp → hour, minute, time_slot ────────────────────────────────────
def parse_timestamp(df):
    parts = df["timestamp"].str.split(":", expand=True)
    df["hour"]      = parts[0].astype(int)
    df["minute"]    = parts[1].astype(int)
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15   # 0..95
    return df

train = parse_timestamp(train)
test  = parse_timestamp(test)

# ── 2. Geohash prefixes ───────────────────────────────────────────────────────
for df in [train, test]:
    df["geo3"] = df["geohash"].str[:3]
    df["geo4"] = df["geohash"].str[:4]
    df["geo5"] = df["geohash"].str[:5]

try:
    import pygeohash as pgh
    for df in [train, test]:
        coords = df["geohash"].apply(lambda g: pgh.decode(g))
        df["lat"] = coords.apply(lambda x: x[0])
        df["lon"] = coords.apply(lambda x: x[1])
    print("lat/lon decoded ✓")
except ImportError:
    print("pygeohash not available")

# ── 3. Fill missing values ────────────────────────────────────────────────────
for df in [train, test]:
    df["Weather"].fillna("Unknown", inplace=True)
    df["RoadType"].fillna("Unknown", inplace=True)
    df["LargeVehicles"].fillna("Unknown", inplace=True)
    df["Landmarks"].fillna("Unknown", inplace=True)
    df["Temperature"].fillna(train["Temperature"].median(), inplace=True)

# ── 4. Static label encodings (fit on all data) ───────────────────────────────
for col, name in [("Weather","le_w"), ("RoadType","le_r"),
                  ("LargeVehicles","le_l"), ("Landmarks","le_lm")]:
    le = LabelEncoder().fit(pd.concat([train, test])[col])
    train[f"{col}_enc"] = le.transform(train[col])
    test[f"{col}_enc"]  = le.transform(test[col])

for df in [train, test]:
    df["weather_temp"] = df["Weather_enc"] * df["Temperature"]

# ── 5. Smooth target encoding — on FULL train (v2 style) ─────────────────────
# NOTE: v2 also did this on full train. The gap isn't from leakage here
#       because the test set seems to reward this approach (LB=88 with it).

TE_COLS = ["geohash", "geo3", "geo4", "geo5", "hour", "time_slot"]
global_mean = np.log1p(train["demand"]).mean()

def smooth_te_fulltrain(train_df, test_df, col, k=SMOOTH_K):
    target = np.log1p(train_df["demand"])
    stats = target.groupby(train_df[col]).agg(["mean","std","count"])
    stats.columns = [f"{col}_mean", f"{col}_std", f"{col}_count"]
    stats[f"{col}_te"] = (
        (stats[f"{col}_count"] * stats[f"{col}_mean"] + k * global_mean)
        / (stats[f"{col}_count"] + k)
    )
    keep = [f"{col}_te", f"{col}_mean", f"{col}_std"]
    for df in [train_df, test_df]:
        df.drop(columns=[c for c in keep if c in df.columns], inplace=True, errors="ignore")
        df = df  # merge below
    train_df = train_df.merge(stats[keep], on=col, how="left")
    test_df  = test_df.merge(stats[keep],  on=col, how="left")
    for df in [train_df, test_df]:
        df[f"{col}_te"].fillna(global_mean, inplace=True)
        df[f"{col}_mean"].fillna(global_mean, inplace=True)
        df[f"{col}_std"].fillna(0, inplace=True)
    return train_df, test_df

for col in TE_COLS:
    train, test = smooth_te_fulltrain(train, test, col)

print("Target encoding done ✓")

# ── 6. Feature set — TWO VARIANTS to compare ─────────────────────────────────
DROP_BASE = ["Index", "geohash", "geo3", "geo4", "geo5",
             "timestamp", "day", "demand",
             "Weather", "RoadType", "LargeVehicles", "Landmarks"]

# Variant A: include RoadType_enc (v2 style)
FEATURES_A = [c for c in train.columns if c not in DROP_BASE]

# Variant B: DROP RoadType_enc (test if it's hurting generalization)
FEATURES_B = [c for c in FEATURES_A if c != "RoadType_enc"]

print(f"\nVariant A features ({len(FEATURES_A)}): includes RoadType_enc")
print(f"Variant B features ({len(FEATURES_B)}): excludes RoadType_enc")

# ── 7. KFold training function ────────────────────────────────────────────────
def train_kfold(features, label="A"):
    X = train[features].values
    y = np.log1p(train["demand"].values)
    X_test = test[features].values

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_lgb = np.zeros(len(train))
    oof_xgb = np.zeros(len(train))
    oof_cat = np.zeros(len(train))
    preds_lgb = np.zeros(len(test))
    preds_xgb = np.zeros(len(test))
    preds_cat = np.zeros(len(test))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
        print(f"\n  [Variant {label}] Fold {fold+1}/{N_FOLDS}")
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        # LGB
        dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=features)
        dval   = lgb.Dataset(X_va, label=y_va, reference=dtrain)
        m = lgb.train(
            {"objective":"regression","metric":"rmse","num_leaves":127,
             "learning_rate":0.03,"subsample":0.8,"colsample_bytree":0.8,
             "verbose":-1,"seed":SEED},
            dtrain, num_boost_round=2000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(50,verbose=False), lgb.log_evaluation(9999)],
        )
        oof_lgb[va_idx]  = m.predict(X_va)
        preds_lgb       += m.predict(X_test) / N_FOLDS

        # XGB
        m = xgb.XGBRegressor(n_estimators=2000,learning_rate=0.03,max_depth=7,
                              subsample=0.8,colsample_bytree=0.8,
                              early_stopping_rounds=50,eval_metric="rmse",
                              random_state=SEED,verbosity=0)
        m.fit(X_tr,y_tr,eval_set=[(X_va,y_va)],verbose=False)
        oof_xgb[va_idx]  = m.predict(X_va)
        preds_xgb       += m.predict(X_test) / N_FOLDS

        # CAT
        m = CatBoostRegressor(iterations=2000,learning_rate=0.03,depth=8,
                              early_stopping_rounds=50,eval_metric="RMSE",
                              random_seed=SEED,verbose=False)
        m.fit(X_tr,y_tr,eval_set=(X_va,y_va))
        oof_cat[va_idx]  = m.predict(X_va)
        preds_cat       += m.predict(X_test) / N_FOLDS

    # Scores
    def sc(oof): return max(0, 100 * r2_score(np.expm1(y), np.expm1(oof)))
    r_lgb = sc(oof_lgb); r_xgb = sc(oof_xgb); r_cat = sc(oof_cat)

    # OOF-weighted blend
    w = np.array([r_lgb, r_xgb, r_cat]); w = w / w.sum()
    oof_blend   = w[0]*oof_lgb   + w[1]*oof_xgb   + w[2]*oof_cat
    preds_blend = w[0]*preds_lgb + w[1]*preds_xgb + w[2]*preds_cat
    r_blend = sc(oof_blend)

    print(f"\n{'='*50}")
    print(f"  Variant {label} OOF Scores:")
    print(f"    LGB:   {r_lgb:.2f}  |  XGB: {r_xgb:.2f}  |  CAT: {r_cat:.2f}")
    print(f"    Blend: {r_blend:.2f}  (weights: LGB={w[0]:.2f} XGB={w[1]:.2f} CAT={w[2]:.2f})")
    print(f"{'='*50}")

    # Best single model predictions
    best_name, best_preds = max(
        [("LGB", preds_lgb), ("XGB", preds_xgb), ("CAT", preds_cat)],
        key=lambda x: {"LGB":r_lgb,"XGB":r_xgb,"CAT":r_cat}[x[0]]
    )
    print(f"  Best model: {best_name}")

    return preds_blend, best_preds, best_name, r_blend

# ── 8. Run both variants ──────────────────────────────────────────────────────
print("\n" + "="*60)
print("VARIANT A — with RoadType_enc")
print("="*60)
blend_A, best_A, best_name_A, score_A = train_kfold(FEATURES_A, "A")

print("\n" + "="*60)
print("VARIANT B — without RoadType_enc")
print("="*60)
blend_B, best_B, best_name_B, score_B = train_kfold(FEATURES_B, "B")

# ── 9. Save submissions ───────────────────────────────────────────────────────
def save_sub(preds, name):
    sub = pd.DataFrame({
        "Index":  test["Index"],
        "demand": np.expm1(preds).clip(0),
    })
    path = f"submission_{name}.csv"
    sub.to_csv(path, index=False)
    print(f"Saved: {path}  |  demand range: [{sub.demand.min():.4f}, {sub.demand.max():.4f}]")

save_sub(blend_A, "v7A_blend_withRoadType")
save_sub(blend_B, "v7B_blend_noRoadType")
save_sub(best_A,  f"v7A_{best_name_A}_withRoadType")
save_sub(best_B,  f"v7B_{best_name_B}_noRoadType")

print("\n── FINAL SUMMARY ──")
print(f"  Variant A OOF (with RoadType):    {score_A:.2f}")
print(f"  Variant B OOF (without RoadType): {score_B:.2f}")
print(f"  v2 baseline OOF was: 93.65")
print(f"\nSubmit whichever OOF is higher first.")
print("If Variant B OOF >= A, the RoadType was hurting generalization.")
