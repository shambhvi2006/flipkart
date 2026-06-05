"""
traffic_v8.py
=============
Merges best ideas from:
- 89.4 notebook: regularization (reg_alpha=0.1, min_child_weight=5), lr=0.05
- v7 (89.2):     geo prefix TEs, time_slot TE, CAT model, k=5 smoothing

Two variants:
  A — log1p target (v7 style)
  B — raw target  (89.4 notebook style)

Both use the same regularized model params.
Submit whichever OOF is higher.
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

SEED    = 42
NFOLDS  = 5
SMOOTH_K = 5

# ── 0. Load ───────────────────────────────────────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")
print(f"Train: {train.shape}, Test: {test.shape}")

# ── 1. Timestamp — correct H:MM parse ────────────────────────────────────────
def parse_timestamp(df):
    parts = df["timestamp"].str.split(":", expand=True)
    df["hour"]      = parts[0].astype(int)
    df["minute"]    = parts[1].astype(int)
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15
    # Cyclical encoding (from 89.4 notebook — keeps continuity)
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)
    df["is_rush"]   = df["hour"].apply(lambda h: 1 if h in [7,8,9,17,18,19] else 0)
    df["is_night"]  = df["hour"].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
    return df

for df in [train, test]:
    parse_timestamp(df)

# ── 2. Geohash prefixes + lat/lon ─────────────────────────────────────────────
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
    print("pygeohash not available — skipping lat/lon")

# ── 3. Fill missing values ────────────────────────────────────────────────────
for df in [train, test]:
    df["Weather"].fillna("Unknown", inplace=True)
    df["RoadType"].fillna("Unknown", inplace=True)
    df["LargeVehicles"].fillna("Unknown", inplace=True)
    df["Landmarks"].fillna("Unknown", inplace=True)
    df["Temperature"].fillna(train["Temperature"].median(), inplace=True)

# ── 4. Label encode categoricals ─────────────────────────────────────────────
for col in ["Weather", "RoadType", "LargeVehicles", "Landmarks"]:
    le = LabelEncoder().fit(pd.concat([train, test])[col].astype(str))
    train[f"{col}_enc"] = le.transform(train[col].astype(str))
    test[f"{col}_enc"]  = le.transform(test[col].astype(str))

for df in [train, test]:
    df["weather_temp"] = df["Weather_enc"] * df["Temperature"]

# ── 5. Target encoding on full train (k=5) ────────────────────────────────────
TE_COLS = ["geohash", "geo3", "geo4", "geo5", "hour", "time_slot"]
global_mean_raw    = train["demand"].mean()
global_mean_log    = np.log1p(train["demand"]).mean()

def add_te(train_df, test_df, col, target_vals, global_mean, suffix=""):
    stats = pd.Series(target_vals, index=train_df.index).groupby(train_df[col]).agg(["mean","std","count"])
    stats.columns = [f"{col}_mean{suffix}", f"{col}_std{suffix}", f"{col}_count{suffix}"]
    stats[f"{col}_te{suffix}"] = (
        stats[f"{col}_count{suffix}"] * stats[f"{col}_mean{suffix}"] + SMOOTH_K * global_mean
    ) / (stats[f"{col}_count{suffix}"] + SMOOTH_K)
    keep = [f"{col}_te{suffix}", f"{col}_mean{suffix}", f"{col}_std{suffix}"]
    for df in [train_df, test_df]:
        for c in keep:
            if c in df.columns: df.drop(columns=[c], inplace=True)
    train_df2 = train_df.merge(stats[keep], on=col, how="left")
    test_df2  = test_df.merge(stats[keep],  on=col, how="left")
    for c in keep:
        test_df2[c].fillna(global_mean, inplace=True)
        test_df2[c].fillna(global_mean, inplace=True)
    return train_df2, test_df2

# Raw target TEs
for col in TE_COLS:
    train, test = add_te(train, test, col, train["demand"].values, global_mean_raw, suffix="_raw")

# Log target TEs
for col in TE_COLS:
    train, test = add_te(train, test, col, np.log1p(train["demand"].values), global_mean_log, suffix="_log")

print("Target encoding done ✓")

# ── 6. Feature sets ───────────────────────────────────────────────────────────
DROP = ["Index", "geohash", "geo3", "geo4", "geo5",
        "timestamp", "day", "demand",
        "Weather", "RoadType", "LargeVehicles", "Landmarks"]

# Variant A: log1p target → use log TEs
# Variant B: raw target   → use raw TEs
# Both include all other features

ALL_FEATS = [c for c in train.columns if c not in DROP]

# For A: drop raw TEs (redundant noise when target is log)
FEATS_A = [c for c in ALL_FEATS if "_raw" not in c]
# For B: drop log TEs
FEATS_B = [c for c in ALL_FEATS if "_log" not in c]

print(f"Variant A features ({len(FEATS_A)}): log1p target + log TEs")
print(f"Variant B features ({len(FEATS_B)}): raw target  + raw TEs")

# ── 7. Model params — regularized (from 89.4 notebook insight) ───────────────
XGB_PARAMS = dict(
    n_estimators=2000, learning_rate=0.05, max_depth=7,
    subsample=0.8, colsample_bytree=0.8,
    min_child_weight=5,       # ← from 89.4 notebook
    reg_alpha=0.1,            # ← from 89.4 notebook
    reg_lambda=1.0,           # ← from 89.4 notebook
    early_stopping_rounds=50, eval_metric="rmse",
    random_state=SEED, verbosity=0, tree_method="hist",
)
LGB_PARAMS = dict(
    num_leaves=127, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    min_child_samples=20,     # ← from 89.4 notebook
    reg_alpha=0.1,            # ← from 89.4 notebook
    reg_lambda=1.0,           # ← from 89.4 notebook
    verbose=-1, seed=SEED,
)
CAT_PARAMS = dict(
    iterations=2000, learning_rate=0.05, depth=8,
    l2_leaf_reg=3.0,          # CAT's regularization
    early_stopping_rounds=50, eval_metric="RMSE",
    random_seed=SEED, verbose=False,
)

# ── 8. Training function ──────────────────────────────────────────────────────
def train_kfold(features, use_log, label):
    X      = train[features].values
    y_raw  = train["demand"].values
    y      = np.log1p(y_raw) if use_log else y_raw
    X_test = test[features].values

    kf = KFold(n_splits=NFOLDS, shuffle=True, random_state=SEED)
    oof_lgb = np.zeros(len(train))
    oof_xgb = np.zeros(len(train))
    oof_cat = np.zeros(len(train))
    pred_lgb = np.zeros(len(test))
    pred_xgb = np.zeros(len(test))
    pred_cat = np.zeros(len(test))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
        print(f"  [{label}] Fold {fold+1}/{NFOLDS}")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr, yva = y[tr_idx], y[va_idx]

        # LGB
        dtr = lgb.Dataset(Xtr, label=ytr)
        dva = lgb.Dataset(Xva, label=yva, reference=dtr)
        m = lgb.train(
            {**LGB_PARAMS, "objective":"regression","metric":"rmse"},
            dtr, num_boost_round=2000, valid_sets=[dva],
            callbacks=[lgb.early_stopping(50,verbose=False), lgb.log_evaluation(9999)],
        )
        oof_lgb[va_idx] = m.predict(Xva)
        pred_lgb += m.predict(X_test) / NFOLDS

        # XGB
        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        oof_xgb[va_idx] = m.predict(Xva)
        pred_xgb += m.predict(X_test) / NFOLDS

        # CAT
        m = CatBoostRegressor(**CAT_PARAMS)
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
        oof_cat[va_idx] = m.predict(Xva)
        pred_cat += m.predict(X_test) / NFOLDS

    # Score on original scale
    def sc(oof):
        pred_orig = np.expm1(oof) if use_log else oof
        return max(0, 100 * r2_score(y_raw, pred_orig))

    r_lgb = sc(oof_lgb); r_xgb = sc(oof_xgb); r_cat = sc(oof_cat)
    w = np.array([r_lgb, r_xgb, r_cat]); w /= w.sum()

    oof_blend   = w[0]*oof_lgb   + w[1]*oof_xgb   + w[2]*oof_cat
    pred_blend  = w[0]*pred_lgb  + w[1]*pred_xgb  + w[2]*pred_cat
    r_blend = sc(oof_blend)

    print(f"\n{'='*55}")
    print(f"  {label} OOF: LGB={r_lgb:.2f} XGB={r_xgb:.2f} CAT={r_cat:.2f}")
    print(f"  {label} Blend OOF: {r_blend:.2f}")
    print(f"{'='*55}\n")

    # Convert all preds to original scale
    inv = np.expm1 if use_log else lambda x: x
    return (inv(pred_blend).clip(0),
            inv(pred_lgb).clip(0),
            inv(pred_xgb).clip(0),
            inv(pred_cat).clip(0),
            r_blend, r_lgb, r_xgb, r_cat)

# ── 9. Run both variants ──────────────────────────────────────────────────────
print("\n" + "="*60)
print("VARIANT A — log1p target, regularized models")
print("="*60)
pA_blend, pA_lgb, pA_xgb, pA_cat, rA, rA_l, rA_x, rA_c = train_kfold(FEATS_A, True, "A")

print("\n" + "="*60)
print("VARIANT B — raw target, regularized models")
print("="*60)
pB_blend, pB_lgb, pB_xgb, pB_cat, rB, rB_l, rB_x, rB_c = train_kfold(FEATS_B, False, "B")

# ── 10. Save submissions ──────────────────────────────────────────────────────
def save(preds, name):
    sub = pd.DataFrame({"Index": test["Index"], "demand": preds})
    sub.to_csv(f"submission_{name}.csv", index=False)
    print(f"Saved {name}.csv — demand [{preds.min():.4f}, {preds.max():.4f}]")

save(pA_blend, "v8A_blend_log")
save(pB_blend, "v8B_blend_raw")
save(pA_cat,   "v8A_cat_log")
save(pB_cat,   "v8B_cat_raw")

print("\n── FINAL SUMMARY ──")
print(f"  v8A blend (log1p + reg): {rA:.2f}")
print(f"  v8B blend (raw  + reg): {rB:.2f}")
print(f"  v7A blend (log1p, no reg): 95.14 OOF → 89.2 LB")
print(f"  89.4 notebook (raw, reg):  ~OOF unknown → 89.4 LB")
print(f"\nSubmit the higher OOF first.")
print("Key hypothesis: regularization + log1p + better TEs = best of both worlds.")
