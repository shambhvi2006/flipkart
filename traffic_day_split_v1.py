"""
traffic_day_split_v1.py
=======================
Honest local validation using day=48 (train) / day=49 (validate).
Target encoding computed ONLY on day=48 rows — no leakage from val.
Feature engineering mirrors v2 exactly.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings("ignore")

# ── 0. Load data ──────────────────────────────────────────────────────────────
train = pd.read_csv("train.csv")   # adjust path if needed
test  = pd.read_csv("test.csv")

print(f"Train shape: {train.shape}")
print(f"Day value counts:\n{train['day'].value_counts()}")

# ── 1. Day split ──────────────────────────────────────────────────────────────
tr = train[train["day"] == 48].copy().reset_index(drop=True)
va = train[train["day"] == 49].copy().reset_index(drop=True)
print(f"\nTrain split (day=48): {tr.shape}")
print(f"Val   split (day=49): {va.shape}")

# ── 2. Timestamp → hour + minute ─────────────────────────────────────────────
def parse_timestamp(df):
    """Parse 'H:MM' string into hour (int) and minute (int)."""
    parts = df["timestamp"].str.split(":", expand=True)
    df["hour"]   = parts[0].astype(int)
    df["minute"] = parts[1].astype(int)
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15  # 0..95
    return df

tr = parse_timestamp(tr)
va = parse_timestamp(va)
test = parse_timestamp(test)

# ── 3. Geohash prefix features ────────────────────────────────────────────────
for df in [tr, va, test]:
    df["geo3"] = df["geohash"].str[:3]
    df["geo4"] = df["geohash"].str[:4]
    df["geo5"] = df["geohash"].str[:5]

# Optional: decode geohash to lat/lon
try:
    import pygeohash as pgh
    def decode_geo(df):
        coords = df["geohash"].apply(lambda g: pgh.decode(g))
        df["lat"] = coords.apply(lambda x: x[0])
        df["lon"] = coords.apply(lambda x: x[1])
        return df
    tr   = decode_geo(tr)
    va   = decode_geo(va)
    test = decode_geo(test)
    print("pygeohash decoded lat/lon ✓")
except ImportError:
    print("pygeohash not available — skipping lat/lon decode")

# ── 4. Target encoding (computed ONLY on tr — no leakage) ────────────────────
SMOOTH_K = 20   # smoothing factor

def smooth_te(df_fit, df_transform, col, target="demand", k=SMOOTH_K):
    """
    Smooth target encoding: encode = (count * col_mean + k * global_mean) / (count + k)
    Fit on df_fit, apply to df_fit and df_transform.
    Returns df_fit and df_transform with new columns: col_te, col_mean, col_std
    """
    global_mean = df_fit[target].mean()
    stats = (
        df_fit.groupby(col)[target]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": f"{col}_raw_mean", "std": f"{col}_std", "count": f"{col}_count"})
    )
    stats[f"{col}_te"] = (
        (stats[f"{col}_count"] * stats[f"{col}_raw_mean"] + k * global_mean)
        / (stats[f"{col}_count"] + k)
    )
    stats[f"{col}_mean"] = stats[f"{col}_raw_mean"]

    keep = [f"{col}_te", f"{col}_mean", f"{col}_std"]

    for df in [df_fit, df_transform]:
        df.drop(columns=[c for c in keep if c in df.columns], inplace=True, errors="ignore")

    df_fit   = df_fit.merge(stats[keep],   on=col, how="left")
    df_transform = df_transform.merge(stats[keep], on=col, how="left")

    # Fill unknowns in val/test with global mean
    df_transform[f"{col}_te"].fillna(global_mean, inplace=True)
    df_transform[f"{col}_mean"].fillna(global_mean, inplace=True)
    df_transform[f"{col}_std"].fillna(0, inplace=True)

    return df_fit, df_transform

TE_COLS = ["geohash", "geo3", "geo4", "geo5", "hour", "time_slot"]

for col in TE_COLS:
    tr, va = smooth_te(tr, va, col)
    # Also encode test using tr stats (for later full-train submission)

print(f"\nTarget encoding done for: {TE_COLS}")

# ── 5. Weather encoding ───────────────────────────────────────────────────────
from sklearn.preprocessing import LabelEncoder

for df in [tr, va, test]:
    df["Weather"].fillna("Unknown", inplace=True)
    df["RoadType"].fillna("Unknown", inplace=True)
    df["LargeVehicles"].fillna("Unknown", inplace=True)
    df["Landmarks"].fillna("Unknown", inplace=True)
    df["Temperature"].fillna(df["Temperature"].median(), inplace=True)

le_weather   = LabelEncoder().fit(pd.concat([tr, va, test])["Weather"])
le_roadtype  = LabelEncoder().fit(pd.concat([tr, va, test])["RoadType"])
le_large     = LabelEncoder().fit(pd.concat([tr, va, test])["LargeVehicles"])
le_landmarks = LabelEncoder().fit(pd.concat([tr, va, test])["Landmarks"])

for df in [tr, va, test]:
    df["Weather_enc"]    = le_weather.transform(df["Weather"])
    df["RoadType_enc"]   = le_roadtype.transform(df["RoadType"])
    df["LargeVehicles_enc"] = le_large.transform(df["LargeVehicles"])
    df["Landmarks_enc"]  = le_landmarks.transform(df["Landmarks"])
    df["weather_temp"]   = df["Weather_enc"] * df["Temperature"]

# ── 6. Feature list ───────────────────────────────────────────────────────────
DROP = ["Index", "geohash", "geo3", "geo4", "geo5",
        "timestamp", "day", "demand",
        "Weather", "RoadType", "LargeVehicles", "Landmarks"]

FEATURES = [c for c in tr.columns if c not in DROP]
print(f"\nFeatures ({len(FEATURES)}): {FEATURES}")

X_tr = tr[FEATURES]
y_tr = np.log1p(tr["demand"])
X_va = va[FEATURES]
y_va = np.log1p(va["demand"])

# ── 7. Train models on day=48, evaluate on day=49 ────────────────────────────
def r2_expm1(y_true, y_pred_log):
    """R² on original scale (undo log1p)."""
    return r2_score(np.expm1(y_true), np.expm1(y_pred_log))

# --- LightGBM ---
print("\n[LGB] Training...")
lgb_tr = lgb.Dataset(X_tr, label=y_tr)
lgb_va = lgb.Dataset(X_va, label=y_va, reference=lgb_tr)

lgb_params = {
    "objective":    "regression",
    "metric":       "rmse",
    "num_leaves":   127,
    "learning_rate": 0.03,
    "subsample":    0.8,
    "colsample_bytree": 0.8,
    "verbose":      -1,
    "seed":         42,
}
lgb_model = lgb.train(
    lgb_params,
    lgb_tr,
    num_boost_round=3000,
    valid_sets=[lgb_va],
    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
)
lgb_pred = lgb_model.predict(X_va)
lgb_r2   = r2_expm1(y_va, lgb_pred)
print(f"  LGB day-split R²: {lgb_r2:.4f}  →  score: {max(0, 100*lgb_r2):.2f}")

# Feature importances
fi = pd.DataFrame({
    "feature":    FEATURES,
    "importance": lgb_model.feature_importance(importance_type="gain"),
}).sort_values("importance", ascending=False)
print("\nTop 20 feature importances (LGB gain):")
print(fi.head(20).to_string(index=False))

# --- XGBoost ---
print("\n[XGB] Training...")
xgb_model = xgb.XGBRegressor(
    n_estimators=3000,
    learning_rate=0.03,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=50,
    eval_metric="rmse",
    random_state=42,
    verbosity=0,
)
xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=200)
xgb_pred = xgb_model.predict(X_va)
xgb_r2   = r2_expm1(y_va, xgb_pred)
print(f"  XGB day-split R²: {xgb_r2:.4f}  →  score: {max(0, 100*xgb_r2):.2f}")

# --- CatBoost ---
print("\n[CAT] Training...")
cat_model = CatBoostRegressor(
    iterations=3000,
    learning_rate=0.03,
    depth=8,
    early_stopping_rounds=50,
    eval_metric="RMSE",
    random_seed=42,
    verbose=200,
)
cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
cat_pred = cat_model.predict(X_va)
cat_r2   = r2_expm1(y_va, cat_pred)
print(f"  CAT day-split R²: {cat_r2:.4f}  →  score: {max(0, 100*cat_r2):.2f}")

# ── 8. Blend and report ───────────────────────────────────────────────────────
# Simple average blend
blend_pred = (lgb_pred + xgb_pred + cat_pred) / 3
blend_r2   = r2_expm1(y_va, blend_pred)
print(f"\n{'='*50}")
print(f"  BLEND day-split R²: {blend_r2:.4f}  →  score: {max(0, 100*blend_r2):.2f}")
print(f"{'='*50}")

print("\n── Summary ──")
for name, r2 in [("LGB", lgb_r2), ("XGB", xgb_r2), ("CAT", cat_r2), ("Blend", blend_r2)]:
    print(f"  {name:6s}: {max(0, 100*r2):.2f}")

# ── 9. Key diagnostics ───────────────────────────────────────────────────────
print("\n── Diagnostics ──")
print(f"Val demand range:   [{np.expm1(y_va).min():.2f}, {np.expm1(y_va).max():.2f}]")
print(f"Val demand mean:    {np.expm1(y_va).mean():.4f}")
print(f"Pred  range (LGB): [{np.expm1(lgb_pred).min():.2f}, {np.expm1(lgb_pred).max():.2f}]")
print(f"Zero demand rows in val: {(np.expm1(y_va) == 0).sum()} / {len(y_va)}")

# Check if any val geohashes are unseen in train
val_geo_unseen = set(va["geohash"]) - set(tr["geohash"])
print(f"Val geohashes unseen in train: {len(val_geo_unseen)} / {va['geohash'].nunique()}")
