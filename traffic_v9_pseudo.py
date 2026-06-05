"""
traffic_v9_pseudo.py
====================
Priority experiment runner built from the v7A setup.

Experiments included:
1. Baseline v7A-style CV.
2. Pseudo-labeling: train on full train, predict test, then validate with
   original train folds + all pseudo-labeled test rows added to each fold.
3. Optional geo_slot TE, geohash-hour ratio, and neighbor features.

The known good defaults intentionally stay close to v7A:
- timestamp is parsed by splitting H:MM directly
- KFold(shuffle=True), never GroupKFold
- target encoding is fit on the full fitting frame for each experiment
- scoring is always on the original demand scale
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 5
BASE_TE_K = 5
GEO_SLOT_TE_K = 50
GEO_HOUR_RATIO_K = 10
PSEUDO_ROUNDS = 2

CATEGORICALS = ["Weather", "RoadType", "LargeVehicles", "Landmarks"]
DROP_COLS = [
    "Index", "geohash", "geo3", "geo4", "geo5", "geo_slot", "geo_hour",
    "timestamp", "day", "demand", *CATEGORICALS,
]

XGB_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.03,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=50,
    eval_metric="rmse",
    random_state=SEED,
    verbosity=0,
    tree_method="hist",
)

LGB_PARAMS = dict(
    objective="regression",
    metric="rmse",
    num_leaves=127,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    verbose=-1,
    seed=SEED,
)

CAT_PARAMS = dict(
    iterations=2000,
    learning_rate=0.03,
    depth=8,
    early_stopping_rounds=50,
    eval_metric="RMSE",
    random_seed=SEED,
    verbose=False,
)


def parse_timestamp(df):
    parts = df["timestamp"].str.split(":", expand=True)
    df["hour"] = parts[0].astype(int)
    df["minute"] = parts[1].astype(int)
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15
    return df


def add_geo_features(df):
    df["geo3"] = df["geohash"].str[:3]
    df["geo4"] = df["geohash"].str[:4]
    df["geo5"] = df["geohash"].str[:5]
    return df


def decode_lat_lon(train_df, test_df):
    try:
        import pygeohash as pgh
    except ImportError:
        print("pygeohash not available - skipping lat/lon and neighbor features")
        return train_df, test_df, False

    all_geo = pd.concat([train_df["geohash"], test_df["geohash"]]).drop_duplicates()
    decoded = {g: pgh.decode(g) for g in all_geo}
    for df in [train_df, test_df]:
        df["lat"] = df["geohash"].map(lambda g: decoded[g][0])
        df["lon"] = df["geohash"].map(lambda g: decoded[g][1])
    return train_df, test_df, True


def fill_and_encode(train_df, test_df):
    temp_median = train_df["Temperature"].median()
    for df in [train_df, test_df]:
        for col in CATEGORICALS:
            df[col] = df[col].fillna("Unknown").astype(str)
        df["Temperature"] = df["Temperature"].fillna(temp_median)

    combined = pd.concat([train_df[CATEGORICALS], test_df[CATEGORICALS]], axis=0)
    for col in CATEGORICALS:
        le = LabelEncoder().fit(combined[col].astype(str))
        train_df[f"{col}_enc"] = le.transform(train_df[col].astype(str))
        test_df[f"{col}_enc"] = le.transform(test_df[col].astype(str))

    for df in [train_df, test_df]:
        df["weather_temp"] = df["Weather_enc"] * df["Temperature"]
    return train_df, test_df


def smooth_te(train_df, test_df, col, k, target_col="demand"):
    target = np.log1p(train_df[target_col].values)
    global_mean = target.mean()
    stats = (
        pd.Series(target, index=train_df.index)
        .groupby(train_df[col])
        .agg(["mean", "std", "count"])
    )
    stats.columns = [f"{col}_mean", f"{col}_std", f"{col}_count"]
    stats[f"{col}_te"] = (
        stats[f"{col}_count"] * stats[f"{col}_mean"] + k * global_mean
    ) / (stats[f"{col}_count"] + k)

    keep = [f"{col}_te", f"{col}_mean", f"{col}_std"]
    train_df = train_df.merge(stats[keep], on=col, how="left")
    test_df = test_df.merge(stats[keep], on=col, how="left")
    for df in [train_df, test_df]:
        df[f"{col}_te"] = df[f"{col}_te"].fillna(global_mean)
        df[f"{col}_mean"] = df[f"{col}_mean"].fillna(global_mean)
        df[f"{col}_std"] = df[f"{col}_std"].fillna(0)
    return train_df, test_df


def add_geo_hour_ratio(train_df, test_df, k=GEO_HOUR_RATIO_K):
    global_mean = train_df["demand"].mean()
    geo = train_df.groupby("geohash")["demand"].agg(["mean", "count"])
    gh = train_df.groupby(["geohash", "hour"])["demand"].agg(["mean", "count"])

    geo["geo_smooth"] = (geo["count"] * geo["mean"] + k * global_mean) / (geo["count"] + k)
    gh["gh_smooth"] = (gh["count"] * gh["mean"] + k * global_mean) / (gh["count"] + k)
    gh = gh.join(geo[["geo_smooth"]], on="geohash")
    gh["geo_hour_ratio"] = gh["gh_smooth"] / gh["geo_smooth"].replace(0, np.nan)

    keep = gh[["geo_hour_ratio"]].reset_index()
    for df in [train_df, test_df]:
        df.drop(columns=["geo_hour_ratio"], inplace=True, errors="ignore")
    train_df = train_df.merge(keep, on=["geohash", "hour"], how="left")
    test_df = test_df.merge(keep, on=["geohash", "hour"], how="left")
    for df in [train_df, test_df]:
        df["geo_hour_ratio"] = df["geo_hour_ratio"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return train_df, test_df


def add_neighbor_features(train_df, test_df, n_neighbors=5):
    if "lat" not in train_df.columns or "lon" not in train_df.columns:
        return train_df, test_df
    try:
        from scipy.spatial import KDTree
    except ImportError:
        print("scipy not available - skipping neighbor features")
        return train_df, test_df

    geo_stats = (
        train_df.groupby("geohash")
        .agg(lat=("lat", "first"), lon=("lon", "first"), demand_mean=("demand", "mean"))
        .reset_index()
    )
    coords = geo_stats[["lat", "lon"]].values
    tree = KDTree(coords)
    k = min(n_neighbors + 1, len(geo_stats))
    _, idxs = tree.query(coords, k=k)

    means = geo_stats["demand_mean"].values
    global_mean = train_df["demand"].mean()
    rows = []
    for i, row in geo_stats.iterrows():
        neighbors = np.atleast_1d(idxs[i])
        neighbors = neighbors[neighbors != i][:n_neighbors]
        vals = means[neighbors] if len(neighbors) else np.array([global_mean])
        rows.append((row["geohash"], vals.mean(), vals.std()))

    neigh = pd.DataFrame(rows, columns=["geohash", "neighbor_demand_mean", "neighbor_demand_std"])
    for df in [train_df, test_df]:
        df.drop(columns=["neighbor_demand_mean", "neighbor_demand_std"], inplace=True, errors="ignore")
    train_df = train_df.merge(neigh, on="geohash", how="left")
    test_df = test_df.merge(neigh, on="geohash", how="left")
    train_global = train_df["demand"].mean()
    for df in [train_df, test_df]:
        df["neighbor_demand_mean"] = df["neighbor_demand_mean"].fillna(train_global)
        df["neighbor_demand_std"] = df["neighbor_demand_std"].fillna(0)
    return train_df, test_df


def build_features(raw_train, raw_test, use_geo_slot=False, use_geo_hour=False, use_neighbors=False):
    train_df = raw_train.copy()
    test_df = raw_test.copy()
    for df in [train_df, test_df]:
        parse_timestamp(df)
        add_geo_features(df)
        if use_geo_slot:
            df["geo_slot"] = df["geohash"] + "_" + df["time_slot"].astype(str)

    train_df, test_df, has_coords = decode_lat_lon(train_df, test_df)
    train_df, test_df = fill_and_encode(train_df, test_df)

    te_cols = [("geohash", BASE_TE_K), ("geo3", BASE_TE_K), ("geo4", BASE_TE_K),
               ("geo5", BASE_TE_K), ("hour", BASE_TE_K), ("time_slot", BASE_TE_K)]
    if use_geo_slot:
        te_cols.append(("geo_slot", GEO_SLOT_TE_K))

    for col, k in te_cols:
        train_df, test_df = smooth_te(train_df, test_df, col, k)

    if use_geo_hour:
        train_df, test_df = add_geo_hour_ratio(train_df, test_df)
    if use_neighbors and has_coords:
        train_df, test_df = add_neighbor_features(train_df, test_df)

    features = [c for c in train_df.columns if c not in DROP_COLS]
    features = [c for c in features if c in test_df.columns and c != "is_pseudo"]
    return train_df, test_df, features


def score_original(y_true_raw, pred_log):
    return max(0, 100 * r2_score(y_true_raw, np.expm1(pred_log).clip(0)))


def fit_predict_fold(X_tr, y_tr, X_va, y_va, X_test, features, fold_label):
    print(f"  {fold_label} LGB")
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=features)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
    lgb_model = lgb.train(
        LGB_PARAMS,
        dtr,
        num_boost_round=2000,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(9999)],
    )

    print(f"  {fold_label} XGB")
    xgb_model = xgb.XGBRegressor(**XGB_PARAMS)
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    print(f"  {fold_label} CAT")
    cat_model = CatBoostRegressor(**CAT_PARAMS)
    cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va))

    return (
        lgb_model.predict(X_va), xgb_model.predict(X_va), cat_model.predict(X_va),
        lgb_model.predict(X_test), xgb_model.predict(X_test), cat_model.predict(X_test),
    )


def cv_train(train_fe, test_fe, features, original_count=None, label="baseline"):
    original_count = original_count or len(train_fe)
    y_all = np.log1p(train_fe["demand"].values)
    y_original_raw = train_fe.iloc[:original_count]["demand"].values
    X_all = train_fe[features].values
    X_test = test_fe[features].values

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_lgb = np.zeros(original_count)
    oof_xgb = np.zeros(original_count)
    oof_cat = np.zeros(original_count)
    pred_lgb = np.zeros(len(test_fe))
    pred_xgb = np.zeros(len(test_fe))
    pred_cat = np.zeros(len(test_fe))
    pseudo_idx = np.arange(original_count, len(train_fe))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(np.arange(original_count)), start=1):
        full_tr_idx = np.concatenate([tr_idx, pseudo_idx])
        X_tr, X_va = X_all[full_tr_idx], X_all[va_idx]
        y_tr, y_va = y_all[full_tr_idx], y_all[va_idx]
        print(f"\n[{label}] Fold {fold}/{N_FOLDS} - train rows {len(full_tr_idx)}, val rows {len(va_idx)}")
        preds = fit_predict_fold(X_tr, y_tr, X_va, y_va, X_test, features, f"[{label} F{fold}]")
        oof_lgb[va_idx], oof_xgb[va_idx], oof_cat[va_idx] = preds[:3]
        pred_lgb += preds[3] / N_FOLDS
        pred_xgb += preds[4] / N_FOLDS
        pred_cat += preds[5] / N_FOLDS

    r_lgb = score_original(y_original_raw, oof_lgb)
    r_xgb = score_original(y_original_raw, oof_xgb)
    r_cat = score_original(y_original_raw, oof_cat)
    weights = np.array([r_lgb, r_xgb, r_cat])
    weights = weights / weights.sum()
    oof_blend = weights[0] * oof_lgb + weights[1] * oof_xgb + weights[2] * oof_cat
    pred_blend = weights[0] * pred_lgb + weights[1] * pred_xgb + weights[2] * pred_cat
    r_blend = score_original(y_original_raw, oof_blend)

    print(f"\n{'=' * 60}")
    print(f"{label} OOF scores")
    print(f"  LGB={r_lgb:.2f}  XGB={r_xgb:.2f}  CAT={r_cat:.2f}")
    print(f"  Blend={r_blend:.2f}  weights LGB={weights[0]:.3f} XGB={weights[1]:.3f} CAT={weights[2]:.3f}")
    print(f"{'=' * 60}\n")

    return {
        "blend_log": pred_blend,
        "lgb_log": pred_lgb,
        "xgb_log": pred_xgb,
        "cat_log": pred_cat,
        "score": r_blend,
        "weights": weights,
    }


def train_full_predict(train_fe, test_fe, features, weights, label):
    X = train_fe[features].values
    y = np.log1p(train_fe["demand"].values)
    X_test = test_fe[features].values

    print(f"\n[{label}] Training final full-data models")
    dtr = lgb.Dataset(X, label=y, feature_name=features)
    lgb_model = lgb.train(LGB_PARAMS, dtr, num_boost_round=2000)
    xgb_model = xgb.XGBRegressor(**{k: v for k, v in XGB_PARAMS.items() if k != "early_stopping_rounds"})
    xgb_model.fit(X, y, verbose=False)
    cat_model = CatBoostRegressor(**{k: v for k, v in CAT_PARAMS.items() if k != "early_stopping_rounds"})
    cat_model.fit(X, y)

    pred_lgb = lgb_model.predict(X_test)
    pred_xgb = xgb_model.predict(X_test)
    pred_cat = cat_model.predict(X_test)
    return weights[0] * pred_lgb + weights[1] * pred_xgb + weights[2] * pred_cat


def save_submission(test_df, pred_log, name):
    pred = np.expm1(pred_log).clip(0)
    sub = pd.DataFrame({"Index": test_df["Index"], "demand": pred})
    path = f"submission_{name}.csv"
    sub.to_csv(path, index=False)
    print(f"Saved {path} | demand range [{pred.min():.4f}, {pred.max():.4f}]")


def make_pseudo_train(raw_train, raw_test, pred_log, round_id):
    pseudo = raw_test.copy()
    pseudo["demand"] = np.expm1(pred_log).clip(0)
    pseudo["is_pseudo"] = 1
    out = raw_train.copy()
    out["is_pseudo"] = 0
    pseudo = pseudo[out.columns]
    print(
        f"Pseudo round {round_id}: added {len(pseudo)} rows, "
        f"pseudo demand mean={pseudo['demand'].mean():.4f}"
    )
    return pd.concat([out, pseudo], ignore_index=True)


def run_experiment(raw_train, raw_test, name, use_geo_slot=False, use_geo_hour=False, use_neighbors=False):
    print(f"\n{'#' * 72}")
    print(f"Experiment: {name}")
    print(f"geo_slot={use_geo_slot}, geo_hour={use_geo_hour}, neighbors={use_neighbors}")
    print(f"{'#' * 72}")

    train_fe, test_fe, features = build_features(
        raw_train, raw_test, use_geo_slot=use_geo_slot,
        use_geo_hour=use_geo_hour, use_neighbors=use_neighbors,
    )
    print(f"{name}: {len(features)} features")
    baseline = cv_train(train_fe, test_fe, features, label=f"{name}_baseline")
    save_submission(raw_test, baseline["blend_log"], f"{name}_baseline_cvblend")

    current_pred_log = train_full_predict(train_fe, test_fe, features, baseline["weights"], f"{name}_pseudo_seed")
    for round_id in range(1, PSEUDO_ROUNDS + 1):
        pseudo_raw_train = make_pseudo_train(raw_train, raw_test, current_pred_log, round_id)
        pseudo_fe, pseudo_test_fe, pseudo_features = build_features(
            pseudo_raw_train, raw_test, use_geo_slot=use_geo_slot,
            use_geo_hour=use_geo_hour, use_neighbors=use_neighbors,
        )
        result = cv_train(
            pseudo_fe, pseudo_test_fe, pseudo_features,
            original_count=len(raw_train), label=f"{name}_pseudo_r{round_id}",
        )
        final_pred_log = train_full_predict(
            pseudo_fe, pseudo_test_fe, pseudo_features, result["weights"], f"{name}_pseudo_r{round_id}",
        )
        save_submission(raw_test, final_pred_log, f"{name}_pseudo_r{round_id}")
        current_pred_log = final_pred_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geo-slot", action="store_true", help="Add geohash x time_slot TE with k=50.")
    parser.add_argument("--geo-hour", action="store_true", help="Add geohash hour demand ratio feature.")
    parser.add_argument("--neighbors", action="store_true", help="Add nearest-geohash neighbor demand features.")
    args = parser.parse_args()

    raw_train = pd.read_csv("train.csv")
    raw_test = pd.read_csv("test.csv")
    print(f"Train: {raw_train.shape}, Test: {raw_test.shape}")

    suffix = "v9"
    if args.geo_slot:
        suffix += "_geoslot"
    if args.geo_hour:
        suffix += "_geohour"
    if args.neighbors:
        suffix += "_neighbors"

    run_experiment(
        raw_train, raw_test, suffix,
        use_geo_slot=args.geo_slot,
        use_geo_hour=args.geo_hour,
        use_neighbors=args.neighbors,
    )


if __name__ == "__main__":
    main()
