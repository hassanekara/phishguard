"""Phase 3: baseline + LightGBM training with hyperparameter tuning.

Run from the project root:
    python -m src.train               # 30 Optuna trials (~10 min on an M4)
    python -m src.train --trials 5    # quick run

Data discipline
  * Train on split_group == "train" (domain-grouped, capped per domain).
  * All model selection (early stopping, Optuna) uses "val" only.
  * The test set is NOT loaded here. It is used once, in src/evaluate.py.

Outputs
  models/lgbm_model.txt, models/model_meta.json, models/baseline_logreg.joblib,
  reports/training_log.json
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.features import BASE_FEATURE_NAMES as FEATURE_NAMES
from src.metrics import macro_f1, summary

N_CLASSES = len(config.CLASSES)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def cap_per_domain(df: pd.DataFrame, max_rows: int, seed: int = config.SEED) -> pd.DataFrame:
    """Keep at most `max_rows` random rows per registered domain."""
    shuffled = df.sample(frac=1.0, random_state=seed)
    return shuffled.groupby("registered_domain", sort=False).head(max_rows).sort_index()


def load_split(split_column: str = "split_group"):
    """Return (train, val) DataFrames for the given split column. Test is excluded."""
    df = pd.read_parquet(config.FEATURES_PARQUET)
    train = df[df[split_column] == "train"]
    val = df[df[split_column] == "val"]
    return train, val


def class_weights(y: np.ndarray, power: float) -> np.ndarray:
    """Per-sample weights = (balanced class weight) ** power.

    power=0 -> no reweighting, power=1 -> fully balanced, 0.5 -> in between.
    Tuned on validation instead of assumed: full balancing often hurts
    precision on the minority class.
    """
    counts = np.bincount(y, minlength=N_CLASSES)
    balanced = len(y) / (N_CLASSES * np.maximum(counts, 1))
    return (balanced ** power)[y]


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def train_baseline(X_tr, y_tr):
    """Logistic regression on log-scaled, standardised features.

    A deliberately simple reference point: if LightGBM can't clearly beat
    this, the extra complexity isn't justified.
    """
    model = make_pipeline(
        FunctionTransformer(np.log1p),       # counts/lengths are heavy-tailed
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    return model.fit(X_tr, y_tr)


BASE_LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": N_CLASSES,
    "metric": "multi_logloss",
    "verbosity": -1,
    "seed": config.SEED,
    "deterministic": True,
    "force_row_wise": True,
}


def fit_lgbm(params: dict, X_tr, y_tr, w_tr, X_val, y_val, max_rounds: int = 2000,
             feature_names: list[str] = FEATURE_NAMES):
    """Train LightGBM with early stopping on validation log-loss."""
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, feature_name=list(feature_names))
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    return lgb.train(
        {**BASE_LGB_PARAMS, **params}, dtrain, num_boost_round=max_rounds,
        valid_sets=[dval], callbacks=[lgb.early_stopping(50, verbose=False)],
    )


def predict_classes(booster, X) -> np.ndarray:
    return booster.predict(X, num_iteration=booster.best_iteration).argmax(axis=1)


def tune(X_tr, y_tr, X_val, y_val, n_trials: int):
    """Optuna search maximising validation macro-F1."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 500, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        power = trial.suggest_float("class_weight_power", 0.0, 1.0)
        booster = fit_lgbm(params, X_tr, y_tr, class_weights(y_tr, power), X_val, y_val)
        trial.set_user_attr("best_iteration", booster.best_iteration)
        score = macro_f1(y_val, predict_classes(booster, X_val))
        print(f"  trial {trial.number:>2}: macro-F1={score:.4f}  rounds={booster.best_iteration}", flush=True)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED))
    study.optimize(objective, n_trials=n_trials)
    return study


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(n_trials: int) -> None:
    log: dict = {}
    train, val = load_split("split_group")
    n_before = len(train)
    train = cap_per_domain(train, config.MAX_ROWS_PER_DOMAIN)
    log["train_rows_before_cap"] = n_before
    log["train_rows_after_cap"] = len(train)
    log["train_label_counts"] = train["label"].value_counts().to_dict()
    log["val_rows"] = len(val)
    print(f"Train rows: {n_before:,} -> {len(train):,} after cap of "
          f"{config.MAX_ROWS_PER_DOMAIN}/domain.  Val rows: {len(val):,}")

    X_tr, y_tr = train[FEATURE_NAMES].to_numpy(), train["label_id"].to_numpy()
    X_val, y_val = val[FEATURE_NAMES].to_numpy(), val["label_id"].to_numpy()

    # 1. Baseline
    t0 = time.perf_counter()
    baseline = train_baseline(X_tr, y_tr)
    log["baseline_val"] = summary(y_val, baseline.predict(X_val))
    log["baseline_train_seconds"] = round(time.perf_counter() - t0, 1)
    joblib.dump(baseline, config.BASELINE_FILE)
    print(f"Baseline (logistic regression)  val macro-F1={log['baseline_val']['macro_f1']:.4f}")

    # 2. LightGBM with default settings, fully balanced weights
    t0 = time.perf_counter()
    default = fit_lgbm({}, X_tr, y_tr, class_weights(y_tr, 1.0), X_val, y_val)
    log["lgbm_default_val"] = summary(y_val, predict_classes(default, X_val))
    log["lgbm_default_train_seconds"] = round(time.perf_counter() - t0, 1)
    print(f"LightGBM default                val macro-F1={log['lgbm_default_val']['macro_f1']:.4f}")

    # 3. Tuning
    print(f"Tuning ({n_trials} trials)...")
    t0 = time.perf_counter()
    study = tune(X_tr, y_tr, X_val, y_val, n_trials)
    log["tuning_seconds"] = round(time.perf_counter() - t0, 1)
    best = dict(study.best_params)
    power = best.pop("class_weight_power")
    best["bagging_freq"] = 1
    log["best_params"] = {**best, "class_weight_power": power}
    log["best_trial_val_macro_f1"] = round(study.best_value, 4)

    # 4. Final model with the best parameters (trained on train, early-stopped on val)
    t0 = time.perf_counter()
    final = fit_lgbm(best, X_tr, y_tr, class_weights(y_tr, power), X_val, y_val)
    log["final_train_seconds"] = round(time.perf_counter() - t0, 1)
    log["final_best_iteration"] = final.best_iteration
    log["lgbm_tuned_val"] = summary(y_val, predict_classes(final, X_val))
    print(f"LightGBM tuned                  val macro-F1={log['lgbm_tuned_val']['macro_f1']:.4f}"
          f"  ({final.best_iteration} rounds)")

    final.save_model(str(config.MODEL_FILE), num_iteration=final.best_iteration)
    meta = {"classes": config.CLASSES, "features": FEATURE_NAMES,
            "params": {**BASE_LGB_PARAMS, **best}, "class_weight_power": power,
            "best_iteration": final.best_iteration,
            "max_rows_per_domain": config.MAX_ROWS_PER_DOMAIN}
    config.MODEL_META.write_text(json.dumps(meta, indent=2))
    config.TRAINING_LOG.write_text(json.dumps(log, indent=2))

    print("\nValidation per-class F1:")
    for name in config.CLASSES:
        b = log["baseline_val"]["per_class"][name]["f1"]
        d = log["lgbm_default_val"]["per_class"][name]["f1"]
        t = log["lgbm_tuned_val"]["per_class"][name]["f1"]
        print(f"  {name:<11} baseline={b:.3f}  default={d:.3f}  tuned={t:.3f}")
    print(f"\nSaved {config.MODEL_FILE.name}, {config.MODEL_META.name}, {config.TRAINING_LOG.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    main(parser.parse_args().trials)
