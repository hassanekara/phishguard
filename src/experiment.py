"""Training experiments launched from the app.

An experiment trains a LightGBM model with user-chosen settings on the training
split and scores it on the VALIDATION split. It never touches the test split
(that stays reserved for the final reported numbers) and never replaces the
production models: each run is saved under models/experiments/<run_id>/.

Typical runtime on the full training split: 20-60 s on an Apple M4.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.features import BASE_FEATURE_NAMES, ROBUST_FEATURE_NAMES
from src.metrics import summary
from src.train import cap_per_domain, class_weights, fit_lgbm, predict_classes

EXPERIMENTS_DIR = config.MODELS_DIR / "experiments"
FEATURE_SETS = {"base (42 features)": BASE_FEATURE_NAMES, "robust (44 features)": ROBUST_FEATURE_NAMES}


@dataclass
class ExperimentSettings:
    feature_set: str = "robust (44 features)"
    learning_rate: float = 0.075
    num_leaves: int = 127
    min_child_samples: int = 21
    feature_fraction: float = 0.75
    class_weight_power: float = 0.45
    max_rounds: int = 400
    train_fraction: float = 1.0
    max_rows_per_domain: int = config.MAX_ROWS_PER_DOMAIN
    note: str = ""

    def validate(self) -> None:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"unknown feature set {self.feature_set!r}")
        if not 0 < self.train_fraction <= 1:
            raise ValueError("train_fraction must be in (0, 1]")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.num_leaves < 2 or self.max_rounds < 1 or self.min_child_samples < 1:
            raise ValueError("num_leaves >= 2, max_rounds >= 1 and min_child_samples >= 1 are required")


@dataclass
class ExperimentResult:
    run_id: str
    settings: dict
    train_rows: int
    val_rows: int
    best_iteration: int
    train_seconds: float
    validation: dict
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


def run_experiment(train: pd.DataFrame, val: pd.DataFrame, settings: ExperimentSettings,
                   out_dir: Path | None = EXPERIMENTS_DIR) -> ExperimentResult:
    """Train on `train`, score on `val`. Both need the feature columns, label_id and registered_domain."""
    settings.validate()
    features = FEATURE_SETS[settings.feature_set]
    missing = set(features) - set(train.columns)
    if missing:
        raise ValueError(f"training data lacks features {sorted(missing)[:5]}... re-run src.spark_features")

    tr = cap_per_domain(train, settings.max_rows_per_domain)
    if settings.train_fraction < 1:
        tr = tr.sample(frac=settings.train_fraction, random_state=config.SEED)
    if tr.label_id.nunique() < len(config.CLASSES):
        raise ValueError("the training sample must contain all four classes")

    X_tr, y_tr = tr[features].to_numpy(), tr.label_id.to_numpy()
    X_val, y_val = val[features].to_numpy(), val.label_id.to_numpy()
    params = {"learning_rate": settings.learning_rate, "num_leaves": settings.num_leaves,
              "min_child_samples": settings.min_child_samples,
              "feature_fraction": settings.feature_fraction, "num_threads": 0}
    t0 = time.perf_counter()
    booster = fit_lgbm(params, X_tr, y_tr, class_weights(y_tr, settings.class_weight_power),
                       X_val, y_val, max_rounds=settings.max_rounds, feature_names=features)
    seconds = time.perf_counter() - t0

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    result = ExperimentResult(run_id=run_id, settings=asdict(settings), train_rows=len(tr), val_rows=len(val),
                              best_iteration=int(booster.best_iteration or booster.current_iteration()),
                              train_seconds=round(seconds, 1),
                              validation=summary(y_val, predict_classes(booster, X_val)))
    if out_dir is not None:
        run_dir = Path(out_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(run_dir / "model.txt"))
        (run_dir / "meta.json").write_text(json.dumps(
            {"features": list(features), "classes": config.CLASSES, "source": "app experiment"}, indent=2))
        (run_dir / "result.json").write_text(json.dumps(asdict(result), indent=2))
    return result


def list_experiments(out_dir: Path = EXPERIMENTS_DIR) -> list[dict]:
    if not Path(out_dir).exists():
        return []
    runs = []
    for f in sorted(Path(out_dir).glob("*/result.json"), reverse=True):
        try:
            runs.append(json.loads(f.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return runs


def experiments_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        v, s = r["validation"], r["settings"]
        rows.append({"run": r["run_id"], "features": s["feature_set"].split(" ")[0],
                     "lr": s["learning_rate"], "leaves": s["num_leaves"], "cw power": s["class_weight_power"],
                     "train rows": r["train_rows"], "rounds": r["best_iteration"],
                     "val macro-F1": v["macro_f1"], "val phishing F1": v["per_class"]["phishing"]["f1"],
                     "seconds": r["train_seconds"], "note": s.get("note", "")})
    return pd.DataFrame(rows)


def production_validation_metrics(val: pd.DataFrame) -> dict:
    """Validation scores of the saved production models (argmax), for a fair comparison."""
    import lightgbm as lgb
    out = {}
    for name, (model_file, meta_file) in {
        "base": (config.MODEL_FILE, config.MODEL_META),
        "defended": (config.DEFENDED_MODEL_FILE, config.DEFENDED_MODEL_META),
    }.items():
        if not Path(model_file).exists():
            continue
        feats = json.loads(Path(meta_file).read_text())["features"]
        booster = lgb.Booster(model_file=str(model_file))
        pred = np.asarray(booster.predict(val[feats].to_numpy())).argmax(axis=1)
        out[name] = summary(val.label_id.to_numpy(), pred)
    return out
