"""Phase 5: train the defended model.

Run from the project root:
    python -m src.redteam.defenses

Defences, and which attacks each is designed for
  D0 canonicalization (already in the pipeline since Phase 1)
       -> percent_encode, userinfo_prefix
  D1 look-alike-robust features (n_suspicious_keywords_norm, brand_outside_domain_norm)
       -> homoglyph_keywords
  D2 adversarial training: training URLs are augmented with
       param_padding, subdomain_to_path, drop_extension, ip_to_domain, homoglyph_keywords
     The SAME transformations are applied to a share of BENIGN URLs too, so
     the model cannot learn "utm_source means malicious".
  D3 phishing decision threshold tuned on validation (phishing is the priority class)

  HELD OUT: tld_swap gets no dedicated defence. Its result shows whether the
  defences generalise to an attack they were not built for.

Data discipline: augmentation uses TRAIN URLs only; early stopping and the
threshold use the clean VALIDATION set; the test set is only used afterwards
to compare models.
"""
from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd

from src import config
from src.features import BASE_FEATURE_NAMES, ROBUST_FEATURE_NAMES, features_for_urls
from src.metrics import summary
from src.redteam.attacks import ATTACKS, apply
from src.train import cap_per_domain, class_weights, fit_lgbm

TRAINING_ATTACKS = ["param_padding", "subdomain_to_path", "drop_extension", "ip_to_domain", "homoglyph_keywords"]
HELD_OUT_ATTACKS = ["tld_swap"]
BENIGN_AUGMENT_SHARE = 0.15
PHISHING_ID = config.CLASS_TO_ID["phishing"]

DEFENDED_MODEL = config.MODELS_DIR / "lgbm_defended.txt"
DEFENDED_META = config.MODELS_DIR / "model_defended_meta.json"
BASE_THRESHOLD_META = config.MODELS_DIR / "model_base_threshold_meta.json"
DEFENSE_JSON = config.REPORTS_DIR / "defense_training.json"


def augment(urls: pd.Series, labels: pd.Series, seed: int) -> pd.DataFrame:
    """One adversarial variant per malicious URL, and for a share of benign URLs."""
    rng = random.Random(seed)
    rows = []
    for url, label in zip(urls, labels):
        if label == "benign" and rng.random() > BENIGN_AUGMENT_SHARE:
            continue
        if label == "defacement":
            continue  # attackers don't craft defacement URLs to evade
        names = TRAINING_ATTACKS[:]
        rng.shuffle(names)
        for name in names:                       # first applicable attack
            adv = apply(name, url, seed)
            if adv and adv != url:
                rows.append((adv, label, name))
                break
    return pd.DataFrame(rows, columns=["url", "label", "attack"])


def tune_threshold(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Phishing threshold that maximises phishing F1 on validation."""
    best_t, best_f1 = None, -1.0
    for t in np.round(np.arange(0.10, 0.71, 0.02), 2):
        pred = np.where(probs[:, PHISHING_ID] >= t, PHISHING_ID, probs.argmax(axis=1))
        f1 = summary(y, pred)["per_class"]["phishing"]["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def main() -> None:
    log: dict = {"training_attacks": TRAINING_ATTACKS, "held_out_attacks": HELD_OUT_ATTACKS}
    base_meta = json.loads(config.MODEL_META.read_text())
    params = {k: v for k, v in base_meta["params"].items()
              if k not in ("objective", "num_class", "metric", "verbosity", "seed", "deterministic", "force_row_wise")}

    feats = pd.read_parquet(config.FEATURES_PARQUET)
    clean = pd.read_parquet(config.CLEAN_PARQUET, columns=["url"])
    train = cap_per_domain(feats[feats.split_group == "train"], config.MAX_ROWS_PER_DOMAIN)
    val = feats[feats.split_group == "val"]

    # D2: adversarial augmentation of training URLs.
    train_urls = clean.loc[train.row_id, "url"]
    aug = augment(train_urls, train.label, config.SEED)
    log["augmented_rows"] = aug.groupby(["label", "attack"]).size().unstack(fill_value=0).to_dict()
    log["augmented_total"] = len(aug)
    print(f"Train rows {len(train):,} + {len(aug):,} adversarial variants")
    print(aug.groupby(["attack", "label"]).size().unstack(fill_value=0))

    aug_X = features_for_urls(aug.url.tolist())[ROBUST_FEATURE_NAMES].to_numpy()
    X_tr = np.vstack([train[ROBUST_FEATURE_NAMES].to_numpy(), aug_X])
    y_tr = np.concatenate([train.label_id.to_numpy(), aug.label.map(config.CLASS_TO_ID).to_numpy()])
    X_val, y_val = val[ROBUST_FEATURE_NAMES].to_numpy(), val.label_id.to_numpy()

    # Same hyperparameters as the Phase 3 model: only the data and features change.
    booster = fit_lgbm(params, X_tr, y_tr, class_weights(y_tr, base_meta["class_weight_power"]),
                       X_val, y_val, feature_names=ROBUST_FEATURE_NAMES)
    val_probs = booster.predict(X_val, num_iteration=booster.best_iteration)

    # D3: thresholds for both models (the base one is kept for the ablation).
    t_def, f1_def = tune_threshold(val_probs, y_val)
    import lightgbm as lgb
    base_booster = lgb.Booster(model_file=str(config.MODEL_FILE))
    t_base, f1_base = tune_threshold(base_booster.predict(val[BASE_FEATURE_NAMES].to_numpy()), y_val)
    log["threshold"] = {"defended": {"phishing_threshold": t_def, "val_phishing_f1": f1_def},
                        "base": {"phishing_threshold": t_base, "val_phishing_f1": f1_base}}
    log["defended_val_argmax"] = summary(y_val, val_probs.argmax(axis=1))
    print(f"Phishing threshold on validation: base {t_base} (F1 {f1_base:.3f}), defended {t_def} (F1 {f1_def:.3f})")

    booster.save_model(str(DEFENDED_MODEL), num_iteration=booster.best_iteration)
    DEFENDED_META.write_text(json.dumps({
        **base_meta, "features": ROBUST_FEATURE_NAMES, "best_iteration": booster.best_iteration,
        "phishing_threshold": t_def, "adversarial_training": TRAINING_ATTACKS,
        "benign_augment_share": BENIGN_AUGMENT_SHARE}, indent=2))
    BASE_THRESHOLD_META.write_text(json.dumps({**base_meta, "phishing_threshold": t_base}, indent=2))
    DEFENSE_JSON.write_text(json.dumps(log, indent=2, default=str))
    print(f"Saved {DEFENDED_MODEL.name}, {DEFENDED_META.name}, {BASE_THRESHOLD_META.name}")


if __name__ == "__main__":
    main()
