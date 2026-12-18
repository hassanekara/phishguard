"""Phase 3: final evaluation on the held-out test set (run once).

Run from the project root, after src.train:
    python -m src.evaluate

Reports
  * test metrics for the tuned LightGBM and the logistic-regression baseline
  * 95% bootstrap confidence intervals
  * row-normalised confusion matrix figure
  * inference speed: batch throughput and single-URL end-to-end latency
  * leakage comparison: same model recipe trained/tested on a row-level random split
Output: reports/metrics.json, reports/figures/confusion_matrix.png
"""
from __future__ import annotations

import json
import time

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config
from src.features import FEATURE_NAMES as ALL_FEATURES, features_for_urls
from src.metrics import bootstrap_ci, summary
from src.train import cap_per_domain, class_weights, fit_lgbm, predict_classes


def load_model():
    booster = lgb.Booster(model_file=str(config.MODEL_FILE))
    meta = json.loads(config.MODEL_META.read_text())
    missing = set(meta["features"]) - set(ALL_FEATURES)
    if missing:
        raise RuntimeError(f"Model uses unknown features {missing}. Re-run src.train.")
    return booster, meta


def plot_confusion(cm: np.ndarray, path) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4), facecolor="#111214")
    ax.set_facecolor("#111214")
    ax.imshow(norm, cmap="Greys_r", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            colour = "#111214" if norm[i, j] > 0.6 else "#e6e6e6"
            ax.text(j, i, f"{norm[i, j]:.1%}\n{cm[i, j]:,}", ha="center", va="center",
                    fontsize=8, color=colour)
    ticks = range(len(config.CLASSES))
    ax.set_xticks(ticks, config.CLASSES, color="#e6e6e6")
    ax.set_yticks(ticks, config.CLASSES, color="#e6e6e6")
    for tick, name in zip(ax.get_yticklabels(), config.CLASSES):
        tick.set_color(config.CLASS_COLORS[name])
    for tick, name in zip(ax.get_xticklabels(), config.CLASSES):
        tick.set_color(config.CLASS_COLORS[name])
    ax.set_xlabel("Predicted", color="#9aa0a6")
    ax.set_ylabel("True", color="#9aa0a6")
    ax.set_title("Test set, row-normalised", color="#e6e6e6", fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def measure_speed(booster, X_test: np.ndarray, raw_urls: list[str], features: list[str]) -> dict:
    # Batch: features already computed, model only.
    t0 = time.perf_counter()
    booster.predict(X_test)
    batch_s = time.perf_counter() - t0

    # Single URL end-to-end: canonicalize + features + predict, one at a time
    # (what the app does when a user pastes a URL).
    latencies = []
    for url in raw_urls:
        t0 = time.perf_counter()
        booster.predict(features_for_urls([url])[features].to_numpy())
        latencies.append((time.perf_counter() - t0) * 1000)
    return {
        "batch_rows": len(X_test),
        "batch_predict_seconds": round(batch_s, 3),
        "batch_urls_per_second": round(len(X_test) / batch_s),
        "single_url_samples": len(latencies),
        "single_url_latency_ms_median": round(float(np.median(latencies)), 2),
        "single_url_latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
    }


def random_split_comparison(meta: dict, features: pd.DataFrame) -> dict:
    """Same recipe, but rows split at random instead of by domain."""
    params = {k: v for k, v in meta["params"].items()
              if k not in ("objective", "num_class", "metric", "verbosity", "seed",
                           "deterministic", "force_row_wise")}
    tr = cap_per_domain(features[features.split_random == "train"], config.MAX_ROWS_PER_DOMAIN)
    va = features[features.split_random == "val"]
    te = features[features.split_random == "test"]
    FEATURE_NAMES = meta["features"]
    booster = fit_lgbm(params, tr[FEATURE_NAMES].to_numpy(), tr.label_id.to_numpy(),
                       class_weights(tr.label_id.to_numpy(), meta["class_weight_power"]),
                       va[FEATURE_NAMES].to_numpy(), va.label_id.to_numpy(),
                       feature_names=FEATURE_NAMES)
    return summary(te.label_id.to_numpy(), predict_classes(booster, te[FEATURE_NAMES].to_numpy()))


def main() -> None:
    booster, meta = load_model()
    features = pd.read_parquet(config.FEATURES_PARQUET)
    test = features[features.split_group == "test"]
    FEATURE_NAMES = meta["features"]
    X_test, y_test = test[FEATURE_NAMES].to_numpy(), test["label_id"].to_numpy()

    y_pred = booster.predict(X_test).argmax(axis=1)
    results = {"model": summary(y_test, y_pred), "model_ci": bootstrap_ci(y_test, y_pred)}

    baseline = joblib.load(config.BASELINE_FILE)
    results["baseline"] = summary(y_test, baseline.predict(X_test))

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion(np.array(results["model"]["confusion_matrix"]),
                   config.FIGURES_DIR / "confusion_matrix.png")

    clean = pd.read_parquet(config.CLEAN_PARQUET, columns=["url"])
    sample_ids = test["row_id"].sample(300, random_state=config.SEED)
    results["speed"] = measure_speed(booster, X_test, clean.loc[sample_ids, "url"].tolist(), FEATURE_NAMES)

    print("Training the same recipe on a random row split (leakage comparison)...")
    results["random_split_model"] = random_split_comparison(meta, features)

    config.METRICS_JSON.write_text(json.dumps(results, indent=2))

    m, ci, b, r = results["model"], results["model_ci"], results["baseline"], results["random_split_model"]
    print(f"\nTEST SET ({len(test):,} URLs, domain-grouped, never seen during training/tuning)")
    print(f"  accuracy  {m['accuracy']:.4f}   (baseline {b['accuracy']:.4f})")
    print(f"  macro-F1  {m['macro_f1']:.4f}   95% CI {ci['macro_f1_95ci']}   (baseline {b['macro_f1']:.4f})")
    print(f"  {'class':<11}{'precision':>10}{'recall':>8}{'F1':>8}   95% CI F1        support  baseline F1")
    for name in config.CLASSES:
        p = m["per_class"][name]
        print(f"  {name:<11}{p['precision']:>10.3f}{p['recall']:>8.3f}{p['f1']:>8.3f}   "
              f"{str(ci[name + '_f1_95ci']):<16}{p['support']:>8,}  {b['per_class'][name]['f1']:.3f}")
    s = results["speed"]
    print(f"\nSpeed: batch {s['batch_urls_per_second']:,} URLs/s (model only); single URL end-to-end "
          f"median {s['single_url_latency_ms_median']} ms, p95 {s['single_url_latency_ms_p95']} ms")
    print(f"\nRandom row split (leaky): macro-F1 {r['macro_f1']:.4f}, phishing F1 "
          f"{r['per_class']['phishing']['f1']:.3f}  vs domain split {m['macro_f1']:.4f} / "
          f"{m['per_class']['phishing']['f1']:.3f}")
    print(f"\nSaved {config.METRICS_JSON.name} and figures/confusion_matrix.png")


if __name__ == "__main__":
    main()
