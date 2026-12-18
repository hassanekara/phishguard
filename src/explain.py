"""Phase 4: global SHAP analysis (which features drive each class overall).

Run from the project root:
    python -m src.explain

Uses a stratified sample of the VALIDATION set (the test set stays reserved
for reporting). Outputs:
    reports/shap_global.json                  mean |SHAP| per feature per class
    reports/figures/shap_importance_<class>.png
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config
from src.predict import URLAnalyzer

SAMPLE_PER_CLASS = 1500
SHAP_GLOBAL_JSON = config.REPORTS_DIR / "shap_global.json"


def plot_importance(importance: pd.Series, class_name: str, path) -> None:
    top = importance.sort_values().tail(12)
    colour = config.CLASS_COLORS[class_name]
    fig, ax = plt.subplots(figsize=(6, 4.2), facecolor="#111214")
    ax.set_facecolor("#111214")
    ax.barh(top.index, top.values, color=colour, height=0.6)
    ax.set_title(f"Mean |SHAP| for the {class_name} class", color="#e6e6e6", fontsize=10)
    ax.tick_params(colors="#c9c9c9", labelsize=8)
    ax.set_xlabel("mean |SHAP| (log-odds)", color="#9aa0a6", fontsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", color="#2a2c30", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    analyzer = URLAnalyzer()
    FEATURE_NAMES = analyzer.features
    features = pd.read_parquet(config.FEATURES_PARQUET)
    val = features[features.split_group == "val"]
    # Equal rows per true class, so minority classes are represented.
    sample = val.groupby("label").sample(n=SAMPLE_PER_CLASS, random_state=config.SEED)
    sv = analyzer.shap_values(sample[FEATURE_NAMES].to_numpy())   # (n, features, classes)

    result = {}
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for k, class_name in enumerate(analyzer.classes):
        importance = pd.Series(np.abs(sv[:, :, k]).mean(axis=0), index=FEATURE_NAMES)
        result[class_name] = importance.sort_values(ascending=False).round(4).to_dict()
        plot_importance(importance, class_name, config.FIGURES_DIR / f"shap_importance_{class_name}.png")

    overall = pd.Series(np.abs(sv).mean(axis=(0, 2)), index=FEATURE_NAMES).sort_values(ascending=False)
    result["overall"] = overall.round(4).to_dict()
    result["never_used_features"] = [f for f in FEATURE_NAMES if overall[f] == 0]
    SHAP_GLOBAL_JSON.write_text(json.dumps(result, indent=2))

    print(f"SHAP on {len(sample):,} validation URLs ({SAMPLE_PER_CLASS} per class)\n")
    for class_name in analyzer.classes + ["overall"]:
        top = list(result[class_name].items())[:6]
        print(f"{class_name:<11} " + ", ".join(f"{f} {v:.2f}" for f, v in top))
    print(f"\nFeatures the model never uses: {result['never_used_features']}")
    print(f"Saved {SHAP_GLOBAL_JSON.name} and figures/shap_importance_<class>.png")


if __name__ == "__main__":
    main()
