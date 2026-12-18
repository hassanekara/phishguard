"""Phase 5: before/after comparison of the base and defended models.

Run from the project root (after src.redteam.defenses):
    python -m src.redteam.compare

For each configuration it measures
  * clean test performance (accuracy, macro-F1, per-class F1, benign FPR)
  * robustness under every attack (src.redteam.run_attacks)
  * single-URL latency
and writes reports/redteam_comparison.json, reports/redteam_tables.md and
reports/figures/redteam_detection_under_attack.png. Every number in the
tables comes from these runs; nothing is typed by hand.
"""
from __future__ import annotations

import json
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config
from src.metrics import summary
from src.redteam.run_attacks import (MODELS, TARGET_CLASSES, Detector, attack_table, evaluate,
                                     load_seeds)

CONFIGS = {  # name -> (model key, use threshold)
    "base": ("base", False),
    "defended (no threshold)": ("defended", False),
    "defended": ("defended", True),
}
OUT_JSON = config.REPORTS_DIR / "redteam_comparison.json"
OUT_MD = config.REPORTS_DIR / "redteam_tables.md"
OUT_FIG = config.FIGURES_DIR / "redteam_detection_under_attack.png"


def clean_test(det: Detector, test: pd.DataFrame) -> dict:
    pred = det.decide(det.booster.predict(test[det.features].to_numpy()))
    s = summary(test.label_id.to_numpy(), pred)
    benign = test.label_id.to_numpy() == config.CLASS_TO_ID["benign"]
    s["benign_false_positive_rate"] = round(float((pred[benign] != config.CLASS_TO_ID["benign"]).mean()), 4)
    return s


def latency_ms(det: Detector, urls: list[str]) -> dict:
    det.predict(urls[:1])  # warm-up
    times = []
    for u in urls:
        t0 = time.perf_counter()
        det.predict([u])
        times.append((time.perf_counter() - t0) * 1000)
    return {"median": round(float(np.median(times)), 2), "p95": round(float(np.percentile(times, 95)), 2)}


def detection_after(r: dict, cls: str) -> dict:
    return {a: row[cls]["detected_after"] for a, row in r["per_attack"].items()
            if row[cls]["applicable"] >= 50}


def plot(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), facecolor="#111214", sharey=False)
    shades = {"base": "#5c6066", "defended (no threshold)": "#9aa0a6", "defended": None}
    for ax, cls in zip(axes, TARGET_CLASSES):
        ax.set_facecolor("#111214")
        attacks = list(detection_after(results["base"]["attacks"], cls))
        y = np.arange(len(attacks))
        h = 0.27
        for k, name in enumerate(CONFIGS):
            vals = [detection_after(results[name]["attacks"], cls).get(a, np.nan) for a in attacks]
            ax.barh(y + (k - 1) * h, vals, height=h, label=name,
                    color=shades[name] or config.CLASS_COLORS[cls])
        ax.set_yticks(y, attacks, color="#c9c9c9", fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"{cls}: share still detected after attack", color="#e6e6e6", fontsize=10)
        ax.tick_params(axis="x", colors="#9aa0a6", labelsize=8)
        ax.grid(axis="x", color="#2a2c30", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, labelcolor="#c9c9c9", loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def markdown(results: dict) -> str:
    names = list(CONFIGS)
    pct = lambda v: "-" if v is None else f"{v:.1%}"
    lines = ["## Clean test set (85,767 URLs)", "",
             "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    rows = [("Macro-F1", lambda r: f"{r['clean']['macro_f1']:.3f}"),
            ("Phishing F1", lambda r: f"{r['clean']['per_class']['phishing']['f1']:.3f}"),
            ("Phishing recall", lambda r: f"{r['clean']['per_class']['phishing']['recall']:.3f}"),
            ("Malware F1", lambda r: f"{r['clean']['per_class']['malware']['f1']:.3f}"),
            ("Benign false-positive rate", lambda r: pct(r["clean"]["benign_false_positive_rate"])),
            ("Single-URL latency (median)", lambda r: f"{r['latency_ms']['median']} ms")]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(results[n]) for n in names) + " |")

    lines += ["", "## Robustness (7,438 phishing + malware test URLs)", "",
              "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for cls in TARGET_CLASSES:
        lines.append(f"| {cls}: detected, clean | " + " | ".join(
            pct(results[n]["attacks"]["clean_detection_rate"][cls]) for n in names) + " |")
        lines.append(f"| {cls}: evaded by best-of attacker | " + " | ".join(
            pct(results[n]["attacks"]["best_of"][cls]) for n in names) + " |")
        lines.append(f"| **{cls}: robust detection rate** | " + " | ".join(
            "**" + pct(results[n]["attacks"]["robust_detection_rate"][cls]) + "**" for n in names) + " |")

    lines += ["", "## Evasion rate per attack (share of detected URLs that become 'benign')", "",
              "| attack | n phishing | " + " | ".join(f"phishing: {n}" for n in names)
              + " | n malware | " + " | ".join(f"malware: {n}" for n in names) + " |",
              "|---|" + "---|" * (2 * len(names) + 2)]
    for a in results["base"]["attacks"]["per_attack"]:
        row = [a]
        for cls in TARGET_CLASSES:
            row.append(f"{results['base']['attacks']['per_attack'][a][cls]['applicable']:,}")
            row += [pct(results[n]["attacks"]["per_attack"][a][cls]["evasion_rate"]) for n in names]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Benign false-positive rate after harmless transformations", "",
              "| transformation | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for t in results["base"]["attacks"]["benign_false_positive_rate"]:
        lines.append(f"| {t} | " + " | ".join(
            pct(results[n]["attacks"]["benign_false_positive_rate"][t]) for n in names) + " |")
    abl = {n: results[n]["attacks"]["ablation_percent_encode_without_decoding"] for n in names}
    lines += ["", "## Ablation: percent-encoding attack with and without canonicalization decoding", "",
              "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names),
              "| evasion, decoding on | " + " | ".join(pct(abl[n]["evasion_rate_with_decoding"]) for n in names) + " |",
              "| evasion, decoding off | " + " | ".join(pct(abl[n]["evasion_rate_without_decoding"]) for n in names) + " |"]
    return "\n".join(lines) + "\n"


def main() -> None:
    seeds, benign = load_seeds()
    table = attack_table(seeds)
    feats = pd.read_parquet(config.FEATURES_PARQUET)
    test = feats[feats.split_group == "test"]
    latency_urls = seeds.url.sample(200, random_state=config.SEED).tolist()

    results = {}
    for name, (model_key, use_threshold) in CONFIGS.items():
        det = Detector(*MODELS[model_key], use_threshold=use_threshold)
        print(f"Evaluating {name} (threshold={det.threshold})...", flush=True)
        results[name] = {"phishing_threshold": det.threshold,
                         "clean": clean_test(det, test),
                         "attacks": evaluate(det, seeds, benign, table),
                         "latency_ms": latency_ms(det, latency_urls)}

    OUT_JSON.write_text(json.dumps(results, indent=2))
    OUT_MD.write_text(markdown(results))
    plot(results)
    print(OUT_MD.read_text())
    print(f"Saved {OUT_JSON.name}, {OUT_MD.name}, figures/{OUT_FIG.name}")


if __name__ == "__main__":
    main()
