"""Phase 5: measure how well a model resists the attacks in attacks.py.

Run from the project root:
    python -m src.redteam.run_attacks                 # attacks the Phase 3 model
    python -m src.redteam.run_attacks --model defended

Definitions (used everywhere in the report)
  seed URL      a phishing or malware URL from the TEST split (unseen domains)
  detected      the model predicts any malicious class (not "benign")
  evasion       a seed that was detected in its original form, but whose
                attacked version is predicted benign
  evasion rate  evasions / seeds detected in original form (per attack)
  best-of       the attacker tries every attack on a URL and keeps any that works

Also measured
  * false-positive drift: the same harmless transformations applied to
    benign test URLs. A defence that flags every URL with "utm_source" is no
    defence at all.
  * ablation: percent-encoding attack with canonicalization's decoding off.
  * vulnerable features: for evaded URLs, which features moved the model
    towards "benign" (change in SHAP value for the benign class).
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from src import config
from src.features import features_for_urls
from src.redteam.attacks import ALL_ATTACKS, apply

BENIGN_ID = config.CLASS_TO_ID["benign"]
PHISHING_ID = config.CLASS_TO_ID["phishing"]
TARGET_CLASSES = ["phishing", "malware"]
BENIGN_FP_ATTACKS = ["param_padding", "percent_encode", "tld_swap", "subdomain_to_path"]
N_BENIGN_SAMPLE = 5000

MODELS = {
    "base": (config.MODEL_FILE, config.MODEL_META),
    "defended": (config.MODELS_DIR / "lgbm_defended.txt", config.MODELS_DIR / "model_defended_meta.json"),
}


class Detector:
    """A model + its feature list + an optional phishing decision threshold."""

    def __init__(self, model_file, meta_file, use_threshold: bool = True):
        self.booster = lgb.Booster(model_file=str(model_file))
        self.meta = json.loads(meta_file.read_text())
        self.features = self.meta["features"]
        self.threshold = self.meta.get("phishing_threshold") if use_threshold else None

    def proba(self, urls: list[str], decode: bool = True) -> np.ndarray:
        X = features_for_urls(urls, decode=decode)[self.features].to_numpy()
        return self.booster.predict(X)

    def decide(self, probs: np.ndarray) -> np.ndarray:
        """argmax, except phishing wins whenever P(phishing) >= threshold."""
        pred = probs.argmax(axis=1)
        if self.threshold is not None:
            pred = np.where(probs[:, PHISHING_ID] >= self.threshold, PHISHING_ID, pred)
        return pred

    def predict(self, urls: list[str], decode: bool = True) -> np.ndarray:
        return self.decide(self.proba(urls, decode))


def load_seeds() -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = pd.read_parquet(config.CLEAN_PARQUET, columns=["url", "label", "split_group"])
    test = clean[clean.split_group == "test"]
    seeds = test[test.label.isin(TARGET_CLASSES)].reset_index(drop=True)
    benign = test[test.label == "benign"].sample(N_BENIGN_SAMPLE, random_state=config.SEED).reset_index(drop=True)
    return seeds, benign


def attack_table(seeds: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, attack) that applies. Deterministic."""
    rows = []
    for i, url in enumerate(seeds.url):
        for name in ALL_ATTACKS:
            adv = apply(name, url, config.SEED)
            if adv is not None and adv != url:
                rows.append((i, name, adv))
    return pd.DataFrame(rows, columns=["seed_idx", "attack", "adv_url"])


def vulnerable_features(det: Detector, originals: list[str], attacked: list[str], top: int = 5) -> dict:
    """Mean change in benign-class SHAP value per feature (attacked - original)."""
    if not originals:
        return {}
    explainer = shap.TreeExplainer(det.booster)

    def benign_shap(urls):
        sv = explainer.shap_values(features_for_urls(urls)[det.features].to_numpy())
        sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv
        return sv[:, :, BENIGN_ID]

    delta = (benign_shap(attacked) - benign_shap(originals)).mean(axis=0)
    s = pd.Series(delta, index=det.features).sort_values(ascending=False)
    return {k: round(float(v), 3) for k, v in s.head(top).items()}


def evaluate(det: Detector, seeds: pd.DataFrame, benign: pd.DataFrame, table: pd.DataFrame) -> dict:
    t0 = time.perf_counter()
    clean_pred = det.predict(seeds.url.tolist())
    seeds = seeds.assign(clean_detected=clean_pred != BENIGN_ID)
    adv_pred = det.predict(table.adv_url.tolist())
    table = table.assign(adv_detected=adv_pred != BENIGN_ID,
                         label=seeds.label.to_numpy()[table.seed_idx],
                         clean_detected=seeds.clean_detected.to_numpy()[table.seed_idx])

    out: dict = {"n_seeds": len(seeds), "n_adversarial_urls": len(table),
                 "clean_detection_rate": {c: round(float(seeds[seeds.label == c].clean_detected.mean()), 4)
                                          for c in TARGET_CLASSES}}
    per_attack = {}
    for name, grp in table.groupby("attack", sort=False):
        row = {"applicable": len(grp)}
        for c in TARGET_CLASSES:
            g = grp[grp.label == c]
            base = g[g.clean_detected]
            row[c] = {"applicable": len(g),
                      "detected_before": round(float(g.clean_detected.mean()), 4) if len(g) else None,
                      "detected_after": round(float(g.adv_detected.mean()), 4) if len(g) else None,
                      "evasion_rate": round(float((~base.adv_detected).mean()), 4) if len(base) else None,
                      "evasions": int((~base.adv_detected).sum())}
        per_attack[name] = row
    out["per_attack"] = per_attack

    # Best-of: an attacker who tries every attack on each detected seed.
    detected_seeds = seeds.index[seeds.clean_detected]
    evaded_any = table[table.clean_detected & ~table.adv_detected].groupby("seed_idx").size().index
    out["best_of"] = {c: round(float(np.isin(detected_seeds[seeds.label[detected_seeds] == c],
                                             evaded_any).mean()), 4) for c in TARGET_CLASSES}
    # Robust detection: share of ALL seeds that are detected AND stay detected
    # under every attack. Unlike evasion rate, the denominator is the same for
    # every model, so models can be compared directly.
    robust = seeds.clean_detected & ~seeds.index.isin(evaded_any)
    out["robust_detection_rate"] = {c: round(float(robust[seeds.label == c].mean()), 4)
                                    for c in TARGET_CLASSES}

    # Ablation: percent-encoding with decoding switched off.
    pe = table[(table.attack == "percent_encode") & table.clean_detected]
    no_decode = det.predict(pe.adv_url.tolist(), decode=False) == BENIGN_ID
    out["ablation_percent_encode_without_decoding"] = {
        "evasion_rate_with_decoding": round(float((~pe.adv_detected).mean()), 4),
        "evasion_rate_without_decoding": round(float(no_decode.mean()), 4)}

    # False-positive drift on benign URLs.
    fp = {"clean": round(float((det.predict(benign.url.tolist()) != BENIGN_ID).mean()), 4)}
    for name in BENIGN_FP_ATTACKS:
        adv = [apply(name, u, config.SEED) for u in benign.url]
        adv = [a for a in adv if a]
        fp[name] = round(float((det.predict(adv) != BENIGN_ID).mean()), 4)
    out["benign_false_positive_rate"] = fp

    # Vulnerable features (on up to 500 evasions per attack).
    evaded = table[table.clean_detected & ~table.adv_detected]
    out["vulnerable_features"] = {}
    for name, grp in evaded.groupby("attack", sort=False):
        g = grp.head(500)
        out["vulnerable_features"][name] = vulnerable_features(
            det, seeds.url.to_numpy()[g.seed_idx].tolist(), g.adv_url.tolist())

    out["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    return out


def print_report(name: str, r: dict) -> None:
    print(f"\n=== {name}: {r['n_seeds']:,} seed URLs, {r['n_adversarial_urls']:,} adversarial URLs ===")
    print("clean detection:", r["clean_detection_rate"])
    print(f"{'attack':<20}{'phish n':>8}{'evasion':>9}   {'malw n':>7}{'evasion':>9}")
    for a, row in r["per_attack"].items():
        p, m = row["phishing"], row["malware"]
        fmt = lambda v: f"{v:>8.1%}" if v is not None else f"{'-':>8}"
        print(f"{a:<20}{p['applicable']:>8,}{fmt(p['evasion_rate'])}   {m['applicable']:>7,}{fmt(m['evasion_rate'])}")
    print("best-of evasion:", r["best_of"])
    print("robust detection rate:", r["robust_detection_rate"])
    print("percent-encode ablation:", r["ablation_percent_encode_without_decoding"])
    print("benign false-positive rate:", r["benign_false_positive_rate"])
    for a, feats in r["vulnerable_features"].items():
        print(f"  {a:<19} -> {feats}")


def main(model: str, use_threshold: bool) -> dict:
    seeds, benign = load_seeds()
    table = attack_table(seeds)
    det = Detector(*MODELS[model], use_threshold=use_threshold)
    result = evaluate(det, seeds, benign, table)
    tag = model + ("" if use_threshold or det.meta.get("phishing_threshold") is None else "_nothreshold")
    (config.REPORTS_DIR / f"redteam_{tag}.json").write_text(json.dumps(result, indent=2))
    print_report(tag, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="base")
    parser.add_argument("--no-threshold", action="store_true")
    args = parser.parse_args()
    main(args.model, not args.no_threshold)
