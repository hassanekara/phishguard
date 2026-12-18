"""Single-URL analysis: prediction, confidence and SHAP explanation.

This is the one entry point the app (and the Red Team scripts) use:

    from src.predict import URLAnalyzer
    analyzer = URLAnalyzer()
    result = analyzer.analyze("http://paypal.com.verify.example.com/login")

Nothing here fetches the URL. Analysis is purely on the string.

About SHAP values here
  LightGBM multiclass predicts one raw score per class, then applies softmax.
  TreeExplainer splits each class's raw score into:
      base value (average score) + one contribution per feature.
  A positive SHAP value for the phishing class means "this feature pushed the
  model towards phishing" for THIS URL. Values are in log-odds units, so they
  add up exactly to the raw score; they are not probabilities.
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import shap

from src import config
from src.features import FEATURE_NAMES as ALL_FEATURES, FEATURES, extract_features, prepare_frame

BINARY_FEATURES = {
    "is_ip_host", "is_punycode", "has_non_ascii", "suspicious_tld", "is_shortener",
    "has_executable_ext", "has_php", "has_embedded_url", "has_double_slash_path",
    "brand_outside_domain", "brand_in_subdomain", "had_userinfo", "had_port",
    "brand_outside_domain_norm",
}


def format_value(name: str, value: float) -> str:
    if name in BINARY_FEATURES:
        return "yes" if value >= 0.5 else "no"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


class URLAnalyzer:
    def __init__(self, model_file=None, meta_file=None):
        model_file = model_file or config.MODEL_FILE
        meta_file = meta_file or config.MODEL_META
        if not model_file.exists():
            raise FileNotFoundError("No trained model. Run `python -m src.train` first.")
        self.booster = lgb.Booster(model_file=str(model_file))
        self.meta = json.loads(meta_file.read_text())
        # Each model declares the features it was trained on.
        self.features = self.meta["features"]
        missing = set(self.features) - set(ALL_FEATURES)
        if missing:
            raise RuntimeError(f"Model uses unknown features {missing}. Re-run src.train.")
        self.classes = self.meta["classes"]
        # Optional rule from Phase 5: phishing wins when P(phishing) >= threshold.
        self.phishing_threshold = self.meta.get("phishing_threshold")
        self.explainer = shap.TreeExplainer(self.booster)

    # ------------------------------------------------------------------
    def shap_values(self, X: np.ndarray) -> np.ndarray:
        """Return SHAP values shaped (n_rows, n_features, n_classes)."""
        values = self.explainer.shap_values(X)
        if isinstance(values, list):                 # older SHAP: list per class
            values = np.stack(values, axis=-1)
        if values.ndim == 2:                         # single-output safety net
            values = values[..., None]
        return values

    def _contributions(self, row_values: np.ndarray, row_shap: np.ndarray, class_idx: int):
        items = [
            {
                "feature": name,
                "value": float(row_values[i]),
                "display_value": format_value(name, row_values[i]),
                "shap": float(row_shap[i, class_idx]),
                "description": FEATURES[name],
            }
            for i, name in enumerate(self.features)
        ]
        return sorted(items, key=lambda d: abs(d["shap"]), reverse=True)

    # ------------------------------------------------------------------
    def analyze(self, url: str, top_k: int = 8) -> dict:
        t0 = time.perf_counter()
        frame = prepare_frame([url])
        X = extract_features(frame)[self.features].to_numpy()
        probs = self.booster.predict(X)[0]
        phishing_idx = self.classes.index("phishing")
        pred_idx = int(probs.argmax())
        decision_rule = "highest probability"
        if (self.phishing_threshold is not None and pred_idx != phishing_idx
                and probs[phishing_idx] >= self.phishing_threshold):
            pred_idx = phishing_idx
            decision_rule = f"phishing threshold (P(phishing) >= {self.phishing_threshold})"
        sv = self.shap_values(X)[0]                  # (n_features, n_classes)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        predicted = self._contributions(X[0], sv, pred_idx)
        phishing = self._contributions(X[0], sv, phishing_idx)

        expected = np.atleast_1d(self.explainer.expected_value)
        return {
            "url": url,
            "canonical": frame.loc[0, "canonical"],
            "registered_domain": frame.loc[0, "registered_domain"],
            "predicted_class": self.classes[pred_idx],
            "confidence": float(probs[pred_idx]),
            "decision_rule": decision_rule,
            "probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
            # Top features by |SHAP| for the predicted class.
            "top_features": predicted[:top_k],
            # Features pushing towards / away from phishing, whatever the prediction.
            "phishing_increasing": [d for d in phishing if d["shap"] > 0][:5],
            "phishing_decreasing": [d for d in phishing if d["shap"] < 0][:5],
            "base_value_predicted_class": float(expected[pred_idx]),
            "analysis_ms": round(elapsed_ms, 1),
        }

    # ------------------------------------------------------------------
    def decide(self, probs: np.ndarray) -> np.ndarray:
        """Class ids for a (n, classes) probability matrix, applying the phishing threshold."""
        pred = probs.argmax(axis=1)
        if self.phishing_threshold is not None:
            p_idx = self.classes.index("phishing")
            pred = np.where(probs[:, p_idx] >= self.phishing_threshold, p_idx, pred)
        return pred

    def predict_batch(self, urls: list[str]):
        """Vectorised verdicts for many URLs (no SHAP). Returns a DataFrame."""
        import pandas as pd
        urls = [u.strip() for u in urls if u and u.strip()]
        if not urls:
            return pd.DataFrame(columns=["url", "canonical", "registered_domain", "verdict", "confidence",
                                         *[f"p_{c}" for c in self.classes]])
        frame = prepare_frame(urls)
        probs = self.booster.predict(extract_features(frame)[self.features].to_numpy())
        pred = self.decide(probs)
        out = pd.DataFrame({"url": urls, "canonical": frame["canonical"].to_numpy(),
                            "registered_domain": frame["registered_domain"].to_numpy(),
                            "verdict": [self.classes[i] for i in pred],
                            "confidence": probs[np.arange(len(pred)), pred]})
        for i, c in enumerate(self.classes):
            out[f"p_{c}"] = probs[:, i]
        return out

    def shap_detail(self, url: str) -> dict:
        """Full SHAP decomposition of one URL, for every feature and every class.

        For class k:  raw_score[k] = expected[k] + sum(shap[:, k])  (log-odds, exact).
        """
        frame = prepare_frame([url])
        X = extract_features(frame)[self.features].to_numpy()
        sv = self.shap_values(X)[0]
        return {
            "features": list(self.features),
            "values": X[0].tolist(),
            "display": [format_value(n, v) for n, v in zip(self.features, X[0])],
            "descriptions": [FEATURES[n] for n in self.features],
            "shap": sv.tolist(),
            "expected": np.atleast_1d(self.explainer.expected_value).tolist(),
            "raw_score": self.booster.predict(X, raw_score=True)[0].tolist(),
            "probabilities": dict(zip(self.classes, self.booster.predict(X)[0].tolist())),
        }
