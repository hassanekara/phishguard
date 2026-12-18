"""Guardrail tests for the LLM layer. No network calls: the validator and the
template are tested directly with hand-written outputs."""
import pytest

from src.llm_explainer import _evidence, _validate, template_explanation

ANALYSIS = {
    "canonical": "paypal.com.verify.example.com/login",
    "predicted_class": "phishing",
    "confidence": 0.62,
    "probabilities": {"benign": 0.35, "phishing": 0.62, "malware": 0.02, "defacement": 0.01},
    "top_features": [
        {"feature": "brand_outside_domain", "display_value": "yes", "shap": 0.9,
         "description": "A known brand name appears outside its real domain."},
        {"feature": "n_suspicious_keywords", "display_value": "1", "shap": 0.4,
         "description": "Count of words like login, verify."},
        {"feature": "tld_length", "display_value": "3", "shap": -0.2,
         "description": "Length of the top-level domain."},
    ],
}
ALLOWED = {"brand_outside_domain", "n_suspicious_keywords", "tld_length"}


def good_output():
    return {"summary": "The model classified this link as phishing, but it is uncertain.",
            "reasons": [{"feature": "brand_outside_domain", "explanation": "PayPal appears outside paypal.com."}],
            "limitations": "Only the address was analysed.", "recommended_action": "Do not log in."}


def test_valid_output_passes():
    _validate(good_output(), ANALYSIS, ALLOWED)


def test_invented_feature_is_rejected():
    out = good_output()
    out["reasons"].append({"feature": "domain_age_days", "explanation": "The domain is 2 days old."})
    with pytest.raises(ValueError, match="not in evidence"):
        _validate(out, ANALYSIS, ALLOWED)


def test_contradicting_the_classifier_is_rejected():
    out = good_output()
    out["summary"] = "This link looks safe."
    with pytest.raises(ValueError, match="prediction"):
        _validate(out, ANALYSIS, ALLOWED)


def test_evidence_contains_no_raw_shap_jargon_fields():
    ev = _evidence(ANALYSIS)
    assert set(ev) == {"url_as_analysed", "predicted_class", "confidence",
                       "all_class_probabilities", "decision_rule", "evidence"}
    assert all(e["name"] in ALLOWED for e in ev["evidence"])


def test_template_states_prediction_and_uncertainty():
    t = template_explanation(ANALYSIS)
    assert "phishing" in t["summary"] and "uncertain" in t["summary"]
    assert "not proof" in t["limitations"]
    _validate(t, ANALYSIS, ALLOWED)   # the fallback passes the same checks


def test_benign_with_high_phishing_risk_is_not_reassuring():
    risky = {**ANALYSIS, "predicted_class": "benign", "confidence": 0.55,
             "probabilities": {"benign": 0.55, "phishing": 0.44, "malware": 0.005, "defacement": 0.005}}
    t = template_explanation(risky)
    assert "44% probability of phishing" in t["summary"]
    assert "caution" in t["recommended_action"].lower()
