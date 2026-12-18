"""Phase 4: turn a SHAP explanation into plain language with an LLM.

Guardrails (each one is enforced in code, not only asked for in the prompt)
  1. The LLM only receives structured evidence: the predicted class, the
     probabilities, and the top SHAP features with their values. It never
     sees anything it could "look up", and nothing fetches the URL.
  2. Structured output: the response must match a JSON schema whose
     `feature` field is an enum of exactly the features we sent. The model
     cannot cite a feature that isn't in the evidence.
  3. After parsing, we check the explanation names the classifier's
     predicted class. If anything fails (no credentials, network error,
     refusal, schema/validation failure) we fall back to a deterministic
     template built from the same evidence. The app always gets an answer.
  4. The LLM never decides the class. The prediction shown to the user
     always comes from the classifier.

Credentials: the Anthropic SDK reads ANTHROPIC_API_KEY (or an `ant auth login`
profile). Without them, the template is used.
"""
from __future__ import annotations

import json
import os

from dotenv import load_dotenv

from src import config

load_dotenv(config.ROOT / ".env")

MODEL = "claude-opus-5-5"
MAX_EVIDENCE_FEATURES = 6

SYSTEM_PROMPT = """You explain the output of a URL classification model to a non-expert user \
(for example an employee who received a link).

The classifier looks ONLY at the text of the URL. It never visited the page, \
never checked domain reputation, and never saw the page content.

Rules:
- The classifier's prediction is final. Restate it; never contradict it, upgrade it or downgrade it.
- Use only the evidence provided. Do not invent facts about the domain, its owner, its age \
or its reputation, even if you recognise the name.
- Lexical features are suspicious indicators, not proof. Never say a URL "is" malicious \
or "has been confirmed" malicious; say the model "classified" it or found indicators.
- When confidence is below 70%, say clearly that the model is uncertain.
- If decision_rule mentions a phishing threshold, explain that the URL was flagged because its \
phishing probability passed a deliberately low alert threshold, even if another class is more likely.
- If the prediction is benign but another class has 30% probability or more, say so and \
advise caution instead of reassurance.
- Plain language, short sentences, no jargon such as "SHAP", "log-odds" or "feature".
- Each reason must refer to one of the evidence items by its exact name."""


def _evidence(analysis: dict) -> dict:
    """The only information the LLM is allowed to see."""
    def item(d):
        return {"name": d["feature"], "value": d["display_value"],
                "meaning": d["description"],
                "effect": "pushed towards this result" if d["shap"] > 0 else "pushed away from this result",
                "strength": round(abs(d["shap"]), 2)}

    return {
        "url_as_analysed": analysis["canonical"],
        "predicted_class": analysis["predicted_class"],
        "confidence": round(analysis["confidence"], 3),
        "all_class_probabilities": {k: round(v, 3) for k, v in analysis["probabilities"].items()},
        "decision_rule": analysis.get("decision_rule", "highest probability"),
        "evidence": [item(d) for d in analysis["top_features"][:MAX_EVIDENCE_FEATURES]],
    }


def _schema(feature_names: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "reasons": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "feature": {"type": "string", "enum": feature_names},
                        "explanation": {"type": "string"},
                    },
                    "required": ["feature", "explanation"],
                    "additionalProperties": False,
                },
            },
            "limitations": {"type": "string"},
            "recommended_action": {"type": "string"},
        },
        "required": ["summary", "reasons", "limitations", "recommended_action"],
        "additionalProperties": False,
    }


# --------------------------------------------------------------------------
# Deterministic fallback
# --------------------------------------------------------------------------
ACTIONS = {
    "benign": "No strong warning signs in the address. Stay careful with login or payment requests.",
    "phishing": "Do not enter passwords or personal details on this page. Report the link to your security team.",
    "malware": "Do not download or open files from this link. Report it to your security team.",
    "defacement": "The address looks like a page of a possibly compromised website. Avoid interacting with it.",
}


def template_explanation(analysis: dict) -> dict:
    ev = _evidence(analysis)
    cls, conf = ev["predicted_class"], ev["confidence"]
    certainty = "fairly confident" if conf >= 0.7 else "uncertain"
    reasons = [
        {"feature": e["name"],
         "explanation": f"{e['meaning']} Here: {e['value']} ({e['effect']})."}
        for e in ev["evidence"][:4]
    ]
    summary = f"The model classified this URL as {cls} with {conf:.0%} confidence; it is {certainty}."
    if analysis.get("decision_rule", "highest probability") != "highest probability":
        summary += (" It was flagged because the phishing probability passed the alert threshold, "
                    "which is set low on purpose so fewer phishing links slip through.")
    action = ACTIONS.get(cls, "")
    risk_class, risk = _highest_malicious(ev)
    if cls == "benign" and risk >= RISK_WARNING:
        summary += f" However, it gives a {risk:.0%} probability of {risk_class}."
        action = (f"Treat with caution: the {risk_class} probability is high. "
                  "Do not enter credentials or download files from this link without checking it.")
    return {
        "summary": summary,
        "reasons": reasons,
        "limitations": "This is based only on the text of the address. The page itself was not visited, "
                       "so these are warning signs, not proof.",
        "recommended_action": action,
    }


# A benign prediction where a malicious class still has this much probability
# is flagged to the user instead of being presented as reassuring.
RISK_WARNING = 0.30


def _highest_malicious(ev: dict) -> tuple[str, float]:
    probs = {k: v for k, v in ev["all_class_probabilities"].items() if k != "benign"}
    name = max(probs, key=probs.get)
    return name, probs[name]


# --------------------------------------------------------------------------
# LLM path
# --------------------------------------------------------------------------
def _validate(result: dict, analysis: dict, allowed: set[str]) -> None:
    if not result.get("reasons"):
        raise ValueError("no reasons returned")
    unknown = {r["feature"] for r in result["reasons"]} - allowed
    if unknown:
        raise ValueError(f"cited features not in evidence: {unknown}")
    if analysis["predicted_class"] not in result["summary"].lower():
        raise ValueError("summary does not state the classifier's prediction")


def explain(analysis: dict, timeout_s: float = 30.0) -> dict:
    """Return {"source": "llm"|"template", "explanation": {...}, "error": str|None}."""
    try:
        import anthropic
    except ImportError as exc:
        return {"source": "template", "explanation": template_explanation(analysis), "error": str(exc)}

    ev = _evidence(analysis)
    allowed = [e["name"] for e in ev["evidence"]]
    try:
        client = anthropic.Anthropic(timeout=timeout_s, max_retries=1)
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            # Low effort: a short, factual rewrite, and the demo needs speed.
            output_config={"effort": "low",
                           "format": {"type": "json_schema", "schema": _schema(allowed)}},
            # Re-run on another model if a safety classifier declines
            # (security topics can trigger them).
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content":
                       "Explain this classification to the user.\n\n" + json.dumps(ev, indent=2)}],
        )
        if response.stop_reason == "refusal":
            raise ValueError("model declined the request")
        text = next(b.text for b in response.content if b.type == "text")
        result = json.loads(text)
        _validate(result, analysis, set(allowed))
        return {"source": "llm", "explanation": result, "error": None}
    except anthropic.AuthenticationError:
        error = "no valid Anthropic credentials (set ANTHROPIC_API_KEY in .env)"
    except anthropic.APIConnectionError:
        error = "could not reach the Anthropic API"
    except anthropic.APIStatusError as exc:
        error = f"API error {exc.status_code}: {exc.message}"
    except (ValueError, StopIteration, json.JSONDecodeError, KeyError) as exc:
        error = f"LLM output rejected: {exc}"
    except TypeError as exc:  # the SDK raises this when no credentials exist at all
        error = ("no Anthropic credentials found (set ANTHROPIC_API_KEY in .env)"
                 if "authentication" in str(exc).lower() else f"TypeError: {exc}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {"source": "template", "explanation": template_explanation(analysis), "error": error}


def credentials_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
