"""Lexical URL features.

One function, `extract_features`, turns a pandas DataFrame of canonicalized
URLs into a numeric feature table. It is used in three places:
  * offline, directly with pandas;
  * offline, wrapped in a Spark pandas_udf (src/spark_features.py);
  * online, for a single URL in the app (via `features_for_urls`).
Because all three call the same code, training and serving cannot drift apart.

Design rules
  * Features are computed on the CANONICAL URL (no scheme, no "www."),
    so the model cannot use the formatting artifacts found in Phase 1.
  * Vectorised pandas string methods wherever possible; a Python loop
    only for entropy, which has no vectorised equivalent.
  * No network access, no DNS, no WHOIS: strings only.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

from src.canonicalize import canonicalize, default_extractor, registered_domain

# --------------------------------------------------------------------------
# Word lists. Kept short and explicit so every entry can be justified.
# --------------------------------------------------------------------------
# Words phishing kits put in paths/hosts to look like a login or account flow.
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "logon", "verify", "verification", "account",
    "update", "secure", "security", "confirm", "banking", "password", "webscr",
    "suspend", "unlock", "billing", "invoice", "wallet", "recover",
]

# Frequently impersonated brands. Seeing one OUTSIDE its real registered
# domain (e.g. paypal.com.evil.example) is a classic phishing pattern.
BRANDS = {
    "paypal": "paypal.com", "apple": "apple.com", "icloud": "icloud.com",
    "microsoft": "microsoft.com", "office365": "office.com", "outlook": "live.com",
    "amazon": "amazon.com", "google": "google.com", "facebook": "facebook.com",
    "netflix": "netflix.com", "ebay": "ebay.com", "chase": "chase.com",
    "wellsfargo": "wellsfargo.com", "bankofamerica": "bankofamerica.com",
    "dropbox": "dropbox.com", "docusign": "docusign.com", "battle.net": "battle.net",
    "instagram": "instagram.com", "whatsapp": "whatsapp.com", "dhl": "dhl.com",
}

# TLDs that public abuse reports repeatedly list as over-represented in
# malicious registrations (cheap or formerly free). This is a prior, not
# proof: SHAP will show whether the model actually relies on it, and the
# Red Team phase tests how easily an attacker can avoid it.
SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "online", "site",
    "work", "buzz", "icu", "info", "live", "click", "link", "rest", "fit", "cn", "ru",
}

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bitly.com", "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc",
}

# Executable / archive / script extensions typical of malware delivery URLs.
EXECUTABLE_EXTENSIONS = (".exe", ".scr", ".bat", ".msi", ".apk", ".jar", ".dll",
                         ".bin", ".sh", ".vbs", ".ps1", ".zip", ".rar", ".7z")


# --------------------------------------------------------------------------
# Feature catalogue: name -> why it is useful. The order is the column order
# the model sees. The descriptions are reused by the app and the LLM layer.
# --------------------------------------------------------------------------
FEATURES: dict[str, str] = {
    # Size
    "url_length": "Total length. Phishing and malware URLs are often long, to hide the real host or carry encoded data.",
    "host_length": "Length of the host. Generated or deceptive hosts (brand + random words) tend to be long.",
    "path_length": "Length of the path. Deep, long paths are common in compromised sites hosting kits.",
    "query_length": "Length of the query string. Long queries can carry redirects or tracking/encoded payloads.",
    # Character composition
    "n_dots": "Number of dots. Many dots usually means many subdomains, e.g. paypal.com.secure.evil.example.",
    "n_hyphens": "Number of hyphens. Common in deceptive hosts like secure-paypal-login.example.",
    "n_underscores": "Number of underscores.",
    "n_slashes": "Number of slashes, i.e. path depth plus embedded URLs.",
    "n_digits": "Number of digits. Random-looking and generated URLs contain many digits.",
    "digit_ratio": "Share of characters that are digits; normalises n_digits by length.",
    "n_special_chars": "Characters other than letters, digits, '.', '/', '-'. Encodings and obfuscation raise this.",
    "n_at": "Number of '@'. In a URL, text before '@' is ignored by the browser: a classic deception trick.",
    "n_equals": "Number of '='; roughly the number of query values.",
    "n_ampersands": "Number of '&'; separates query parameters.",
    "n_percent": "Remaining '%' after decoding; leftover encoding is unusual in normal links.",
    "n_tilde": "Number of '~'; marks personal pages on shared hosting.",
    # Host structure
    "n_host_labels": "Number of dot-separated parts of the host (subdomain depth).",
    "n_subdomain_labels": "Host parts in front of the registered domain. Attackers stack subdomains to show a brand first.",
    "host_n_digits": "Digits in the host. Legitimate brand hosts rarely contain many digits.",
    "host_n_hyphens": "Hyphens in the host.",
    "longest_host_label": "Longest single host part. Very long labels suggest generated domains.",
    "host_entropy": "Shannon entropy of the host. Randomly generated hosts have high entropy.",
    "is_ip_host": "Host is a raw IP address. Legitimate sites almost always use a domain name.",
    "is_punycode": "Host uses punycode (xn--), which can hide look-alike Unicode characters.",
    "has_non_ascii": "URL contains non-ASCII characters (possible homoglyphs).",
    "tld_length": "Length of the top-level domain.",
    "suspicious_tld": "TLD is on a list of TLDs over-represented in abuse reports.",
    "is_shortener": "Host is a known URL shortener, which hides the real destination.",
    # Path and query structure
    "n_path_segments": "Number of path parts.",
    "longest_path_token": "Longest path part. Long random tokens are typical of kits and malware drops.",
    "has_executable_ext": "Path ends with an executable or archive extension (.exe, .apk, .zip, ...).",
    "has_php": "Path contains '.php'. Very common in compromised CMS sites and phishing kits.",
    "n_query_params": "Number of query parameters.",
    "has_embedded_url": "Another URL ('http' or 'www.') appears inside the path or query: a redirect pattern.",
    "has_double_slash_path": "'//' inside the path, often a sign of an embedded redirect.",
    # Semantics
    "n_suspicious_keywords": "Count of words like login, verify, account, secure.",
    "brand_outside_domain": "A known brand name appears in the URL but the registered domain is not that brand's.",
    "brand_in_subdomain": "A known brand name appears in the subdomain part of the host.",
    # Obfuscation signals from canonicalization
    "had_userinfo": "URL contains a user@ section before the host.",
    "had_port": "URL specifies an explicit port, unusual for normal websites.",
    "decode_rounds": "How many rounds of percent-decoding changed the URL (double encoding hides keywords).",
    # Randomness
    "url_entropy": "Shannon entropy of the whole canonical URL.",
    # --- Added in Phase 5 (Red Team defence) -------------------------------
    # Same signals as above, but computed after undoing look-alike character
    # swaps ("l0g1n" -> "login", "p4ypal" -> "paypal").
    "n_suspicious_keywords_norm": "Suspicious keywords counted after undoing look-alike digit/symbol swaps (l0g1n -> login).",
    "brand_outside_domain_norm": "Brand name outside its real domain, after undoing look-alike swaps (p4ypa1 -> paypal).",
}
FEATURE_NAMES = list(FEATURES)

# The original 42 features (Phase 2). Each trained model stores the list it
# uses in its meta file, so adding features never silently breaks an old model.
BASE_FEATURE_NAMES = FEATURE_NAMES[:42]
ROBUST_FEATURE_NAMES = FEATURE_NAMES

# Undo common look-alike substitutions. "1" is ambiguous (i or l), so text is
# normalised twice and the larger count is kept.
_LEET_I = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_LEET_L = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})

# Columns `extract_features` needs as input (produced by canonicalize + registered_domain).
INPUT_COLUMNS = ["canonical", "host", "path", "query", "registered_domain",
                 "is_ip_host", "is_punycode", "has_non_ascii",
                 "had_userinfo", "had_port", "decode_rounds"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


def _keyword_count(series: pd.Series, words: list[str]) -> pd.Series:
    total = pd.Series(0, index=series.index, dtype="int32")
    for word in words:
        total += series.str.count(word, flags=0).astype("int32")
    return total


def _brand_features(host: pd.Series, canonical: pd.Series, reg_domain: pd.Series):
    """Two brand signals, looped over the 20 brands (vectorised per brand)."""
    outside = pd.Series(False, index=host.index)
    in_sub = pd.Series(False, index=host.index)
    # Subdomain = host minus the ".registered_domain" suffix ("" if none).
    subdomain = pd.Series(
        [h[: len(h) - len(r) - 1] if len(h) > len(r) and h.endswith("." + r) else ""
         for h, r in zip(host, reg_domain)],
        index=host.index, dtype="object")
    for brand, real_domain in BRANDS.items():
        mentioned = canonical.str.contains(brand, regex=False)
        not_real = reg_domain != real_domain
        outside |= mentioned & not_real
        in_sub |= subdomain.str.contains(brand, regex=False) & not_real
    return outside, in_sub


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def extract_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute all features. `frame` must contain INPUT_COLUMNS.

    Returns a DataFrame with exactly FEATURE_NAMES as columns, float64,
    same index as the input.
    """
    missing = set(INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"extract_features: missing input columns {sorted(missing)}")

    url = frame["canonical"].fillna("").astype(str)
    host = frame["host"].fillna("").astype(str)
    path = frame["path"].fillna("").astype(str)
    query = frame["query"].fillna("").astype(str)
    reg = frame["registered_domain"].fillna("").astype(str)
    url_lower = url.str.lower()

    f = pd.DataFrame(index=frame.index)

    # Size
    f["url_length"] = url.str.len()
    f["host_length"] = host.str.len()
    f["path_length"] = path.str.len()
    f["query_length"] = query.str.len()

    # Character composition
    f["n_dots"] = url.str.count(r"\.")
    f["n_hyphens"] = url.str.count("-")
    f["n_underscores"] = url.str.count("_")
    f["n_slashes"] = url.str.count("/")
    f["n_digits"] = url.str.count(r"\d")
    f["digit_ratio"] = (f["n_digits"] / f["url_length"].replace(0, np.nan)).fillna(0.0)
    f["n_special_chars"] = url.str.count(r"[^A-Za-z0-9./\-]")
    f["n_at"] = url.str.count("@")
    f["n_equals"] = url.str.count("=")
    f["n_ampersands"] = url.str.count("&")
    f["n_percent"] = url.str.count("%")
    f["n_tilde"] = url.str.count("~")

    # Host structure
    host_labels = host.str.split(".")
    f["n_host_labels"] = host_labels.str.len().where(host != "", 0)
    reg_labels = reg.str.count(r"\.") + 1
    f["n_subdomain_labels"] = (f["n_host_labels"] - reg_labels).clip(lower=0)
    f["host_n_digits"] = host.str.count(r"\d")
    f["host_n_hyphens"] = host.str.count("-")
    f["longest_host_label"] = host_labels.map(lambda parts: max((len(p) for p in parts), default=0))
    f["host_entropy"] = host.map(_entropy)
    f["is_ip_host"] = frame["is_ip_host"].astype(bool)
    f["is_punycode"] = frame["is_punycode"].astype(bool)
    f["has_non_ascii"] = frame["has_non_ascii"].astype(bool)
    tld = host.str.rsplit(".", n=1).str[-1].where(~f["is_ip_host"], "")
    f["tld_length"] = tld.str.len()
    f["suspicious_tld"] = tld.isin(SUSPICIOUS_TLDS)
    f["is_shortener"] = host.isin(URL_SHORTENERS)

    # Path and query structure
    segments = path.str.strip("/").str.split("/")
    f["n_path_segments"] = segments.str.len().where(path.str.strip("/") != "", 0)
    f["longest_path_token"] = path.str.split(r"[/\-_.=&?]", regex=True).map(
        lambda parts: max((len(p) for p in parts), default=0))
    path_lower = path.str.lower()
    f["has_executable_ext"] = path_lower.str.endswith(EXECUTABLE_EXTENSIONS)
    f["has_php"] = path_lower.str.contains(".php", regex=False)
    f["n_query_params"] = query.str.split("&").str.len().where(query != "", 0)
    rest = (path + "?" + query).str.lower()
    f["has_embedded_url"] = rest.str.contains(r"https?:|www\.", regex=True)
    f["has_double_slash_path"] = path.str.contains("//", regex=False)

    # Semantics
    f["n_suspicious_keywords"] = _keyword_count(url_lower, SUSPICIOUS_KEYWORDS)
    f["brand_outside_domain"], f["brand_in_subdomain"] = _brand_features(host, url_lower, reg)

    # Obfuscation signals
    f["had_userinfo"] = frame["had_userinfo"].astype(bool)
    f["had_port"] = frame["had_port"].astype(bool)
    f["decode_rounds"] = frame["decode_rounds"]

    # Randomness
    f["url_entropy"] = url.map(_entropy)

    # Look-alike-robust versions (Phase 5 defence)
    norm_i = url_lower.map(lambda s: s.translate(_LEET_I))
    norm_l = url_lower.map(lambda s: s.translate(_LEET_L))
    f["n_suspicious_keywords_norm"] = np.maximum(_keyword_count(norm_i, SUSPICIOUS_KEYWORDS),
                                                 _keyword_count(norm_l, SUSPICIOUS_KEYWORDS))
    out_i, _ = _brand_features(host, norm_i, reg)
    out_l, _ = _brand_features(host, norm_l, reg)
    f["brand_outside_domain_norm"] = out_i | out_l

    return f[FEATURE_NAMES].astype("float64")


def prepare_frame(raw_urls: list[str], decode: bool = True) -> pd.DataFrame:
    """Raw URL strings -> DataFrame with INPUT_COLUMNS (used online)."""
    extractor = default_extractor()
    rows = []
    for raw in raw_urls:
        c = canonicalize(raw, decode=decode).to_dict()
        c["registered_domain"] = registered_domain(c["host"], extractor) or c["canonical"]
        rows.append(c)
    return pd.DataFrame(rows)


def features_for_urls(raw_urls: list[str], decode: bool = True) -> pd.DataFrame:
    """Raw URL strings -> feature table. This is what the app calls."""
    return extract_features(prepare_frame(raw_urls, decode=decode))
