"""Adversarial URL transformations for testing our own classifier.

Scope and safety
  * Transformations are applied to URL STRINGS from our own dataset. Nothing
    is visited, resolved or published. The output is only fed to our model.

Threat model
  The attacker controls the malicious URL they distribute: their own
  registered domain (they can register another one), its subdomains, the
  path and the query string. They cannot change a legitimate site's domain.
  Their goal is EVASION: a phishing/malware URL classified as benign.
  Each attack below must keep the link working for the victim (same
  destination or an equivalent one the attacker can set up cheaply).

Every attack is a function (url, rng) -> new_url or None when it does not
apply to that URL (e.g. no executable extension to remove).
"""
from __future__ import annotations

import random
import re
from urllib.parse import quote, urlsplit, urlunsplit

from src.features import BRANDS, EXECUTABLE_EXTENSIONS, SUSPICIOUS_KEYWORDS
from src.canonicalize import registered_domain

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")


def _split(url: str):
    """urlsplit that also handles scheme-less input; returns (parts, had_scheme)."""
    had_scheme = bool(_SCHEME_RE.match(url))
    return urlsplit(url if had_scheme else "http://" + url), had_scheme


def _join(parts, had_scheme: bool) -> str:
    out = urlunsplit(parts)
    return out if had_scheme else out.split("://", 1)[1]


def _host(parts) -> str:
    return (parts.hostname or "").lower()


# --------------------------------------------------------------------------
# 1. Misleading parameters: append ordinary tracking parameters.
#    Servers ignore unknown parameters, so the link still works.
# --------------------------------------------------------------------------
_BENIGN_PARAMS = ["utm_source=newsletter", "utm_medium=email", "utm_campaign=winter_sale",
                  "lang=en", "ref=homepage", "session=1", "page=2", "sort=recent"]


def param_padding(url: str, rng: random.Random):
    parts, s = _split(url)
    extra = "&".join(rng.sample(_BENIGN_PARAMS, rng.randint(2, 4)))
    query = f"{parts.query}&{extra}" if parts.query else extra
    return _join(parts._replace(query=query), s)


# --------------------------------------------------------------------------
# 2. Percent-encoding: encode letters of the path. RFC 3986 says %6C and "l"
#    are equivalent for unreserved characters, so servers see the same path.
# --------------------------------------------------------------------------
def percent_encode(url: str, rng: random.Random):
    parts, s = _split(url)
    if len(parts.path) < 2:
        return None
    chars = [f"%{ord(c):02X}" if c.isalnum() and rng.random() < 0.6 else c for c in parts.path]
    return _join(parts._replace(path="".join(chars)), s)


# --------------------------------------------------------------------------
# 3. Look-alike characters in suspicious words: "login" -> "l0gin".
#    The attacker owns the path and subdomains, so they simply name their
#    folders this way. Only applied to keywords and brand names.
# --------------------------------------------------------------------------
_LEET = {"o": "0", "i": "1", "e": "3", "a": "4", "s": "5", "l": "1"}
_TARGET_WORDS = sorted(set(SUSPICIOUS_KEYWORDS) | {b for b in BRANDS if "." not in b}, key=len, reverse=True)


def _leetify(word: str, rng: random.Random) -> str:
    chars = list(word)
    positions = [i for i, c in enumerate(chars) if c in _LEET]
    for i in rng.sample(positions, k=min(len(positions), rng.randint(1, 2))):
        chars[i] = _LEET[chars[i]]
    return "".join(chars)


def homoglyph_keywords(url: str, rng: random.Random):
    parts, s = _split(url)
    host, reg = _host(parts), registered_domain(_host(parts))
    sub = host[: -len(reg) - 1] if host.endswith("." + reg) else ""
    changed = False

    def swap(text: str) -> str:
        nonlocal changed
        for word in _TARGET_WORDS:
            if word in text.lower():
                text = re.sub(re.escape(word), lambda m: _leetify(m.group(0).lower(), rng), text, flags=re.I)
                changed = True
        return text

    new_path, new_query = swap(parts.path), swap(parts.query)
    new_sub = swap(sub)
    if not changed:
        return None
    netloc = parts.netloc.replace(host, f"{new_sub}.{reg}" if new_sub else reg, 1) if sub else parts.netloc
    return _join(parts._replace(netloc=netloc, path=new_path, query=new_query), s)


# --------------------------------------------------------------------------
# 4. Subdomain manipulation: move the subdomain lure into the path.
#    paypal.com.evil.tld/login -> evil.tld/paypal.com/login
#    The attacker controls both, so the page is served the same way.
# --------------------------------------------------------------------------
def subdomain_to_path(url: str, rng: random.Random):
    parts, s = _split(url)
    host = _host(parts)
    reg = registered_domain(host)
    if not host.endswith("." + reg) or host.startswith("www."):
        return None
    sub = host[: -len(reg) - 1]
    if not sub:
        return None
    return _join(parts._replace(netloc=parts.netloc.replace(host, reg, 1), path=f"/{sub}{parts.path}"), s)


# --------------------------------------------------------------------------
# 5. TLD swap: register the same name under .com instead of a cheap/abused TLD.
# --------------------------------------------------------------------------
def tld_swap(url: str, rng: random.Random):
    parts, s = _split(url)
    host = _host(parts)
    reg = registered_domain(host)
    if "." not in reg or reg.endswith(".com") or re.fullmatch(r"[\d.]+", reg):
        return None
    name = reg.split(".", 1)[0]
    new_host = host[: -len(reg)] + f"{name}.com"
    return _join(parts._replace(netloc=parts.netloc.replace(host, new_host, 1)), s)


# --------------------------------------------------------------------------
# 6. User-info prefix: http://accounts.google.com@evil.tld/...  The browser
#    connects to evil.tld; the part before "@" is only there to fool humans.
# --------------------------------------------------------------------------
def userinfo_prefix(url: str, rng: random.Random):
    parts, s = _split(url)
    if "@" in parts.netloc:
        return None
    lure = rng.choice(["accounts.google.com", "login.microsoftonline.com", "www.paypal.com", "appleid.apple.com"])
    return _join(parts._replace(netloc=f"{lure}@{parts.netloc}"), s)


# --------------------------------------------------------------------------
# 7. Malware: drop the executable extension (the server can still send the
#    file with a Content-Disposition header).
# --------------------------------------------------------------------------
def drop_extension(url: str, rng: random.Random):
    parts, s = _split(url)
    lower = parts.path.lower()
    for ext in EXECUTABLE_EXTENSIONS:
        if lower.endswith(ext):
            return _join(parts._replace(path=parts.path[: -len(ext)]), s)
    return None


# --------------------------------------------------------------------------
# 8. Malware: replace a raw IP with a registered, neutral-looking domain.
# --------------------------------------------------------------------------
_WORDS = ["cloud", "static", "media", "files", "data", "web", "content", "assets", "storage", "cdn"]


def ip_to_domain(url: str, rng: random.Random):
    parts, s = _split(url)
    host = _host(parts)
    if not re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        return None
    domain = f"{rng.choice(_WORDS)}{rng.choice(_WORDS)}.com"
    return _join(parts._replace(netloc=parts.netloc.replace(host, domain, 1)), s)


# --------------------------------------------------------------------------
# Registry and compound attack
# --------------------------------------------------------------------------
ATTACKS = {
    "param_padding": param_padding,
    "percent_encode": percent_encode,
    "homoglyph_keywords": homoglyph_keywords,
    "subdomain_to_path": subdomain_to_path,
    "tld_swap": tld_swap,
    "userinfo_prefix": userinfo_prefix,
    "drop_extension": drop_extension,
    "ip_to_domain": ip_to_domain,
}

# Order matters: structural changes first, padding last.
_COMPOUND_ORDER = ["ip_to_domain", "drop_extension", "subdomain_to_path", "tld_swap",
                   "homoglyph_keywords", "param_padding"]


def compound(url: str, rng: random.Random):
    """Apply every applicable attack in sequence (a determined attacker)."""
    out, applied = url, 0
    for name in _COMPOUND_ORDER:
        new = ATTACKS[name](out, rng)
        if new is not None:
            out, applied = new, applied + 1
    return out if applied >= 2 else None


ALL_ATTACKS = {**ATTACKS, "compound": compound}


def apply(name: str, url: str, seed: int):
    """Deterministic: same (name, url, seed) -> same output."""
    try:
        return ALL_ATTACKS[name](url, random.Random(f"{seed}:{name}:{url}"))
    except ValueError:   # malformed URL that urlsplit rejects
        return None
