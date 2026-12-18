"""URL canonicalization.

Why this module exists
----------------------
The dataset merges several sources that format URLs differently: some
rows start with "http://", some with "www.", some with neither. If we
compute features on raw strings, the model can learn *which source a URL
came from* instead of *what makes it malicious*. Canonicalizing first
removes those formatting differences.

The same function is used offline (training data) and online (the app),
so there is no train/serve skew. It is also our first Red Team defence:
it undoes cheap obfuscations such as repeated percent-encoding.

Standard library only, so it is fast and has no hidden network calls.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, asdict
from urllib.parse import unquote, urlsplit

# Matches an explicit scheme like "http://", "https://", "ftp://".
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_MAX_DECODE_ROUNDS = 3


@dataclass(frozen=True)
class CanonicalURL:
    canonical: str        # host + path + query, normalised; used as dedup key
    host: str             # lowercase host, no port, no userinfo, no "www."
    path: str
    query: str
    had_scheme: bool      # formatting signal: kept for the audit, NOT a model feature
    had_www: bool         # same
    had_userinfo: bool    # "user@host" trick, e.g. http://paypal.com@evil.example
    had_port: bool
    had_fragment: bool
    decode_rounds: int    # how many percent-decoding passes changed the string
    is_ip_host: bool
    is_punycode: bool     # host contains an "xn--" label (internationalised domain)
    has_non_ascii: bool
    parse_error: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _decode_repeatedly(text: str) -> tuple[str, int]:
    """Percent-decode until the string stops changing (max 3 rounds).

    Attackers sometimes double-encode ("%2570" -> "%70" -> "p") to hide
    keywords. Counting the rounds is itself a useful signal.
    """
    rounds = 0
    for _ in range(_MAX_DECODE_ROUNDS):
        decoded = unquote(text)
        if decoded == text:
            break
        text, rounds = decoded, rounds + 1
    return text, rounds


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def canonicalize(raw_url: str, decode: bool = True) -> CanonicalURL:
    """Normalise one URL string. Never raises: malformed input is flagged.

    decode=False skips percent-decoding. It exists only for the Red Team
    ablation (measuring what decoding buys us); the pipeline always decodes.
    """
    text = (raw_url or "").strip()
    had_scheme = bool(_SCHEME_RE.match(text))

    # urlsplit only recognises the host if there is a scheme, so add one for parsing.
    to_parse = text if had_scheme else "http://" + text
    try:
        parts = urlsplit(to_parse)
        netloc, path, query, fragment = parts.netloc, parts.path, parts.query, parts.fragment
        parse_error = False
    except ValueError:  # e.g. unbalanced "[" in an IPv6-looking host
        netloc, path, query, fragment = "", text, "", ""
        parse_error = True

    # Remove userinfo ("user:pass@") and port from the host.
    had_userinfo = "@" in netloc
    host_port = netloc.rsplit("@", 1)[-1]
    host, had_port = host_port, False
    if not host_port.startswith("["):  # IPv6 hosts contain ":" legitimately
        host, sep, port = host_port.partition(":")
        had_port = bool(sep and port)

    host = host.lower().rstrip(".")
    had_www = host.startswith("www.")
    if had_www:
        host = host[4:]

    rounds_path = rounds_query = 0
    if decode:
        path, rounds_path = _decode_repeatedly(path)
        query, rounds_query = _decode_repeatedly(query)
    if path == "/":
        path = ""

    canonical = host + path + (("?" + query) if query else "")

    return CanonicalURL(
        canonical=canonical,
        host=host,
        path=path,
        query=query,
        had_scheme=had_scheme,
        had_www=had_www,
        had_userinfo=had_userinfo,
        had_port=had_port,
        had_fragment=bool(fragment),
        decode_rounds=max(rounds_path, rounds_query),
        is_ip_host=_is_ip(host),
        is_punycode="xn--" in host,
        has_non_ascii=not canonical.isascii(),
        parse_error=parse_error,
    )


_EXTRACTOR = None


def default_extractor():
    """One shared tldextract instance. Building one costs ~19 ms (it loads the
    suffix list), so creating it per call made the Red Team run 100x slower."""
    global _EXTRACTOR
    if _EXTRACTOR is None:
        import tldextract
        _EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())
    return _EXTRACTOR


def registered_domain(host: str, extractor=None) -> str:
    """Return the registrable domain ("paypal.co.uk" for "login.paypal.co.uk").

    This is the grouping key for the train/val/test split. IP hosts are
    their own group. `extractor` is a tldextract.TLDExtract instance; we
    create it with the bundled suffix list so the result is reproducible
    and needs no network access.
    """
    if not host:
        return ""
    if _is_ip(host):
        return host
    if extractor is None:
        extractor = default_extractor()
    ext = extractor(host)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}"
    return ext.domain or host
