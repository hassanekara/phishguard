"""Tests for URL canonicalization. Synthetic URLs only (example.* / reserved names).

Run: pytest tests/
"""
from src.canonicalize import canonicalize


def test_scheme_and_www_do_not_change_canonical_form():
    variants = ["http://www.example.com/login", "https://example.com/login",
                "www.example.com/login", "example.com/login", "  EXAMPLE.com/login "]
    assert {canonicalize(v).canonical for v in variants} == {"example.com/login"}


def test_formatting_flags_are_recorded():
    c = canonicalize("https://www.example.com/")
    assert c.had_scheme and c.had_www
    assert c.canonical == "example.com"


def test_userinfo_trick_uses_real_host():
    # Browser goes to evil.example, not paypal.com
    c = canonicalize("http://paypal.com@evil.example/verify")
    assert c.host == "evil.example"
    assert c.had_userinfo


def test_port_is_stripped_and_flagged():
    c = canonicalize("http://example.com:8080/a")
    assert c.host == "example.com" and c.had_port


def test_ip_host_detected():
    assert canonicalize("http://192.0.2.10/admin").is_ip_host
    assert not canonicalize("http://example.com").is_ip_host


def test_double_percent_encoding_is_decoded():
    # "%2570" -> "%70" -> "p"
    c = canonicalize("example.com/%2570aypal/login")
    assert c.path == "/paypal/login"
    assert c.decode_rounds == 2


def test_punycode_and_non_ascii():
    assert canonicalize("http://xn--pypal-4ve.example/").is_punycode
    assert canonicalize("http://pаypal.example/").has_non_ascii  # Cyrillic "а"


def test_malformed_input_never_raises():
    for bad in ["", "   ", "http://[::1", "%%%%", "http://"]:
        canonicalize(bad)  # must not raise


def test_fragment_dropped_but_flagged():
    c = canonicalize("example.com/page#section")
    assert c.canonical == "example.com/page" and c.had_fragment
