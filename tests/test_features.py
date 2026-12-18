"""Feature tests. Synthetic URLs only (example.* / reserved IP ranges)."""
import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES, extract_features, features_for_urls


def feats(url: str) -> pd.Series:
    return features_for_urls([url]).iloc[0]


def test_output_shape_and_columns():
    out = features_for_urls(["example.com", "http://192.0.2.1/x.exe"])
    assert list(out.columns) == FEATURE_NAMES
    assert out.shape == (2, len(FEATURE_NAMES))
    assert not out.isna().any().any()


def test_scheme_and_www_do_not_change_features():
    a = feats("http://www.example.com/login?a=1")
    b = feats("example.com/login?a=1")
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_brand_outside_real_domain():
    # Registered domain is example.com (reserved); the brand sits in the subdomain.
    f = feats("paypal.com.account-verify.example.com/signin")
    assert f["brand_outside_domain"] == 1
    assert f["brand_in_subdomain"] == 1
    assert f["n_subdomain_labels"] == 3           # "paypal", "com", "account-verify"
    assert f["n_suspicious_keywords"] >= 3         # account, verify, signin


def test_brand_on_its_own_domain_is_not_flagged():
    f = feats("www.paypal.com/myaccount")
    assert f["brand_outside_domain"] == 0
    assert f["brand_in_subdomain"] == 0


def test_ip_executable_and_port():
    f = feats("http://198.51.100.7:8080/bins/payload.exe")
    assert f["is_ip_host"] == 1 and f["had_port"] == 1 and f["has_executable_ext"] == 1
    assert f["tld_length"] == 0  # an IP has no TLD


def test_embedded_redirect_and_userinfo():
    f = feats("http://login.example@203.0.113.5/r.php?next=http://example.org")
    assert f["had_userinfo"] == 1 and f["has_embedded_url"] == 1 and f["has_php"] == 1


def test_counts_on_simple_url():
    f = feats("a-b.example.org/x/y?p=1&q=2")
    assert f["n_hyphens"] == 1 and f["n_path_segments"] == 2 and f["n_query_params"] == 2
    assert f["n_equals"] == 2 and f["n_ampersands"] == 1


def test_empty_and_malformed_input_do_not_crash():
    out = features_for_urls(["", "   ", "http://[::1", "%%%"])
    assert np.isfinite(out.to_numpy()).all()


def test_single_url_matches_batch():
    """Online path (one URL at a time) must equal the batch path."""
    urls = ["example.com/a", "http://www.paypal.com.secure.example/login",
            "198.51.100.7/x.apk", "sub.example.co.uk/%2570ath?x=1"]
    batch = features_for_urls(urls).reset_index(drop=True)
    one_by_one = pd.concat([features_for_urls([u]) for u in urls], ignore_index=True)
    pd.testing.assert_frame_equal(batch, one_by_one)
