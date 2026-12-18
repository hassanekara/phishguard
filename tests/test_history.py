import pandas as pd
import pytest

from src.history import History

PROBS = {"benign": 0.1, "phishing": 0.8, "malware": 0.05, "defacement": 0.05}


def test_add_list_and_counts(tmp_path):
    h = History(tmp_path / "h.db")
    h.add("http://login.example.com", "phishing", 0.8, PROBS, "defended")
    h.add("https://example.org", "benign", 0.9, {**PROBS, "benign": 0.9, "phishing": 0.0}, "base")
    df = h.list()
    assert len(df) == 2
    assert df.iloc[0].url == "https://example.org"          # newest first
    assert df.iloc[1].p_phishing == pytest.approx(0.8)
    assert h.counts()["phishing"] == 1 and h.counts()["malware"] == 0
    assert len(h.list(limit=1)) == 1


def test_rejects_unknown_verdict(tmp_path):
    with pytest.raises(ValueError):
        History(tmp_path / "h.db").add("x", "spam", 0.5, PROBS, "base")


def test_batch_and_clear(tmp_path):
    h = History(tmp_path / "h.db")
    frame = pd.DataFrame({"url": ["a.example", "b.example"], "canonical": ["a.example", "b.example"],
                          "registered_domain": ["a.example", "b.example"], "verdict": ["benign", "malware"],
                          "confidence": [0.9, 0.7], "p_benign": [0.9, 0.1], "p_phishing": [0.05, 0.1],
                          "p_malware": [0.03, 0.7], "p_defacement": [0.02, 0.1]})
    assert h.add_batch(frame, "defended") == 2
    assert set(h.list().source) == {"batch"}
    h.clear()
    assert h.list().empty


def test_survives_deleted_file(tmp_path):
    h = History(tmp_path / "h.db")
    (tmp_path / "h.db").unlink()
    assert h.list().empty
