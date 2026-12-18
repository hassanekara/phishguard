"""Smoke test: every page renders without an exception (needs the trained artifacts)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
PAGES = ["overview", "analyzer", "explain", "dataset", "training", "redteam", "defense"]

pytestmark = pytest.mark.skipif(not config.DEFENDED_MODEL_FILE.exists(), reason="models not trained")


@pytest.fixture(autouse=True)
def separate_history(tmp_path, monkeypatch):
    monkeypatch.setenv("PHISHGUARD_HISTORY_DB", str(tmp_path / "history.db"))


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.switch_page(f"views/{page}.py")
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_analyze_url_end_to_end(tmp_path, monkeypatch):
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.switch_page("views/analyzer.py")
    at.run()
    at.text_input(key="an_input").input("http://198.51.100.7:8080/bins/payload.exe")
    at.button[0].click()     # the form's Analyze button
    at.run()
    assert not at.exception
    assert any("malware" in m.value for m in at.markdown)
