import io
import json
import zipfile

import pandas as pd

from src.reports import build_markdown_report, build_report_zip


def test_report_marks_missing_results(tmp_path):
    md = build_markdown_report(tmp_path)
    assert "_Missing: run `python -m src.data_prep`._" in md
    assert "_No URLs analysed yet._" in md


def test_zip_contains_report_results_and_history(tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "metrics_extra.json").write_text(json.dumps({"x": 1}))
    (tmp_path / "figures" / "a.png").write_bytes(b"png")
    hist = pd.DataFrame({"url": ["a.example"], "verdict": ["benign"]})
    data = build_report_zip(tmp_path, history=hist, experiments=[])
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert {"phishguard_report.md", "results/metrics_extra.json", "results/figures/a.png", "history.csv"} <= set(names)
