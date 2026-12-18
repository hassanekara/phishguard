"""Analysis history: every URL checked in the app, stored in a local SQLite file.

Stored: the URL text, the verdict, the probabilities and the model used.
Nothing is fetched. The file lives in data/history.db (git-ignored) and can be
cleared from the app.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config

DEFAULT_DB = config.ROOT / "data" / "history.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    url TEXT NOT NULL,
    canonical TEXT,
    registered_domain TEXT,
    verdict TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities TEXT NOT NULL,
    decision_rule TEXT,
    model TEXT NOT NULL,
    source TEXT NOT NULL
)"""


class History:
    def __init__(self, db_path: Path | str | None = None):
        # PHISHGUARD_HISTORY_DB lets tests (or a demo) use a separate file.
        self.db_path = Path(db_path or os.environ.get("PHISHGUARD_HISTORY_DB") or DEFAULT_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # Re-create the table if the file was deleted while the app is running.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.db_path)
        con.execute(_SCHEMA)
        return con

    def add(self, url: str, verdict: str, confidence: float, probabilities: dict, model: str,
            canonical: str = "", registered_domain: str = "", decision_rule: str = "",
            source: str = "single") -> int:
        if verdict not in config.CLASSES:
            raise ValueError(f"unknown verdict {verdict!r}")
        with closing(self._connect()) as con, con:
            cur = con.execute(
                "INSERT INTO analyses (created_at, url, canonical, registered_domain, verdict, confidence,"
                " probabilities, decision_rule, model, source) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), url, canonical,
                 registered_domain, verdict, float(confidence), json.dumps(probabilities),
                 decision_rule, model, source))
            return int(cur.lastrowid)

    def add_analysis(self, analysis: dict, model: str, source: str = "single") -> int:
        """Store the dict returned by URLAnalyzer.analyze()."""
        return self.add(analysis["url"], analysis["predicted_class"], analysis["confidence"],
                        analysis["probabilities"], model, analysis.get("canonical", ""),
                        analysis.get("registered_domain", ""), analysis.get("decision_rule", ""), source)

    def add_batch(self, frame: pd.DataFrame, model: str) -> int:
        """Store the DataFrame returned by URLAnalyzer.predict_batch()."""
        for row in frame.itertuples(index=False):
            probs = {c: float(getattr(row, f"p_{c}")) for c in config.CLASSES}
            self.add(row.url, row.verdict, row.confidence, probs, model, row.canonical,
                     row.registered_domain, "", "batch")
        return len(frame)

    def list(self, limit: int | None = None) -> pd.DataFrame:
        query = "SELECT * FROM analyses ORDER BY id DESC" + (" LIMIT ?" if limit else "")
        with closing(self._connect()) as con:
            df = pd.read_sql_query(query, con, params=(limit,) if limit else ())
        if df.empty:
            return df
        probs = df.pop("probabilities").map(json.loads)
        for c in config.CLASSES:
            df[f"p_{c}"] = probs.map(lambda p, c=c: p.get(c, 0.0))
        return df

    def counts(self) -> dict:
        with closing(self._connect()) as con:
            rows = con.execute("SELECT verdict, COUNT(*) FROM analyses GROUP BY verdict").fetchall()
        out = {c: 0 for c in config.CLASSES}
        out.update(dict(rows))
        return out

    def clear(self) -> None:
        with closing(self._connect()) as con, con:
            con.execute("DELETE FROM analyses")
