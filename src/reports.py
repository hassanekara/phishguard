"""Downloadable experiment reports.

build_markdown_report() writes one readable summary of every result on disk
(data audit, test metrics, Red Team, defences, app experiments, history).
build_report_zip() bundles that summary with the raw JSON results, the figures
and the analysis history, so the numbers can be checked independently.

Only numbers found in the result files are reported; missing results are
listed as missing, never filled in.
"""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import config


def _load(reports_dir: Path, name: str):
    path = Path(reports_dir) / name
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def build_markdown_report(reports_dir: Path = config.REPORTS_DIR, history: pd.DataFrame | None = None,
                          experiments: list[dict] | None = None) -> str:
    audit = _load(reports_dir, "data_audit.json")
    metrics = _load(reports_dir, "metrics.json")
    comp = _load(reports_dir, "redteam_comparison.json")
    defense = _load(reports_dir, "defense_training.json")
    lines = ["# PhishGuard: experiment report",
             f"Generated {datetime.now().isoformat(timespec='seconds')} from the result files in `reports/`.", ""]

    lines += ["## Dataset", ""]
    if audit:
        lines += [f"- Source file: `{audit['source_file']}` (SHA-256 `{audit['sha256'][:16]}…`)",
                  f"- Raw rows: {audit['raw_rows']:,}; after cleaning: {audit['clean_rows']:,}",
                  f"- Scheme-less phishing rows dropped as label noise: {audit['dropped_schemeless_phishing']:,}",
                  "", "| class | raw | clean |", "|---|---|---|"]
        for c in config.CLASSES:
            lines.append(f"| {c} | {audit['raw_label_counts'][c]['count']:,} | {audit['clean_label_counts'][c]['count']:,} |")
    else:
        lines.append("_Missing: run `python -m src.data_prep`._")

    lines += ["", "## Test-set performance (domains never seen in training)", ""]
    if metrics and comp:
        rows = [("Logistic regression baseline", metrics["baseline"]),
                ("LightGBM base", comp["base"]["clean"]),
                ("LightGBM defended (threshold)", comp["defended"]["clean"])]
        lines += ["| model | accuracy | macro-F1 | " + " | ".join(f"{c} F1" for c in config.CLASSES) + " |",
                  "|---|---|---|" + "---|" * len(config.CLASSES)]
        for name, m in rows:
            lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | "
                         + " | ".join(f"{m['per_class'][c]['f1']:.3f}" for c in config.CLASSES) + " |")
        ci = metrics["model_ci"]["macro_f1_95ci"]
        r = metrics["random_split_model"]
        lines += ["", f"- Base model macro-F1 95% bootstrap CI: {ci[0]:.3f}–{ci[1]:.3f}",
                  f"- Same recipe on a random row split (domain leakage): macro-F1 {r['macro_f1']:.3f}",
                  f"- Batch throughput: {metrics['speed']['batch_urls_per_second']:,} URLs/s"]
    else:
        lines.append("_Missing: run `python -m src.evaluate` and `python -m src.redteam.compare`._")

    lines += ["", "## Red Team and defences", ""]
    if comp:
        lines += ["| | base | defended |", "|---|---|---|"]
        for c in ["phishing", "malware"]:
            lines.append(f"| {c}: robust detection rate | {_pct(comp['base']['attacks']['robust_detection_rate'][c])}"
                         f" | {_pct(comp['defended']['attacks']['robust_detection_rate'][c])} |")
            lines.append(f"| {c}: evaded by best-of attacker | {_pct(comp['base']['attacks']['best_of'][c])}"
                         f" | {_pct(comp['defended']['attacks']['best_of'][c])} |")
        lines.append(f"| benign false-positive rate (clean) | {_pct(comp['base']['clean']['benign_false_positive_rate'])}"
                     f" | {_pct(comp['defended']['clean']['benign_false_positive_rate'])} |")
        if defense:
            lines += ["", f"- Adversarial training attacks: {', '.join(defense['training_attacks'])}",
                      f"- Held-out attack: {', '.join(defense['held_out_attacks'])}"]
            thr = (defense.get("threshold") or {}).get("defended", {}).get("phishing_threshold")
            if thr is not None:
                lines.append(f"- Phishing threshold chosen on validation: {thr}")
        lines += ["", "Full analysis: `reports/redteam_report.md`."]
    else:
        lines.append("_Missing: run `python -m src.redteam.compare`._")

    lines += ["", "## Training experiments run from the app (validation split)", ""]
    if experiments:
        lines += ["| run | features | learning rate | leaves | rounds | val macro-F1 | val phishing F1 |",
                  "|---|---|---|---|---|---|---|"]
        for e in experiments:
            s, v = e["settings"], e["validation"]
            lines.append(f"| {e['run_id']} | {s['feature_set']} | {s['learning_rate']} | {s['num_leaves']} | "
                         f"{e['best_iteration']} | {v['macro_f1']:.3f} | {v['per_class']['phishing']['f1']:.3f} |")
    else:
        lines.append("_None yet._")

    lines += ["", "## URL analysis history", ""]
    if history is not None and not history.empty:
        counts = history.verdict.value_counts()
        lines += [f"- URLs analysed: {len(history):,}"] + [f"- {c}: {int(counts.get(c, 0)):,}" for c in config.CLASSES]
        lines.append("- Full list: `history.csv` in this archive.")
    else:
        lines.append("_No URLs analysed yet._")
    lines += ["", "---", "All URLs were analysed as text. None was visited, fetched or resolved."]
    return "\n".join(lines) + "\n"


def build_report_zip(reports_dir: Path = config.REPORTS_DIR, history: pd.DataFrame | None = None,
                     experiments: list[dict] | None = None) -> bytes:
    reports_dir = Path(reports_dir)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("phishguard_report.md", build_markdown_report(reports_dir, history, experiments))
        for pattern in ["*.json", "*.md", "figures/*.png"]:
            for f in sorted(reports_dir.glob(pattern)):
                zf.write(f, f"results/{f.relative_to(reports_dir)}")
        if history is not None and not history.empty:
            zf.writestr("history.csv", history.to_csv(index=False))
        if experiments:
            zf.writestr("experiments.json", json.dumps(experiments, indent=2))
    return buf.getvalue()
