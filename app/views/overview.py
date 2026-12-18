"""Overview: state of the dataset, the production model, its robustness and recent activity."""
import streamlit as st

import ui
from src import config
from src.experiment import list_experiments
from src.reports import build_markdown_report, build_report_zip

ui.header("Overview", "Four-class URL classifier (benign, phishing, malware, defacement) trained on the "
          "public malicious-URL dataset. All figures below are read from the result files the pipeline "
          "wrote; none are typed by hand.")

audit = ui.load_json("data_audit.json")
comp = ui.load_json("redteam_comparison.json")
metrics = ui.load_json("metrics.json")

if not (audit and comp and metrics):
    ui.missing("Pipeline results", "python -m src.data_prep && python -m src.spark_features && "
               "python -m src.train && python -m src.evaluate && python -m src.redteam.defenses && "
               "python -m src.redteam.compare")
    st.stop()

d, b = comp["defended"], comp["base"]
ui.kpis([
    ("URLs in dataset", f"{audit['raw_rows']:,}", f"{audit['clean_rows']:,} after cleaning"),
    ("Test macro-F1", f"{d['clean']['macro_f1']:.3f}", f"production model · base {b['clean']['macro_f1']:.3f}"),
    ("Phishing recall", f"{d['clean']['per_class']['phishing']['recall']:.3f}",
     f"base {b['clean']['per_class']['phishing']['recall']:.3f}"),
    ("Robust detection", ui.pct(d["attacks"]["robust_detection_rate"]["phishing"]),
     f"phishing under every attack · base {ui.pct(b['attacks']['robust_detection_rate']['phishing'])}"),
    ("Latency", f"{d['latency_ms']['median']:.0f} ms", "one URL, median"),
])

import pandas as pd

st.markdown("### Models")
rows = [
    {"model": "Defended LightGBM", "status": "production", "features": 44,
     "decision": f"threshold {d['phishing_threshold']}", "test macro-F1": d["clean"]["macro_f1"],
     "benign FP rate": d["clean"]["benign_false_positive_rate"],
     "robust phishing": d["attacks"]["robust_detection_rate"]["phishing"]},
    {"model": "Base LightGBM", "status": "reference", "features": 42, "decision": "argmax",
     "test macro-F1": b["clean"]["macro_f1"], "benign FP rate": b["clean"]["benign_false_positive_rate"],
     "robust phishing": b["attacks"]["robust_detection_rate"]["phishing"]},
    {"model": "Logistic regression", "status": "baseline", "features": 42, "decision": "argmax",
     "test macro-F1": metrics["baseline"]["macro_f1"], "benign FP rate": None, "robust phishing": None},
]
st.dataframe(pd.DataFrame(rows).style.format(
    {"test macro-F1": "{:.3f}", "benign FP rate": lambda v: "–" if v is None or v != v else ui.pct(v),
     "robust phishing": lambda v: "–" if v is None or v != v else ui.pct(v)},
    na_rep="–"), hide_index=True, use_container_width=True)

left, right = st.columns([1.35, 1], gap="large")
with left:
    st.markdown("### Per-class test performance (production model)")
    pc = d["clean"]["per_class"]
    st.dataframe(pd.DataFrame([{"class": c, "precision": pc[c]["precision"], "recall": pc[c]["recall"],
                                "F1": pc[c]["f1"], "test URLs": pc[c]["support"]} for c in config.CLASSES])
                 .style.format({"precision": "{:.3f}", "recall": "{:.3f}", "F1": "{:.3f}", "test URLs": "{:,}"}),
                 hide_index=True, use_container_width=True)
    ui.note("Test set: 85,767 URLs whose registered domains never appear in training. On a random row split "
            f"the same recipe scores {metrics['random_split_model']['macro_f1']:.3f} macro-F1; the gap is "
            "memorised domains, which is why the grouped split is used.")

with right:
    st.markdown("### Recent analyses")
    hist = ui.history().list(limit=8)
    if hist.empty:
        st.markdown('<span class="pg-muted">No URL analysed yet.</span>', unsafe_allow_html=True)
    else:
        show = hist[["created_at", "verdict", "url"]].rename(columns={"created_at": "time (UTC)"})
        show["time (UTC)"] = show["time (UTC)"].str.slice(5, 16).str.replace("T", " ")
        st.dataframe(ui.color_verdicts(show), hide_index=True, use_container_width=True)
    if st.button("Analyze a URL", type="primary"):
        st.switch_page("views/analyzer.py")

    st.markdown("### Pipeline")
    steps = [("Data audit and cleaning", "data_prep", audit is not None),
             ("Lexical features (PySpark pandas_udf)", "spark_features", config.FEATURES_PARQUET.exists()),
             ("LightGBM training (Optuna)", "train", config.MODEL_FILE.exists()),
             ("Test evaluation", "evaluate", metrics is not None),
             ("Global SHAP", "explain", ui.load_json("shap_global.json") is not None),
             ("Adversarial defences", "redteam.defenses", config.DEFENDED_MODEL_FILE.exists()),
             ("Red Team comparison", "redteam.compare", comp is not None)]
    st.dataframe(pd.DataFrame([{"step": s, "done": "yes" if ok else "no"} for s, m, ok in steps]),
                 hide_index=True, use_container_width=True,
                 column_config={"done": st.column_config.TextColumn(width="small")})

    st.markdown("### Report")
    st.markdown('<span class="pg-muted">Summary of every result on disk, with the raw JSON results, '
                'figures and analysis history.</span>', unsafe_allow_html=True)
    full_hist = ui.history().list()
    exps = list_experiments()
    c1, c2 = st.columns(2)
    c1.download_button("Report (.md)", build_markdown_report(history=full_hist, experiments=exps),
                       file_name="phishguard_report.md", mime="text/markdown", use_container_width=True)
    c2.download_button("Full bundle (.zip)", build_report_zip(history=full_hist, experiments=exps),
                       file_name="phishguard_results.zip", mime="application/zip", use_container_width=True)
