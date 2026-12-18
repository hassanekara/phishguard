"""Training & Evaluation: test metrics, training log, live training experiments, reports."""
import json
from dataclasses import asdict

import pandas as pd
import streamlit as st

import ui
from src import config
from src.experiment import (FEATURE_SETS, ExperimentSettings, experiments_table, list_experiments,
                            production_validation_metrics, run_experiment)
from src.reports import build_markdown_report, build_report_zip

ui.header("Training & Evaluation", "LightGBM multiclass model tuned with Optuna on the validation split, "
          "evaluated once on the held-out test split (85,767 URLs from unseen domains).")
metrics, comp, log = ui.load_json("metrics.json"), ui.load_json("redteam_comparison.json"), ui.load_json("training_log.json")

tab_eval, tab_log, tab_exp, tab_rep = st.tabs(["Evaluation", "Training log", "Run an experiment", "Reports"])

# ----------------------------- Evaluation -----------------------------------
with tab_eval:
    if not (metrics and comp):
        ui.missing("Evaluation results", "python -m src.evaluate && python -m src.redteam.compare")
    else:
        results = {"Defended LightGBM (production)": comp["defended"]["clean"],
                   "Base LightGBM": comp["base"]["clean"],
                   "Defended, no threshold": comp["defended (no threshold)"]["clean"],
                   "Logistic regression baseline": metrics["baseline"],
                   "Base LightGBM, random row split (leaky)": metrics["random_split_model"]}
        name = st.columns([1.2, 2])[0].selectbox("Model", list(results))
        m = results[name]
        ci = metrics["model_ci"]["macro_f1_95ci"] if name == "Base LightGBM" else None
        ui.kpis([("Accuracy", f"{m['accuracy']:.3f}"),
                 ("Macro-F1", f"{m['macro_f1']:.3f}", f"95% CI {ci[0]:.3f}–{ci[1]:.3f}" if ci else ""),
                 ("Phishing F1", f"{m['per_class']['phishing']['f1']:.3f}"),
                 ("Malware F1", f"{m['per_class']['malware']['f1']:.3f}"),
                 ("Benign FP rate", ui.pct(m.get("benign_false_positive_rate")), "benign URLs flagged")])
        if "random" in name:
            ui.note("This model was trained and tested on a random row split, where 82.5% of test URLs share a "
                    "domain with training. Its higher score measures memorised domains, not generalisation.")
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.markdown("### Per class")
            pc = m["per_class"]
            st.dataframe(pd.DataFrame([{"class": c, "precision": pc[c]["precision"], "recall": pc[c]["recall"],
                                        "F1": pc[c]["f1"], "support": pc[c]["support"]} for c in config.CLASSES])
                         .style.format({"precision": "{:.3f}", "recall": "{:.3f}", "F1": "{:.3f}", "support": "{:,}"}),
                         hide_index=True, use_container_width=True)
            st.markdown("### All models on the test split")
            st.dataframe(pd.DataFrame([{"model": n, "accuracy": r["accuracy"], "macro-F1": r["macro_f1"],
                                        **{f"{c} F1": r["per_class"][c]["f1"] for c in config.CLASSES}}
                                       for n, r in results.items()])
                         .style.format({c: "{:.3f}" for c in ["accuracy", "macro-F1"] + [f"{c} F1" for c in config.CLASSES]}),
                         hide_index=True, use_container_width=True)
        with right:
            st.markdown("### Confusion matrix")
            norm = st.toggle("Row-normalised", value=True)
            st.altair_chart(ui.confusion_chart(m["confusion_matrix"], normalise=norm), use_container_width=True)
        sp = metrics["speed"]
        st.markdown("### Speed")
        lat = comp["defended"]["latency_ms"]
        ui.kpis([("Batch scoring", f"{sp['batch_urls_per_second']:,} URLs/s", f"{sp['batch_rows']:,} test URLs"),
                 ("One URL, median", f"{lat['median']} ms", "features + model, end to end"),
                 ("One URL, p95", f"{lat['p95']} ms", "")])

# ----------------------------- Training log ---------------------------------
with tab_log:
    if log is None:
        ui.missing("Training log", "python -m src.train")
    else:
        ui.kpis([("Train rows", f"{log['train_rows_after_cap']:,}", f"{log['train_rows_before_cap']:,} before domain cap"),
                 ("Validation rows", f"{log['val_rows']:,}"),
                 ("Tuning", f"{log['tuning_seconds'] / 60:.1f} min", "Optuna TPE, 30 trials"),
                 ("Final fit", f"{log['final_train_seconds']:.0f} s", f"{log['final_best_iteration']} rounds")])
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            st.markdown("### Validation macro-F1 at each stage")
            stages = pd.DataFrame([("Logistic regression", log["baseline_val"]["macro_f1"]),
                                   ("LightGBM, default parameters", log["lgbm_default_val"]["macro_f1"]),
                                   ("LightGBM, tuned", log["lgbm_tuned_val"]["macro_f1"])],
                                  columns=["stage", "macro-F1"])
            st.altair_chart(ui.hbar(stages, "macro-F1", "stage", ui.ACCENT, "validation macro-F1", sort=None),
                            use_container_width=True)
        with right:
            st.markdown("### Best parameters")
            st.dataframe(pd.DataFrame(list(log["best_params"].items()), columns=["parameter", "value"])
                         .astype({"value": str}), hide_index=True, use_container_width=True)
        bench = ui.load_json("feature_benchmark.json")
        if bench:
            st.markdown("### Feature extraction: pandas vs PySpark")
            ui.kpis([("URLs", f"{bench['rows']:,}", f"{bench['n_features']} features"),
                     ("pandas, 1 core", f"{bench['pandas_seconds']} s", f"{bench['pandas_urls_per_second']:,} URLs/s"),
                     ("Spark local[{0}]".format(bench["spark_cores"]), f"{bench['spark_seconds']} s",
                      f"{bench['spark_urls_per_second']:,} URLs/s"),
                     ("Outputs identical", "yes" if bench["max_abs_feature_difference"] == 0 else "no",
                      bench["machine"])])

# ----------------------------- Experiment -----------------------------------
with tab_exp:
    st.markdown('<span class="pg-muted">Train a new LightGBM model with your own settings. It is scored on the '
                'validation split only; the test split and the production models are not touched. '
                'Each run is saved under <code>models/experiments/</code>.</span>', unsafe_allow_html=True)
    feats = ui.load_features()
    if feats is None:
        ui.missing("Feature table", "python -m src.spark_features")
    else:
        with st.form("experiment"):
            c1, c2, c3 = st.columns(3)
            fs = c1.selectbox("Feature set", list(FEATURE_SETS), index=1)
            lr = c1.select_slider("Learning rate", [0.01, 0.02, 0.05, 0.075, 0.1, 0.2, 0.3], value=0.075)
            leaves = c2.select_slider("Leaves per tree", [15, 31, 63, 127, 255], value=127)
            mcs = c2.select_slider("Min samples per leaf", [5, 10, 21, 50, 100, 200], value=21)
            power = c3.slider("Class-weight power (0 none, 1 balanced)", 0.0, 1.0, 0.45, 0.05)
            frac = c3.select_slider("Share of training data", [0.1, 0.25, 0.5, 1.0], value=1.0)
            c4, c5 = st.columns([1, 2])
            rounds = c4.number_input("Max boosting rounds", 50, 2000, 400, 50)
            note = c5.text_input("Note", placeholder="what you are testing")
            go = st.form_submit_button("Train", type="primary")
        if go:
            settings = ExperimentSettings(feature_set=fs, learning_rate=lr, num_leaves=leaves, min_child_samples=mcs,
                                          class_weight_power=power, train_fraction=frac, max_rounds=int(rounds),
                                          note=note)
            train = feats[feats.split_group == "train"]
            val = feats[feats.split_group == "val"]
            try:
                with st.spinner("Training (about 10–60 s)..."):
                    res = run_experiment(train, val, settings)
                st.session_state.last_exp = asdict(res)
            except ValueError as exc:
                st.error(str(exc))

        @st.cache_data(show_spinner=False)
        def prod_val():
            return production_validation_metrics(feats[feats.split_group == "val"])

        last = st.session_state.get("last_exp")
        if last:
            prod = prod_val()
            v = last["validation"]
            st.markdown(f"### Run {last['run_id']}")
            ui.kpis([("Validation macro-F1", f"{v['macro_f1']:.3f}",
                      f"production base {prod['base']['macro_f1']:.3f} · defended {prod['defended']['macro_f1']:.3f}"
                      if prod else ""),
                     ("Phishing F1", f"{v['per_class']['phishing']['f1']:.3f}",
                      f"base {prod['base']['per_class']['phishing']['f1']:.3f}" if prod else ""),
                     ("Rounds", last["best_iteration"], "early stopping on validation"),
                     ("Training time", f"{last['train_seconds']} s", f"{last['train_rows']:,} rows")])
            st.caption("Production scores here use argmax on validation, the same rule as the experiment.")
            c1, c2 = st.columns([1, 1], gap="large")
            with c1:
                pc = v["per_class"]
                st.dataframe(pd.DataFrame([{"class": c, "precision": pc[c]["precision"], "recall": pc[c]["recall"],
                                            "F1": pc[c]["f1"]} for c in config.CLASSES])
                             .style.format({"precision": "{:.3f}", "recall": "{:.3f}", "F1": "{:.3f}"}),
                             hide_index=True, use_container_width=True)
            with c2:
                st.altair_chart(ui.confusion_chart(v["confusion_matrix"]), use_container_width=True)

        runs = list_experiments()
        st.markdown("### All experiments")
        if runs:
            st.dataframe(experiments_table(runs).style.format(
                {"val macro-F1": "{:.3f}", "val phishing F1": "{:.3f}", "train rows": "{:,}"}),
                hide_index=True, use_container_width=True)
            st.download_button("Download experiments (.json)", json.dumps(runs, indent=2), "experiments.json",
                               "application/json")
        else:
            st.markdown('<span class="pg-muted">No experiment yet.</span>', unsafe_allow_html=True)

# ----------------------------- Reports --------------------------------------
with tab_rep:
    hist, runs = ui.history().list(), list_experiments()
    report = build_markdown_report(history=hist, experiments=runs)
    c1, c2, c3 = st.columns([1, 1, 3])
    c1.download_button("Report (.md)", report, "phishguard_report.md", "text/markdown", use_container_width=True)
    c2.download_button("Full bundle (.zip)", build_report_zip(history=hist, experiments=runs),
                       "phishguard_results.zip", "application/zip", use_container_width=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)
    with st.container(border=True, height=520):
        st.markdown(report)
