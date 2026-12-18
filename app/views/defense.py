"""Defensive Lab: the defences, their effect, their cost, and a live threshold explorer."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui
from src import config
from src.metrics import summary

ui.header("Defensive Lab", "Defences built after the Red Team phase, and what they cost. The defended model "
          "uses the same hyperparameters as the base model; only its data, features and decision rule changed.")
comp, defense = ui.load_json("redteam_comparison.json"), ui.load_json("defense_training.json")
if comp is None or defense is None:
    ui.missing("Defence results", "python -m src.redteam.defenses && python -m src.redteam.compare")
    st.stop()
b, d = comp["base"], comp["defended"]

tab_sum, tab_attacks, tab_thr = st.tabs(["Before / after", "Per attack", "Threshold explorer"])

with tab_sum:
    ui.kpis([
        ("Robust phishing detection", ui.pct(d["attacks"]["robust_detection_rate"]["phishing"]),
         f"base {ui.pct(b['attacks']['robust_detection_rate']['phishing'])}"),
        ("Robust malware detection", ui.pct(d["attacks"]["robust_detection_rate"]["malware"]),
         f"base {ui.pct(b['attacks']['robust_detection_rate']['malware'])}"),
        ("Test macro-F1", f"{d['clean']['macro_f1']:.3f}", f"base {b['clean']['macro_f1']:.3f}"),
        ("Benign FP rate", ui.pct(d["clean"]["benign_false_positive_rate"]),
         f"base {ui.pct(b['clean']['benign_false_positive_rate'])}"),
    ])
    left, right = st.container(), st.container()
    with left:
        st.markdown("### Defences")
        st.dataframe(pd.DataFrame([
            ("D0", "Canonicalization: strip scheme, www, port, user-info; decode percent-encoding",
             "percent_encode, userinfo_prefix"),
            ("D1", "Look-alike-robust keyword and brand features (undo 0→o, 1→i/l, 3→e, ...)", "homoglyph_keywords"),
            ("D2", f"Adversarial training: {defense['augmented_total']:,} transformed training URLs, also on 15% "
                   "of benign URLs", ", ".join(defense["training_attacks"])),
            ("D3", f"Phishing threshold {defense['threshold']['defended']['phishing_threshold']} chosen on validation",
             "phishing recall"),
            ("–", "No dedicated defence (held out to test generalisation)", ", ".join(defense["held_out_attacks"])),
        ], columns=["id", "defence", "targets"]), hide_index=True, use_container_width=True)
    with right:
        st.markdown("### Before and after")
        rows = []
        for label, fn in [
            ("Phishing detected, clean", lambda r: r["attacks"]["clean_detection_rate"]["phishing"]),
            ("Phishing evaded by best-of attacker", lambda r: r["attacks"]["best_of"]["phishing"]),
            ("Phishing robust detection", lambda r: r["attacks"]["robust_detection_rate"]["phishing"]),
            ("Malware detected, clean", lambda r: r["attacks"]["clean_detection_rate"]["malware"]),
            ("Malware evaded by best-of attacker", lambda r: r["attacks"]["best_of"]["malware"]),
            ("Malware robust detection", lambda r: r["attacks"]["robust_detection_rate"]["malware"]),
            ("Benign false-positive rate", lambda r: r["clean"]["benign_false_positive_rate"]),
        ]:
            rows.append({"metric": label, **{n: fn(comp[n]) for n in ["base", "defended (no threshold)", "defended"]}})
        st.dataframe(pd.DataFrame(rows).style.format({c: "{:.1%}" for c in ["base", "defended (no threshold)", "defended"]}),
                     hide_index=True, use_container_width=True)
    ui.note("<b>Trade-off.</b> Robustness improves about four-fold, at a cost of "
            f"{b['clean']['macro_f1'] - d['clean']['macro_f1']:.3f} macro-F1 and more benign URLs flagged "
            f"({ui.pct(b['clean']['benign_false_positive_rate'])} → {ui.pct(d['clean']['benign_false_positive_rate'])}). "
            "Most of the extra false positives come from the lower phishing threshold.")
    ho = defense["held_out_attacks"][0]
    pa_b, pa_d = b["attacks"]["per_attack"][ho], d["attacks"]["per_attack"][ho]
    ui.note(f"<b>Held-out attack ({ho}).</b> Share of phishing URLs still detected after the attack: "
            f"{ui.pct(pa_b['phishing']['detected_after'])} → {ui.pct(pa_d['phishing']['detected_after'])}; malware: "
            f"{ui.pct(pa_b['malware']['detected_after'])} → {ui.pct(pa_d['malware']['detected_after'])}. The defences did not "
            "make the model weaker against an unseen attack, but did not solve it: the TLD stays cheap to change.")

with tab_attacks:
    st.markdown('<span class="pg-muted">Share of malicious test URLs still detected after each attack '
                '(population-independent, unlike the evasion rate).</span>', unsafe_allow_html=True)
    cls = st.segmented_control("Class", ["phishing", "malware"], default="phishing") or "phishing"
    rows = []
    for n in ["base", "defended"]:
        for a, row in comp[n]["attacks"]["per_attack"].items():
            if row[cls]["applicable"] >= 50:
                rows.append({"attack": a, "model": n, "detected after attack": row[cls]["detected_after"],
                             "held out": a in defense["held_out_attacks"]})
    df = pd.DataFrame(rows)
    chart = alt.Chart(df).mark_bar(height=11).encode(
        y=alt.Y("attack:N", title=None, axis=ui._axis(grid=False)),
        yOffset=alt.YOffset("model:N", sort=["base", "defended"]),
        x=alt.X("detected after attack:Q", axis=ui._axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", scale=alt.Scale(domain=["base", "defended"], range=["#4a4e54", ui.COLORS[cls]]),
                        title=None),
        tooltip=["attack", "model", alt.Tooltip("detected after attack:Q", format=".1%")])
    st.altair_chart(ui.finish(chart, height=360), use_container_width=True)
    wide = df.pivot(index="attack", columns="model", values="detected after attack")
    wide["change (pts)"] = (wide["defended"] - wide["base"]) * 100
    st.dataframe(wide.style.format({"base": "{:.1%}", "defended": "{:.1%}", "change (pts)": "{:+.1f}"}),
                 use_container_width=True)

with tab_thr:
    st.markdown('<span class="pg-muted">Phishing wins whenever P(phishing) ≥ threshold. Lower thresholds catch '
                'more phishing and flag more benign URLs. Computed live on the <b>validation</b> split '
                '(where the threshold was chosen), not the test split.</span>', unsafe_allow_html=True)
    feats = ui.load_features()
    models = ui.load_models()
    if feats is None or "defended" not in models:
        ui.missing("Feature table and defended model", "python -m src.spark_features && python -m src.redteam.defenses")
        st.stop()

    @st.cache_data(show_spinner="Scoring the validation split...")
    def val_probs():
        val = feats[feats.split_group == "val"]
        m = models["defended"]
        return m.booster.predict(val[m.features].to_numpy()), val.label_id.to_numpy()

    probs, y = val_probs()
    P = config.CLASS_TO_ID["phishing"]
    B = config.CLASS_TO_ID["benign"]

    def at(t: float) -> dict:
        pred = np.where(probs[:, P] >= t, P, probs.argmax(axis=1)) if t < 1 else probs.argmax(axis=1)
        s = summary(y, pred)
        return {"threshold": t, "phishing precision": s["per_class"]["phishing"]["precision"],
                "phishing recall": s["per_class"]["phishing"]["recall"], "phishing F1": s["per_class"]["phishing"]["f1"],
                "macro-F1": s["macro_f1"], "benign FP rate": float((pred[y == B] != B).mean())}

    @st.cache_data(show_spinner=False)
    def sweep():
        return pd.DataFrame([at(round(t, 2)) for t in np.arange(0.10, 0.72, 0.02)])

    chosen = defense["threshold"]["defended"]["phishing_threshold"]
    t = st.slider("Threshold", 0.10, 0.70, float(chosen), 0.02)
    cur = at(t)
    ui.kpis([("Phishing precision", f"{cur['phishing precision']:.3f}"), ("Phishing recall", f"{cur['phishing recall']:.3f}"),
             ("Phishing F1", f"{cur['phishing F1']:.3f}"), ("Macro-F1", f"{cur['macro-F1']:.3f}"),
             ("Benign FP rate", ui.pct(cur["benign FP rate"]))])
    sw = sweep()
    long = sw.melt(id_vars="threshold", value_vars=["phishing precision", "phishing recall", "phishing F1", "benign FP rate"],
                   var_name="metric", value_name="value")
    lines = alt.Chart(long).mark_line(strokeWidth=1.8).encode(
        x=alt.X("threshold:Q", axis=ui._axis()), y=alt.Y("value:Q", axis=ui._axis(), title=None),
        color=alt.Color("metric:N", scale=alt.Scale(
            domain=["phishing precision", "phishing recall", "phishing F1", "benign FP rate"],
            range=["#8b9096", ui.COLORS["phishing"], ui.ACCENT, ui.COLORS["malware"]]), title=None),
        tooltip=["threshold", "metric", alt.Tooltip("value:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"t": [t]})).mark_rule(color="#e3e4e6", strokeDash=[3, 3]).encode(x="t:Q")
    st.altair_chart(ui.finish(lines + rule, height=320), use_container_width=True)
    st.caption(f"Production threshold: {chosen} (maximises validation phishing F1 for the defended model).")
