"""Explainable AI: per-URL SHAP decomposition, global importance, plain-language explanation."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui
from src import config
from src.llm_explainer import MODEL as LLM_MODEL, credentials_available, explain, template_explanation

ui.header("Explainable AI", "SHAP (TreeExplainer) splits the model's raw score for a class into a base value "
          "plus one contribution per feature. Contributions are in log-odds and add up exactly to the score.")
models = ui.require_models()
tab_local, tab_global, tab_method = st.tabs(["Explain a URL", "Global importance", "Method"])


@st.cache_data(show_spinner=False, max_entries=64)
def detail(url: str, model_name: str) -> dict:
    return models[model_name].shap_detail(url)


@st.cache_data(show_spinner=False, max_entries=64)
def llm(url: str, model_name: str, _analysis: dict) -> dict:
    return explain(_analysis)


def waterfall(det: dict, cls: str, top_n: int) -> alt.Chart:
    k = config.CLASSES.index(cls)
    sv = np.array(det["shap"])[:, k]
    order = np.argsort(-np.abs(sv))
    rows, running = [], det["expected"][k]
    rows.append({"step": "base value", "start": 0.0, "end": running, "kind": "base", "value": running})
    for i in order[:top_n]:
        rows.append({"step": f"{det['features'][i]} = {det['display'][i]}", "start": running,
                     "end": running + sv[i], "kind": "up" if sv[i] > 0 else "down", "value": sv[i]})
        running += sv[i]
    rest = sv[order[top_n:]].sum()
    rows.append({"step": f"{len(order) - top_n} other features", "start": running, "end": running + rest,
                 "kind": "up" if rest > 0 else "down", "value": rest})
    running += rest
    rows.append({"step": "raw score", "start": 0.0, "end": running, "kind": "total", "value": running})
    df = pd.DataFrame(rows)
    df["order"] = range(len(df))
    color = alt.Color("kind:N", legend=None, scale=alt.Scale(
        domain=["base", "up", "down", "total"], range=["#4a4e54", ui.COLORS[cls], "#5d7fa8", "#8b9096"]))
    bars = alt.Chart(df).mark_bar(height=14).encode(
        y=alt.Y("step:N", sort=alt.SortField("order"), title=None, axis=ui._axis(grid=False, labelLimit=300)),
        x=alt.X("start:Q", title=f"raw score for '{cls}' (log-odds)", axis=ui._axis()),
        x2="end:Q", color=color,
        tooltip=["step", alt.Tooltip("value:Q", format="+.3f", title="contribution")])
    return ui.finish(bars, height=26 * len(df) + 30)


# ----------------------------- Local ----------------------------------------
with tab_local:
    recent = ui.history().list(limit=30)
    default = st.session_state.get("xai_url") or (recent.url.iloc[0] if not recent.empty else
                                                 "http://paypal.com.account-verify.example.com/signin/webscr?cmd=login")
    with st.form("xai", border=False):
        c1, c2, c3 = st.columns([6, 1.6, 1])
        url = c1.text_input("URL", value=default, label_visibility="collapsed").strip()
        model_name = c2.selectbox("Model", list(models), format_func=lambda m: ui.MODEL_LABELS[m],
                                  label_visibility="collapsed")
        c3.form_submit_button("Explain", type="primary", use_container_width=True)
    if not recent.empty:
        st.markdown('<span class="pg-muted">URLs from your history are listed in the Analyzer; the last one '
                    'analysed is pre-filled here.</span>', unsafe_allow_html=True)
    if not url:
        st.stop()
    st.session_state.xai_url = url
    try:
        a = models[model_name].analyze(url)
        det = detail(url, model_name)
    except Exception as exc:
        st.error(f"Could not analyse this input: {exc}")
        st.stop()

    c1, c2 = st.columns([1.6, 1])
    with c1:
        st.markdown(f'Verdict {ui.verdict(a["predicted_class"])}&nbsp;&nbsp;<span class="pg-muted">'
                    f'{a["decision_rule"]}</span>', unsafe_allow_html=True)
    cls = c2.selectbox("Explain the score of class", config.CLASSES,
                       index=config.CLASSES.index(a["predicted_class"]))
    top_n = st.slider("Features shown", 5, 20, 10)

    k = config.CLASSES.index(cls)
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.altair_chart(waterfall(det, cls, top_n), use_container_width=True)
        st.caption(f"base value {det['expected'][k]:+.3f} + contributions = raw score {det['raw_score'][k]:+.3f}. "
                   f"Softmax over the four raw scores gives P({cls}) = {det['probabilities'][cls]:.1%}.")
    with right:
        st.markdown("### Probabilities")
        st.markdown(ui.prob_bars(det["probabilities"]), unsafe_allow_html=True)
        st.markdown("### URL as analysed")
        ui.mono(a["canonical"])

    with st.expander("All features and their contribution to each class"):
        sv = np.array(det["shap"])
        table = pd.DataFrame({"feature": det["features"], "value": det["display"], **{
            f"SHAP {c}": sv[:, i] for i, c in enumerate(config.CLASSES)}, "description": det["descriptions"]})
        table = table.reindex(table[f"SHAP {cls}"].abs().sort_values(ascending=False).index)
        st.dataframe(table.style.format({f"SHAP {c}": "{:+.3f}" for c in config.CLASSES}),
                     hide_index=True, use_container_width=True, height=360)
        st.download_button("Download (.csv)", table.to_csv(index=False), "shap_explanation.csv", "text/csv")

    st.markdown("### Plain-language explanation")
    has_key = credentials_available()
    use_llm = st.toggle(f"Use the LLM ({LLM_MODEL})", value=False, disabled=not has_key,
                        help=None if has_key else "Set ANTHROPIC_API_KEY in .env to enable. Without it, a "
                        "deterministic template explains the same evidence.")
    if use_llm:
        with st.spinner("Asking the LLM to explain the SHAP evidence..."):
            out = llm(url, model_name, a)
    else:
        out = {"source": "template", "explanation": template_explanation(a), "error": None}
    if out["error"]:
        st.caption(f"LLM not used, template shown instead: {out['error']}")
    e = out["explanation"]
    src = ("LLM, constrained to the SHAP evidence and checked by code" if out["source"] == "llm"
           else "Deterministic template")
    st.markdown(f'<span class="pg-muted">Source: {src}</span>', unsafe_allow_html=True)
    st.markdown(e["summary"])
    st.markdown("\n".join(f"- **{r['feature']}**: {r['explanation']}" for r in e["reasons"]))
    st.markdown(f"**Limits.** {e['limitations']}")
    st.markdown(f"**Recommended action.** {e['recommended_action']}")
    ui.note("The LLM only rewrites the evidence it receives: the top SHAP features, their values and the "
            "probabilities. Its answer must follow a JSON schema whose feature names are limited to that "
            "evidence, and code rejects any answer that names another feature or contradicts the verdict.")

# ----------------------------- Global ---------------------------------------
with tab_global:
    g = ui.load_json("shap_global.json")
    if g is None:
        ui.missing("Global SHAP results", "python -m src.explain")
    else:
        st.markdown('<span class="pg-muted">Mean |SHAP| per feature on a validation sample of 1,500 URLs per '
                    'class (base model, 42 features).</span>', unsafe_allow_html=True)
        cls_g = st.segmented_control("Class", ["overall"] + config.CLASSES, default="overall")
        cls_g = cls_g or "overall"
        top = pd.DataFrame(list(g[cls_g].items()), columns=["feature", "mean |SHAP|"]).head(15)
        st.altair_chart(ui.hbar(top, "mean |SHAP|", "feature", ui.COLORS.get(cls_g, ui.ACCENT),
                                "mean |SHAP| (log-odds)"), use_container_width=True)
        if g.get("never_used_features"):
            ui.note("Never used by the model: " + ", ".join(g["never_used_features"]) +
                    ". Canonicalization removes the user:password@ part before scoring, so this feature is "
                    "always 0 on the analysed URL.")
        ui.note("Caveat: for defacement the top feature is the number of subdomain labels. In this dataset every "
                "defacement URL was collected with its full host, so part of this signal is a collection "
                "artifact rather than attacker behaviour.")

# ----------------------------- Method ---------------------------------------
with tab_method:
    st.markdown("""
**What SHAP measures.** LightGBM outputs one raw score per class; softmax turns them into probabilities.
TreeExplainer computes, for each class, how much each feature moved the raw score away from the average
(base value). The decomposition is exact: base value + sum of contributions = raw score.

**How to read it.** A positive value pushes the URL towards the class; a negative value pushes it away.
Values are in log-odds, so +0.7 on one feature roughly doubles the odds of the class, all else equal.

**What it does not say.** SHAP explains the *model*, not the world. A feature can matter because of how the
dataset was collected (see the defacement caveat in Global importance). The model only sees the URL text,
so SHAP can never point at page content, hosting or domain age.

**Where the LLM fits.** The LLM is optional and never decides anything. It receives the verdict, the
probabilities and the top SHAP features, and must answer in a fixed JSON schema. Code checks that every
feature it cites was in the evidence and that it states the model's verdict; otherwise the template is used.
""")
