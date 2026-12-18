"""URL Analyzer: single URL, batch, and history."""
import io

import pandas as pd
import streamlit as st

import ui
from src import config
from src.llm_explainer import template_explanation

MAX_BATCH = 5000
EXAMPLES = {  # synthetic: reserved names (example.*) and documentation IP range 198.51.100.0/24
    "Look-alike login": "http://paypal.com.account-verify.example.com/signin/webscr?cmd=login",
    "Executable on IP": "http://198.51.100.7:8080/bins/payload.exe",
    "CMS article": "http://www.example.com/index.php?option=com_content&view=article&id=12",
    "Ordinary page": "https://en.wikipedia.org/wiki/Phishing",
}

ui.header("URL Analyzer", "Classifies a URL from its text alone. The URL is never opened, fetched or "
          "resolved, so it is safe to paste live phishing links here.")
models = ui.require_models()
hist = ui.history()

tab_single, tab_batch, tab_history = st.tabs(["Single URL", "Batch", "History"])

# ----------------------------- Single ---------------------------------------
with tab_single:
    def _use_example(url: str) -> None:
        st.session_state.an_input = url
        st.session_state.an_submitted = url

    with st.form("single", border=False):
        c_url, c_model, c_btn = st.columns([6, 1.6, 1])
        typed = c_url.text_input("URL", key="an_input", placeholder="Paste a URL, e.g. http://login.example.top/verify",
                                 label_visibility="collapsed")
        model_name = c_model.selectbox("Model", list(models), format_func=lambda m: ui.MODEL_LABELS[m],
                                       label_visibility="collapsed", key="an_model")
        if c_btn.form_submit_button("Analyze", type="primary", use_container_width=True):
            st.session_state.an_submitted = typed.strip()
            st.session_state.an_saved = None

    st.markdown('<span class="pg-muted">Synthetic examples:</span>', unsafe_allow_html=True)
    for col, (label, ex) in zip(st.columns(len(EXAMPLES) + 2), EXAMPLES.items()):
        col.button(label, on_click=_use_example, args=(ex,), use_container_width=True)

    url = st.session_state.get("an_submitted", "")
    if url:
        if len(url) > 4096:
            st.error("URL longer than 4,096 characters: refusing to analyse it.")
            st.stop()
        try:
            a = models[model_name].analyze(url)
        except Exception as exc:  # malformed input should never crash the page
            st.error(f"Could not analyse this input: {exc}")
            st.stop()
        key = (url, model_name)
        if st.session_state.get("an_saved") != key:   # store once per submission
            hist.add_analysis(a, model_name, source="single")
            st.session_state.an_saved = key
        st.session_state.xai_url = url

        st.markdown("&nbsp;", unsafe_allow_html=True)
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            rule = "" if a["decision_rule"] == "highest probability" else \
                f' · flagged by the phishing threshold ({models[model_name].phishing_threshold})'
            st.markdown(f'{ui.verdict(a["predicted_class"])}&nbsp;&nbsp;<span class="pg-muted">'
                        f'P = {a["confidence"]:.1%}{rule} · {a["analysis_ms"]} ms</span>', unsafe_allow_html=True)
            st.markdown("### Class probabilities")
            st.markdown(ui.prob_bars(a["probabilities"]), unsafe_allow_html=True)
            st.markdown("### URL as analysed")
            ui.mono(a["canonical"])
            st.markdown(f'<span class="pg-muted">registered domain: {a["registered_domain"]}</span>',
                        unsafe_allow_html=True)
        with right:
            e = template_explanation(a)
            st.markdown("### Summary")
            st.markdown(e["summary"])
            st.markdown("\n".join(f"- **{r['feature']}**: {r['explanation']}" for r in e["reasons"][:4]))
            st.markdown(f"**Recommended action.** {e['recommended_action']}")
            if st.button("Open full SHAP explanation", icon=":material/insights:"):
                st.switch_page("views/explain.py")

# ----------------------------- Batch ----------------------------------------
with tab_batch:
    st.markdown(f'<span class="pg-muted">One URL per line, or a CSV/TXT file (a column named "url", or the '
                f'first column). Up to {MAX_BATCH:,} URLs.</span>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1], gap="large")
    text = c1.text_area("URLs", height=160, label_visibility="collapsed",
                        placeholder="http://example.com/login\nhttp://198.51.100.7/a.exe")
    upload = c2.file_uploader("File", type=["csv", "txt"], label_visibility="collapsed")
    model_b = c2.selectbox("Model ", list(models), format_func=lambda m: ui.MODEL_LABELS[m], key="batch_model")
    save = c2.checkbox("Save results to history", value=True)
    if st.button("Analyze batch", type="primary"):
        urls = [l for l in text.splitlines() if l.strip()]
        if upload is not None:
            try:
                raw = upload.getvalue().decode("utf-8", errors="replace")
                if upload.name.endswith(".csv"):
                    df_in = pd.read_csv(io.StringIO(raw), dtype=str)
                    col = "url" if "url" in df_in.columns else df_in.columns[0]
                    urls += df_in[col].dropna().tolist()
                else:
                    urls += [l for l in raw.splitlines() if l.strip()]
            except Exception as exc:
                st.error(f"Could not read the file: {exc}")
        if not urls:
            st.warning("No URLs given.")
        elif len(urls) > MAX_BATCH:
            st.error(f"{len(urls):,} URLs: the limit is {MAX_BATCH:,}.")
        else:
            with st.spinner(f"Analysing {len(urls):,} URLs..."):
                res = models[model_b].predict_batch(urls)
            if save:
                hist.add_batch(res, model_b)
            st.session_state.batch_result = res

    res = st.session_state.get("batch_result")
    if res is not None and not res.empty:
        counts = res.verdict.value_counts()
        ui.kpis([("URLs", f"{len(res):,}")] + [(c, f"{int(counts.get(c, 0)):,}") for c in config.CLASSES])
        show = res[["verdict", "confidence", "url", "registered_domain"] + [f"p_{c}" for c in config.CLASSES]]
        st.dataframe(ui.color_verdicts(show).format({"confidence": "{:.1%}", **{f"p_{c}": "{:.1%}" for c in config.CLASSES}}),
                     hide_index=True, use_container_width=True, height=380)
        st.download_button("Download results (.csv)", res.to_csv(index=False), "phishguard_batch.csv", "text/csv")

# ----------------------------- History --------------------------------------
with tab_history:
    df = hist.list()
    if df.empty:
        st.markdown('<span class="pg-muted">No analyses yet. Every URL you analyse is stored locally in '
                    '<code>data/history.db</code>.</span>', unsafe_allow_html=True)
    else:
        counts = df.verdict.value_counts()
        ui.kpis([("Analysed", f"{len(df):,}")] + [(c, f"{int(counts.get(c, 0)):,}") for c in config.CLASSES])
        c1, c2, c3 = st.columns([2, 2, 3])
        verdicts = c1.multiselect("Verdict", config.CLASSES, default=config.CLASSES)
        query = c2.text_input("Contains", placeholder="filter by text")
        view = df[df.verdict.isin(verdicts)]
        if query:
            view = view[view.url.str.contains(query, case=False, regex=False)]
        show = view[["created_at", "verdict", "confidence", "url", "model", "source"]]
        st.dataframe(ui.color_verdicts(show).format({"confidence": "{:.1%}"}), hide_index=True,
                     use_container_width=True, height=420)
        d1, d2, _ = st.columns([1.2, 1.2, 4])
        d1.download_button("Download history (.csv)", df.to_csv(index=False), "phishguard_history.csv", "text/csv",
                           use_container_width=True)
        with d2.popover("Clear history", use_container_width=True):
            st.markdown(f"Delete all {len(df):,} stored analyses? This cannot be undone.")
            if st.button("Delete history", type="primary"):
                hist.clear()
                st.rerun()
