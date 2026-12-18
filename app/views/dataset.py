"""Dataset Explorer: audit, cleaning, splits, domains, URL browser and feature distributions."""
import altair as alt
import pandas as pd
import streamlit as st

import ui
from src import config
from src.features import FEATURES, FEATURE_NAMES

ui.header("Dataset Explorer", "Public malicious-URL dataset (malicious_phish.csv). URLs below are shown as "
          "plain text: they are not links and are never opened.")
audit = ui.load_json("data_audit.json")
if audit is None:
    ui.missing("Data audit", "python -m src.data_prep")
    st.stop()

dom = audit["domain_concentration_by_class"]
ui.kpis([("Raw rows", f"{audit['raw_rows']:,}"), ("Clean rows", f"{audit['clean_rows']:,}"),
         ("Removed", f"{audit['raw_rows'] - audit['clean_rows']:,}", "duplicates, conflicts, label noise"),
         ("Registered domains", f"{sum(v['unique_domains'] for v in dom.values()):,}", "summed per class"),
         ("Domains in >1 split", f"{audit['domains_in_multiple_group_splits']}", "grouped split")])

tab_overview, tab_split, tab_browse, tab_features = st.tabs(
    ["Composition & cleaning", "Splits & domains", "Browse URLs", "Feature distributions"])

with tab_overview:
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### Classes before and after cleaning")
        df = pd.DataFrame([{"class": c, "stage": s, "URLs": audit[k][c]["count"]}
                           for c in config.CLASSES for s, k in [("raw", "raw_label_counts"), ("clean", "clean_label_counts")]])
        chart = alt.Chart(df).mark_bar(height=11).encode(
            y=alt.Y("class:N", sort=config.CLASSES, title=None, axis=ui._axis(grid=False)),
            yOffset=alt.YOffset("stage:N", sort=["raw", "clean"]),
            x=alt.X("URLs:Q", axis=ui._axis(format="~s")),
            color=alt.Color("stage:N", scale=alt.Scale(domain=["raw", "clean"], range=["#4a4e54", ui.ACCENT]),
                            title=None),
            tooltip=["class", "stage", alt.Tooltip("URLs:Q", format=",")])
        st.altair_chart(ui.finish(chart, height=230), use_container_width=True)
        tbl = pd.DataFrame([{"class": c, "raw": audit["raw_label_counts"][c]["count"],
                             "clean": audit["clean_label_counts"][c]["count"],
                             "clean share": audit["clean_label_counts"][c]["share"]} for c in config.CLASSES])
        st.dataframe(tbl.style.format({"raw": "{:,}", "clean": "{:,}", "clean share": "{:.1%}"}),
                     hide_index=True, use_container_width=True)
    with right:
        st.markdown("### Cleaning steps")
        steps = pd.DataFrame([
            ("Raw rows", audit["raw_rows"]),
            ("Exact duplicate rows", audit["exact_duplicate_rows"]),
            ("Duplicates after canonicalization", audit["canonical_duplicate_rows"]),
            ("Canonical URLs with conflicting labels (dropped)", audit["canonical_urls_with_conflicting_labels"]),
            ("Scheme-less 'phishing' rows (label noise, dropped)", audit["dropped_schemeless_phishing"]),
            ("Clean rows", audit["clean_rows"])], columns=["step", "rows"])
        st.dataframe(steps.style.format({"rows": "{:,}"}), hide_index=True, use_container_width=True)
        ui.note("Canonicalization removes the scheme, <code>www.</code>, ports and user-info, and decodes "
                "percent-encoding, so the model cannot learn how each source happened to format its URLs.")
    st.markdown("### Formatting artifacts in the raw data")
    st.markdown('<span class="pg-muted">Share of raw URLs per class with each property. Large differences '
                'between classes are collection artifacts a model would otherwise exploit.</span>',
                unsafe_allow_html=True)
    prof = pd.DataFrame(audit["format_profile_by_class"]).T.reindex(config.CLASSES)
    cols = [c for c in ["had_scheme", "had_www", "had_port", "is_ip_host", "share_percent_encoded", "median_raw_length"]
            if c in prof.columns]
    st.dataframe(prof[cols].style.format({c: "{:.1%}" for c in cols if c != "median_raw_length"}),
                 use_container_width=True)

with tab_split:
    st.markdown("### Grouped split by registered domain")
    st.markdown('<span class="pg-muted">Each registered domain is hashed into one of 100 buckets: 0–14 test, '
                '15–29 validation, 30–99 train. No domain appears in two splits.</span>', unsafe_allow_html=True)
    sp = audit["split_group_label_counts"]
    tbl = pd.DataFrame([{"split": s, **{c: sp[s][c]["count"] for c in config.CLASSES},
                         "total": sum(sp[s][c]["count"] for c in config.CLASSES)} for s in ["train", "val", "test"]])
    st.dataframe(tbl.style.format({c: "{:,}" for c in config.CLASSES + ["total"]}), hide_index=True,
                 use_container_width=True)
    st.markdown("### Most frequent domains per class")
    c = st.segmented_control("Class ", config.CLASSES, default="phishing", key="dom_cls") or "phishing"
    top = pd.DataFrame(list(dom[c]["top_domains"].items()), columns=["domain", "URLs"])
    st.altair_chart(ui.hbar(top, "URLs", "domain", ui.COLORS[c], "URLs", fmt=","), use_container_width=True)
    st.caption(f"{dom[c]['unique_domains']:,} distinct domains; the top 10 hold {dom[c]['top10_share']:.1%} of "
               f"{c} URLs. Training caps each domain at {config.MAX_ROWS_PER_DOMAIN} URLs so large domains do not dominate.")

with tab_browse:
    urls = ui.load_clean_urls()
    if urls is None:
        ui.missing("Clean dataset", "python -m src.data_prep")
    else:
        c1, c2, c3, c4 = st.columns([1.3, 1.3, 2.5, 1])
        cls_f = c1.multiselect("Class", config.CLASSES, default=config.CLASSES)
        split_f = c2.multiselect("Split", ["train", "val", "test"], default=["train", "val", "test"])
        text_f = c3.text_input("URL or domain contains", placeholder="e.g. paypal, .exe, wp-admin")
        n_show = c4.selectbox("Rows", [100, 500, 2000], index=0)
        view = urls[urls.label.isin(cls_f) & urls.split_group.isin(split_f)]
        if text_f:
            view = view[view.url.str.contains(text_f, case=False, regex=False)]
        st.caption(f"{len(view):,} matching URLs; showing a random sample of {min(n_show, len(view)):,}.")
        sample = view.sample(min(n_show, len(view)), random_state=config.SEED) if len(view) else view
        st.dataframe(sample.rename(columns={"label": "class", "split_group": "split"})
                     .style.map(lambda v: f"color: {ui.COLORS.get(v, ui.TEXT)}", subset=["class"]),
                     hide_index=True, use_container_width=True, height=420)
        st.download_button("Download sample (.csv)", sample.to_csv(index=False), "dataset_sample.csv", "text/csv")

with tab_features:
    feats = ui.load_features()
    if feats is None:
        ui.missing("Feature table", "python -m src.spark_features")
    else:
        @st.cache_data(show_spinner=False)
        def train_sample(n_per_class: int = 15000) -> pd.DataFrame:
            tr = feats[feats.split_group == "train"]
            parts = [g.sample(min(n_per_class, len(g)), random_state=config.SEED) for _, g in tr.groupby("label")]
            return pd.concat(parts)[FEATURE_NAMES + ["label"]]

        sample = train_sample()
        f = st.selectbox("Feature", FEATURE_NAMES, index=FEATURE_NAMES.index("n_hyphens"),
                         format_func=lambda n: f"{n}: {FEATURES[n]}")
        left, right = st.columns([1.5, 1], gap="large")
        with left:
            cap = float(sample[f].quantile(0.99)) or 1.0
            d = sample[["label", f]].copy()
            d[f] = d[f].clip(upper=cap)
            chart = alt.Chart(d).transform_density(f, groupby=["label"], as_=[f, "density"], extent=[0, cap]).mark_line(
                strokeWidth=1.8).encode(
                x=alt.X(f"{f}:Q", axis=ui._axis(), title=f"{f} (clipped at 99th percentile)"),
                y=alt.Y("density:Q", axis=ui._axis(), title="density"),
                color=alt.Color("label:N", scale=alt.Scale(domain=config.CLASSES,
                                                           range=[ui.COLORS[c] for c in config.CLASSES]), title=None))
            st.altair_chart(ui.finish(chart, height=300), use_container_width=True)
        with right:
            q = sample.groupby("label")[f].describe(percentiles=[.25, .5, .75])[["mean", "25%", "50%", "75%", "max"]]
            st.dataframe(q.reindex(config.CLASSES).style.format("{:.2f}"), use_container_width=True)
            st.caption("Training split only, up to 15,000 URLs per class.")
