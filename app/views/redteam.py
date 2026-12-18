"""Red Team Lab: attack results on the test set, and a live lab to attack any URL."""
import subprocess
import sys

import altair as alt
import pandas as pd
import streamlit as st

import ui
from src import config
from src.redteam.attacks import ALL_ATTACKS, apply

CONFIGS = {"base": "Base", "defended (no threshold)": "Defended, no threshold", "defended": "Defended (production)"}
DESCRIPTIONS = {
    "param_padding": "adds harmless tracking parameters (utm_source, lang, ...)",
    "percent_encode": "percent-encodes letters of keywords in the path",
    "homoglyph_keywords": "swaps letters for look-alikes in path and subdomains (login → l0gin)",
    "subdomain_to_path": "moves the brand from the subdomain into the path",
    "tld_swap": "registers the same name under a common TLD (.xyz → .com)",
    "userinfo_prefix": "prepends a trusted name as user-info (www.bank.com@evil)",
    "drop_extension": "removes the executable extension (/a.exe → /a)",
    "ip_to_domain": "replaces a raw IP by a plain-looking domain",
    "compound": "chains every applicable attack",
}

ui.header("Red Team Lab", "We attack our own classifier. The attacker controls the malicious URL they send "
          "(their domain, subdomains, path and query) and wants it classified as benign, without breaking the link.")
comp = ui.load_json("redteam_comparison.json")
models = ui.require_models()

tab_res, tab_lab, tab_run = st.tabs(["Results on the test set", "Attack a URL", "Re-run evaluation"])

with tab_res:
    if comp is None:
        ui.missing("Red Team results", "python -m src.redteam.compare")
    else:
        sel = st.segmented_control("Model", list(CONFIGS), default="base", format_func=CONFIGS.get) or "base"
        r = comp[sel]["attacks"]
        ui.kpis([("Seed URLs", f"{r['n_seeds']:,}", "phishing + malware, test split"),
                 ("Adversarial URLs", f"{r['n_adversarial_urls']:,}"),
                 ("Best-of evasion", f"{ui.pct(r['best_of']['phishing'])} / {ui.pct(r['best_of']['malware'])}",
                  "phishing / malware"),
                 ("Robust detection", f"{ui.pct(r['robust_detection_rate']['phishing'])} / "
                                      f"{ui.pct(r['robust_detection_rate']['malware'])}",
                  "detected under every attack")])
        rows = []
        for a, row in r["per_attack"].items():
            for c in ["phishing", "malware"]:
                rows.append({"attack": a, "class": c, "applicable": row[c]["applicable"],
                             "detected before": row[c]["detected_before"], "detected after": row[c]["detected_after"],
                             "evasion rate": row[c]["evasion_rate"]})
        df = pd.DataFrame(rows)
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.markdown("### Evasion rate per attack")
            st.caption("Share of URLs detected before the attack that become 'benign' after it. "
                       "Attacks applicable to fewer than 50 URLs are hidden from the chart.")
            plot = df[df.applicable >= 50]
            chart = alt.Chart(plot).mark_bar(height=10).encode(
                y=alt.Y("attack:N", title=None, axis=ui._axis(grid=False)),
                yOffset=alt.YOffset("class:N"),
                x=alt.X("evasion rate:Q", axis=ui._axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("class:N", scale=alt.Scale(domain=["phishing", "malware"],
                                                           range=[ui.COLORS["phishing"], ui.COLORS["malware"]]), title=None),
                tooltip=["attack", "class", alt.Tooltip("evasion rate:Q", format=".1%"), "applicable"])
            st.altair_chart(ui.finish(chart, height=380), use_container_width=True)
        with right:
            st.markdown("### Table")
            st.dataframe(df.style.format({"detected before": "{:.1%}", "detected after": "{:.1%}",
                                          "evasion rate": "{:.1%}", "applicable": "{:,}"}),
                         hide_index=True, use_container_width=True, height=420)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("### Features the attacks exploit")
            st.caption("Largest drop of the feature's SHAP contribution towards 'benign' (more negative = pushed "
                       "towards benign), averaged over attacked URLs.")
            att = st.selectbox("Attack", list(r["vulnerable_features"]))
            vf = pd.DataFrame(list(r["vulnerable_features"][att].items()), columns=["feature", "shift towards benign"])
            st.dataframe(vf.style.format({"shift towards benign": "{:+.3f}"}), hide_index=True, use_container_width=True)
        with c2:
            st.markdown("### Side effect on benign URLs")
            st.caption("False-positive rate on 5,000 benign test URLs after the same harmless transformations.")
            fp = pd.DataFrame([{"transformation": t, "false-positive rate": v}
                               for t, v in r["benign_false_positive_rate"].items()])
            st.dataframe(fp.style.format({"false-positive rate": "{:.1%}"}), hide_index=True, use_container_width=True)
            ab = r["ablation_percent_encode_without_decoding"]
            ui.note(f"Canonicalization ablation: percent-encoding evades {ui.pct(ab['evasion_rate_with_decoding'])} "
                    f"of detections with decoding on, and {ui.pct(ab['evasion_rate_without_decoding'])} with it off.")
        report = config.REPORTS_DIR / "redteam_report.md"
        if report.exists():
            st.download_button("Download Red Team report (.md)", report.read_text(), "redteam_report.md", "text/markdown")

with tab_lab:
    st.markdown('<span class="pg-muted">Every attack is applied to the URL string and the result is scored by '
                'both models. Nothing is visited. Attacks that do not apply to the URL are listed as such.</span>',
                unsafe_allow_html=True)
    with st.form("lab", border=False):
        c1, c2 = st.columns([6, 1])
        lab_url = c1.text_input("URL", value="http://signin.example.tk/webscr/login.php?cmd=_login-submit",
                                label_visibility="collapsed").strip()
        c2.form_submit_button("Attack", type="primary", use_container_width=True)
    if lab_url:
        variants = {"(original)": lab_url}
        for name in ALL_ATTACKS:
            adv = apply(name, lab_url, config.SEED)
            variants[name] = adv
        valid = {k: v for k, v in variants.items() if v}
        try:
            scored = {m: models[m].predict_batch(list(valid.values())) for m in ["base", "defended"] if m in models}
        except Exception as exc:
            st.error(f"Could not score this input: {exc}")
            st.stop()
        rows = []
        for name, url in variants.items():
            row = {"attack": name, "attacked URL": url or "not applicable"}
            for m, res in scored.items():
                if url:
                    i = list(valid).index(name)
                    row[f"{m} verdict"] = res.verdict.iloc[i]
                    row[f"{m} P(benign)"] = res.p_benign.iloc[i]
                else:
                    row[f"{m} verdict"], row[f"{m} P(benign)"] = "–", None
            rows.append(row)
        out = pd.DataFrame(rows)
        verdict_cols = [c for c in out.columns if c.endswith("verdict")]
        styled = out.style.map(lambda v: f"color: {ui.COLORS.get(v, ui.TEXT)}", subset=verdict_cols).format(
            {c: (lambda v: "–" if v is None or v != v else ui.pct(v)) for c in out.columns if c.endswith("P(benign)")})
        st.dataframe(styled, hide_index=True, use_container_width=True, height=390)
        orig = {m: out.loc[0, f"{m} verdict"] for m in scored}
        evaded = {m: [r["attack"] for r in rows[1:] if r[f"{m} verdict"] == "benign" and orig[m] != "benign"]
                  for m in scored}
        for m, names in evaded.items():
            if orig[m] == "benign":
                st.markdown(f"- **{m}**: the original URL is already classified benign.")
            else:
                st.markdown(f"- **{m}**: {len(names)} of {sum(1 for r in rows[1:] if r['attacked URL'] != 'not applicable')} "
                            f"applicable attacks evade" + (f" ({', '.join(names)})" if names else ""))
        with st.expander("What each attack does"):
            st.markdown("\n".join(f"- **{k}**: {v}" for k, v in DESCRIPTIONS.items()))

with tab_run:
    st.markdown("Re-runs the full adversarial evaluation (`python -m src.redteam.compare`): 7,438 seed URLs, "
                "about 34,000 attacked URLs, three model configurations. It takes about two minutes and "
                "overwrites the result files in `reports/`.")
    confirm = st.checkbox("I understand the result files will be overwritten")
    if st.button("Run evaluation", type="primary", disabled=not confirm):
        with st.spinner("Running the Red Team evaluation (about 2 minutes)..."):
            proc = subprocess.run([sys.executable, "-m", "src.redteam.compare"], cwd=config.ROOT,
                                  capture_output=True, text=True, timeout=1800)
        if proc.returncode == 0:
            st.success("Evaluation finished; the results above are updated.")
            st.cache_data.clear()
        else:
            st.error("The evaluation failed.")
        st.code((proc.stdout or "")[-4000:] + (proc.stderr or "")[-2000:], language="text")
