# PhishGuard

Intelligent anti-phishing platform: a four-class URL classifier (benign / phishing / malware /
defacement) built on lexical features, PySpark, LightGBM and SHAP, with an optional LLM
explanation layer, a Red Team evaluation of the model against adversarial URLs, and a web
application to use and inspect all of it.

URLs are only ever handled as strings. Nothing in this project fetches, resolves or
visits a URL.

## Quick start (macOS)

Run everything from the `phishing-detector` folder.

**1. Install** (once):

```bash
brew install libomp openjdk@17
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
echo 'export JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"' >> .venv/bin/activate
```

**2. Data:** place `malicious_phish.csv` in `data/raw/` (see [Data](#data)).

**3. Build the models** (once; training is the long step, about 17 minutes on an Apple M4;
skip this if `models/` and `reports/` already exist):

```bash
source .venv/bin/activate
python -m src.data_prep               # audit, clean, split by domain
python -m src.spark_features          # 44 lexical features with PySpark (~10 s)
python -u -m src.train --trials 30    # baseline + Optuna-tuned LightGBM       (~17 min)
python -m src.evaluate                # test metrics, confusion matrix, speed
python -m src.explain                 # global SHAP
python -m src.redteam.defenses        # adversarially trained model
python -m src.redteam.compare         # Red Team before/after                  (~2 min)
```

**4. Launch the app:**

```bash
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501.

**5. Optional, LLM explanations:** `cp .env.example .env`, put your Anthropic API key in
`.env`, and restart the app. Without a key, every page still works: explanations use a
deterministic template built from the same SHAP evidence.

**Tests:** `python -m pytest -q` (the page tests need the trained models).

## The application

| Section | What it does |
|---|---|
| **Overview** | Dataset size, production-model metrics, robustness, recent analyses, pipeline status, report download |
| **URL Analyzer** | Single URL (verdict, probabilities, reasons), batch scoring (paste or CSV/TXT upload, up to 5,000 URLs, CSV export), analysis history (filter, export, clear) |
| **Explainable AI** | SHAP waterfall for any URL and any class, full feature table, global importance per class, optional LLM explanation |
| **Dataset Explorer** | Class composition before/after cleaning, cleaning steps, formatting artifacts, grouped split, top domains, URL browser, feature distributions per class |
| **Training & Evaluation** | Test metrics for every model (precision, recall, F1, macro-F1, confusion matrix), training log, PySpark benchmark, **live training experiments** scored on validation, downloadable reports |
| **Red Team Lab** | Results of 9 attacks on 7,438 test URLs, exploited features, effect on benign URLs, a lab that attacks any URL against both models, re-run of the full evaluation |
| **Defensive Lab** | Defences and what they target, before/after comparison, held-out attack, per-attack detection, live threshold explorer on the validation split |

Every number shown is read from a result file written by the pipeline (`reports/*.json`)
or computed live from the saved models; none is typed by hand.

Where things are stored:

- Analysis history: `data/history.db` (SQLite, local only, clearable from the app).
- Training experiments: `models/experiments/<run id>/`. They never replace the production
  models and never use the test split.
- Downloadable report: a Markdown summary, plus a ZIP with the raw JSON results, figures
  and history (Overview, or Training & Evaluation → Reports).

## Setup (macOS, Apple Silicon)

```bash
brew install libomp openjdk@17          # OpenMP for LightGBM, Java for PySpark
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

PySpark needs to find Java:

```bash
export JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"
```

## Data

Source: Kaggle, "Malicious URLs dataset" (`malicious_phish.csv`).
Download it manually from the Kaggle page (Kaggle account needed), check the licence
shown on that page, and place the file at `data/raw/malicious_phish.csv`.
The audit script records the file's SHA-256 in `reports/data_audit.json`, so anyone
can check they are using the same file.

## Phase 1 results (measured)

| | Rows |
|---|---|
| Raw | 651,191 (benign 428,103 · defacement 96,457 · phishing 94,111 · malware 32,520) |
| After dedup, conflict removal and phishing-noise filter | 560,632 (benign 423,020 · defacement 95,304 · malware 22,787 · phishing 19,521) |
| Train / val / test (grouped by domain) | 404,216 / 70,649 / 85,767 |

Raw file SHA-256: `d83ce942075dd63e…` (full hash in `reports/data_audit.json`).
With a row-level random split, 82.5% of test rows would share their domain with a
training row. With the domain-grouped split, no domain appears in more than one split.

## Phase 1: audit and split

```bash
python -m src.data_prep
pytest tests/
```

What it does:

1. Checks the schema and that the four expected labels exist.
2. Counts empty rows, exact duplicates, and URLs with conflicting labels.
3. Canonicalizes every URL (`src/canonicalize.py`): strips scheme and `www.`,
   removes port and `user@` prefixes, decodes repeated percent-encoding.
4. Measures formatting differences between classes (source artifacts) and how
   concentrated each class is on a few domains.
5. Drops canonical URLs with conflicting labels, then deduplicates.
   It also drops phishing rows that have no scheme (69,208 rows). Most of these
   are ordinary pages (RFCs on ietf.org, Wikipedia articles, SourceForge projects),
   while the phishing rows that do have a scheme look like real phishing kits. The
   model never sees the scheme, because canonicalization strips it, so this filter
   chooses rows without bringing the formatting artifact back. You can turn it off
   with `DROP_SCHEMELESS_PHISHING` in `src/config.py`.
6. Splits 70/15/15 **by registered domain**: a domain's split is a fixed function of
   its name (MD5 bucket), so no domain appears in two splits. A row-level random split
   is also stored, only to measure how much it would inflate results.

## Phase 2: features

```bash
source .venv/bin/activate          # sets JAVA_HOME
python -m src.spark_features
```

`src/features.py` defines 42 lexical features. `FEATURES` maps each feature name to
the reason it is included. The features are computed on the canonical URL, so the
scheme and `www.` can't influence them. The same `extract_features` function runs in
plain pandas, inside a Spark `pandas_udf`, and in the app for a single URL. The tests
check that the batch and single-URL outputs are identical, and the Spark script checks
Spark against pandas on every row.

Measured on an Apple M4 (10 cores, 16 GB), 560,632 URLs, including parquet read and write,
after the 2 Phase 5 features were added (44 features):

| Engine | Time | Throughput |
|---|---|---|
| pandas, 1 core | 17.8 s | ~31K URLs/s |
| Spark `local[10]`, `pandas_udf` | 9.4 s (+1.4 s session start) | ~60K URLs/s |

Spark and pandas outputs are identical (max difference 0.0). At this size Spark is about 1.9×
faster on 10 cores; JVM↔Python Arrow transfer eats most of the parallel gain. With the original
42 features it was 1.45× faster (10.3 s vs 7.1 s).

## Phase 3: model

```bash
python -m src.train        # baseline + LightGBM + 30 Optuna trials (~17 min on M4)
python -m src.evaluate     # test set, run once
```

Training uses the domain-grouped train split, capped at 200 rows per registered domain
(404,216 → 300,469 rows). Early stopping and Optuna only look at validation. The class
weight strength is tuned like any other hyperparameter; the best value was 0.46, which
falls between no weighting and fully balanced.

**Test set** (85,767 URLs from domains never seen in training or tuning):

| | Baseline (logistic regression) | LightGBM tuned |
|---|---|---|
| Accuracy | 0.714 | 0.886 |
| Macro-F1 | 0.592 | **0.721** (95% CI 0.715–0.726) |
| Benign F1 | 0.805 | 0.929 |
| Phishing F1 | 0.216 | **0.472** (P 0.458, R 0.487) |
| Malware F1 | 0.637 | 0.646 (P 0.960, R 0.487) |
| Defacement F1 | 0.709 | 0.836 |

- **Leakage:** the same recipe on a row-level random split scores macro-F1 0.890 and
  phishing F1 0.684. Splitting by domain shows the difference is mostly memorised domains.
- **Malware recall:** 83% of missed malware URLs come from 5 domains: pastebin.com
  (`/raw/...` payloads), 9779.info, google.com, live.com and chinesevie.com. These are
  mostly payloads hosted on legitimate platforms, which look benign from the URL alone.
  Without those 5 domains, malware recall is 0.847.
- **Speed:** 126,647 URLs/s in batch (model only); a single URL takes a median 17 ms
  end to end (canonicalize, features, predict) with p95 49 ms.
- **Caveat:** the confidence intervals resample rows. Errors cluster by domain, so the
  real uncertainty is larger than these intervals suggest.

## Phase 4: explanations

```bash
python -m src.explain      # global SHAP importance (validation sample, 1,500 per class)
```

- `src/predict.py` (`URLAnalyzer.analyze(url)`) returns the predicted class, the
  probabilities, the top SHAP features for the predicted class, and the features
  pushing towards or away from phishing. It takes ~30 ms per URL after warm-up.
- `src/llm_explainer.py` turns that into plain language with `claude-opus-5-5`. The
  guardrails are enforced in code:
  - The LLM only sees structured evidence (class, probabilities, top 6 features).
  - A JSON schema restricts cited features to the evidence sent.
  - The output is rejected if it doesn't state the classifier's prediction.
  - On any failure (no key, network, refusal, invalid output), a deterministic
    template built from the same evidence is used instead.
  - If the prediction is benign but a malicious class is ≥30%, the advice warns
    rather than reassures.

  To enable the LLM, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`.

What the global SHAP analysis shows:

| Class | Most influential features |
|---|---|
| phishing | n_hyphens, n_slashes, n_special_chars, n_suspicious_keywords, path_length |
| malware | has_executable_ext, is_ip_host, digit_ratio |
| defacement | **n_subdomain_labels**, tld_length, longest_path_token, n_slashes |

`n_subdomain_labels` tops the defacement class because every defacement URL in the data
has no subdomain. That is a trait of how the source was collected. As a result, any
Joomla-style URL (`index.php?option=com_content…`) gets classified as defacement, even on
a harmless domain. `had_userinfo` is never used, because no training URL contains
`user@host`.

## Phase 5: Red Team

```bash
python -m src.redteam.run_attacks            # attack the Phase 3 model
python -m src.redteam.defenses               # train the defended model
python -m src.redteam.compare                # before/after tables and chart
```

See **`reports/redteam_report.md`**. In short: tracking parameters alone let 54% of detected
phishing URLs evade the original model, and an attacker trying every transformation evades
81% (phishing) and 88% (malware). After the defences (canonicalization, look-alike-robust
features, adversarial training, phishing threshold), the share of phishing URLs that stay
detected under every attack rises from 10.1% to 42.9% (malware: 6.2% → 28.5%). The cost is
clean macro-F1 0.721 → 0.694 and benign false positives 4.5% → 7.1%.

Each model stores its feature list in its meta file: the Phase 3 model uses the original 42
features, the defended model uses all 44.

## Phase 6: application

See [The application](#the-application). The production model is the defended model, with its
phishing threshold (0.38): when the threshold rather than the highest probability decides,
the verdict says so. Example URLs in the app use reserved names (`example.com`,
`198.51.100.0/24`).

## Project layout

```
src/          pipeline code (shared by notebook and app): features, training, SHAP,
              LLM layer, history store, experiments, reports, redteam/
tests/        unit tests
data/         raw / processed data (not committed)
models/       trained model artifacts
reports/      audit, metrics, Red Team report, figures
notebooks/    experiment narrative
app/          PhishGuard (Streamlit): streamlit_app.py, ui.py, views/ (one file per section)
docs/         architecture diagram, slides
```
