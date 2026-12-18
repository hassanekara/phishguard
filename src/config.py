"""Project-wide constants: paths, labels, colours, random seed.

Everything that more than one module needs lives here, so a change
(e.g. a new split ratio) happens in exactly one place.
"""
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SPLITS = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_CSV = DATA_RAW / "malicious_phish.csv"
CLEAN_PARQUET = DATA_PROCESSED / "urls_clean.parquet"
AUDIT_JSON = REPORTS_DIR / "data_audit.json"
LABEL_SAMPLE_CSV = REPORTS_DIR / "label_review_sample.csv"

# --- Labels ----------------------------------------------------------------
# Order matters: it defines the integer class ids used by the model.
CLASSES = ["benign", "phishing", "malware", "defacement"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# Colours used by every chart and by the app (one source of truth).
CLASS_COLORS = {
    "benign": "#3fb950",      # green
    "phishing": "#f85149",    # red
    "malware": "#d29922",     # orange
    "defacement": "#a371f7",  # purple
}

# --- Label-noise filter ----------------------------------------------------
# Phase 1 audit: most "phishing" rows WITHOUT a scheme are ordinary pages
# (RFCs on ietf.org, Wikipedia articles, SourceForge projects). Rows WITH a
# scheme look like genuine phishing. We drop the scheme-less phishing rows.
# The model never sees the scheme (canonicalization strips it), so this
# filter selects rows without re-introducing the formatting artifact.
DROP_SCHEMELESS_PHISHING = True

# --- Training --------------------------------------------------------------
FEATURES_PARQUET = DATA_PROCESSED / "features.parquet"
# Cap rows per registered domain in TRAINING only, so a few huge domains
# (wikipedia.org, mixh.jp, ...) don't dominate what the model learns.
MAX_ROWS_PER_DOMAIN = 200
MODEL_FILE = MODELS_DIR / "lgbm_model.txt"
MODEL_META = MODELS_DIR / "model_meta.json"
BASELINE_FILE = MODELS_DIR / "baseline_logreg.joblib"
DEFENDED_MODEL_FILE = MODELS_DIR / "lgbm_defended.txt"
DEFENDED_MODEL_META = MODELS_DIR / "model_defended_meta.json"
TRAINING_LOG = REPORTS_DIR / "training_log.json"
METRICS_JSON = REPORTS_DIR / "metrics.json"

# --- Reproducibility -------------------------------------------------------
SEED = 42

# Split by hashing the registered domain into 100 buckets.
# Buckets [0, 15) -> test, [15, 30) -> validation, [30, 100) -> train.
TEST_BUCKETS = range(0, 15)
VAL_BUCKETS = range(15, 30)
