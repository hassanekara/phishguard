"""Phase 1: load, audit, clean and split the URL dataset.

Run from the project root:
    python -m src.data_prep                      # uses data/raw/malicious_phish.csv
    python -m src.data_prep --csv path/to/file.csv

Outputs
    reports/data_audit.json          every number reported below, machine-readable
    reports/label_review_sample.csv  50 URLs per class for manual label checking
    data/processed/urls_clean.parquet

The script never fetches or resolves any URL. URLs are treated as strings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from src import config
from src.canonicalize import canonicalize, registered_domain

EXPECTED_COLUMNS = {"url", "type"}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(csv_path) -> pd.DataFrame:
    if not csv_path.exists():
        sys.exit(
            f"Dataset not found at {csv_path}\n"
            "Download malicious_phish.csv from Kaggle (see README) and put it there."
        )
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding_errors="replace")
    df.columns = [c.strip().lower() for c in df.columns]
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        sys.exit(f"Unexpected schema. Missing columns {missing}; found {list(df.columns)}")
    df = df[["url", "type"]].rename(columns={"type": "label"})
    df["label"] = df["label"].str.strip().str.lower()
    return df


# --------------------------------------------------------------------------
# Audit helpers
# --------------------------------------------------------------------------
def label_counts(series: pd.Series) -> dict:
    counts = series.value_counts()
    return {
        label: {"count": int(n), "share": round(n / len(series), 4)}
        for label, n in counts.items()
    }


def per_class_format_profile(df: pd.DataFrame) -> dict:
    """Share of each formatting trait per class.

    Large differences here (e.g. 'had_scheme' near 0% for benign and near
    100% for phishing) reveal source artifacts the model could cheat on.
    """
    traits = ["had_scheme", "had_www", "had_userinfo", "had_port", "had_fragment",
              "is_ip_host", "is_punycode", "has_non_ascii", "parse_error"]
    profile = {}
    for label, group in df.groupby("label"):
        profile[label] = {t: round(float(group[t].mean()), 4) for t in traits}
        profile[label]["share_percent_encoded"] = round(float((group["decode_rounds"] > 0).mean()), 4)
        profile[label]["median_raw_length"] = int(group["url"].str.len().median())
    return profile


def domain_concentration(df: pd.DataFrame, top_n: int = 10) -> dict:
    """Top registered domains per class and how much of the class they cover.

    If 10 domains make up 60% of a class, the model may be learning those
    domains rather than a general pattern.
    """
    result = {}
    for label, group in df.groupby("label"):
        counts = group["registered_domain"].value_counts()
        result[label] = {
            "unique_domains": int(counts.size),
            "top_domains": {d: int(n) for d, n in counts.head(top_n).items()},
            f"top{top_n}_share": round(float(counts.head(top_n).sum() / len(group)), 4),
        }
    return result


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def domain_bucket(domain: str) -> int:
    """Deterministic bucket 0-99 from the registered domain.

    hashlib, not Python's hash(): hash() is randomised per process, which
    would make the split change between runs.
    """
    return int(hashlib.md5(domain.encode("utf-8")).hexdigest(), 16) % 100


def bucket_to_split(bucket: int) -> str:
    if bucket in config.TEST_BUCKETS:
        return "test"
    if bucket in config.VAL_BUCKETS:
        return "val"
    return "train"


def random_split(n_rows: int) -> np.ndarray:
    """Row-level random split with the same ratios. Used only to measure
    how much a naive split inflates the metrics (leakage comparison)."""
    rng = np.random.default_rng(config.SEED)
    draws = rng.random(n_rows)
    return np.where(draws < 0.15, "test", np.where(draws < 0.30, "val", "train"))


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def run(csv_path) -> dict:
    t0 = time.perf_counter()
    audit: dict = {"source_file": csv_path.name, "sha256": sha256_of(csv_path)}

    df = load_raw(csv_path)
    audit["raw_rows"] = len(df)
    audit["raw_label_counts"] = label_counts(df["label"])

    # 1. Label set check: do not assume the four classes exist.
    found = set(df["label"].unique())
    audit["missing_expected_classes"] = sorted(set(config.CLASSES) - found)
    audit["unexpected_labels"] = sorted(found - set(config.CLASSES))
    if audit["missing_expected_classes"]:
        print(f"WARNING: expected classes not found: {audit['missing_expected_classes']}")

    # 2. Empty values.
    empty_url = df["url"].str.strip() == ""
    audit["empty_urls"] = int(empty_url.sum())
    df = df[~empty_url & df["label"].isin(config.CLASSES)].copy()

    # 3. Exact duplicates on the raw string.
    audit["exact_duplicate_rows"] = int(df.duplicated(["url", "label"]).sum())
    raw_conflicts = df.groupby("url")["label"].nunique()
    audit["raw_urls_with_conflicting_labels"] = int((raw_conflicts > 1).sum())

    # 4. Canonicalize every URL.
    canon = pd.DataFrame([canonicalize(u).to_dict() for u in df["url"]], index=df.index)
    df = pd.concat([df, canon], axis=1)

    # 5. Duplicates and conflicts after canonicalization.
    #    Two raw strings that differ only by "http://" or "www." collapse here.
    audit["canonical_duplicate_rows"] = int(df.duplicated(["canonical", "label"]).sum())
    canon_conflicts = df.groupby("canonical")["label"].nunique()
    conflicting_keys = set(canon_conflicts[canon_conflicts > 1].index)
    audit["canonical_urls_with_conflicting_labels"] = len(conflicting_keys)
    audit["conflict_examples"] = (
        df[df["canonical"].isin(conflicting_keys)]
        .groupby("canonical")["label"].apply(lambda s: sorted(set(s)))
        .head(15).to_dict()
    )

    # 6. Registered domain (computed once per unique host; much faster).
    import tldextract
    extractor = tldextract.TLDExtract(suffix_list_urls=())
    host_to_domain = {h: registered_domain(h, extractor) for h in df["host"].unique()}
    df["registered_domain"] = df["host"].map(host_to_domain)
    empty_domain = df["registered_domain"] == ""
    df.loc[empty_domain, "registered_domain"] = df.loc[empty_domain, "canonical"]

    # 7. Audit on the full (pre-cleaning) data, so artifacts are visible.
    audit["format_profile_by_class"] = per_class_format_profile(df)
    audit["domain_concentration_by_class"] = domain_concentration(df)
    domain_label_counts = df.groupby("registered_domain")["label"].nunique()
    audit["domains_spanning_multiple_classes"] = int((domain_label_counts > 1).sum())

    # 8. Clean: drop label conflicts entirely (we cannot know which label is
    #    right), then keep one row per canonical URL.
    df = df[~df["canonical"].isin(conflicting_keys)]
    df = df.drop_duplicates("canonical", keep="first").reset_index(drop=True)

    # 8b. Label-noise filter (see config.DROP_SCHEMELESS_PHISHING for the reasoning).
    if config.DROP_SCHEMELESS_PHISHING:
        noisy = (df["label"] == "phishing") & ~df["had_scheme"]
        audit["dropped_schemeless_phishing"] = int(noisy.sum())
        df = df[~noisy].reset_index(drop=True)

    audit["clean_rows"] = len(df)
    audit["clean_label_counts"] = label_counts(df["label"])

    # 9. Splits.
    df["split_group"] = df["registered_domain"].map(domain_bucket).map(bucket_to_split)
    df["split_random"] = random_split(len(df))
    audit["split_group_label_counts"] = {
        split: label_counts(part["label"]) for split, part in df.groupby("split_group")
    }
    # Leakage check: does any registered domain appear in more than one group split?
    leak = df.groupby("registered_domain")["split_group"].nunique()
    audit["domains_in_multiple_group_splits"] = int((leak > 1).sum())  # must be 0
    # For comparison: how many test rows share a domain with train in the random split?
    train_domains = set(df.loc[df["split_random"] == "train", "registered_domain"])
    rand_test = df[df["split_random"] == "test"]
    audit["random_split_test_rows_with_domain_seen_in_train"] = round(
        float(rand_test["registered_domain"].isin(train_domains).mean()), 4
    )

    # 10. Save outputs.
    df["label_id"] = df["label"].map(config.CLASS_TO_ID).astype("int8")
    keep = ["url", "canonical", "host", "path", "query", "registered_domain",
            "label", "label_id", "split_group", "split_random",
            "had_scheme", "had_www", "had_userinfo", "had_port", "had_fragment",
            "decode_rounds", "is_ip_host", "is_punycode", "has_non_ascii", "parse_error"]
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df[keep].to_parquet(config.CLEAN_PARQUET, index=False)

    sample = df.groupby("label").sample(n=50, random_state=config.SEED)
    sample[["label", "url", "canonical"]].to_csv(config.LABEL_SAMPLE_CSV, index=False)

    audit["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    with open(config.AUDIT_JSON, "w") as fh:
        json.dump(audit, fh, indent=2, default=str)
    return audit


def print_summary(audit: dict) -> None:
    print(f"\nFile: {audit['source_file']}  sha256={audit['sha256'][:16]}...")
    print(f"Raw rows: {audit['raw_rows']:,}")
    print("Raw label counts:")
    for label, v in audit["raw_label_counts"].items():
        print(f"  {label:<12}{v['count']:>9,}  ({v['share']:.1%})")
    if audit["unexpected_labels"]:
        print(f"Unexpected labels (dropped): {audit['unexpected_labels']}")
    print(f"Empty URLs: {audit['empty_urls']}")
    print(f"Exact duplicate rows: {audit['exact_duplicate_rows']:,}")
    print(f"Raw URLs with conflicting labels: {audit['raw_urls_with_conflicting_labels']:,}")
    print(f"Duplicates after canonicalization: {audit['canonical_duplicate_rows']:,}")
    print(f"Canonical URLs with conflicting labels (dropped): "
          f"{audit['canonical_urls_with_conflicting_labels']:,}")

    print("\nFormatting profile by class (possible source artifacts):")
    prof = audit["format_profile_by_class"]
    cols = ["had_scheme", "had_www", "is_ip_host", "share_percent_encoded"]
    print("  " + f"{'class':<12}" + "".join(f"{c:>23}" for c in cols))
    for label, p in prof.items():
        print("  " + f"{label:<12}" + "".join(f"{p[c]:>23.1%}" for c in cols))

    print("\nTop-10 domain share per class (concentration):")
    for label, d in audit["domain_concentration_by_class"].items():
        top3 = ", ".join(list(d["top_domains"])[:3])
        print(f"  {label:<12} unique={d['unique_domains']:>8,}  top10={d['top10_share']:.1%}  e.g. {top3}")

    if "dropped_schemeless_phishing" in audit:
        print(f"\nDropped scheme-less phishing rows (label noise): "
              f"{audit['dropped_schemeless_phishing']:,}")
    print(f"Clean rows: {audit['clean_rows']:,}")
    for label, v in audit["clean_label_counts"].items():
        print(f"  {label:<12}{v['count']:>9,}  ({v['share']:.1%})")
    for split, counts in audit["split_group_label_counts"].items():
        total = sum(v["count"] for v in counts.values())
        detail = "  ".join(f"{k}={v['share']:.1%}" for k, v in counts.items())
        print(f"  {split:<6}{total:>9,}  {detail}")
    print(f"Domains in >1 group split (must be 0): {audit['domains_in_multiple_group_splits']}")
    print(f"Random split: test rows whose domain is also in train: "
          f"{audit['random_split_test_rows_with_domain_seen_in_train']:.1%}")
    print(f"\nRuntime: {audit['runtime_seconds']}s")
    print(f"Full audit: {config.AUDIT_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=str, default=str(config.RAW_CSV))
    args = parser.parse_args()
    from pathlib import Path
    print_summary(run(Path(args.csv)))
