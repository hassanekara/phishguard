"""Phase 2: distributed feature extraction with a Spark pandas_udf, plus an
honest benchmark against plain pandas on the same data.

Run from the project root (venv active, so JAVA_HOME is set):
    python -m src.spark_features

What it does
  1. pandas path:  read clean parquet -> extract_features -> write parquet (timed)
  2. Spark path:   same, with extract_features wrapped in a pandas_udf (timed)
  3. Checks both outputs are identical, row by row.
  4. Writes data/processed/features.parquet and reports/feature_benchmark.json.

How the pandas_udf works
  Spark splits the table into Arrow batches (10,000 rows by default) and
  sends each batch to a Python worker as pandas Series. Our UDF rebuilds a
  small DataFrame from those Series, calls the SAME extract_features used
  everywhere else, and returns a DataFrame that Spark turns into a struct
  column. Workers run in parallel, one per core.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

import pandas as pd

from src import config
from src.features import FEATURE_NAMES, INPUT_COLUMNS, extract_features

META_COLUMNS = ["row_id", "label", "label_id", "split_group", "split_random", "registered_domain"]
FEATURES_PARQUET = config.DATA_PROCESSED / "features.parquet"
SPARK_OUTPUT_DIR = config.DATA_PROCESSED / "features_spark"
BENCHMARK_JSON = config.REPORTS_DIR / "feature_benchmark.json"


def load_clean() -> pd.DataFrame:
    if not config.CLEAN_PARQUET.exists():
        sys.exit("Run `python -m src.data_prep` first.")
    df = pd.read_parquet(config.CLEAN_PARQUET)
    df.insert(0, "row_id", range(len(df)))  # stable key to compare outputs
    return df


# --------------------------------------------------------------------------
# pandas path
# --------------------------------------------------------------------------
def run_pandas(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    feats = extract_features(df[INPUT_COLUMNS])
    out = pd.concat([df[META_COLUMNS], feats], axis=1)
    out.to_parquet(FEATURES_PARQUET, index=False)
    return out, time.perf_counter() - t0


# --------------------------------------------------------------------------
# Spark path
# --------------------------------------------------------------------------
def build_spark():
    # Python workers must find our `src` package and use the same interpreter.
    os.environ["PYTHONPATH"] = str(config.ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    if "JAVA_HOME" not in os.environ:
        sys.exit("JAVA_HOME is not set. Activate the venv: source .venv/bin/activate")

    from pyspark.sql import SparkSession
    return (SparkSession.builder
            .master("local[*]")
            .appName("url-features")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def make_feature_udf():
    from pyspark.sql.functions import pandas_udf
    from pyspark.sql.types import DoubleType, StructField, StructType

    # nullable=True is required: Arrow batches coming back from pandas are
    # always marked nullable, and Spark rejects a mismatch (seen in testing).
    schema = StructType([StructField(name, DoubleType(), nullable=True) for name in FEATURE_NAMES])

    @pandas_udf(schema)
    def feature_udf(canonical: pd.Series, host: pd.Series, path: pd.Series, query: pd.Series,
                    registered_domain: pd.Series, is_ip_host: pd.Series, is_punycode: pd.Series,
                    has_non_ascii: pd.Series, had_userinfo: pd.Series, had_port: pd.Series,
                    decode_rounds: pd.Series) -> pd.DataFrame:
        frame = pd.DataFrame({
            "canonical": canonical, "host": host, "path": path, "query": query,
            "registered_domain": registered_domain, "is_ip_host": is_ip_host,
            "is_punycode": is_punycode, "has_non_ascii": has_non_ascii,
            "had_userinfo": had_userinfo, "had_port": had_port, "decode_rounds": decode_rounds,
        })
        return extract_features(frame).reset_index(drop=True)

    return feature_udf


def run_spark(spark, df_with_ids: pd.DataFrame) -> tuple[pd.DataFrame, float, int]:
    from pyspark.sql.functions import col

    # Write the input (with row_id) once so Spark reads it from disk like a real job.
    input_path = config.DATA_PROCESSED / "spark_input.parquet"
    df_with_ids[META_COLUMNS + [c for c in INPUT_COLUMNS if c != "registered_domain"]] \
        .to_parquet(input_path, index=False)
    shutil.rmtree(SPARK_OUTPUT_DIR, ignore_errors=True)

    feature_udf = make_feature_udf()
    t0 = time.perf_counter()
    sdf = spark.read.parquet(str(input_path))
    n_partitions = spark.sparkContext.defaultParallelism * 2
    sdf = sdf.repartition(n_partitions)
    result = sdf.select(*META_COLUMNS,
                        feature_udf(*[col(c) for c in INPUT_COLUMNS]).alias("f")) \
                .select(*META_COLUMNS, "f.*")
    result.write.mode("overwrite").parquet(str(SPARK_OUTPUT_DIR))
    elapsed = time.perf_counter() - t0

    out = pd.read_parquet(SPARK_OUTPUT_DIR)
    input_path.unlink(missing_ok=True)
    return out, elapsed, n_partitions


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------
def compare(pandas_out: pd.DataFrame, spark_out: pd.DataFrame) -> dict:
    a = pandas_out.sort_values("row_id").reset_index(drop=True)
    b = spark_out.sort_values("row_id").reset_index(drop=True)
    same_rows = len(a) == len(b) and (a["row_id"].to_numpy() == b["row_id"].to_numpy()).all()
    max_abs_diff = float((a[FEATURE_NAMES] - b[FEATURE_NAMES]).abs().max().max()) if same_rows else None
    return {"same_row_ids": bool(same_rows), "max_abs_feature_difference": max_abs_diff}


def main() -> None:
    df = load_clean()
    n = len(df)
    print(f"Rows: {n:,}  Features: {len(FEATURE_NAMES)}")

    pandas_out, t_pandas = run_pandas(df)
    print(f"pandas (1 core):        {t_pandas:6.1f}s  -> {n / t_pandas:,.0f} URLs/s")

    t0 = time.perf_counter()
    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")
    t_startup = time.perf_counter() - t0
    cores = spark.sparkContext.defaultParallelism
    try:
        spark_out, t_spark, n_parts = run_spark(spark, df)
    finally:
        spark.stop()
    print(f"Spark local[{cores}]:     {t_spark:6.1f}s  -> {n / t_spark:,.0f} URLs/s "
          f"(+{t_startup:.1f}s session startup, {n_parts} partitions)")

    check = compare(pandas_out, spark_out)
    print(f"Outputs identical: rows={check['same_row_ids']}, "
          f"max |difference| = {check['max_abs_feature_difference']}")

    report = {
        "rows": n, "n_features": len(FEATURE_NAMES),
        "pandas_seconds": round(t_pandas, 2), "pandas_urls_per_second": round(n / t_pandas),
        "spark_cores": cores, "spark_partitions": n_parts,
        "spark_seconds": round(t_spark, 2), "spark_urls_per_second": round(n / t_spark),
        "spark_session_startup_seconds": round(t_startup, 2),
        "machine": "Apple M4, 10 cores, 16 GB RAM",
        **check,
    }
    with open(BENCHMARK_JSON, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"Saved {FEATURES_PARQUET.name} and {BENCHMARK_JSON.name}")


if __name__ == "__main__":
    main()
