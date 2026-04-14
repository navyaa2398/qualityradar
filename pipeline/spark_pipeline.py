"""
pipeline/spark_pipeline.py

PySpark batch auditing pipeline for processing annotation data at scale.

Reads raw annotations and gold labels, computes per-annotator quality
metrics in parallel, and writes results to an output path.

Usage:
    spark-submit pipeline/spark_pipeline.py \
        --input s3://annotations/incoming/ \
        --gold s3://annotations/gold/ \
        --output s3://annotations/audit_results/
"""

import argparse
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def build_spark_session(app_name: str = "QualityRadarPipeline"):
    from pyspark.sql import SparkSession
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", "200")
        .getOrCreate()
    )


def run_pipeline(input_path: str, gold_path: str, output_path: str) -> None:
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, StringType

    spark = build_spark_session()
    logger.info(f"Reading annotations from {input_path}")

    # Load annotations
    annotations_df = (
        spark.read.json(input_path)
        .select("annotation_id", "annotator_id", "task_id", "label", "confidence", "timestamp")
        .withColumn("confidence", F.col("confidence").cast(DoubleType()))
    )

    # Load gold labels
    gold_df = (
        spark.read.json(gold_path)
        .select(
            F.col("task_id").alias("gold_task_id"),
            F.col("label").alias("gold_label"),
            F.col("category"),
        )
    )

    # Join annotations with gold
    joined = (
        annotations_df
        .join(gold_df, annotations_df.task_id == gold_df.gold_task_id, "inner")
        .withColumn("is_correct", (F.col("label") == F.col("gold_label")).cast("int"))
    )

    # Per-annotator aggregates
    annotator_stats = (
        joined.groupBy("annotator_id")
        .agg(
            F.count("*").alias("n_tasks"),
            F.mean("is_correct").alias("accuracy"),
            F.mean("confidence").alias("mean_confidence"),
            F.sum(
                F.when((F.col("label") == "correct") & (F.col("gold_label") == "correct"), 1).otherwise(0)
            ).alias("tp"),
            F.sum(
                F.when((F.col("label") == "correct") & (F.col("gold_label") != "correct"), 1).otherwise(0)
            ).alias("fp"),
            F.sum(
                F.when((F.col("label") != "correct") & (F.col("gold_label") == "correct"), 1).otherwise(0)
            ).alias("fn"),
        )
        .withColumn("precision", F.col("tp") / (F.col("tp") + F.col("fp") + F.lit(1e-9)))
        .withColumn("recall",    F.col("tp") / (F.col("tp") + F.col("fn") + F.lit(1e-9)))
        .withColumn("f1",
            2 * F.col("precision") * F.col("recall") / (F.col("precision") + F.col("recall") + F.lit(1e-9))
        )
        .withColumn("run_date", F.lit(datetime.now().strftime("%Y-%m-%d")))
    )

    # Per-category error rates
    category_errors = (
        joined.groupBy("annotator_id", "category")
        .agg(
            F.count("*").alias("n"),
            F.mean((F.col("is_correct") == 0).cast("int")).alias("error_rate"),
        )
        .filter(F.col("n") >= 5)
    )

    # Write outputs
    logger.info(f"Writing annotator stats to {output_path}/annotator_stats")
    annotator_stats.write.mode("overwrite").parquet(f"{output_path}/annotator_stats")

    logger.info(f"Writing category errors to {output_path}/category_errors")
    category_errors.write.mode("overwrite").parquet(f"{output_path}/category_errors")

    n = annotator_stats.count()
    logger.info(f"Pipeline complete: processed {n} annotators")
    spark.stop()


def main():
    parser = argparse.ArgumentParser(description="QualityRadar Spark Pipeline")
    parser.add_argument("--input",  required=True, help="Input annotations path (JSON/JSONL)")
    parser.add_argument("--gold",   required=True, help="Gold labels path (JSON/JSONL)")
    parser.add_argument("--output", required=True, help="Output path for audit results (Parquet)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    run_pipeline(args.input, args.gold, args.output)


if __name__ == "__main__":
    main()
