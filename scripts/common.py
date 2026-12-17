"""
common.py - shared helpers for the Bank Marketing distributed-computing project.

Every script imports get_spark() and load_bank() so that the session
configuration and schema are defined in exactly ONE place.
"""
import os
from pyspark.sql import SparkSession
from pyspark.sql.types import (StructType, StructField, IntegerType, StringType)

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(PROJECT_DIR, "data", "bank.csv")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")

# Explicit schema: faster than inferSchema (no extra pass over the data) and
# protects the pipeline against silent type drift when new files arrive.
BANK_SCHEMA = StructType([
    StructField("age", IntegerType(), True),
    StructField("job", StringType(), True),
    StructField("marital", StringType(), True),
    StructField("education", StringType(), True),
    StructField("default", StringType(), True),
    StructField("balance", IntegerType(), True),
    StructField("housing", StringType(), True),
    StructField("loan", StringType(), True),
    StructField("contact", StringType(), True),
    StructField("day", IntegerType(), True),
    StructField("month", StringType(), True),
    StructField("duration", IntegerType(), True),
    StructField("campaign", IntegerType(), True),
    StructField("pdays", IntegerType(), True),
    StructField("previous", IntegerType(), True),
    StructField("poutcome", StringType(), True),
    StructField("y", StringType(), True),
])


def get_spark(app_name="BankMarketing", master="local[*]", shuffle_partitions=8):
    """Create (or reuse) a SparkSession.

    shuffle_partitions defaults to 8 instead of Spark's 200: with only ~4.5k
    rows, 200 tiny shuffle tasks would spend more time on scheduling than on work.
    """
    spark = (SparkSession.builder
             .appName(app_name)
             .master(master)
             .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
             .config("spark.driver.memory", "1500m")
             # larger thread stack: avoids a StackOverflowError (deep regex recursion in
             # the JDK) that stream-execution threads can hit when a query is stopped mid-batch
             .config("spark.driver.extraJavaOptions", "-Xss16m")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.sql.adaptive.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_bank(spark, path=DATA_PATH):
    """Read bank.csv with the explicit schema."""
    return (spark.read
            .option("header", True)
            .schema(BANK_SCHEMA)
            .csv(path))


def out(*parts):
    """Build (and create) an output path under outputs/."""
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
