"""
01_hive_runner.py - execute the HiveQL files (hive/*.hql) using Spark's Hive support.

On a real cluster you would run:  hive -f 01_create_tables.hql --hivevar RAW_LOCATION=...
Here a local Hive metastore (embedded Derby) + local warehouse dir emulate that, so the
SAME .hql files are executed and their results captured.
"""
import os, re, shutil, sys
from pyspark.sql import SparkSession
from common import PROJECT_DIR, out

WORK = os.path.join(PROJECT_DIR, "outputs", "hive_runtime")
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK)
os.chdir(WORK)                                    # derby metastore_db is created in cwd

RAW_DIR = os.path.join(WORK, "raw")              # plays the role of the HDFS directory
os.makedirs(RAW_DIR)
shutil.copy(os.path.join(PROJECT_DIR, "data", "bank.csv"), RAW_DIR)

spark = (SparkSession.builder.appName("Bank-Hive").master("local[*]")
         .config("spark.sql.warehouse.dir", os.path.join(WORK, "warehouse"))
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.driver.extraJavaOptions", "-Xss16m")
         .config("spark.ui.showConsoleProgress", "false")
         .enableHiveSupport().getOrCreate())
spark.sparkContext.setLogLevel("ERROR")


def statements(path):
    text = open(path).read().replace("${hivevar:RAW_LOCATION}", "file://" + RAW_DIR)
    text = re.sub(r"--[^\n]*", "", text)         # strip comments
    return [s.strip() for s in text.split(";") if s.strip()]


for f in ("01_create_tables.hql", "02_analysis_queries.hql"):
    print(f"\n################ {f} ################")
    for i, stmt in enumerate(statements(os.path.join(PROJECT_DIR, "hive", f)), 1):
        head = " ".join(stmt.split())[:90]
        print(f"\n--- [{i}] {head}{'...' if len(stmt) > 90 else ''}")
        res = spark.sql(stmt)
        if stmt.upper().startswith(("SELECT", "WITH")):
            res.show(30, truncate=False)
        elif stmt.upper().startswith("EXPLAIN"):
            print(res.collect()[0][0][:1800])

spark.sql("SHOW PARTITIONS bank_db.bank_curated").show(20, truncate=False)
spark.stop()
