# Distributed Analytics on Bank Marketing Data (Hadoop · Hive · Spark)

```
Bank_Distributed_Analytics.ipynb  MAIN ENTRY POINT: explanations, GitHub process, live EDA, results
data/bank.csv                 4,521 customers x 17 columns
hive/00_hdfs_setup.sh         HDFS upload + fsck/replication inspection   (needs a Hadoop cluster)
hive/01_create_tables.hql     external raw table -> partitioned Parquet table
hive/02_analysis_queries.hql  8 analytical queries (CTE, window, NTILE, EXPLAIN)
scripts/common.py             SparkSession + explicit schema (single source of truth)
scripts/01_hive_runner.py     runs the .hql files via Spark's Hive support (no cluster needed)
scripts/02_eda_spark.py       EDA in Spark
scripts/03_ml_models.py       Spark ML:  python 03_ml_models.py realistic | with_duration
scripts/04_streaming.py       Structured Streaming: windows, watermark, fraud rules
scripts/05_parallelism.py     partitioning / caching / broadcast / Parquet benchmarks
outputs/                      logs, metrics JSON, charts produced by the runs
REPORT.md                     full write-up
```

## Start here
Open `Bank_Distributed_Analytics.ipynb` (`jupyter lab`) from the project root and run all cells (~1.5 min).
The notebook regenerates from `tools/build_notebook.py`.

## Run the scripts
```bash
pip install -r requirements.txt
cd scripts
python 01_hive_runner.py
python 02_eda_spark.py
python 03_ml_models.py realistic        # ~3.5 min on 1 core
python 03_ml_models.py with_duration    # ~3.5 min
python 04_streaming.py                  # ~75 s
python 05_parallelism.py                # ~2 min
```
On a real cluster replace `local[*]` in `common.py` with `yarn` (spark-submit --master yarn)
and read from `hdfs://...` instead of `data/bank.csv`.
