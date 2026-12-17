"""Builds Bank_Distributed_Analytics.ipynb (run once; then execute with nbconvert)."""
import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

# ───────────────────────────── 0. TITLE ─────────────────────────────
md("""
# Distributed Analytics on Bank Marketing Data
### Hadoop · Hive · Spark SQL · Spark ML · Structured Streaming

**Dataset:** `bank.csv` (4,521 customers × 17 columns) **Target:** `y` – did the client subscribe to a term deposit?

> This notebook is the **main entry point of the project**. It (1) explains the whole process, (2) shows how the project is organised on **GitHub**, (3) runs a **live Spark exploratory data analysis**, and (4) summarises the Hive, ML, streaming and parallelism work, whose scripts live in `scripts/` and `hive/` and whose saved results are loaded here.

## Table of contents
1. Business problem & objectives
2. How the rubric is covered
3. GitHub: repository, structure and process
4. Environment setup
5. Data loading with an explicit schema
6. **Exploratory Data Analysis (live, Spark)**
7. Hadoop & Hive layer
8. Preprocessing & feature engineering
9. Predictive modelling & validation
10. Real-time transaction analysis (Structured Streaming)
11. Efficient data handling & data parallelism
12. Conclusions, limitations and next steps
13. Presentation / video outline
""")

md("""
## 1. Business problem & objectives

A bank phones customers to sell a **term deposit**. Only about **11.5 %** say yes, so most calls are wasted. The questions are:

* Which customers should be called first?
* What patterns separate buyers from non-buyers?
* How would the same platform monitor live transactions for fraud?
* How do we process this efficiently when data grows from thousands to billions of rows?

| # | Objective (from the brief) | Where it is done |
|---|---|---|
| 1 | Data analysis and management with **Hadoop + Hive** | Section 7, `hive/` |
| 2 | **EDA with Spark** | Section 6 (live) and `scripts/02_eda_spark.py` |
| 3 | **Predictive modelling** with Spark ML | Sections 8-9, `scripts/03_ml_models.py` |
| 4 | **Real-time** analysis with Spark Streaming | Section 10, `scripts/04_streaming.py` |
| 5 | **Data parallelism** | Section 11, `scripts/05_parallelism.py` |
""")

md("""
## 2. How the grading rubric is covered

| Rubric item | Weight | Evidence in this project |
|---|---|---|
| Distributed computing concepts | 10 % | HDFS blocks/replication, Hive external vs managed tables, Spark lazy evaluation, shuffles, partitions, caching, broadcast (Sections 7, 11) |
| Data analysis & management | 15 % | Raw → curated (Parquet, partitioned) Hive layers, 8 HiveQL queries (Section 7) |
| EDA & preprocessing | 15 % | Section 6 (quality, distributions, target analysis, outliers, correlations) and Section 8 (documented preprocessing decisions) |
| Model development & validation | 15 % | 3 models, grid search + 3-fold CV, stratified split, class weights, PR-AUC, lift, **leakage experiment** (Section 9) |
| Real-time processing | 10 % | Tumbling and sliding windows, watermark, output modes, stream-static join, 2 fraud rules (Section 10) |
| Efficiency & parallelism | 10 % | 7 measured experiments including ones that did **not** speed up (Section 11) |
| Innovation & creativity | 5 % | Leakage study, lift/gains analysis, upsert sink for update-mode streams, honest benchmarking |
| Documentation & presentation | 20 % | This notebook, `README.md`, `REPORT.md`, video outline (Section 13) |
""")

# ───────────────────────────── 3. GITHUB ─────────────────────────────
md("""
## 3. GitHub: repository, structure and process

### 3.1 Repository location
Replace the placeholders with **your own** account and repository name:

```
https://github.com/<your-username>/bank-distributed-analytics
```

Colab / nbviewer links (work once the repository is public):

```
https://colab.research.google.com/github/<your-username>/bank-distributed-analytics/blob/main/Bank_Distributed_Analytics.ipynb
https://nbviewer.org/github/<your-username>/bank-distributed-analytics/blob/main/Bank_Distributed_Analytics.ipynb
```

### 3.2 Repository structure

```
bank-distributed-analytics/
├── Bank_Distributed_Analytics.ipynb   ← this notebook (main entry point)
├── README.md                          ← quick start & file map
├── REPORT.md                          ← full written report, mapped to the rubric
├── requirements.txt                   ← Python dependencies
├── .gitignore                         ← excludes Spark/Hive runtime junk and big benchmark data
├── data/
│   └── bank.csv                       ← raw dataset (375 KB, fine for Git)
├── hive/
│   ├── 00_hdfs_setup.sh               ← upload to HDFS, fsck, replication
│   ├── 01_create_tables.hql           ← external raw table → partitioned Parquet table
│   └── 02_analysis_queries.hql        ← 8 analytical HiveQL queries
├── scripts/
│   ├── common.py                      ← SparkSession + explicit schema (single source of truth)
│   ├── 01_hive_runner.py              ← runs the .hql files via Spark's Hive support
│   ├── 02_eda_spark.py                ← full EDA as a script
│   ├── 03_ml_models.py                ← Spark ML (realistic | with_duration)
│   ├── 04_streaming.py                ← Structured Streaming
│   └── 05_parallelism.py              ← performance experiments
├── outputs/                           ← logs, metrics (JSON/CSV) and charts produced by the runs
└── tools/build_notebook.py            ← regenerates this notebook
```

### 3.3 Process: from local folder to GitHub

```bash
# 1. Create an EMPTY repository on github.com (New repository → no README/licence) named bank-distributed-analytics

# 2. In the project folder
cd bank_project
git init -b main
git add .
git status                       # check that .gitignore removed runtime junk
git commit -m "Initial commit: Hive, Spark EDA/ML, streaming, parallelism"

# 3. Connect and push
git remote add origin https://github.com/<your-username>/bank-distributed-analytics.git
git push -u origin main

# 4. Day-to-day workflow (feature branches keep main working)
git checkout -b feature/model-tuning
#   ... edit, run, test ...
git add scripts/03_ml_models.py outputs/ml/metrics_realistic.json
git commit -m "Tune GBT grid; add lift metric"
git push -u origin feature/model-tuning     # then open a Pull Request on GitHub

# 5. Mark the submitted version
git tag -a v1.0 -m "Submission version"
git push origin v1.0
```

**Why these choices**
* `data/bank.csv` is small, so it is committed to keep the project reproducible; for large data you would keep only a download script (or use Git LFS / HDFS).
* `.gitignore` removes `metastore_db/`, `spark-warehouse/`, checkpoints and the ~80 MB benchmark datasets, which are regenerated by the scripts.
* Results (`outputs/*.json`, `*.csv`, `*.png`) **are** committed so reviewers can see results without a 10-minute re-run.
* Commit messages state *what* and *why*; a `v1.0` tag freezes the graded version.
* This environment could not create the GitHub repository for you, so the commands above must be run from your own machine and account.
""")

# ───────────────────────────── 4. SETUP ─────────────────────────────
md("""
## 4. Environment setup

Requirements: **Java 17 or 21**, Python ≥ 3.10 and `pip install -r requirements.txt` (PySpark 4.x, pandas, matplotlib, pyarrow). The notebook was tested with PySpark 4.3.0 and OpenJDK 21 on a machine with **1 CPU core and 3 GB RAM**.

`scripts/common.py` holds the shared Spark configuration:
* `spark.sql.shuffle.partitions = 8` instead of the default 200 – with ~4.5 k rows, 200 tiny tasks cost more than the work itself (measured in Section 11).
* an **explicit schema**, which avoids an extra pass over the file for `inferSchema` and guards against type drift.
""")

code("""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown
from pyspark.sql import functions as F

PROJECT = os.getcwd()                               # notebook sits in the project root
sys.path.insert(0, os.path.join(PROJECT, "scripts"))
from common import get_spark, load_bank, BANK_SCHEMA

pd.set_option("display.max_columns", 50, "display.width", 140)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})

spark = get_spark("Bank-Notebook", master="local[*]")
print("Spark version :", spark.version)
print("Default parallelism (cores) :", spark.sparkContext.defaultParallelism)
""")

# ───────────────────────────── 5. LOAD ─────────────────────────────
md("""
## 5. Data loading with an explicit schema

**Dataset dictionary**

| Column | Type | Meaning |
|---|---|---|
| age, balance, day, duration, campaign, pdays, previous | integer | age; account balance; day of last contact; last call length (s); contacts this campaign; days since previous campaign (`-1` = never contacted); contacts before this campaign |
| job, marital, education, default, housing, loan, contact, month, poutcome | string | categorical attributes (`"unknown"` encodes missing) |
| **y** | string | **target** – subscribed to term deposit (`yes`/`no`) |

Spark is **lazily evaluated**: `spark.read...` only builds a plan; work happens at an *action* (`count`, `show`, `collect`). We `cache()` the DataFrame because the EDA reuses it dozens of times.
""")

code("""
df = load_bank(spark).cache()
n = df.count()                      # first action: triggers the read and fills the cache
print(f"rows = {n:,}   columns = {len(df.columns)}   partitions = {df.rdd.getNumPartitions()}")
df.printSchema()
df.show(5, truncate=False)
""")

# ───────────────────────────── 6. EDA ─────────────────────────────
md("""
## 6. Exploratory Data Analysis (live, Spark)

> **Pattern used throughout:** heavy work (counts, group-bys, quantiles) runs in Spark; only the **small aggregated result** is converted to pandas for plotting. Calling `toPandas()` on raw data would not scale.

### 6.1 Data quality
We check for true nulls, hidden missing values (the string `"unknown"`) and duplicates.
""")

code("""
cat_cols = ["job","marital","education","default","housing","loan","contact","month","poutcome"]
num_cols = ["age","balance","day","duration","campaign","pdays","previous"]

nulls  = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).toPandas().T
nulls.columns = ["null_count"]
unk    = df.select([F.sum((F.col(c) == "unknown").cast("int")).alias(c) for c in cat_cols]).toPandas().T
unk.columns = ["unknown_count"]
quality = nulls.join(unk, how="left").fillna(0).astype(int)
quality["unknown_pct"] = (quality["unknown_count"] / n * 100).round(1)
display(quality[(quality.null_count > 0) | (quality.unknown_count > 0)])
print("Total true nulls   :", int(nulls.null_count.sum()))
print("Duplicate rows     :", n - df.dropDuplicates().count())
""")

md("""
**Reading the result.** There are **no true nulls and no duplicates**, but missing data is *hidden* in `"unknown"` strings: `poutcome` (≈82 %), `contact` (≈29 %), `education` and `job` (small). A naive `isNull()` check would have wrongly reported a perfectly clean file. We **keep `unknown` as its own category** because the absence of information is itself predictive (shown below).

### 6.2 Numeric summary and skewness
""")

code("""
summary = df.select(num_cols).summary("count","mean","stddev","min","25%","50%","75%","max").toPandas().set_index("summary").T
skew = df.select([F.skewness(c).alias(c) for c in num_cols]).toPandas().T
skew.columns = ["skewness"]
display(summary.join(skew.round(2)))
""")

md("""
**Reading the result.** `balance` (skew ≈ 6.6), `previous` (≈ 5.9), `campaign` (≈ 4.7) and `duration` (≈ 2.8) are strongly right-skewed: a few extreme values dominate the mean (e.g. balance mean ≈ 1,423 vs median ≈ 444). This is the reason for the **log transformations** in Section 8. `balance` also has negative values (overdrafts), so a signed log is needed.

### 6.3 Target distribution (class imbalance)
""")

code("""
target = df.groupBy("y").count().withColumn("pct", F.round(F.col("count")/n*100, 2)).toPandas()
display(target)
fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.bar(target["y"], target["count"], color=["#adb5bd", "#e76f51"])
for i, r in target.iterrows():
    ax.text(i, r["count"], f'{r["pct"]}%', ha="center", va="bottom")
ax.set_title("Subscribed to term deposit?"); ax.set_ylabel("customers")
plt.show()
""")

md("""
**Reading the result.** Only **11.5 %** of customers subscribed. A model that always answers "no" would be **88.5 % accurate** while finding no buyers at all, so **accuracy is a misleading metric here**. Later we use PR-AUC, recall and lift, plus class weights during training.

### 6.4 Who subscribes? Conversion rate by category
`sub_rate_pct` = share of customers in the group with `y = yes`. The red line is the overall rate (11.5 %).
""")

code("""
rates = {}
for c in cat_cols:
    rates[c] = (df.groupBy(c)
                  .agg(F.count("*").alias("customers"),
                       F.round(F.avg((F.col("y") == "yes").cast("int")) * 100, 2).alias("sub_rate_pct"))
                  .orderBy(F.desc("sub_rate_pct")).toPandas())

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
for ax, (c, pdf) in zip(axes.ravel(), rates.items()):
    pdf = pdf.sort_values("sub_rate_pct")
    ax.barh(pdf[c], pdf["sub_rate_pct"], color="#2a6f97")
    ax.axvline(11.52, color="red", ls="--", lw=1)
    ax.set_title(f"Subscription rate by {c}"); ax.set_xlabel("% subscribed")
plt.tight_layout(); plt.show()
""")

md("""
**Key findings**

| Pattern | Evidence |
|---|---|
| **Previous campaign outcome is the strongest signal** | `poutcome = success` → ~64 % subscribe (only 129 customers) vs ~9 % when unknown |
| Life stage | retired ≈ 23 %, students ≈ 23 % vs blue-collar ≈ 7 % |
| Debt lowers conversion | housing loan ≈ 8.6 % vs 15.3 % without; personal loan ≈ 6.2 % vs 12.5 % |
| Contact channel | `contact = unknown` ≈ 4.6 % vs ≈ 14 % for cellular / telephone |
| Education / marital | tertiary ≈ 14 % vs primary ≈ 9 %; single and divorced ≈ 14-15 % vs married ≈ 10 % |

⚠️ **Small-sample warning.** Some groups are tiny (e.g. only ~20-80 customers contacted in Mar/Sep/Oct/Dec), so their very high rates are **not reliable evidence**; always read the rate together with the `customers` column.

### 6.5 Campaign seasonality: volume vs conversion
""")

code("""
order = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
m = rates["month"].set_index("month").reindex(order)
fig, a1 = plt.subplots(figsize=(10, 4.5))
a1.bar(m.index, m["customers"], color="#adb5bd"); a1.set_ylabel("customers contacted")
a2 = a1.twinx(); a2.plot(m.index, m["sub_rate_pct"], color="#d62828", marker="o"); a2.set_ylabel("subscription rate %")
plt.title("Campaign volume vs conversion by month"); plt.show()
display(m.T)
""")

md("""
**Reading the result.** **May** alone is ~31 % of all calls yet converts at only ~6.7 %: the bank made its heaviest effort in its *least* productive month. The rare months with huge rates are low-volume, so they hint at an opportunity but need more data before acting.

### 6.6 Outliers (IQR rule, computed with `approxQuantile`)
Fences are `Q1 − 1.5·IQR` and `Q3 + 1.5·IQR`. Outliers are **flagged, not deleted**: a large balance or a long call is legitimate information, and tree models are robust to them.
""")

code("""
rows = []
for c in ["age","balance","duration","campaign","previous"]:
    q1, q3 = df.approxQuantile(c, [0.25, 0.75], 0.001)
    lo, hi = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
    k = df.filter((F.col(c) < lo) | (F.col(c) > hi)).count()
    rows.append((c, lo, hi, k, round(k/n*100, 2)))
display(pd.DataFrame(rows, columns=["feature","lower_fence","upper_fence","n_outliers","pct"]))
""")

md("### 6.7 Distributions of numeric features by outcome\nBinning is done in Spark (1st-99th percentile to ignore extreme tails); only the bin counts reach pandas.")

code("""
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, c in zip(axes.ravel(), ["age","balance","duration","campaign","pdays","previous"]):
    lo, hi = df.approxQuantile(c, [0.01, 0.99], 0.001)
    w = max((hi - lo) / 30, 1)
    b = (df.filter((F.col(c) >= lo) & (F.col(c) <= hi))
           .withColumn("bin", F.floor((F.col(c) - lo) / w) * w + lo)
           .groupBy("bin", "y").count().toPandas())
    for lab, col in [("no", "#adb5bd"), ("yes", "#e76f51")]:
        s = b[b.y == lab]; ax.bar(s["bin"], s["count"], width=w*0.9, color=col, alpha=0.85, label=f"y={lab}")
    ax.set_title(c); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md("""
### 6.8 The `pdays = -1` sentinel
The data dictionary says `-1` means *"not previously contacted"*. Feeding `-1` to a model as a number would suggest "contacted one day *before* the campaign". We examine it, then split it into a flag + a clean value in Section 8.
""")

code("""
(df.groupBy(F.when(F.col("pdays") == -1, "never contacted before").otherwise("contacted before").alias("group"))
   .agg(F.count("*").alias("customers"), F.round(F.avg((F.col("y")=="yes").cast("int"))*100, 2).alias("sub_rate_pct"))
   .show(truncate=False))
""")

md("""
**Reading the result.** 82 % of customers were never contacted before (`-1`). Previously-contacted customers convert at roughly 2-3× the rate, so the *flag itself* is informative.

### 6.9 Correlation with the target and the call-duration **leakage** trap
""")

code("""
dfn = df.withColumn("y_num", (F.col("y") == "yes").cast("int"))
corr = pd.DataFrame([(c, dfn.stat.corr(c, "y_num")) for c in num_cols], columns=["feature", "corr_with_y"])
corr = corr.sort_values("corr_with_y", key=abs, ascending=False).round(3)
display(corr)
dfn.groupBy("y").agg(F.round(F.avg("duration"),1).alias("avg_duration_s"),
                     F.expr("percentile_approx(duration, 0.5)").alias("median_duration_s")).show()
""")

md("""
**Reading the result and why it matters.** `duration` has the **highest correlation (≈ 0.40)**: buyers talk for ~553 s on average vs ~226 s for non-buyers. But call length is **only known after the call ends**, which is exactly when the outcome is known. A model using it cannot decide *whom to call*; it is **data leakage** for this business question. We therefore train a *realistic* model without `duration` and a *benchmark* model with it, to measure the inflation (Section 9).

### 6.10 EDA conclusions
1. Clean in format, but missing values hide in `"unknown"`.
2. Heavy class imbalance (11.5 % positive) → use PR-AUC, recall, lift and class weights.
3. Skewed numeric features → log-transform.
4. `pdays = -1` and `duration` need special handling.
5. Most predictive: previous success, contact channel, age/occupation, absence of debt.
""")

# ───────────────────────────── 7. HIVE ─────────────────────────────
md("""
## 7. Hadoop & Hive layer

### 7.1 Concepts
* **HDFS** splits files into blocks (128 MB default) replicated across DataNodes (3× by default) for fault tolerance and parallel reads. Our 375 KB file fits in one block, which illustrates why HDFS is poor for *many small files* and why we convert to **Parquet**.
* **Hive** puts a SQL table on top of files (*schema-on-read*) and translates HiveQL to distributed jobs.
* **External table** (raw layer): dropping it never deletes the source files. **Managed table** (curated layer): Hive owns the data.
* **Partitioning** (`PARTITIONED BY month`) stores each month in its own directory, so `WHERE month='may'` reads only that directory (*partition pruning*). **Parquet** is columnar and compressed, so queries read only the needed columns.

### 7.2 Data flow
```
bank.csv → HDFS /raw → Hive EXTERNAL bank_raw (all STRING) → CAST + label → Hive bank_curated (Parquet, partitioned by month)
```

### 7.3 What was executed
| File | What it does | Run status |
|---|---|---|
| `hive/00_hdfs_setup.sh` | `hdfs dfs -put`, `-ls`, `fsck -blocks -locations`, `-setrep` | **Not executed** (needs a Hadoop cluster) |
| `hive/01_create_tables.hql` | DDL for raw + curated tables, dynamic-partition insert | Executed through **Spark's Hive support** (`scripts/01_hive_runner.py`) |
| `hive/02_analysis_queries.hql` | 8 queries: aggregation, HAVING, partition pruning, CTE, RANK, NTILE, EXPLAIN | Executed the same way |

> **Portability finding.** Spark's Hive support ignores `skip.header.line.count`, so the header row was read as data and Spark 4's strict ANSI casting failed on `CAST('age' AS INT)`. Real Hive honours the property; we added a defensive `WHERE age <> 'age'` that is harmless in both.

The first part of the curated-table DDL:
""")

code("""
print(open("hive/01_create_tables.hql").read()[:1800])
""")

md("""
### 7.4 Two representative queries (run live here with Spark SQL on the same data)
The notebook registers the data as a view so the *same SQL* can run without a metastore. (The complete Hive run is logged in `outputs/hive_log.txt`.)
""")

code("""
df.withColumn("subscribed", (F.col("y") == "yes").cast("tinyint")).createOrReplaceTempView("bank_curated")

print("Q: conversion by age band x debt status (CTE + CASE)")
spark.sql('''
WITH seg AS (
  SELECT subscribed,
         CASE WHEN age < 30 THEN '1. <30' WHEN age < 40 THEN '2. 30-39' WHEN age < 50 THEN '3. 40-49'
              WHEN age < 60 THEN '4. 50-59' ELSE '5. 60+' END AS age_band,
         CASE WHEN housing='yes' OR loan='yes' THEN 'has debt' ELSE 'no debt' END AS debt
  FROM bank_curated)
SELECT age_band, debt, COUNT(*) customers, ROUND(100*AVG(subscribed),2) sub_rate_pct
FROM seg GROUP BY age_band, debt ORDER BY age_band, debt''').show()

print("Q: balance deciles (window function NTILE)")
spark.sql('''
SELECT decile, MIN(balance) min_bal, MAX(balance) max_bal, ROUND(100*AVG(subscribed),2) sub_rate_pct
FROM (SELECT balance, subscribed, NTILE(10) OVER (ORDER BY balance) decile FROM bank_curated) t
GROUP BY decile ORDER BY decile''').show()
""")

md("""
**Reading the result.** Customers **under 30 without a loan convert at ≈ 25 %**, versus ≈ 9.5 % for under-30s with debt: debt status separates customers more than age does. Conversion is **not monotonic in balance** (peak in decile 9), so "wealthier customers buy more" is *not* supported by this data.
""")

# ───────────────────────────── 8. PREPROCESSING ─────────────────────────────
md("""
## 8. Preprocessing & feature engineering

| Issue found in EDA | Treatment | Reason |
|---|---|---|
| `pdays = -1` sentinel | `was_contacted_before` flag + `pdays_clean` (0 if never) | `-1` is a code, not a quantity |
| Skewed `balance` with negatives | signed log: `sign(x)·log(1+|x|)` | tames outliers, keeps overdrafts |
| Skewed `campaign` | `log1p` | same |
| Housing and personal loan | `has_debt` = housing OR loan | strong, compact signal |
| `"unknown"` categories | kept as a category | missingness is predictive |
| Categorical features | `StringIndexer` → `OneHotEncoder` | models need numbers without implied order |
| Scale differences | `StandardScaler` | needed for regularised Logistic Regression |
| 11.5 % positive class | inverse-frequency **class weights** (training only) | stop the model ignoring buyers |
| Leakage | pipeline **fit on train only**; `duration` excluded from the deployable model | no information from test or the future |
""")

code("""
eng = (df
  .withColumn("was_contacted_before", (F.col("pdays") != -1).cast("int"))
  .withColumn("pdays_clean", F.when(F.col("pdays") == -1, 0).otherwise(F.col("pdays")))
  .withColumn("balance_log", F.round(F.signum("balance") * F.log1p(F.abs("balance")), 3))
  .withColumn("campaign_log", F.round(F.log1p("campaign"), 3))
  .withColumn("has_debt", ((F.col("housing") == "yes") | (F.col("loan") == "yes")).cast("int")))
eng.select("pdays","was_contacted_before","pdays_clean","balance","balance_log","campaign","campaign_log",
           "housing","loan","has_debt").show(8)
print("balance skewness  before:", round(df.select(F.skewness("balance")).first()[0], 2),
      " after log:", round(eng.select(F.skewness("balance_log")).first()[0], 2))
""")

md("""
**Reading the result.** The signed log compresses the long positive tail: `balance` skewness falls from ≈ 6.6 to ≈ −1.6 (still not perfectly symmetric, but far less extreme), and the sentinel is no longer misread as a number. The full pipeline (indexers → one-hot → assembler → scaler → model) is in `scripts/03_ml_models.py`.
""")

# ───────────────────────────── 9. MODELS ─────────────────────────────
md("""
## 9. Predictive modelling & validation

**Target:** subscription to a term deposit. (Predicting credit `default` was rejected: only 76 positives = 1.7 %, too few to learn.)

**Protocol**
1. **Stratified 80/20 split** → train 3,662 / test 859 (test has 93 subscribers).
2. **3-fold cross-validation + grid search** per model, optimising **PR-AUC** (more informative than ROC-AUC at 11.5 % prevalence).
3. One final evaluation on the untouched test set. **The model is selected by CV score, never by test score.**

**Why these models**
| Model | Reason |
|---|---|
| Logistic Regression | interpretable baseline; good with one-hot features; coefficients explain drivers |
| Random Forest | captures non-linearities and interactions; robust to scale |
| Gradient-Boosted Trees | usually strongest on tabular data |

**Metrics:** ROC-AUC, PR-AUC, precision/recall/F1 for the "yes" class, confusion matrix, and **lift / cumulative gains** (the business view: *if I call only the top-k % of scored customers, what share of buyers do I reach?*).

> The training takes ~3.5 min per variant on one core, so this notebook **loads the saved results** produced by `scripts/03_ml_models.py`. To re-train: `python scripts/03_ml_models.py realistic` and `... with_duration`.
""")

code("""
def load_metrics(variant):
    r = json.load(open(f"outputs/ml/metrics_{variant}.json"))
    rows = []
    for name, v in r.items():
        if "cv_pr_auc_mean" not in v: continue
        rows.append({"model": name, "CV PR-AUC": v["cv_pr_auc_mean"], "test ROC-AUC": v["test_roc_auc"],
                     "test PR-AUC": v["test_pr_auc"], "precision": v["precision_yes"], "recall": v["recall_yes"],
                     "F1": v["f1_yes"], "accuracy": v["accuracy"],
                     "top-10% captured": v["lift"]["top10pct"]["captured_pct"],
                     "top-20% captured": v["lift"]["top20pct"]["captured_pct"],
                     "top-20% lift": v["lift"]["top20pct"]["lift"], "best params": v["best_params"]})
    return pd.DataFrame(rows).set_index("model"), r

realistic, r_real = load_metrics("realistic")
print("REALISTIC model (no call duration) - what we could deploy")
display(realistic)
print("Baseline 'always no' accuracy on the test set:", r_real["Baseline_always_no"]["accuracy"])
""")

md("""
**Reading the results honestly**

* **Accuracy is a trap:** the "always no" baseline scores **89.2 %**, higher than every model (71-79 %). The models trade accuracy for *finding buyers* (recall ≈ 58-62 %).
* **The three models are statistically indistinguishable.** With only 93 positives in the test set, differences of ±0.02 in ROC-AUC are within noise. We do not claim a winner; Logistic Regression is chosen by CV score and because it is the simplest to explain.
* **Business value:** calling only the top-scored **20 %** of customers reaches **52-58 %** of all buyers (≈ 2.6-2.9× better than random calling).
* **No over-fitting sign:** CV PR-AUC (0.31-0.35) matches test PR-AUC (0.33-0.35).
* Absolute performance is modest (ROC-AUC ≈ 0.75) because without the call itself, customer attributes only partly predict the outcome.
""")

code("""
display(Image("outputs/ml/curves_realistic.png"))
""")

md("""
**Left to right:** ROC curve, precision-recall curve (dashed line = 11 % random baseline) and cumulative gains (dashed diagonal = calling at random). The further the curve is above the diagonal, the more the model helps target calls.

### 9.1 Innovation: quantifying the data-leakage inflation
""")

code("""
leaky, _ = load_metrics("with_duration")
cmp = pd.DataFrame({
    "ROC-AUC (realistic)": realistic["test ROC-AUC"], "ROC-AUC (with duration)": leaky["test ROC-AUC"],
    "PR-AUC (realistic)": realistic["test PR-AUC"],   "PR-AUC (with duration)": leaky["test PR-AUC"],
    "top-20% captured (realistic)": realistic["top-20% captured"], "top-20% captured (with duration)": leaky["top-20% captured"]})
display(cmp)
""")

md("""
**Reading the result.** Adding `duration` lifts ROC-AUC from ≈ 0.74 to ≈ 0.90 and PR-AUC from ≈ 0.34 to ≈ 0.53. This looks excellent, but it is **not a usable model**: the feature does not exist at decision time. Reporting both versions shows how a careless analysis could overstate performance by a large margin.

### 9.2 Interpretation: which features drive the prediction?
""")

code("""
imp = json.load(open("outputs/ml/importance_realistic.json"))
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
rf = imp["rf_importance"][:10][::-1]; lr = imp["lr_coef"][:10][::-1]
ax[0].barh([a for a, _ in rf], [b for _, b in rf], color="#2a6f97"); ax[0].set_title("Random Forest importance")
ax[1].barh([a for a, _ in lr], [b for _, b in lr], color=["#2a9d8f" if b > 0 else "#e76f51" for _, b in lr])
ax[1].set_title("Logistic Regression coefficients (+ raises P(subscribe))")
plt.tight_layout(); plt.show()
""")

md("""
**Reading the result.** Both models independently highlight the same drivers the EDA found: **previous-campaign success** (strongly positive), **unknown contact channel** (negative), being married (negative) and being retired / certain months (positive). Agreement between EDA, a linear model and a tree model is a useful sanity check.
""")

# ───────────────────────────── 10. STREAMING ─────────────────────────────
md("""
## 10. Real-time transaction analysis (Structured Streaming)

We use **Structured Streaming**, the current Spark API (DStreams are legacy). A stream is treated as an *unbounded table* that grows as events arrive; queries run incrementally in micro-batches.

**Design (`scripts/04_streaming.py`)**
```
rate source (60 txn/s) → simulate transactions (amount, channel, out-of-order event time)
        ⋈ broadcast join with the real customer table (balance, job, age)
        → 4 concurrent queries: tumbling window │ sliding window │ burst alerts │ large-txn alerts
```

| Concept | How it is used |
|---|---|
| **Tumbling window** (10 s) | non-overlapping buckets: volume, total and average amount |
| **Sliding window** (30 s every 10 s) | smoothed per-channel trend; each event falls in 3 windows |
| **Watermark** (10 s) | accepts events up to 10 s late, then finalises the window and **frees state**, so memory does not grow forever |
| **Output modes** | `append` = each window emitted once, final; `update` + `foreachBatch` **upsert** = live low-latency view; `append` rows = alerts |
| **Stream-static join** | enrich each transaction with the customer's balance (broadcast, no shuffle of the stream) |
| **Rule R1** | amount > 60 % of balance **and** > 1,500 |
| **Rule R2** | ≥ 4 transactions by one customer within 10 s (burst) |

> **Bug found and fixed:** the first version wrote update-mode windows to the memory sink, which *appends* every update, so the same window appeared 5 times with different counts and the KPIs were wrong. The fix was `foreachBatch` with an upsert for live views and `append` mode for finalised windows.

The job needs ~75 s of wall-clock time, so the notebook shows the results saved from a real run (`outputs/streaming/`). Re-run with `python scripts/04_streaming.py`.
""")

code("""
kpi = pd.read_csv("outputs/streaming/kpi_tumbling.csv", parse_dates=["window_start", "window_end"])
print("Finalised 10-second windows from the saved run (the first window is partial because the stream had just started):")
display(kpi)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].bar(kpi["window_start"].dt.strftime("%H:%M:%S"), kpi["txns"], color="#2a6f97"); ax[0].set_title("Transactions per 10 s window")
ax[1].plot(kpi["window_start"].dt.strftime("%H:%M:%S"), kpi["large_flags"], marker="o", color="#d62828"); ax[1].set_title("Large-transaction flags per window")
for a in ax: a.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.show()
""")

code("""
alerts = pd.read_csv("outputs/streaming/large_txn_alerts.csv")
print(f"{len(alerts)} large-transaction alerts in the saved run. Sample:")
display(alerts.head(8))
""")

md("""
**Observed behaviour:** about **590-610 transactions per finalised window** (60/s × 10 s); 4 concurrent queries processed ≈ 45-74 rows/s each on a single core, keeping up with the source; the watermarked tumbling query held only **2 state rows**, showing that old windows are purged. 12 burst alerts came from the two deliberately "hot" customers.

**Limitations:** transactions and fraud patterns are **simulated**, so no fraud precision/recall is claimed; the rules are hand-written heuristics. A natural extension is to apply the saved ML pipeline (`outputs/ml/model/`) inside `foreachBatch`.
""")

# ───────────────────────────── 11. PARALLELISM ─────────────────────────────
md("""
## 11. Efficient data handling & data parallelism

**Data parallelism** means splitting data into **partitions** that tasks process simultaneously. Spark runs one task per partition per stage; a **shuffle** (group-by, join) moves data between partitions over the network/disk and is the most expensive operation.

To make timings measurable the data was replicated to **904,200 rows**; each number is the **median of 3 runs** after a warm-up (`scripts/05_parallelism.py`, ≈ 2 min).
""")

code("""
res = json.load(open("outputs/parallel/results.json"))
rows = [
 ("E. File format",      "CSV",                         res["E_format"]["csv"],          f'{res["E_size_mb"]["csv"]} MB'),
 ("E. File format",      "Parquet",                     res["E_format"]["parquet"],      f'{res["E_size_mb"]["parquet"]} MB'),
 ("B. shuffle.partitions","200 (Spark default)",        res["B_shuffle_partitions"]["200"], ""),
 ("B. shuffle.partitions","8",                          res["B_shuffle_partitions"]["8"],   ""),
 ("B. shuffle.partitions","4",                          res["B_shuffle_partitions"]["4"],   ""),
 ("B. shuffle.partitions","200 + adaptive execution",   res["B_shuffle_partitions"]["200_with_AQE"], ""),
 ("D. Join",             "sort-merge",                  res["D_join"]["sort_merge"],     ""),
 ("D. Join",             "broadcast",                   res["D_join"]["broadcast"],      ""),
 ("C. Caching",          "no cache",                    res["C_cache"]["no_cache"],      ""),
 ("C. Caching",          "cache()",                     res["C_cache"]["cache"],         ""),
] + [("A. Partition count", f"repartition({k})", v, "") for k, v in res["A_partitions"].items()] \\
  + [("G. Master", k, v, "") for k, v in res["G_local_master"].items() if k != "cpu_count"]
display(pd.DataFrame(rows, columns=["experiment", "setting", "seconds", "size"]))
print("CPU cores on the machine that ran this:", res["G_local_master"]["cpu_count"])
print("Partition skew:", json.dumps(res["F_skew"], indent=1))
display(Image("outputs/parallel/benchmarks.png"))
""")

md("""
**What each experiment teaches**

| Experiment | Finding | Lesson |
|---|---|---|
| **File format** | CSV 74.2 MB → Parquet **6.4 MB** (11.6× smaller); query 1.15 s → 0.37 s | columnar + compressed + column pruning |
| **Shuffle partitions** | default 200 → 0.97 s; 8 → 0.34 s; 4 → 0.27 s; 200 with **AQE** → 0.39 s | the default suits big data, not small; adaptive query execution fixes most of it automatically |
| **Join strategy** | sort-merge 0.88 s vs **broadcast 0.40 s** | broadcast small dimension tables, no shuffle of the big side |
| **Caching** | 1.47 s → 1.00 s over 5 queries | cache what is reused by several actions |
| **Partition skew** | `repartition(8)` is balanced (max/mean 1.0); hashing on `month` gives max/mean **1.86** | a skewed key makes one task do ~2× the work and stalls the stage |
| **Partition count / `local[1]` vs `local[4]`** | **more partitions were slower** (1 → 0.80 s, 200 → 2.80 s) and `local[4]` gave no speed-up | **this machine has 1 core**, so true parallel speed-up is physically impossible; only overhead is visible |

> **Honest note:** the two experiments that would show multi-core gains could not do so here. Re-run `05_parallelism.py` on a multi-core machine or cluster; a common starting point is 2-4 partitions per available core, to be re-measured there.
""")

# ───────────────────────────── 12. CONCLUSION ─────────────────────────────
md("""
## 12. Conclusions, limitations and next steps

### Conclusions
1. **Data management:** a raw → curated (Parquet, partitioned) Hive design; HiveQL reproduced the Spark results exactly (4,521 customers, 521 subscribers = 11.52 %).
2. **EDA:** previous-campaign success, contact channel, life stage and absence of debt best separate buyers; the May campaign was the largest and least productive.
3. **Modelling:** a leakage-free model achieves ROC-AUC ≈ 0.75 and reaches ≈ 52-58 % of buyers by calling the top 20 % of customers (≈ 2.6-2.9× lift). Three model families perform equivalently; the interpretable Logistic Regression was selected on CV.
4. **Streaming:** windows, watermark, upsert and two alert rules run concurrently at the source rate.
5. **Performance:** Parquet, tuned shuffle partitions, AQE and broadcast joins gave the biggest measurable gains; added parallelism did *not* help on a single core.

### Limitations (stated honestly)
* **4.5 k rows:** Spark is overkill at this size; the pipeline is built to scale by changing `local[*]` → `yarn` and the source → `hdfs://`.
* **Single split, 93 test positives:** model rankings are uncertain; repeated CV or more data would tighten them.
* **No year/date:** temporal leakage and trend effects cannot be checked.
* **Simulated streaming data;** HDFS script and a real Hive server were not run here.
* **Correlation is not causation:** e.g. "no debt → higher conversion" does not prove that removing debt causes subscription.

### Next steps
Cost-sensitive threshold tuning (cost of a call vs value of a deposit), probability calibration, scoring inside the stream with the saved pipeline, Delta/Iceberg tables, and running the benchmarks on a multi-node cluster.
""")

md("""
## 13. Presentation / video outline (≈ 8-10 min)

| Time | Content |
|---|---|
| 0:00 | Problem and the 11.5 % base rate |
| 1:00 | Architecture and the GitHub repository (Section 3) |
| 2:00 | Hive: external vs curated tables, partitions |
| 3:30 | EDA: 3 charts - category rates, month volume vs conversion, duration leakage |
| 5:00 | Models: the accuracy trap, lift chart, leakage experiment |
| 6:30 | Streaming demo: windows, watermark, alerts |
| 8:00 | Parallelism table, including what did *not* speed up |
| 9:00 | Limitations and next steps |

**Tips for the recording:** speak to the *interpretation* (the "Reading the result" boxes), not only the code; show one chart per point; state limitations out loud, since an honest limitation scores better than an unsupported claim.
""")

code("""
spark.stop()
print("Spark session closed. End of notebook.")
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "Bank_Distributed_Analytics.ipynb")
print("cells:", len(C))
