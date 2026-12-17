"""
02_eda_spark.py - Exploratory Data Analysis with Apache Spark (Objective 2)

Everything heavy (counts, group-bys, quantiles, correlations) runs in Spark.
Only the tiny aggregated result tables are converted to pandas for plotting,
which is the standard pattern: never toPandas() the raw data at scale.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from common import get_spark, load_bank, out

spark = get_spark("Bank-EDA")
df = load_bank(spark).cache()          # reused many times below -> cache once
n = df.count()
print(f"\n=== 1. SHAPE ===\nrows={n}, columns={len(df.columns)}")
df.printSchema()

# ------------------------------------------------------------------ quality
print("=== 2. DATA QUALITY ===")
nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns])
print("Null counts per column:")
nulls.show(truncate=False)

cat_cols = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "poutcome", "y"]
num_cols = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]

# In this dataset missing values are encoded as the literal string "unknown"
unk = df.select([F.sum((F.col(c) == "unknown").cast("int")).alias(c)
                 for c in cat_cols if c != "y"])
print("Hidden missing values ('unknown' strings):")
unk.show(truncate=False)
print("Duplicate rows:", n - df.dropDuplicates().count())

# ----------------------------------------------------------- numeric summary
print("=== 3. NUMERIC SUMMARY ===")
df.select(num_cols).summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max").show()

# skewness / kurtosis show which features need transformation
df.select([F.round(F.skewness(c), 2).alias(f"skew_{c}") for c in num_cols]).show()

# ----------------------------------------------------------------- target
print("=== 4. TARGET (y = subscribed to term deposit) ===")
target = df.groupBy("y").count().withColumn("pct", F.round(F.col("count") / n * 100, 2))
target.show()

# ------------------------------------------------- conversion by category
print("=== 5. SUBSCRIPTION RATE BY CATEGORY ===")
rates = {}
for c in ["job", "marital", "education", "default", "housing", "loan",
          "contact", "month", "poutcome"]:
    r = (df.groupBy(c)
           .agg(F.count("*").alias("customers"),
                F.round(F.avg((F.col("y") == "yes").cast("int")) * 100, 2).alias("sub_rate_pct"))
           .orderBy(F.desc("sub_rate_pct")))
    rates[c] = r.toPandas()
    print(f"-- {c}")
    r.show(20, truncate=False)

# -------------------------------------------------------------- outliers
print("=== 6. OUTLIERS (IQR rule, computed with approxQuantile) ===")
rows = []
for c in ["age", "balance", "duration", "campaign", "previous"]:
    q1, q3 = df.approxQuantile(c, [0.25, 0.75], 0.001)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    k = df.filter((F.col(c) < lo) | (F.col(c) > hi)).count()
    rows.append((c, lo, hi, k, round(k / n * 100, 2)))
spark.createDataFrame(rows, ["feature", "lower_fence", "upper_fence", "n_outliers", "pct"]).show()

# --------------------------------------------------------- pdays sentinel
print("=== 7. pdays = -1 SENTINEL ===")
df.groupBy(F.when(F.col("pdays") == -1, "never contacted before").otherwise("contacted before").alias("grp")) \
  .agg(F.count("*").alias("customers"),
       F.round(F.avg((F.col("y") == "yes").cast("int")) * 100, 2).alias("sub_rate_pct")).show()

# ---------------------------------------------------------- correlations
print("=== 8. CORRELATION WITH TARGET (point-biserial via Pearson on 0/1) ===")
dfn = df.withColumn("y_num", (F.col("y") == "yes").cast("int"))
corr = [(c, round(dfn.stat.corr(c, "y_num"), 3)) for c in num_cols]
corr_df = spark.createDataFrame(corr, ["feature", "corr_with_y"]).orderBy(F.desc(F.abs("corr_with_y")))
corr_df.show()

# ---------------------------------------------------------- duration insight
print("=== 9. CALL DURATION vs OUTCOME ===")
dfn.groupBy("y").agg(F.round(F.avg("duration"), 1).alias("avg_duration_s"),
                     F.round(F.expr("percentile_approx(duration, 0.5)"), 1).alias("median_duration_s")).show()

# ------------------------------------------------------------------ plots
print("=== 10. SAVING PLOTS ===")
fig, ax = plt.subplots(3, 3, figsize=(17, 13))
for a, (c, pdf) in zip(ax.ravel(), rates.items()):
    pdf = pdf.sort_values("sub_rate_pct")
    a.barh(pdf[c], pdf["sub_rate_pct"], color="#2a6f97")
    a.axvline(11.52, color="red", ls="--", lw=1, label="overall 11.5%")
    a.set_title(f"Subscription rate by {c}")
    a.set_xlabel("% subscribed")
    a.legend(fontsize=7)
plt.tight_layout()
plt.savefig(out("eda", "subscription_rate_by_category.png"), dpi=110)
plt.close()

# numeric histograms (binned in Spark, plotted from the small bin table)
fig, ax = plt.subplots(2, 3, figsize=(16, 8))
for a, c in zip(ax.ravel(), ["age", "balance", "duration", "campaign", "pdays", "previous"]):
    lo, hi = df.approxQuantile(c, [0.01, 0.99], 0.001)
    width = max((hi - lo) / 30, 1)
    b = (df.filter((F.col(c) >= lo) & (F.col(c) <= hi))
           .withColumn("bin", F.floor((F.col(c) - lo) / width) * width + lo)
           .groupBy("bin", "y").count().toPandas())
    for lab, col in [("no", "#adb5bd"), ("yes", "#e76f51")]:
        s = b[b.y == lab]
        a.bar(s["bin"], s["count"], width=width * 0.9, color=col, label=f"y={lab}", alpha=0.85)
    a.set_title(f"{c} (1st-99th percentile)")
    a.legend(fontsize=7)
plt.tight_layout()
plt.savefig(out("eda", "numeric_distributions.png"), dpi=110)
plt.close()

# monthly campaign volume vs conversion
months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
m = rates["month"].set_index("month").reindex(months)
fig, a1 = plt.subplots(figsize=(10, 5))
a1.bar(m.index, m["customers"], color="#adb5bd")
a1.set_ylabel("customers contacted")
a2 = a1.twinx()
a2.plot(m.index, m["sub_rate_pct"], color="#d62828", marker="o")
a2.set_ylabel("subscription rate %")
plt.title("Campaign volume vs conversion by month")
plt.tight_layout()
plt.savefig(out("eda", "month_volume_vs_conversion.png"), dpi=110)
plt.close()

# save key tables as CSV for the report
corr_df.toPandas().to_csv(out("eda", "correlation_with_target.csv"), index=False)
for c, pdf in rates.items():
    pdf.to_csv(out("eda", f"rate_by_{c}.csv"), index=False)
print("Saved plots + tables to outputs/eda/")
spark.stop()
