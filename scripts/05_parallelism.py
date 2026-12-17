"""
05_parallelism.py - Efficient data handling through data parallelism (Objective 5)

Each experiment changes ONE thing and measures wall-clock time (median of 3 runs).
The 4.5k-row file is replicated to ~900k rows so differences are measurable.

Experiments
  A. Number of partitions (degree of parallelism) for a group-by
  B. spark.sql.shuffle.partitions: Spark default (200) vs tuned
  C. cache() vs recomputing for repeated queries
  D. Broadcast join vs sort-merge (shuffle) join
  E. File format: CSV vs Parquet (columnar, compressed)
  F. Partition skew check with spark_partition_id()
  G. Parallelism: local[1] vs local[4] (honest note on this machine's CPU count)

NOTE: timings depend on the machine. The sandbox this was developed in has
1 CPU core, so G cannot show true multi-core speedup; on a multi-core
machine or cluster, A and G are where the gains are largest.
"""
import os, time, json, statistics, shutil
import pandas as pd
from pyspark.sql import functions as F
from common import get_spark, load_bank, out

REPLICAS = 200
results = {}


def bench(label, fn, runs=3):
    fn()                                  # warm-up (JIT, file cache) - not timed
    ts = []
    for _ in range(runs):
        t = time.time(); fn(); ts.append(time.time() - t)
    med = statistics.median(ts)
    print(f"  {label:48s} {med:7.2f}s   (runs: {', '.join(f'{x:.2f}' for x in ts)})")
    return round(med, 3)


def build_big(spark):
    base = load_bank(spark)
    reps = spark.range(REPLICAS).withColumnRenamed("id", "rep")
    # perturb balance/age slightly per replica so the copies are not identical
    return (base.crossJoin(reps)
            .withColumn("balance", F.col("balance") + (F.col("rep") % 7).cast("int"))
            .drop("rep"))


# =============================================================== setup
spark = get_spark("Bank-Parallel", master="local[4]", shuffle_partitions=8)
big = build_big(spark)
PARQ = out("parallel", "bank_big_parquet", "x")[:-2]
CSV = out("parallel", "bank_big_csv", "x")[:-2]
for p in (PARQ, CSV):
    shutil.rmtree(p, ignore_errors=True)
big.repartition(8).write.mode("overwrite").parquet(PARQ)
big.repartition(8).write.mode("overwrite").option("header", True).csv(CSV)
size = lambda d: sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if not f.startswith(("_", "."))) / 1e6
print(f"Rows: {spark.read.parquet(PARQ).count():,}   Parquet: {size(PARQ):.1f} MB   CSV: {size(CSV):.1f} MB")
results["E_size_mb"] = {"csv": round(size(CSV), 1), "parquet": round(size(PARQ), 1)}

agg = lambda d: d.groupBy("job", "month").agg(F.avg("balance"), F.count("*"),
                                               F.avg((F.col("y") == "yes").cast("int"))).collect()

# ======================================================= A. partitions
print("\nA. Number of partitions (group-by on ~900k rows, data already in memory)")
data = spark.read.parquet(PARQ).cache()
data.count()
results["A_partitions"] = {}
for n in (1, 2, 4, 8, 32, 200):
    d = data.repartition(n)
    results["A_partitions"][n] = bench(f"repartition({n})", lambda d=d: agg(d))

# =================================================== B. shuffle partitions
print("\nB. spark.sql.shuffle.partitions")
results["B_shuffle_partitions"] = {}
for n in (200, 8, 4):
    spark.conf.set("spark.sql.shuffle.partitions", str(n))
    spark.conf.set("spark.sql.adaptive.enabled", "false")      # isolate the setting itself
    results["B_shuffle_partitions"][n] = bench(f"shuffle.partitions={n} (AQE off)", lambda: agg(data))
spark.conf.set("spark.sql.shuffle.partitions", "200")
spark.conf.set("spark.sql.adaptive.enabled", "true")
results["B_shuffle_partitions"]["200_with_AQE"] = bench("shuffle.partitions=200 (AQE ON)", lambda: agg(data))
spark.conf.set("spark.sql.shuffle.partitions", "8")

# ========================================================== C. caching
print("\nC. cache() vs recompute: 5 different queries on the same derived dataset")
def derive():
    return (spark.read.parquet(PARQ)
            .withColumn("balance_log", F.signum("balance") * F.log1p(F.abs("balance")))
            .withColumn("is_yes", (F.col("y") == "yes").cast("int")))
queries = lambda d: [d.groupBy(c).agg(F.avg("balance_log"), F.avg("is_yes")).collect()
                     for c in ("job", "marital", "education", "month", "poutcome")]
results["C_cache"] = {"no_cache": bench("no cache (re-read + re-derive each query)", lambda: queries(derive()))}
cached = derive().cache(); cached.count()
results["C_cache"]["cache"] = bench("cache()", lambda: queries(cached))
cached.unpersist()

# ====================================================== D. join strategy
print("\nD. Join: broadcast vs sort-merge (900k rows x 12-row job lookup)")
lookup = spark.createDataFrame([(j, i) for i, j in enumerate(
    ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
     "self-employed", "services", "student", "technician", "unemployed", "unknown"])], ["job", "job_code"])
spark.conf.set("spark.sql.adaptive.enabled", "false")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
results["D_join"] = {"sort_merge": bench("sort-merge join (broadcast disabled)",
                     lambda: data.join(lookup, "job").groupBy("job_code").count().collect())}
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", str(10 * 1024 * 1024))
results["D_join"]["broadcast"] = bench("broadcast hash join",
                     lambda: data.join(F.broadcast(lookup), "job").groupBy("job_code").count().collect())
spark.conf.set("spark.sql.adaptive.enabled", "true")

# ============================================================== E. format
print("\nE. File format (read + aggregate)")
results["E_format"] = {
    "csv": bench("CSV (schema supplied, 17 columns parsed)",
                 lambda: agg(spark.read.option("header", True).csv(CSV, schema=load_bank(spark).schema))),
    "parquet": bench("Parquet (reads only the 4 needed columns)", lambda: agg(spark.read.parquet(PARQ))),
}

# ============================================================== F. skew
print("\nF. Partition balance (rows per partition) after different strategies")
def part_sizes(d):
    return [r["count"] for r in d.groupBy(F.spark_partition_id().alias("p")).count().collect()]
skew = {}
for name, d in [("repartition(8) round-robin", data.repartition(8)),
                ("repartition(8, 'month') hash on skewed key", data.repartition(8, "month"))]:
    s = part_sizes(d)
    skew[name] = {"min": min(s), "max": max(s), "max_over_mean": round(max(s) / (sum(s) / len(s)), 2)}
    print(f"  {name:45s} min={min(s):>7,} max={max(s):>7,} max/mean={skew[name]['max_over_mean']}")
results["F_skew"] = skew

data.unpersist()
spark.stop()

# ======================================================= G. local[1] vs [4]
print(f"\nG. Cores available to this machine: {os.cpu_count()}")
results["G_local_master"] = {"cpu_count": os.cpu_count()}
for m in ("local[1]", "local[4]"):
    sp = get_spark("Bank-Parallel-G", master=m, shuffle_partitions=8)
    d = sp.read.parquet(PARQ).repartition(8).cache(); d.count()
    results["G_local_master"][m] = bench(f"master={m}", lambda: agg(d))
    sp.stop()

with open(out("parallel", "results.json"), "w") as f:
    json.dump(results, f, indent=2)

# ------------------------------------------------------------------ plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(16, 8))
def bar(a, d, title, color="#2a6f97"):
    a.bar([str(k) for k in d], list(d.values()), color=color); a.set_title(title); a.set_ylabel("seconds")
bar(ax[0, 0], results["A_partitions"], "A. partitions")
bar(ax[0, 1], results["B_shuffle_partitions"], "B. shuffle.partitions", "#e76f51")
bar(ax[0, 2], results["C_cache"], "C. cache", "#2a9d8f")
bar(ax[1, 0], results["D_join"], "D. join strategy", "#e9c46a")
bar(ax[1, 1], results["E_format"], "E. file format", "#8d99ae")
bar(ax[1, 2], {k: v for k, v in results["G_local_master"].items() if k != "cpu_count"}, "G. local[1] vs local[4]", "#6d597a")
plt.tight_layout(); plt.savefig(out("parallel", "benchmarks.png"), dpi=110)
shutil.rmtree(CSV, ignore_errors=True)       # keep the repo small
shutil.rmtree(PARQ, ignore_errors=True)
print("\nSaved outputs/parallel/results.json and benchmarks.png")
