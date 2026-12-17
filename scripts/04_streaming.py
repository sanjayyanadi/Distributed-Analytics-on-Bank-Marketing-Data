"""
04_streaming.py - Real-time transaction analysis (Objective 4)

Uses Spark *Structured* Streaming (the current API; the old DStream API is
legacy). Transactions are simulated from Spark's built-in `rate` source and
enriched with the real customer table (bank.csv) through a stream-static join.

What it demonstrates
  1. Tumbling window  (10 s)           -> live volume / amount KPIs
  2. Sliding window   (30 s every 10 s) -> smoothed trend per channel
  3. Watermark (10 s)                   -> handles late / out-of-order events
                                           and lets Spark drop old window state
  4. Stream-static join (broadcast)     -> enrich with customer balance / job
  5. Rule-based fraud detection
       R1  amount > 60% of the customer's balance AND amount > 1,500
       R2  burst: >= 4 transactions by the same customer in one 10 s window
  6. Multiple concurrent streaming queries sharing one source
  7. Three output modes:
       append      - a window is emitted ONCE, after the watermark proves it is
                     complete (exact, final numbers; costs latency = window + watermark)
       update      - every changed window is emitted on each micro-batch (low
                     latency); consumed here with foreachBatch + UPSERT into a
                     serving store, the real-world pattern for dashboards
       append rows - plain row-level alerts, no aggregation
"""
import time
from pyspark.sql import functions as F
from common import get_spark, load_bank, out

RUN_SECONDS = 60
RATE = 60                       # simulated transactions per second

spark = get_spark("Bank-Streaming", shuffle_partitions=4)
spark.conf.set("spark.sql.streaming.checkpointLocation", out("streaming", "_chk") )

# ----------------------------------------------------------- static dimension
# The id must be materialised BEFORE joining with a stream: Spark rejects
# non-deterministic functions (monotonically_increasing_id) inside the plan of
# a streaming query, even on the static side. So we write the dimension table
# to Parquet once and read it back - exactly how a real dimension table is served.
DIM_PATH = out("streaming", "customers_dim")
(load_bank(spark)
 .withColumn("cust_id", F.monotonically_increasing_id())
 .select("cust_id", "age", "job", "balance")
 .write.mode("overwrite").parquet(DIM_PATH))
customers = spark.read.parquet(DIM_PATH).cache()
n_cust = customers.count()
print(f"Static customer table: {n_cust} rows (will be broadcast-joined)")

# ------------------------------------------------------ simulated source
raw = (spark.readStream.format("rate")
       .option("rowsPerSecond", RATE).option("numPartitions", 2).load())

# Two "hot" customers receive ~1 txn/s each -> ~5-6 txns per 10 s window,
# which exercises the burst rule R2 (>= 4 in a window).
hot = F.col("value") % 53 == 0
txn = (raw
       .withColumn("cust_id", F.when(hot, ((F.col("value") / 53).cast("long") % 2))
                               .otherwise((F.rand(7) * n_cust).cast("long")))
       # ~2% of transactions are abnormally large -> exercises rule R1
       .withColumn("amount", F.round(
           F.when(F.rand(11) < 0.02, 1500 + F.rand(13) * 9000)
            .otherwise(F.exp(F.lit(3.5) + F.randn(17) * 0.9)), 2))
       .withColumn("channel", F.element_at(F.array(F.lit("ATM"), F.lit("POS"), F.lit("ONLINE"), F.lit("BRANCH")),
                                           (F.rand(19) * 4).cast("int") + 1))
       # out-of-order events: event time is up to 6 s older than arrival time
       .withColumn("event_time", F.col("timestamp") - F.expr("make_interval(0,0,0,0,0,0,rand(23)*6)"))
       .select(F.col("value").alias("txn_id"), "cust_id", "amount", "channel", "event_time"))

enriched = (txn.join(F.broadcast(customers), "cust_id", "left")
            .withColumn("rule_large", (F.col("amount") > 0.6 * F.abs(F.col("balance"))) & (F.col("amount") > 1500)))

wm = enriched.withWatermark("event_time", "10 seconds")

# ============================================================ QUERIES
# Q1 tumbling window KPIs
q1_df = (wm.groupBy(F.window("event_time", "10 seconds").alias("w"))
         .agg(F.count("*").alias("txns"),
              F.round(F.sum("amount"), 2).alias("total_amount"),
              F.round(F.avg("amount"), 2).alias("avg_amount"),
              F.sum(F.col("rule_large").cast("int")).alias("large_flags"))
         .select(F.col("w.start").alias("window_start"), F.col("w.end").alias("window_end"),
                 "txns", "total_amount", "avg_amount", "large_flags"))
# APPEND mode: each window is written exactly once, when the watermark passes its end.
q1 = (q1_df.writeStream.queryName("kpi_tumbling").outputMode("append")
      .format("memory").start())


def upserter(store, keys):
    """foreachBatch sink: keep only the LATEST row per key (UPSERT), because in
    update mode the same window is re-emitted every time new events change it."""
    def _f(batch_df, batch_id):
        for r in batch_df.collect():          # micro-batch result is tiny -> safe on the driver
            d = r.asDict()
            store[tuple(d[k] for k in keys)] = d
    return _f


sliding_store, burst_store = {}, {}

# Q2 sliding window per channel
q2_df = (wm.groupBy(F.window("event_time", "30 seconds", "10 seconds").alias("w"), "channel")
         .agg(F.count("*").alias("txns"), F.round(F.sum("amount"), 2).alias("total_amount"))
         .select(F.col("w.start").alias("window_start"), "channel", "txns", "total_amount"))
q2 = (q2_df.writeStream.queryName("channel_sliding").outputMode("update")
      .foreachBatch(upserter(sliding_store, ["window_start", "channel"])).start())

# Q3 burst detection (R2): >=4 txns by same customer within 10 s
q3_df = (wm.groupBy(F.window("event_time", "10 seconds").alias("w"), "cust_id")
         .agg(F.count("*").alias("txns"), F.round(F.sum("amount"), 2).alias("total"))
         .filter(F.col("txns") >= 4)
         .select(F.col("w.start").alias("window_start"), "cust_id", "txns", "total"))
q3 = (q3_df.writeStream.queryName("burst_alerts").outputMode("update")
      .foreachBatch(upserter(burst_store, ["window_start", "cust_id"])).start())

# Q4 per-transaction alerts (R1) written to files like a real alert sink
q4_df = (enriched.filter("rule_large")
         .select("txn_id", "cust_id", "job", "age", "balance", "amount", "channel", "event_time"))
q4 = (q4_df.writeStream.queryName("large_txn_alerts").outputMode("append")
      .format("memory").start())

# ====================================================== run + observe
import pandas as pd
t0 = time.time()
for checkpoint in (30, RUN_SECONDS):
    time.sleep(max(0, checkpoint - (time.time() - t0)))
    print(f"\n########## SNAPSHOT at ~{checkpoint}s ##########")
    print("FINALISED 10-second tumbling windows (append mode, after watermark):")
    spark.sql("SELECT * FROM kpi_tumbling ORDER BY window_start").show(truncate=False)

    sl = pd.DataFrame(list(sliding_store.values()))
    if len(sl):
        latest = sl[sl.window_start == sl.window_start.max()].sort_values("channel")
        print("LIVE sliding window 30s/10s per channel (update mode, latest window):")
        print(latest.to_string(index=False))

    bu = pd.DataFrame(list(burst_store.values()))
    print("\nBurst alerts (>=4 txns by one customer in 10 s):")
    print(bu.sort_values(["window_start", "txns"], ascending=[False, False]).head(6).to_string(index=False)
          if len(bu) else "  (none yet)")
    print("\nLarge-transaction alerts (most recent 5):")
    spark.sql("SELECT * FROM large_txn_alerts ORDER BY event_time DESC LIMIT 5").show(truncate=False)

print("\n########## STREAM HEALTH ##########")
for q in (q1, q2, q3, q4):
    p = q.lastProgress
    if p:
        print(f"{q.name:18s} batches={p['batchId']:>3d}  input_rows/s={p.get('inputRowsPerSecond', 0):7.1f}  "
              f"processed_rows/s={p.get('processedRowsPerSecond', 0):8.1f}  "
              f"state_rows={sum(s.get('numRowsTotal', 0) for s in p.get('stateOperators', []))}")

total = spark.sql("SELECT sum(txns) t FROM kpi_tumbling").collect()[0]["t"]  # finalised windows only
alerts = spark.sql("SELECT count(*) c FROM large_txn_alerts").collect()[0]["c"]
print(f"\nTransactions in FINALISED windows: {total}   large-txn alerts: {alerts}   "
      f"burst alerts: {len(burst_store)}")

spark.sql("SELECT * FROM kpi_tumbling ORDER BY window_start").toPandas() \
     .to_csv(out("streaming", "kpi_tumbling.csv"), index=False)
spark.sql("SELECT * FROM large_txn_alerts ORDER BY event_time").toPandas() \
     .to_csv(out("streaming", "large_txn_alerts.csv"), index=False)

# Stopping a query mid-batch makes Spark log "Stage cancelled" stack traces.
# They are expected and harmless, so mute the logger just for shutdown.
spark.sparkContext.setLogLevel("OFF")
for q in (q1, q2, q3, q4):
    q.stop()
spark.stop()
