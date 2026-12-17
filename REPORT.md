# Distributed Analytics on Bank Marketing Data
### Hadoop · Hive · Spark SQL · Spark ML · Structured Streaming

**Business question.** A bank phones customers to sell a term deposit. Only **11.5 %** say yes. Which customers should be called first, what patterns separate buyers from non-buyers, and how would the same platform watch live transactions for fraud?

> **Scope note (read first).** Everything below was *executed* and the numbers are copied from the run logs in `outputs/`, with three exceptions that are stated explicitly: (1) `hive/00_hdfs_setup.sh` needs a real Hadoop cluster and was **not run**; (2) the HiveQL was run through **Spark's Hive support** (embedded Derby metastore, local warehouse), not on a Hive server; (3) the streaming transactions are **simulated**. The sandbox had **1 CPU core and 3 GB RAM**, so absolute timings and multi-core speed-ups are not representative of a cluster.

---

## 1. Architecture

```
bank.csv ──► HDFS (/user/<u>/bank_project/raw)         [00_hdfs_setup.sh]
                │  schema-on-read
                ▼
        Hive EXTERNAL table  bank_raw   (OpenCSVSerde, all STRING)
                │  CAST + derive label
                ▼
        Hive table  bank_curated  (Parquet, PARTITIONED BY month)   ──► HiveQL analytics (8 queries)
                │
                ├──► Spark EDA (DataFrames)                     ──► insights, charts
                ├──► Spark ML pipeline (LR / RF / GBT + CV)     ──► ranked call list
                └──► Structured Streaming (rate source ⋈ customer dim) ─► windows, alerts
```
Design choices: raw layer is *external* so dropping the table never deletes source data; the curated layer is *typed, columnar and partitioned* so queries read only what they need; the Spark schema is *explicit* (no `inferSchema` pass, protects against type drift).

---

## 2. Data management with Hadoop & Hive  *(rubric 1–2)*

* **HDFS** (`00_hdfs_setup.sh`): `put`, `fsck -files -blocks -locations` (shows block size, replication, DataNode placement), `setrep`. Concepts: a file is split into blocks (128 MB default) replicated across DataNodes; this 375 KB file occupies one block, which is why HDFS is a poor fit for *many small files* — the motivation for the Parquet conversion below.
* **Hive**: `bank_raw` (external) → `bank_curated` (Parquet, partitioned by `month`, 12 partitions confirmed with `SHOW PARTITIONS`).
* **Verification:** Hive results reproduce the Spark EDA exactly — 4,521 customers, 521 subscribers, **11.52 %**; retired **23.48 %**; previous-campaign success **64.34 %**.
* **Partition pruning:** `EXPLAIN` of a `WHERE month='may'` query shows the plan reading only the `subscribed` and `month` columns (column pruning) from the partitioned Parquet table.
* **Portability finding:** Spark's Hive support ignores `skip.header.line.count`, so the header row was read as data and Spark 4's strict ANSI casting rejected `CAST('age' AS INT)`. Fixed with a defensive `WHERE age <> 'age'` that is harmless in real Hive.

Selected HiveQL findings (Q4, age × debt): customers **under 30 with no housing/personal loan convert at 25.4 %**, versus 9.5 % for under-30s with debt. Q6 (balance deciles): conversion is **not monotonic** in balance (peak 19.0 % in decile 9, 12.8 % in the top decile), so "rich customers buy more" is not supported.

---

## 3. Exploratory data analysis & preprocessing  *(rubric 3)*

### Data quality
| Check | Result |
|---|---|
| Rows / columns | 4,521 / 17 |
| True nulls | 0 |
| Duplicates | 0 |
| Hidden missing (`"unknown"`) | `poutcome` 3,705 (82 %), `contact` 1,324 (29 %), `education` 187, `job` 38 |
| Class balance | no 4,000 (88.5 %) · yes 521 (11.5 %) |

### Key findings
* **Previous outcome dominates:** `poutcome=success` → 64.3 % subscribe (129 customers) vs 9.1 % for never-contacted.
* **Segments:** retired 23.5 %, students 22.6 % vs blue-collar 7.3 %; tertiary education 14.3 % vs primary 9.4 %; single/divorced 14–15 % vs married 9.9 %.
* **Debt hurts:** housing loan 8.6 % vs 15.3 % without; personal loan 6.2 % vs 12.5 %.
* **Channel:** `contact=unknown` converts at only 4.6 % vs ~14.4 % for cellular/telephone.
* **Seasonality (caution):** Oct/Dec/Mar show 43–46 % but on only 20–80 customers each; May is 31 % of all calls and converts at just 6.7 %. High rates in tiny months are **small-sample effects**, not proof those months are better.
* **Duration:** subscribers talk 553 s on average vs 226 s (correlation 0.40, the strongest numeric feature) — but see leakage below.
* **Skew / outliers:** skewness balance 6.6, previous 5.9, campaign 4.7, duration 2.8; 11 % of balances are outside IQR fences (max 71,188; min −3,313).

### Preprocessing decisions (and why)
| Issue | Treatment |
|---|---|
| `pdays = -1` sentinel (82 % of rows) | split into `was_contacted_before` flag + `pdays_clean` (0 when never contacted) so −1 is not treated as a number |
| Skewed `balance` with negatives | signed log: `sign(x)·log(1+|x|)` |
| Skewed `campaign`, `duration` | `log1p` |
| Debt | combined flag `has_debt` (housing OR loan) |
| `"unknown"` categories | **kept as their own category** — the *absence* of information is itself predictive (`contact=unknown` is the strongest negative signal) |
| Categoricals | StringIndexer (`handleInvalid=keep`) → OneHotEncoder |
| Scaling | StandardScaler (for LR; harmless for trees) |
| Imbalance | inverse-frequency class weights (neg 0.57, pos 4.28) used in training only |
| Leakage | pipeline fit on **train only**; `duration` removed from the deployable model |

---

## 4. Model development & validation  *(rubric 4)*

**Target:** subscribed to term deposit. (Predicting credit `default` was rejected: only 76 positives = 1.7 %, too few to learn from.)

**Protocol:** stratified 80/20 split (train 3,662 / test 859; test contains 93 subscribers) → 3-fold cross-validation with a hyper-parameter grid per model, optimising **PR-AUC** → single evaluation on the untouched test set. Model selection uses the **CV score, never the test score**.

**Why these models:** Logistic Regression (interpretable, strong baseline for one-hot data); Random Forest (non-linear, interaction-capable, robust to scaling); Gradient-Boosted Trees (usually strongest on tabular data). All three support class weights.

### Results — realistic model (no `duration`)
| Model | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Precision (yes) | Recall (yes) | F1 | Top-20 % captures |
|---|---|---|---|---|---|---|---|
| Logistic Regression | **0.346** | 0.738 | 0.336 | 0.205 | 0.591 | 0.305 | 51.6 % (lift 2.6×) |
| Random Forest | 0.322 | **0.762** | 0.334 | 0.282 | 0.624 | **0.388** | **58.1 %** (lift 2.9×) |
| Gradient-Boosted Trees | 0.313 | 0.755 | **0.347** | 0.227 | 0.581 | 0.326 | 51.6 % (lift 2.6×) |
| *Baseline "always no"* | – | 0.5 | 0.108 (prevalence) | – | 0 | – | – |

Best hyper-parameters (from CV): LR regParam 0.01, elasticNet 0.5; RF 50 trees, depth 5; GBT depth 3, step 0.1.

**How to read this honestly**
* **Accuracy is a trap:** "always no" scores **89.2 %**, higher than every model (70.8–78.7 %). That is why PR-AUC, recall, and lift are used.
* **The three models are statistically indistinguishable.** With only 93 test positives, ROC-AUC differences of ±0.02 are within sampling noise; I would not claim one "wins". Logistic Regression was selected by CV score and because it is the simplest and most explainable.
* **Business value:** calling only the top-scored 10 % of customers reaches ~37–39 % of all subscribers (lift ≈ 3.7–3.9×); the top 20 % reaches 52–58 %.
* **CV and test agree** (≈0.31–0.35 vs 0.33–0.35), so there is no sign of over-fitting.
* The absolute level is modest (ROC-AUC ≈ 0.75): without knowing the call itself, the customer attributes only partly predict the outcome.

### The data-leakage experiment (innovation)
`duration` is only known *after* the call that also reveals the outcome, so it cannot be used to decide whom to call.

| Variant | LR ROC-AUC | LR PR-AUC | LR recall | LR top-20 % captured |
|---|---|---|---|---|
| Realistic (no duration) | 0.738 | 0.336 | 0.59 | 51.6 % |
| With duration (leaky) | **0.896** | **0.534** | 0.82 | 77.4 % |

Including it lifts ROC-AUC by ~0.16 and PR-AUC by ~0.20 — impressive-looking, but **not deployable**. Reporting both makes the inflation visible.

### Interpretation
* RF importance (top): `poutcome=success` 0.140, `contact=cellular` 0.074, `balance_log` 0.073, `contact=unknown` 0.059, `previous` 0.055.
* LR standardised coefficients: `poutcome=success` **+0.36**, `contact=unknown` **−0.33**, `marital=married` **−0.19**, `month=oct` +0.19, `job=retired` +0.13. Both models agree on the same drivers as the EDA — a useful consistency check.

---

## 5. Real-time processing  *(rubric 5)*

`04_streaming.py` uses **Structured Streaming** (the current API; DStreams are legacy). Source: built-in `rate` generator at 60 txn/s → simulated transactions (amount, channel, event time with up to 6 s of **out-of-order jitter**) → **broadcast stream-static join** with the real customer table (balance, job, age).

| Concept | Implementation | Observed |
|---|---|---|
| Tumbling window | 10 s: count, sum, avg, flags | ~590–610 txns per finalised window |
| Sliding window | 30 s every 10 s per channel | 16 state rows, ~40–70 txns/channel |
| Watermark | 10 s | windows finalised once, state purged (kpi query held only 2 state rows) |
| Output modes | `append` (final windows), `update` + `foreachBatch` **upsert** (live views), `append` rows (alerts) | duplicates from naïve update-mode sink were found and fixed |
| Rule R1 | amount > 60 % of balance **and** > 1,500 | 51–72 alerts per ~60 s run |
| Rule R2 | ≥ 4 txns by one customer in 10 s | 12 burst alerts (two seeded "hot" customers) |
| Throughput | 4 concurrent queries, 1 core | 45–74 processed rows/s per query, keeping up with a 60 rows/s source |

Limitations: fraud rules are hand-written heuristics on **synthetic** data, so no precision/recall is claimed. Natural extension: apply the saved ML pipeline (`outputs/ml/model/`) inside `foreachBatch` for scoring.

---

## 6. Efficient data handling & parallelism  *(rubric 6)*

Bank data replicated to **904,200 rows**; each timing is the median of 3 runs after a warm-up.

| Experiment | Result | Lesson |
|---|---|---|
| **E. File format** | CSV 74.2 MB → Parquet **6.4 MB** (11.6× smaller); query 1.15 s → **0.37 s** | columnar + compression + column pruning |
| **B. `shuffle.partitions`** | 200 → 0.97 s; 8 → 0.34 s; 4 → 0.27 s; 200 with **AQE** → 0.39 s | default 200 is wrong for small data; adaptive execution recovers most of the loss automatically |
| **D. Join strategy** | sort-merge 0.88 s vs **broadcast 0.40 s** (2.2×) | broadcast small dimension tables, avoids shuffling the big side |
| **C. Caching** | 1.47 s → 1.00 s for 5 queries on a derived dataset | cache data reused across actions |
| **A. Partition count** | 1 → 0.80 s; 8 → 1.15 s; 200 → **2.80 s** | on **1 core** more partitions only add scheduling overhead — no parallel gain is possible |
| **G. local[1] vs local[4]** | 0.42 s vs 0.38 s | no real speed-up: machine has 1 core |
| **F. Skew** | `repartition(8)` max/mean = 1.00; hash-partitioning by `month` max/mean = **1.86** | a skewed key makes one task do ~2× the average work |

Honest takeaway: **A and G could not demonstrate multi-core speed-up in this environment.** They show the *cost* side of parallelism (overhead). On a multi-core machine or cluster, partitions ≈ 2–4 × total cores is the usual starting rule, which should be re-measured there.

---

## 7. Limitations & future work
* Small dataset (4.5 k rows): Spark is overkill; the pipeline is built so that the same code scales when `local[*]` becomes `yarn` and the source becomes HDFS.
* Single train/test split with 93 positives → wide uncertainty on model ranking; repeated CV or more data would tighten it.
* Year/date is absent; `month` and `day` are used without year, so temporal leakage cannot be checked.
* Streaming data and fraud labels are synthetic.
* Ideas: threshold tuning by campaign cost/benefit; calibrated probabilities; SMOTE vs class weights; scoring inside the stream; Delta/Iceberg tables.

---

## 8. Suggested video structure (≈ 8–10 min)
1. **0:00** Problem and 11.5 % base rate · 2. **1:00** Architecture diagram (Section 1) · 3. **2:00** Hive: external vs curated, partitions · 4. **3:30** EDA: 3 charts (`outputs/eda/`) · 5. **5:00** Models + the *accuracy trap* + leakage experiment · 6. **6:30** Streaming demo (windows, watermark, alerts) · 7. **8:00** Parallelism table, including what *didn't* speed up · 8. **9:00** Limitations and next steps.
