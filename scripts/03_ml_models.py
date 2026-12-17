"""
03_ml_models.py - Predictive modelling with Spark ML (Objective 3)

Task      : predict whether a client subscribes to a term deposit (y = yes).
Variants  : python 03_ml_models.py realistic    (excludes 'duration')
            python 03_ml_models.py with_duration (includes it, benchmark only)

WHY TWO VARIANTS?  'duration' (call length) is only known AFTER the call ends,
which is also when the outcome is known. A model that uses it cannot be used
to decide WHO TO CALL. It is data leakage for the business question, so the
"realistic" variant is the one we would deploy; the other shows how misleading
the headline numbers become when leakage is allowed.
"""
import sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler)
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier, GBTClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.functions import vector_to_array
from common import get_spark, load_bank, out

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "realistic"
assert VARIANT in ("realistic", "with_duration")
SEED = 42

spark = get_spark(f"Bank-ML-{VARIANT}", shuffle_partitions=8)
raw = load_bank(spark)

# ===================================================================
# 1. FEATURE ENGINEERING (all expressed as Spark column ops -> parallel)
# ===================================================================
df = (raw
      .withColumn("label", (F.col("y") == "yes").cast("double"))
      # pdays=-1 is a sentinel for "never contacted"; feeding -1 to a model as a
      # number would be misleading, so split it into a flag + a clean value.
      .withColumn("was_contacted_before", (F.col("pdays") != -1).cast("double"))
      .withColumn("pdays_clean", F.when(F.col("pdays") == -1, 0).otherwise(F.col("pdays")).cast("double"))
      # balance is heavily right-skewed (skew 6.6) and has negatives -> signed log
      .withColumn("balance_log", F.signum("balance") * F.log1p(F.abs("balance")))
      # campaign is skewed (4.7) -> log
      .withColumn("campaign_log", F.log1p("campaign"))
      .withColumn("has_debt", ((F.col("housing") == "yes") | (F.col("loan") == "yes")).cast("double"))
      .withColumn("age", F.col("age").cast("double"))
      .withColumn("day", F.col("day").cast("double"))
      .withColumn("previous", F.col("previous").cast("double"))
      .withColumn("duration_log", F.log1p("duration"))
      .withColumn("row_id", F.monotonically_increasing_id()))

cat_cols = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "poutcome"]
num_cols = ["age", "balance_log", "day", "campaign_log", "pdays_clean",
            "previous", "was_contacted_before", "has_debt"]
if VARIANT == "with_duration":
    num_cols.append("duration_log")

# ===================================================================
# 2. STRATIFIED TRAIN / TEST SPLIT (80/20)
# ===================================================================
# randomSplit would be fine, but with an 11.5% positive rate we want both
# classes represented in the same proportion on both sides.
train = df.sampleBy("label", fractions={0.0: 0.8, 1.0: 0.8}, seed=SEED).cache()
test = df.join(train.select("row_id"), "row_id", "left_anti").cache()
ntr, nte = train.count(), test.count()
print(f"\nVARIANT={VARIANT}  train={ntr}  test={nte}")
for name, d in [("train", train), ("test", test)]:
    pos = d.filter("label=1").count()
    print(f"  {name}: positives={pos} ({pos / d.count() * 100:.2f}%)")

# Class weights: inverse frequency, so the 11.5% minority class is not ignored.
pos = train.filter("label=1").count()
neg = ntr - pos
w_pos, w_neg = ntr / (2.0 * pos), ntr / (2.0 * neg)
print(f"  class weights: neg={w_neg:.3f}  pos={w_pos:.3f}")
train = train.withColumn("w", F.when(F.col("label") == 1, w_pos).otherwise(w_neg))
test = test.withColumn("w", F.lit(1.0))

# ===================================================================
# 3. PREPROCESSING PIPELINE (fit on TRAIN only -> no leakage from test)
# ===================================================================
indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in cat_cols]
encoder = OneHotEncoder(inputCols=[f"{c}_idx" for c in cat_cols],
                        outputCols=[f"{c}_ohe" for c in cat_cols], handleInvalid="keep")
assembler = VectorAssembler(inputCols=num_cols + [f"{c}_ohe" for c in cat_cols],
                            outputCol="features_raw", handleInvalid="keep")
scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=False, withStd=True)
prep_stages = indexers + [encoder, assembler, scaler]

# ===================================================================
# 4. MODELS + HYPER-PARAMETER GRIDS
# ===================================================================
lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="w", maxIter=100)
rf = RandomForestClassifier(featuresCol="features", labelCol="label", weightCol="w", seed=SEED)
gbt = GBTClassifier(featuresCol="features", labelCol="label", weightCol="w", seed=SEED, maxIter=40)

grids = {
    "LogisticRegression": (lr, ParamGridBuilder()
                           .addGrid(lr.regParam, [0.001, 0.01, 0.1])
                           .addGrid(lr.elasticNetParam, [0.0, 0.5]).build()),
    "RandomForest": (rf, ParamGridBuilder()
                     .addGrid(rf.numTrees, [50, 100])
                     .addGrid(rf.maxDepth, [5, 8]).build()),
    "GradientBoostedTrees": (gbt, ParamGridBuilder()
                             .addGrid(gbt.maxDepth, [3, 5])
                             .addGrid(gbt.stepSize, [0.05, 0.1]).build()),
}

# PR-AUC is the CV objective: with 11.5% positives ROC-AUC looks optimistic.
# NOTE: class weights are used only for *training* (weightCol on the estimator).
# The evaluator must NOT use them, otherwise positives count 4x and the metric
# describes a re-weighted dataset (~50% positives) instead of the real one.
cv_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                        metricName="areaUnderPR")   # UNWEIGHTED so CV scores are comparable to test scores
auc_roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
auc_pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")

# Pre-fit the preprocessing once and reuse for all CVs (fast on a single core).
prep_model = Pipeline(stages=prep_stages).fit(train)
train_p = prep_model.transform(train).select("row_id", "label", "w", "features").cache()
test_full = prep_model.transform(test)
test_p = test_full.select("row_id", "label", "w", "features", "y").cache()
train_p.count(); test_p.count()

# recover human-readable feature names from the assembler's ML metadata
# (StandardScaler drops the metadata, so read it from the assembler's output column)
meta = test_full.schema["features_raw"].metadata["ml_attr"]
attrs = meta["attrs"]
feature_names = [None] * meta["num_attrs"]
for grp in attrs.values():
    for a in grp:
        feature_names[a["idx"]] = a["name"]

# ===================================================================
# 5. TRAIN / TUNE / EVALUATE
# ===================================================================
results, best_models, curves = {}, {}, {}


def lift_table(pred_df, k_list=(0.1, 0.2, 0.3)):
    """Top-k% lift: if we only call the k% highest-scored customers, what share of
    all subscribers do we reach? (the number a marketing manager cares about)."""
    s = (pred_df.withColumn("p1", vector_to_array("probability")[1])
         .select("p1", "label").toPandas().sort_values("p1", ascending=False))
    total_pos = s["label"].sum()
    out_ = {}
    for k in k_list:
        top = s.head(int(len(s) * k))
        out_[f"top{int(k*100)}pct"] = {"captured_pct": round(top["label"].sum() / total_pos * 100, 1),
                                       "lift": round((top["label"].mean()) / (total_pos / len(s)), 2)}
    return out_, s


for name, (est, grid) in grids.items():
    t0 = time.time()
    cv = CrossValidator(estimator=est, estimatorParamMaps=grid, evaluator=cv_eval,
                        numFolds=3, seed=SEED, parallelism=1)
    cvm = cv.fit(train_p)
    best = cvm.bestModel
    elapsed = time.time() - t0

    pred = best.transform(test_p).cache()
    tp = pred.filter("label=1 AND prediction=1").count()
    fp = pred.filter("label=0 AND prediction=1").count()
    fn = pred.filter("label=1 AND prediction=0").count()
    tn = pred.filter("label=0 AND prediction=0").count()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    lifts, scored = lift_table(pred)

    # best params actually chosen by CV
    pm = cvm.getEstimatorParamMaps()[int(np.argmax(cvm.avgMetrics))]
    best_params = {p.name: v for p, v in pm.items()}

    results[name] = {
        "cv_pr_auc_mean": round(float(max(cvm.avgMetrics)), 4),
        "test_roc_auc": round(auc_roc.evaluate(pred), 4),
        "test_pr_auc": round(auc_pr.evaluate(pred), 4),
        "accuracy": round((tp + tn) / (tp + tn + fp + fn), 4),
        "precision_yes": round(precision, 4),
        "recall_yes": round(recall, 4),
        "f1_yes": round(f1, 4),
        "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "lift": lifts,
        "best_params": best_params,
        "train_seconds": round(elapsed, 1),
    }
    best_models[name] = best
    curves[name] = scored
    print(f"\n[{name}] ({elapsed:.0f}s)")
    print(json.dumps(results[name], indent=2))

# naive baseline: always predict "no"
base_acc = test_p.filter("label=0").count() / nte
results["Baseline_always_no"] = {"accuracy": round(base_acc, 4), "recall_yes": 0.0}
print(f"\nBaseline 'always no' accuracy = {base_acc:.4f}  <- why accuracy alone is misleading")

with open(out("ml", f"metrics_{VARIANT}.json"), "w") as f:
    json.dump(results, f, indent=2)

# ===================================================================
# 6. INTERPRETATION: feature importance / coefficients
# ===================================================================
rf_imp = best_models["RandomForest"].featureImportances.toArray()
imp = sorted(zip(feature_names, rf_imp), key=lambda t: -t[1])[:12]
lr_coef = best_models["LogisticRegression"].coefficients.toArray()
coef = sorted(zip(feature_names, lr_coef), key=lambda t: -abs(t[1]))[:12]
print("\nTop RandomForest importances:")
for n_, v in imp:
    print(f"  {n_:28s} {v:.4f}")
print("\nTop Logistic Regression coefficients (standardised):")
for n_, v in coef:
    print(f"  {n_:28s} {v:+.3f}")
with open(out("ml", f"importance_{VARIANT}.json"), "w") as f:
    json.dump({"rf_importance": imp, "lr_coef": coef}, f, indent=2)

# ===================================================================
# 7. PLOTS
# ===================================================================
def roc_pr(s):
    y, p = s["label"].values, s["p1"].values
    order = np.argsort(-p)
    y = y[order]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    tpr, fpr = tps / y.sum(), fps / (1 - y).sum()
    prec = tps / (tps + fps)
    return fpr, tpr, tpr, prec


fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for name, s in curves.items():
    fpr, tpr, rec, prec = roc_pr(s)
    ax[0].plot(fpr, tpr, label=f"{name} (AUC={results[name]['test_roc_auc']})")
    ax[1].plot(rec, prec, label=f"{name} (AP={results[name]['test_pr_auc']})")
    ys = s["label"].values
    cum = np.cumsum(ys) / ys.sum() * 100
    ax[2].plot(np.arange(1, len(ys) + 1) / len(ys) * 100, cum, label=name)
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_title("ROC curve"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
ax[1].axhline(0.115, color="k", ls="--", lw=0.8); ax[1].set_title("Precision-Recall curve"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
ax[2].plot([0, 100], [0, 100], "k--", lw=0.8); ax[2].set_title("Cumulative gains"); ax[2].set_xlabel("% customers called (best-scored first)"); ax[2].set_ylabel("% of subscribers reached")
for a in ax: a.legend(fontsize=8)
plt.suptitle(f"Model comparison - {VARIANT}")
plt.tight_layout()
plt.savefig(out("ml", f"curves_{VARIANT}.png"), dpi=110)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].barh([n_ for n_, _ in imp][::-1], [v for _, v in imp][::-1], color="#2a6f97")
ax[0].set_title("Random Forest feature importance")
ax[1].barh([n_ for n_, _ in coef][::-1], [v for _, v in coef][::-1],
           color=["#2a9d8f" if v > 0 else "#e76f51" for _, v in coef][::-1])
ax[1].set_title("Logistic Regression coefficients (+ raises P(subscribe))")
plt.tight_layout()
plt.savefig(out("ml", f"importance_{VARIANT}.png"), dpi=110)
plt.close()

# persist the best model by test PR-AUC (re-loadable by the streaming job)
# Select by CROSS-VALIDATION score (never by test score: the test set must stay unseen)
best_name = max((k for k in results if k != "Baseline_always_no"), key=lambda k: results[k]["cv_pr_auc_mean"])
print(f"\nBest model by CV PR-AUC: {best_name}")
if VARIANT == "realistic":
    prep_model.write().overwrite().save(out("ml", "model", "prep_pipeline"))
    best_models[best_name].write().overwrite().save(out("ml", "model", "best_classifier"))
    with open(out("ml", "model", "best_name.txt"), "w") as f:
        f.write(best_name)
    print("Saved deployable pipeline to outputs/ml/model/")
spark.stop()
