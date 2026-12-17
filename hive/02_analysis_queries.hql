-- 02_analysis_queries.hql : analytical HiveQL (runs unchanged in Hive and Spark SQL)
USE bank_db;

-- Q1 sanity check: row count and subscription rate
SELECT COUNT(*) AS customers, SUM(subscribed) AS subscribers,
       ROUND(100 * AVG(subscribed), 2) AS sub_rate_pct
FROM bank_curated;

-- Q2 conversion by job, with a minimum-volume filter (HAVING) to avoid tiny groups
SELECT job, COUNT(*) AS customers, ROUND(100 * AVG(subscribed), 2) AS sub_rate_pct,
       ROUND(AVG(balance), 0) AS avg_balance
FROM bank_curated
GROUP BY job
HAVING COUNT(*) >= 100
ORDER BY sub_rate_pct DESC;

-- Q3 partition-pruned query: only the 'may' directory is scanned
SELECT contact, COUNT(*) AS customers, ROUND(100 * AVG(subscribed), 2) AS sub_rate_pct
FROM bank_curated
WHERE `month` = 'may'
GROUP BY contact;

-- Q4 customer segments: age band x debt status (CTE + CASE)
WITH seg AS (
  SELECT subscribed,
         CASE WHEN age < 30 THEN '1. <30' WHEN age < 40 THEN '2. 30-39'
              WHEN age < 50 THEN '3. 40-49' WHEN age < 60 THEN '4. 50-59' ELSE '5. 60+' END AS age_band,
         CASE WHEN housing = 'yes' OR loan = 'yes' THEN 'has debt' ELSE 'no debt' END AS debt
  FROM bank_curated)
SELECT age_band, debt, COUNT(*) AS customers, ROUND(100 * AVG(subscribed), 2) AS sub_rate_pct
FROM seg GROUP BY age_band, debt ORDER BY age_band, debt;

-- Q5 window function: rank jobs by average balance WITHIN each education level
SELECT education, job, ROUND(AVG(balance), 0) AS avg_balance,
       RANK() OVER (PARTITION BY education ORDER BY AVG(balance) DESC) AS rank_in_education
FROM bank_curated
WHERE education <> 'unknown'
GROUP BY education, job;

-- Q6 NTILE: balance deciles and their conversion (do richer customers subscribe more?)
SELECT decile, MIN(balance) AS min_bal, MAX(balance) AS max_bal,
       ROUND(100 * AVG(subscribed), 2) AS sub_rate_pct
FROM (SELECT balance, subscribed, NTILE(10) OVER (ORDER BY balance) AS decile FROM bank_curated) t
GROUP BY decile ORDER BY decile;

-- Q7 effect of previous campaign outcome on this campaign
SELECT poutcome, COUNT(*) AS customers, SUM(subscribed) AS subscribers,
       ROUND(100 * AVG(subscribed), 2) AS sub_rate_pct
FROM bank_curated
GROUP BY poutcome ORDER BY sub_rate_pct DESC;

-- Q8 EXPLAIN shows partition pruning / pushdown in the plan
EXPLAIN SELECT COUNT(*) FROM bank_curated WHERE `month` = 'may' AND subscribed = 1;
