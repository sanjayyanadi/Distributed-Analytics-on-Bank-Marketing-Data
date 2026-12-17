-- 01_create_tables.hql : schema-on-read over raw CSV, then a curated columnar table
CREATE DATABASE IF NOT EXISTS bank_db;
USE bank_db;

-- 1) RAW layer: external table, data stays where it is (dropping the table does NOT delete files)
--    OpenCSVSerde reads every column as STRING, so we cast in the curated layer.
DROP TABLE IF EXISTS bank_raw;
CREATE EXTERNAL TABLE bank_raw (
  age STRING, job STRING, marital STRING, education STRING, `default` STRING,
  balance STRING, housing STRING, loan STRING, contact STRING, `day` STRING,
  `month` STRING, duration STRING, campaign STRING, pdays STRING, previous STRING,
  poutcome STRING, y STRING
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES ("separatorChar" = ",", "quoteChar" = "\"")
STORED AS TEXTFILE
LOCATION '${hivevar:RAW_LOCATION}'
TBLPROPERTIES ("skip.header.line.count" = "1");

-- 2) CURATED layer: typed, columnar (Parquet), partitioned by month.
--    Partition pruning means "WHERE month='may'" reads only that directory.
DROP TABLE IF EXISTS bank_curated;
CREATE TABLE bank_curated (
  age INT, job STRING, marital STRING, education STRING, `default` STRING,
  balance INT, housing STRING, loan STRING, contact STRING, `day` INT,
  duration INT, campaign INT, pdays INT, previous INT, poutcome STRING,
  y STRING, subscribed TINYINT
)
PARTITIONED BY (`month` STRING)
STORED AS PARQUET;

-- (Hive only) allow dynamic partition inserts:
-- SET hive.exec.dynamic.partition=true;
-- SET hive.exec.dynamic.partition.mode=nonstrict;

INSERT OVERWRITE TABLE bank_curated PARTITION (`month`)
SELECT CAST(age AS INT), job, marital, education, `default`,
       CAST(balance AS INT), housing, loan, contact, CAST(`day` AS INT),
       CAST(duration AS INT), CAST(campaign AS INT), CAST(pdays AS INT),
       CAST(previous AS INT), poutcome, y,
       CAST(CASE WHEN y = 'yes' THEN 1 ELSE 0 END AS TINYINT),
       `month`
FROM bank_raw
-- Defensive header filter: Hive honours skip.header.line.count, but Spark's Hive
-- support does not, so the header row would otherwise be read as data. Harmless in Hive.
WHERE age <> 'age';
