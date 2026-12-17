#!/usr/bin/env bash
# 00_hdfs_setup.sh - load bank.csv into HDFS (run on a Hadoop edge node)
# NOT executed in the development sandbox (no Hadoop cluster available there);
# the HiveQL in 01/02 was executed through Spark's Hive support instead.
set -euo pipefail

HDFS_DIR=/user/${USER}/bank_project
hdfs dfs -mkdir -p ${HDFS_DIR}/raw
hdfs dfs -put -f ../data/bank.csv ${HDFS_DIR}/raw/

# verify the upload and inspect how HDFS stored it
hdfs dfs -ls -h ${HDFS_DIR}/raw
hdfs dfs -du -h ${HDFS_DIR}/raw
hdfs fsck ${HDFS_DIR}/raw/bank.csv -files -blocks -locations   # block size, replication, DataNodes

# optional: show replication & block size explicitly
hdfs dfs -stat "name=%n size=%b replication=%r blocksize=%o" ${HDFS_DIR}/raw/bank.csv
# raise replication for the demo (default is 3 on a real cluster, 1 on pseudo-distributed)
hdfs dfs -setrep -w 2 ${HDFS_DIR}/raw/bank.csv
