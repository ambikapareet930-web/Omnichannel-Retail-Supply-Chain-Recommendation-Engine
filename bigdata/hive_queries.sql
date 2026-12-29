-- Run spark_als.py with an HDFS output folder first, e.g. hdfs:///retail
CREATE EXTERNAL TABLE IF NOT EXISTS events (
  event_id STRING, customer_id STRING, channel STRING, product_id STRING,
  event_time TIMESTAMP, quantity INT, store_id STRING, rating DOUBLE)
PARTITIONED BY (event_type STRING)
STORED AS PARQUET LOCATION '/retail/events';
MSCK REPAIR TABLE events;

-- Activity by channel
SELECT channel, event_type, COUNT(*) AS events FROM events GROUP BY channel, event_type;
-- Top 10 selling products
SELECT product_id, SUM(quantity) AS units FROM events
WHERE event_type = 'PURCHASE' GROUP BY product_id ORDER BY units DESC LIMIT 10;
-- Return rate by store
SELECT store_id,
       SUM(IF(event_type='RETURN',1,0)) / SUM(IF(event_type='PURCHASE',1,0)) AS return_rate
FROM events GROUP BY store_id;
