"""Stock change per product and store from the 'orders' topic, in 10-minute windows.
spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 bigdata/spark_streaming.py"""
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("OmnichannelStreaming").getOrCreate()
schema = ("event_id STRING, customer_id STRING, channel STRING, product_id STRING, "
          "event_type STRING, event_time STRING, quantity INT, store_id STRING")
orders = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", "localhost:9092")
          .option("subscribe", "orders").option("startingOffsets", "earliest").load()
          .select(F.from_json(F.col("value").cast("string"), schema).alias("e")).select("e.*")
          .withColumn("event_time", F.to_timestamp("event_time")))
delta = F.when(F.col("event_type") == "PURCHASE", -F.col("quantity")).otherwise(F.col("quantity"))
changes = (orders.withWatermark("event_time", "1 day").dropDuplicates(["event_id", "event_time"])
           .groupBy(F.window("event_time", "10 minutes"), "product_id", "store_id")
           .agg(F.sum(delta).alias("stock_change")))
changes.writeStream.outputMode("update").format("console").option("truncate", False).start().awaitTermination()
