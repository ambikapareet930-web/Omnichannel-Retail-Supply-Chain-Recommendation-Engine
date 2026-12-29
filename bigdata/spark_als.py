"""Batch ALS with Spark MLlib.  spark-submit bigdata/spark_als.py data outputs/spark
Arguments are input and output folders (local paths or hdfs:// URIs)."""
import sys

from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, Window, functions as F

src, dst = (sys.argv[1:3] if len(sys.argv) > 2 else ("data", "outputs/spark"))
spark = SparkSession.builder.appName("OmnichannelALS").getOrCreate()

events = (spark.read.csv(f"{src}/events.csv", header=True, inferSchema=True)
          .dropDuplicates(["event_id"]).dropna(subset=["customer_id", "product_id", "event_type"])
          .withColumn("channel", F.regexp_replace(F.lower(F.trim("channel")), " ", "_")))
weight = (F.when(F.col("event_type") == "VIEW", 1).when(F.col("event_type") == "ADD_TO_CART", 3)
          .when(F.col("event_type") == "PURCHASE", 5).when(F.col("event_type") == "RETURN", -5))
pairs = (events.groupBy("customer_id", "product_id").agg(F.sum(weight).alias("strength"))
         .filter("strength > 0"))

for col in ("customer_id", "product_id"):
    pairs = StringIndexer(inputCol=col, outputCol=col[:-3] + "_idx").fit(pairs).transform(pairs)
pairs = pairs.withColumn("user", F.col("customer_idx").cast("int")).withColumn(
    "item", F.col("product_idx").cast("int")).cache()

model = ALS(userCol="user", itemCol="item", ratingCol="strength", implicitPrefs=True,
            rank=8, alpha=10.0, regParam=0.1, maxIter=12, seed=42,
            coldStartStrategy="drop").fit(pairs)

users = pairs.select("user", "customer_id").distinct()
items = pairs.select("item", "product_id").distinct()
# Ask for 30 candidates so stock filtering still leaves 5.
recs = (model.recommendForAllUsers(30).select("user", F.explode("recommendations").alias("r"))
        .select("user", "r.item", F.col("r.rating").alias("score")))
stock = (spark.read.csv(f"{src}/inventory.csv", header=True, inferSchema=True)
         .groupBy("product_id").agg(F.sum("available_stock").alias("stock")).filter("stock > 0"))
bought = events.filter("event_type = 'PURCHASE'").select("customer_id", "product_id").distinct()
ranked = (recs.join(users, "user").join(items, "item").join(stock, "product_id")
          .join(bought, ["customer_id", "product_id"], "left_anti"))
order = Window.partitionBy("customer_id").orderBy(F.desc("score"))
top = ranked.withColumn("rank", F.row_number().over(order)).filter("rank <= 5")

events.write.mode("overwrite").partitionBy("event_type").parquet(f"{dst}/events")
top.select("customer_id", "rank", "product_id", "score", "stock").write.mode("overwrite").parquet(f"{dst}/recommendations")
top.orderBy("customer_id", "rank").show(15, truncate=False)
spark.stop()
