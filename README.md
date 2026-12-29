# Omnichannel Retail Supply Chain Recommendation Engine
Big Data Analytics mini project, VII Semester, CSE (Women), Sharnbasva University, Kalaburagi.
Submitted by: Pareet Ambika Babanna (SW23CSE075)

## Run it (Python 3.9 or newer)
    pip install -r requirements.txt
    python run_all.py                     # pipeline, evaluation, charts
    python -m src.app                     # web demo at http://127.0.0.1:8000
    python -m unittest tests.test_project

In the web demo, pick a customer, store and mode, then press "Sell out" on a product.
It disappears from the list, which shows the inventory-aware ranking.
Data is generated on the first run. To regenerate: python -m src.generate_data

## Folders
    src/       data generator, cleaning, ALS model, recommender, evaluation, web app
    bigdata/   Spark MLlib, Kafka producer, Spark Streaming, Hive queries
    data/      synthetic events, products and inventory (CSV)
    outputs/   metrics.json, recommendations.csv, charts
    docs/      original case study, implementation report, slides

## Results (synthetic data, newest 20% of events as test)
| Model      | Precision@10 | Recall@10 | NDCG@10 |
|------------|--------------|-----------|---------|
| Popularity | 0.045 | 0.250 | 0.141 |
| ALS        | 0.098 | 0.540 | 0.358 |
| Hybrid     | 0.093 | 0.510 | 0.339 |

ALS alone scored slightly higher than the hybrid here.
In-stock rate (store pickup, top 5): 80.7% without the stock filter, 100% with it.

## Big Data stack (optional)
The files in bigdata/ were NOT run while preparing this project (no Spark, Kafka or
Hadoop was available). Test them on your setup before showing them as working.
Use Java 11 or 17 and Python 3.11 with `pip install -r requirements-bigdata.txt`.

1. Spark batch: `spark-submit bigdata/spark_als.py data outputs/spark`
2. Start a Kafka broker on localhost:9092, then `python bigdata/kafka_producer.py`
3. In another terminal, run the spark-submit command at the top of bigdata/spark_streaming.py
   (start it after the producer has created the `orders` topic)
4. Hive: run spark_als.py with output hdfs:///retail, then `hive -f bigdata/hive_queries.sql`

## Limitations
- Synthetic data: the scores show the method works, not how it would do for a real retailer.
- New customers get popular products (cold start). New products get little exposure.
- The stream simulation is an in-memory replay, not Kafka.
- RMSE is not reported because the model learns from implicit feedback, not star ratings.
- Click-through and conversion rate need real users and were not measured.
