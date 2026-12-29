"""Publishes data/events.csv to Kafka.  Needs: pip install kafka-python"""
import csv
import json
import time
from pathlib import Path

from kafka import KafkaProducer

producer = KafkaProducer(bootstrap_servers="localhost:9092",
                         key_serializer=str.encode,
                         value_serializer=lambda v: json.dumps(v).encode())
with open(Path(__file__).resolve().parents[1] / "data" / "events.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        topic = "orders" if row["event_type"] in ("PURCHASE", "RETURN") else "customer-events"
        row["quantity"] = int(row["quantity"])   # Spark schema expects a number
        producer.send(topic, key=row["product_id"], value=row)
        time.sleep(0.01)
producer.flush()
