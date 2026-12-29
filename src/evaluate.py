"""Time-based train / validation / test evaluation."""
import math
import time

import numpy as np

from .config import WAREHOUSE
from .recommender import Recommender

GRID = [{"rank": r, "alpha": a} for r in (4, 8, 16) for a in (1.0, 10.0)]


def split(events):
    """Oldest 70% train, next 10% validation, newest 20% test."""
    a, b = int(len(events) * 0.7), int(len(events) * 0.8)
    return events.iloc[:a], events.iloc[a:b], events.iloc[b:]


def relevant_items(train, future):
    """Products a customer adds to cart or buys later, not already bought in training."""
    bought = train[train["event_type"] == "PURCHASE"].groupby("customer_id")["product_id"].apply(set)
    fut = future[future["event_type"].isin(["ADD_TO_CART", "PURCHASE"])]
    truth = fut.groupby("customer_id")["product_id"].apply(set).to_dict()
    truth = {c: items - bought.get(c, set()) for c, items in truth.items()}
    return {c: v for c, v in truth.items() if v}


def ranking_metrics(model, truth, method, k=10):
    precision, recall, ndcg = [], [], []
    for cust, items in truth.items():
        if cust not in model.user_index:
            continue
        recs = [r["product_id"] for r in model.recommend(cust, k=k, method=method, check_stock=False)]
        hits = [1 if p in items else 0 for p in recs]
        precision.append(sum(hits) / k)
        recall.append(sum(hits) / len(items))
        dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(items), k)))
        ndcg.append(dcg / ideal)
    return {f"precision@{k}": float(np.mean(precision)), f"recall@{k}": float(np.mean(recall)),
            f"ndcg@{k}": float(np.mean(ndcg)), "customers_evaluated": len(precision)}


def evaluate(events, products, inventory):
    train, valid, test = split(events)
    truth_valid = relevant_items(train, valid)
    trials = []
    for params in GRID:                                   # tune on validation only
        model = Recommender(train, products, inventory, **params)
        trials.append((ranking_metrics(model, truth_valid, "hybrid")["ndcg@10"], params))
    best = max(trials, key=lambda t: t[0])[1]

    history = events.iloc[: len(train) + len(valid)]
    model = Recommender(history, products, inventory, **best)
    truth = relevant_items(history, test)
    results = {m: ranking_metrics(model, truth, m) for m in ("popularity", "als", "hybrid")}

    stores = sorted(s for s in inventory["store_id"].unique() if s != WAREHOUSE)
    in_stock = {}
    for label, check in (("without_stock_filter", False), ("with_stock_filter", True)):
        ok = total = 0
        for n, cust in enumerate(model.customers):
            store = stores[n % len(stores)]
            for r in model.recommend(cust, store, "pickup", 5, check_stock=check):
                ok += r["stock"] > 0
                total += 1
        in_stock[label] = ok / total

    times = []
    for cust in model.customers:
        t = time.perf_counter()
        model.recommend(cust)
        times.append((time.perf_counter() - t) * 1000)
    return {"best_params": best, "split": {"train": len(train), "validation": len(valid), "test": len(test)},
            "ranking": results, "in_stock_rate": in_stock,
            "latency_ms": {"median": float(np.median(times)), "p95": float(np.percentile(times, 95))}}
