"""Hybrid, inventory-aware recommender."""
import numpy as np

from .als import ImplicitALS
from .config import WAREHOUSE
from .preprocessing import interaction_strength


def _scale(x):
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


class Recommender:
    def __init__(self, events, products, inventory, rank=8, reg=1.0, alpha=10.0,
                 w_als=0.7, w_cat=0.2, w_pop=0.1):
        self.weights = (w_als, w_cat, w_pop)
        self.products = products.set_index("product_id")
        self.product_ids = list(self.products.index)
        self.item_index = {p: i for i, p in enumerate(self.product_ids)}
        pairs = interaction_strength(events)
        self.customers = sorted(pairs["customer_id"].unique())
        self.user_index = {c: i for i, c in enumerate(self.customers)}

        self.R = np.zeros((len(self.customers), len(self.product_ids)))
        for row in pairs.itertuples():
            self.R[self.user_index[row.customer_id], self.item_index[row.product_id]] = row.strength
        self.model = ImplicitALS(rank=rank, reg=reg, alpha=alpha).fit(np.log1p(self.R))

        self.popularity = _scale(np.log1p((self.R > 0).sum(axis=0).astype(float)))
        cats = self.products["category"].to_numpy()
        names = sorted(set(cats))
        onehot = np.array([cats == c for c in names], dtype=float).T
        affinity = self.R @ onehot
        affinity /= np.maximum(affinity.sum(axis=1, keepdims=True), 1e-9)
        self.category_score = affinity @ onehot.T

        bought = events[events["event_type"] == "PURCHASE"]
        self.purchased = bought.groupby("customer_id")["product_id"].apply(set).to_dict()
        self.stock = {(r.product_id, r.store_id): int(r.available_stock) for r in inventory.itertuples()}

    def scores(self, customer_id, method="hybrid"):
        u = self.user_index.get(customer_id)
        if u is None or method == "popularity":           # cold-start fallback
            return self.popularity.copy()
        als = _scale(self.model.scores(u))
        if method == "als":
            return als
        w_als, w_cat, w_pop = self.weights
        return w_als * als + w_cat * _scale(self.category_score[u]) + w_pop * self.popularity

    def available(self, product_id, store_id, mode):
        """pickup: stock in the chosen store. delivery: warehouse plus that store."""
        local = self.stock.get((product_id, store_id), 0)
        if mode == "pickup":
            return local
        return local + self.stock.get((product_id, WAREHOUSE), 0)

    def recommend(self, customer_id, store_id="store_01", mode="delivery", k=5,
                  method="hybrid", check_stock=True, exclude=None):
        score = self.scores(customer_id, method)
        seen = self.purchased.get(customer_id, set()) if exclude is None else exclude
        result = []
        for i in np.argsort(-score, kind="stable"):
            pid = self.product_ids[i]
            if pid in seen:
                continue
            qty = self.available(pid, store_id, mode)
            if check_stock and qty <= 0:                  # filter BEFORE cutting to k
                continue
            p = self.products.loc[pid]
            result.append({"product_id": pid, "name": p["name"], "category": p["category"],
                           "price": int(p["price"]), "score": round(float(score[i]), 3), "stock": qty})
            if len(result) == k:
                break
        return result

    def update_stock(self, product_id, store_id, change):
        key = (product_id, store_id)
        self.stock[key] = max(0, self.stock.get(key, 0) + change)
        return self.stock[key]
