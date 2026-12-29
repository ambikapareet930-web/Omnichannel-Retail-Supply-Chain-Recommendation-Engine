"""Creates a SYNTHETIC omnichannel retail dataset (no real customers)."""
import csv
import random
from datetime import datetime, timedelta

from .config import DATA, SEED, WAREHOUSE

CATEGORIES = ["Electronics", "Fashion", "Grocery", "Home", "Beauty", "Sports", "Books", "Toys"]
CHANNELS = ["web", "mobile_app", "store", "social"]
STORES = [f"store_{i:02d}" for i in range(1, 7)]
FIELDS = ["event_id", "customer_id", "channel", "product_id", "event_type",
          "event_time", "quantity", "store_id", "rating"]
END = datetime(2026, 12, 28, 23, 0)


def _write(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def generate(n_customers=400, n_products=120, n_sessions=9000, seed=SEED):
    rng = random.Random(seed)
    DATA.mkdir(exist_ok=True)

    products = []
    for i in range(n_products):
        cat = CATEGORIES[i % len(CATEGORIES)]
        products.append({"product_id": f"prod_{501 + i}", "name": f"{cat} Item {i // len(CATEGORIES) + 1}",
                         "category": cat, "price": rng.randrange(99, 4999, 50)})
    by_cat = {c: [p["product_id"] for p in products if p["category"] == c] for c in CATEGORIES}
    # A few products in each category are much more popular than the rest.
    cat_weights = {c: [1 / (r + 1) ** 0.8 for r in range(len(v))] for c, v in by_cat.items()}

    customers = [f"cust_{201 + i}" for i in range(n_customers)]
    tastes = {c: rng.sample(CATEGORIES, 2) for c in customers}
    home = {c: rng.choice(STORES) for c in customers}

    events = []
    start = END - timedelta(days=120)

    def add(customer, channel, product, kind, when, store, rating=""):
        events.append({"event_id": "", "customer_id": customer, "channel": channel,
                       "product_id": product, "event_type": kind,
                       "event_time": when.strftime("%Y-%m-%d %H:%M:%S"),
                       "quantity": 1 if kind != "PURCHASE" else rng.choice([1, 1, 1, 2]),
                       "store_id": store, "rating": rating})

    for _ in range(n_sessions):
        cust = rng.choice(customers)
        cat = rng.choice(tastes[cust]) if rng.random() < 0.85 else rng.choice(CATEGORIES)
        prod = rng.choices(by_cat[cat], cat_weights[cat])[0]
        when = start + timedelta(seconds=rng.randrange(120 * 86400 - 7200))
        channel, store = rng.choice(CHANNELS), home[cust]
        add(cust, channel, prod, "VIEW", when, store)
        if rng.random() < 0.40:
            add(cust, channel, prod, "ADD_TO_CART", when + timedelta(minutes=2), store)
            if rng.random() < 0.55:
                add(cust, channel, prod, "PURCHASE", when + timedelta(minutes=8), store,
                    rng.choice([3, 3.5, 4, 4.5, 5]))
                if rng.random() < 0.05:
                    add(cust, "store", prod, "RETURN", when + timedelta(minutes=90), store)

    events.sort(key=lambda e: e["event_time"])
    for i, e in enumerate(events):
        e["event_id"] = f"evt_{10001 + i}"

    # Deliberately add dirty records so the cleaning stage has real work to do.
    dirty = [dict(e) for e in rng.sample(events, 150)]                  # duplicates
    for i, e in enumerate(rng.sample(events, 100)):                     # missing customer id
        dirty.append({**e, "event_id": f"evt_bad_{i}", "customer_id": ""})
    for e in rng.sample(events, 500):                                   # inconsistent channel names
        e["channel"] = {"web": "WEB ", "mobile_app": "Mobile App",
                        "store": "Store", "social": "SOCIAL"}[e["channel"]]
    events += dirty

    inventory = []
    for p in products:
        sold_out = rng.random() < 0.08  # out of stock everywhere
        for loc in STORES + [WAREHOUSE]:
            stock = 0 if sold_out or rng.random() < 0.25 else rng.randrange(1, 60)
            inventory.append({"product_id": p["product_id"], "store_id": loc, "available_stock": stock})

    _write(DATA / "products.csv", list(products[0]), products)
    _write(DATA / "events.csv", FIELDS, events)
    _write(DATA / "inventory.csv", ["product_id", "store_id", "available_stock"], inventory)
    return len(events), len(products), len(inventory)


if __name__ == "__main__":
    print("events, products, inventory rows:", generate())
