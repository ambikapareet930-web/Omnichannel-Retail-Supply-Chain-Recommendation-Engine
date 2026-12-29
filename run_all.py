"""Runs the whole pipeline: data -> cleaning -> training -> evaluation -> outputs."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATA, OUT, WAREHOUSE
from src.evaluate import evaluate
from src.generate_data import generate
from src.preprocessing import load
from src.recommender import Recommender
from src.stream_simulator import replay


def bar_chart(series, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    series.plot.bar(ax=ax, color="#2f6f9f", rot=0)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    if not (DATA / "events.csv").exists():
        generate()
    raw, events, products, inventory = load()
    print(f"[1] Loaded {len(raw)} raw events, {len(events)} after cleaning")

    metrics = evaluate(events, products, inventory)
    print("[2] Evaluation finished")
    for name, m in metrics["ranking"].items():
        print(f"    {name:11s} P@10={m['precision@10']:.3f}  R@10={m['recall@10']:.3f}  NDCG@10={m['ndcg@10']:.3f}")
    print(f"    in-stock rate: {metrics['in_stock_rate']['without_stock_filter']:.1%} without filter, "
          f"{metrics['in_stock_rate']['with_stock_filter']:.1%} with filter")

    model = Recommender(events, products, inventory, **metrics["best_params"])
    stores = sorted(s for s in inventory["store_id"].unique() if s != WAREHOUSE)
    rows = [{"customer_id": c, "store_id": stores[n % len(stores)], "rank": i + 1, **r}
            for n, c in enumerate(model.customers)
            for i, r in enumerate(model.recommend(c, stores[n % len(stores)], "delivery", 5))]
    pd.DataFrame(rows).to_csv(OUT / "recommendations.csv", index=False)
    print(f"[3] Saved {len(rows)} recommendations")

    metrics["raw_events"], metrics["clean_events"] = len(raw), len(events)
    metrics["stream_simulation"] = replay(model, events)   # changes in-memory stock only
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    bar_chart(events["channel"].value_counts(), "Events by channel", "events", OUT / "events_by_channel.png")
    bar_chart(events["event_type"].value_counts(), "Events by type", "events", OUT / "events_by_type.png")
    comp = pd.DataFrame(metrics["ranking"]).T[["precision@10", "recall@10", "ndcg@10"]].T.astype(float)
    fig, ax = plt.subplots(figsize=(7, 4))
    comp.plot.bar(ax=ax, rot=0)
    ax.set_title("Model comparison on test data")
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)
    print("[4] Charts and metrics written to outputs/")


if __name__ == "__main__":
    main()
