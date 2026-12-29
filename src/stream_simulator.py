"""Replays events one at a time to show live stock updates without Kafka."""
import time

from .config import OUT


def replay(model, events, limit=5000):
    """PURCHASE reduces stock and RETURN restores it, at the event's store."""
    sample = events.tail(limit)
    changed = 0
    start = time.perf_counter()
    for e in sample.itertuples():
        if e.event_type in ("PURCHASE", "RETURN"):
            sign = -1 if e.event_type == "PURCHASE" else 1
            model.update_stock(e.product_id, e.store_id, sign * int(e.quantity))
            changed += 1
    seconds = time.perf_counter() - start
    return {"events_processed": len(sample), "stock_updates": changed,
            "events_per_second": round(len(sample) / seconds)}
