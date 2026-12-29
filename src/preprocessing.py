"""Validation, cleaning and feature engineering."""
import pandas as pd

from .config import DATA, EVENT_WEIGHTS

CHANNEL_MAP = {"web": "web", "mobile_app": "mobile_app", "mobile app": "mobile_app",
               "store": "store", "social": "social"}


def clean_events(raw):
    df = raw.drop_duplicates(subset="event_id")
    df = df.dropna(subset=["event_id", "customer_id", "product_id", "event_type", "event_time"]).copy()
    df["channel"] = df["channel"].str.strip().str.lower().map(CHANNEL_MAP)
    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce")
    df = df[df["event_type"].isin(EVENT_WEIGHTS) & df["channel"].notna() & df["event_time"].notna()]
    return df.sort_values(["event_time", "event_id"]).reset_index(drop=True)


def interaction_strength(events):
    """One row per (customer, product): summed event weights, kept only if positive."""
    s = events.assign(strength=events["event_type"].map(EVENT_WEIGHTS))
    s = s.groupby(["customer_id", "product_id"], as_index=False)["strength"].sum()
    return s[s["strength"] > 0].reset_index(drop=True)


def load():
    raw = pd.read_csv(DATA / "events.csv")
    return (raw, clean_events(raw), pd.read_csv(DATA / "products.csv"),
            pd.read_csv(DATA / "inventory.csv"))
