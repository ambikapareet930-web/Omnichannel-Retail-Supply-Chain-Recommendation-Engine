"""Project paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

SEED = 42
# Interaction strength of each event type (implicit feedback).
EVENT_WEIGHTS = {"VIEW": 1.0, "ADD_TO_CART": 3.0, "PURCHASE": 5.0, "RETURN": -5.0}
WAREHOUSE = "warehouse_01"
