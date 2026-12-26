"""FactorVAE on the CUFEL GRU annual calendar."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream/code"
sys.path.insert(0, str(UPSTREAM))
from prepare import FEATURES, PROVIDER, digest, intervals, membership, save_json

YEARS = (2024, 2025, 2026)
END = "2026-11-12"
CFG = json.loads((UPSTREAM / "config.json").read_text())
CFG["selection"] = "maximum mean daily validation Spearman, first epoch in ties"
EXECUTION = dict(account=1_000_000, open_cost=.00025, close_cost=.00075, min_cost=0., trade_unit=100)


def splits_for(year):
    return {
        "train": (f"{year-6}-01-01", f"{year-2}-12-31"),
        "valid": (f"{year-1}-01-01", f"{year-1}-12-31"),
        "test": (f"{year}-01-01", min(f"{year}-12-31", END)),
    }
