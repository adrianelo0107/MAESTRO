"""Agent interface: historical signal date, complete descending ranking, equal-weight candidate holdings."""
import csv
from pathlib import Path
from datetime import date

RESULTS = Path(__file__).resolve().parent / "results"

def rankings(signal_date, *, seed=None):
    """Return [(ticker, score)] for exactly this signal date; never fall back to a stale day."""
    day = date.fromisoformat(str(signal_date)).isoformat()
    if seed is not None and seed not in range(5):
        raise ValueError("seed must be 0 to 4 or None for ensemble")
    path = RESULTS / ("signals_master.csv" if seed is None else f"signals_seed_{seed}.csv")
    with path.open(newline="", encoding="utf-8") as f:
        rows = [(r["ticker"], float(r["score"])) for r in csv.DictReader(f) if r["date"] == day]
    if not rows:
        raise KeyError(f"No signal for {day}; use a recorded trading date.")
    return sorted(rows, key=lambda r: (-r[1], r[0]))

def ranking(signal_date, *, seed=None, strip_prefix=False):
    return [t[2:] if strip_prefix else t for t, _ in rankings(signal_date, seed=seed)]

def target_weights(signal_date, *, topk=30):
    if not isinstance(topk, int) or topk <= 0:
        raise ValueError("topk must be a positive integer")
    names = ranking(signal_date)[:topk]
    if len(names) < topk:
        raise ValueError("Not enough eligible stocks for requested topk")
    return {ticker: 1.0 / len(names) for ticker in names}

if __name__ == "__main__":
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument("date");p.add_argument("--topk",type=int,default=30);a=p.parse_args()
    print(json.dumps(target_weights(a.date,topk=a.topk),indent=2))
