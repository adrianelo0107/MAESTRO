import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import gc
import json
import time
import random
import shutil
import warnings
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import baostock as bs

from master import MASTERModel

warnings.filterwarnings("ignore")

# ============================================================
# 1. 全局参数
# ============================================================

ROOT = Path.cwd()
OLD = ROOT / "market_data"
RECENT = ROOT / "market_data_2024_2026"
MERGED = ROOT / "market_data_full"
OUT = ROOT / "master_retrained_results"

MERGED.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

TRAIN_END = "2023-12-31"
VALID_START = "2024-01-01"
VALID_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2026-11-11"

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 40
PATIENCE = 8
LR = 1e-5

TOPK = 30
PERIODS = [1, 4, 5]
COSTS = [0, 0.0005, 0.001, 0.002]
INITIAL = 1_000_000

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("=" * 65)
print("MASTER FULL RETRAINING")
print("Device:", DEVICE)
print("Seeds:", SEEDS)
print("Maximum epochs:", EPOCHS)
print("=" * 65)

for folder in [OLD, RECENT]:
    if not folder.exists():
        raise FileNotFoundError(folder)

# ============================================================
# 2. 合并两批个股行情
# ============================================================

def merge_csv(files, target, date_col="date"):
    frames = [
        pd.read_csv(f)
        for f in files
        if f.exists()
    ]

    if not frames:
        return

    df = pd.concat(frames, ignore_index=True)

    df = (
        df.drop_duplicates(date_col, keep="last")
          .sort_values(date_col)
    )

    df.to_csv(target, index=False)


print("\n[1/9] Merging stock data")

stock_files = sorted({
    p.name
    for folder in [OLD, RECENT]
    for p in folder.glob("*_raw.csv")
} | {
    p.name
    for folder in [OLD, RECENT]
    for p in folder.glob("*_adjusted.csv")
})

for name in stock_files:
    merge_csv(
        [OLD / name, RECENT / name],
        MERGED / name
    )

print("Stock files:", len(stock_files))

# ============================================================
# 3. 补充指数数据
# ============================================================

print("\n[2/9] Preparing index data")

index_codes = {
    "CSI300": "sh.000300",
    "CSI500": "sh.000905",
    "CSI800": "sh.000906",
}

fields = (
    "date,code,open,high,low,close,"
    "preclose,volume,amount,pctChg"
)

need_download = [
    name for name in index_codes
    if not (OLD / f"{name}.csv").exists()
    and not (MERGED / f"{name}.csv").exists()
]

if need_download:
    login = bs.login()

    if login.error_code != "0":
        raise RuntimeError(login.error_msg)

    try:
        for name in need_download:
            print("Downloading:", name)

            rs = bs.query_history_k_data_plus(
                index_codes[name],
                fields,
                start_date="2020-06-01",
                end_date="2022-12-31",
                frequency="d"
            )

            if rs.error_code != "0":
                raise RuntimeError(rs.error_msg)

            rows = []

            while rs.next():
                rows.append(rs.get_row_data())

            if not rows:
                raise RuntimeError(
                    f"No index data: {name}"
                )

            pd.DataFrame(
                rows, columns=rs.fields
            ).to_csv(
                MERGED / f"{name}_early.csv",
                index=False
            )

    finally:
        bs.logout()

for name in index_codes:
    merge_csv(
        [
            OLD / f"{name}.csv",
            MERGED / f"{name}_early.csv",
            MERGED / f"{name}.csv",
            RECENT / f"{name}.csv",
        ],
        MERGED / f"{name}.csv"
    )

    idx = pd.read_csv(MERGED / f"{name}.csv")

    if idx["date"].min() > "2020-07-01":
        raise RuntimeError(
            f"{name}: early history is missing"
        )

# ============================================================
# 4. 合并交易日历及历史股票池
# ============================================================

print("\n[3/9] Preparing historical universe")

merge_csv(
    [OLD / "calendar.csv", RECENT / "calendar.csv"],
    MERGED / "calendar.csv",
    date_col="calendar_date"
)

def normalize_code(code):
    code = str(code).strip().upper()
    return code.replace(".", "")

old_pred_path = ROOT / "master_csi300_predictions.csv"

if not old_pred_path.exists():
    raise FileNotFoundError(old_pred_path)

old_pred = pd.read_csv(old_pred_path)

old_pred["datetime"] = pd.to_datetime(
    old_pred["datetime"]
)

old_pred["instrument"] = (
    old_pred["instrument"].map(normalize_code)
)

history = pd.read_csv(
    RECENT / "hs300_history.csv"
)

history["query_date"] = pd.to_datetime(
    history["query_date"]
)

history["instrument"] = (
    history["code"].map(normalize_code)
)

snapshots = {
    pd.Timestamp(d): set(g["instrument"])
    for d, g in history.groupby("query_date")
}

snapshot_dates = sorted(snapshots)

universe = {
    pd.Timestamp(d): set(g["instrument"])
    for d, g in old_pred.groupby("datetime")
}

calendar = pd.read_csv(
    MERGED / "calendar.csv"
)

calendar = pd.DatetimeIndex(
    pd.to_datetime(
        calendar.loc[
            calendar["is_trading_day"].astype(int) == 1,
            "calendar_date"
        ]
    )
).sort_values().unique()

for d in calendar:
    if d < pd.Timestamp("2023-01-01"):
        continue

    pos = np.searchsorted(
        snapshot_dates, d, side="right"
    ) - 1

    if pos >= 0:
        universe[d] = snapshots[snapshot_dates[pos]]

universe_rows = [
    (d, s)
    for d, stocks in sorted(universe.items())
    for s in sorted(stocks)
]

universe_df = pd.DataFrame(
    universe_rows,
    columns=["datetime", "instrument"]
)

universe_df.to_csv(
    OUT / "historical_universe.csv",
    index=False
)

# Weekly snapshots compatible with previous feature script
hist_rows = []

for d, stocks in sorted(universe.items()):
    for s in sorted(stocks):
        code = s[:2].lower() + "." + s[2:]

        hist_rows.append({
            "updateDate": d.strftime("%Y-%m-%d"),
            "query_date": d.strftime("%Y-%m-%d"),
            "code": code,
            "code_name": s,
        })

pd.DataFrame(hist_rows).to_csv(
    MERGED / "hs300_history.csv",
    index=False
)

print("Universe records:", len(universe_df))
print("Universe days:", len(universe))

# ============================================================
# 5. 复用已经成功运行过的特征工程
# ============================================================

print("\n[4/9] Building unified Alpha158 + Market63")

builder = ROOT / "build_recent_features.py"

if not builder.exists():
    raise FileNotFoundError(builder)

source = builder.read_text()

# Preserve the previous feature definitions and column order.
replacements = {
    "market_data_2024_2026": "market_data_full",
    "master_recent_features": "master_full_features",
    "qlib_recent": "qlib_full",
    "2023-01-01": "2020-06-01",
}

for old, new in replacements.items():
    source = source.replace(old, new)

full_builder = ROOT / "build_full_features.py"
full_builder.write_text(source)

feature_dir = ROOT / "master_full_features"

alpha_path = feature_dir / "alpha158_raw.pkl"
market_path = feature_dir / "market63_raw.pkl"

if not alpha_path.exists() or not market_path.exists():
    subprocess.run(
        ["python", str(full_builder)],
        check=True
    )

alpha = pd.read_pickle(alpha_path)
market = pd.read_pickle(market_path)

if alpha.shape[1] != 158:
    raise RuntimeError(
        f"Expected 158 stock features: {alpha.shape}"
    )

if market.shape[1] != 63:
    raise RuntimeError(
        f"Expected 63 market features: {market.shape}"
    )

if not isinstance(alpha.index, pd.MultiIndex):
    raise RuntimeError("Alpha158 requires MultiIndex")

if "datetime" not in alpha.index.names:
    raise RuntimeError(
        f"Unexpected index: {alpha.index.names}"
    )

alpha = alpha.reorder_levels(
    ["datetime", "instrument"]
).sort_index()

alpha.index = pd.MultiIndex.from_arrays(
    [
        pd.to_datetime(
            alpha.index.get_level_values("datetime")
        ),
        [
            normalize_code(x)
            for x in alpha.index.get_level_values(
                "instrument"
            )
        ]
    ],
    names=["datetime", "instrument"]
)

market.index = pd.to_datetime(market.index)
market = market.sort_index()

if alpha.index.get_level_values(
    "datetime"
).min() > pd.Timestamp("2021-01-01"):
    raise RuntimeError(
        "Feature builder did not include early data"
    )

print("Alpha158:", alpha.shape)
print("Market63:", market.shape)

# ============================================================
# 6. 训练集标准化
# ============================================================

print("\n[5/9] Normalizing features")

universe_index = pd.MultiIndex.from_frame(
    universe_df[["datetime", "instrument"]]
)

fit_index = alpha.index.intersection(
    universe_index
)

fit_dates = fit_index.get_level_values("datetime")

fit_index = fit_index[
    (fit_dates >= pd.Timestamp("2020-09-01"))
    & (fit_dates <= pd.Timestamp(TRAIN_END))
]

def robust_normalize(df, fit_df, name):
    fit_df = fit_df.replace(
        [np.inf, -np.inf], np.nan
    )

    median = fit_df.median()

    mad = (
        fit_df.sub(median).abs().median()
        * 1.4826
    )

    mad = mad.replace(0, 1.0).fillna(1.0)
    median = median.fillna(0.0)

    result = (
        df.replace([np.inf, -np.inf], np.nan)
          .sub(median)
          .div(mad)
          .clip(-3, 3)
          .fillna(0)
          .astype(np.float32)
    )

    pd.DataFrame({
        "median": median,
        "scale": mad,
    }).to_csv(OUT / f"{name}_scaler.csv")

    return result

alpha_norm = robust_normalize(
    alpha,
    alpha.loc[fit_index],
    "stock158"
)

market_fit = market.loc[
    "2020-09-01":TRAIN_END
]

market_norm = robust_normalize(
    market,
    market_fit,
    "market63"
)

del alpha, market
gc.collect()

# ============================================================
# 7. 构建收益标签和8日时序样本
# ============================================================

print("\n[6/9] Building daily training samples")

close_dict = {}
tradable_dict = {}

for f in sorted(MERGED.glob("*_adjusted.csv")):
    stock = f.name.replace("_adjusted.csv", "")

    df = pd.read_csv(f)
    df["date"] = pd.to_datetime(df["date"])

    close_dict[stock] = pd.Series(
        pd.to_numeric(df["close"], errors="coerce").values,
        index=df["date"]
    )

    raw_path = MERGED / f"{stock}_raw.csv"

    if raw_path.exists():
        raw = pd.read_csv(raw_path)

        raw["date"] = pd.to_datetime(raw["date"])

        status = pd.to_numeric(
            raw["tradestatus"], errors="coerce"
        )

        volume = pd.to_numeric(
            raw["volume"], errors="coerce"
        )

        tradable_dict[stock] = pd.Series(
            ((status == 1) & (volume > 0)).values,
            index=raw["date"]
        )

close = pd.DataFrame(close_dict).reindex(calendar)

tradable = (
    pd.DataFrame(tradable_dict)
      .reindex(calendar)
      .fillna(False)
      .astype(bool)
)

labels = close.shift(-5) / close.shift(-1) - 1

symbols = sorted(
    set(alpha_norm.index.get_level_values("instrument"))
    & set(close.columns)
)

symbol_pos = {
    s: i for i, s in enumerate(symbols)
}

date_pos = {
    d: i for i, d in enumerate(calendar)
}

feature_cube = np.zeros(
    (len(calendar), len(symbols), 158),
    dtype=np.float32
)

available = np.zeros(
    (len(calendar), len(symbols)),
    dtype=bool
)

di = alpha_norm.index.get_level_values(
    "datetime"
).map(date_pos)

si = alpha_norm.index.get_level_values(
    "instrument"
).map(symbol_pos)

ok = pd.notna(di) & pd.notna(si)

di = np.asarray(di[ok], dtype=int)
si = np.asarray(si[ok], dtype=int)

feature_cube[di, si] = (
    alpha_norm.to_numpy()[ok]
)

available[di, si] = True

market_array = (
    market_norm.reindex(calendar)
               .fillna(0)
               .to_numpy(dtype=np.float32)
)

del alpha_norm, market_norm
gc.collect()

def make_samples(start, end, require_label=True):
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    samples = []

    for d in calendar:
        if not start <= d <= end:
            continue

        i = date_pos[d]

        if i < 7 or d not in universe:
            continue

        # Purge labels crossing the dataset boundary.
        if require_label:
            if i + 5 >= len(calendar):
                continue
            if calendar[i + 5] > end:
                continue

        names = sorted(
            universe[d] & set(symbols)
        )

        names = [
            s for s in names
            if s in tradable.columns
            and tradable.at[d, s]
        ]

        if not names:
            continue

        positions = np.array(
            [symbol_pos[s] for s in names]
        )

        valid = available[
            i-7:i+1, positions
        ].all(axis=0)

        if require_label:
            y = labels.loc[d, names].to_numpy()
            valid &= np.isfinite(y)

        positions = positions[valid]

        names = [
            s for s, keep in zip(names, valid)
            if keep
        ]

        if len(names) < 30:
            continue

        samples.append(
            (d, i, positions, names)
        )

    return samples

train = make_samples(
    "2020-09-01", TRAIN_END
)

valid = make_samples(
    VALID_START, VALID_END
)

test = make_samples(
    TEST_START, TEST_END,
    require_label=False
)

def batch(sample):
    d, i, positions, names = sample

    x_stock = feature_cube[
        i-7:i+1, positions, :
    ].transpose(1, 0, 2)

    x_market = np.broadcast_to(
        market_array[i-7:i+1][None, :, :],
        (len(names), 8, 63)
    )

    x = np.concatenate(
        [x_stock, x_market], axis=-1
    )

    y = labels.loc[d, names].to_numpy(
        dtype=np.float32
    )

    return x, y

for name, samples in [
    ("TRAIN", train),
    ("VALID", valid),
    ("TEST", test)
]:
    if not samples:
        raise RuntimeError(f"Empty dataset: {name}")

    print(
        name,
        samples[0][0].date(),
        samples[-1][0].date(),
        "days:", len(samples),
        "stocks:", sum(len(s[3]) for s in samples)
    )

# ============================================================
# 8. MASTER 模型训练
# ============================================================

print("\n[7/9] Training MASTER from scratch")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def build_model(seed):
    wrapper = MASTERModel(
        d_feat=158,
        d_model=256,
        t_nhead=4,
        s_nhead=2,
        T_dropout_rate=0.5,
        S_dropout_rate=0.5,
        beta=5,
        gate_input_start_index=158,
        gate_input_end_index=221,
        n_epochs=EPOCHS,
        lr=LR,
        GPU=-1,
        seed=seed,
        train_stop_loss_thred=0.95,
        save_path=str(OUT) + "/",
        save_prefix=f"retrained_{seed}"
    )

    return wrapper.model.to(DEVICE)

def corr(a, b, rank=False):
    mask = np.isfinite(a) & np.isfinite(b)

    a = a[mask]
    b = b[mask]

    if len(a) < 3:
        return np.nan

    if rank:
        a = pd.Series(a).rank().to_numpy()
        b = pd.Series(b).rank().to_numpy()

    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan

    return np.corrcoef(a, b)[0, 1]

def evaluate(model, samples):
    model.eval()

    ic = []
    ric = []
    losses = []

    with torch.no_grad():
        for sample in samples:
            x, y = batch(sample)

            xt = torch.from_numpy(x).to(DEVICE)

            pred = (
                model(xt).reshape(-1)
                     .detach().cpu().numpy()
            )

            ic.append(corr(pred, y))
            ric.append(corr(pred, y, rank=True))

            mask = np.isfinite(y)

            if mask.sum() > 1:
                yy = y[mask]

                yy = (
                    yy - yy.mean()
                ) / max(yy.std(), 1e-6)

                losses.append(
                    np.mean((pred[mask] - yy) ** 2)
                )

    return (
        np.nanmean(ic),
        np.nanmean(ric),
        np.nanmean(losses)
    )

def train_one(seed):
    set_seed(seed)

    model = build_model(seed)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    checkpoint = OUT / f"master_seed_{seed}.pt"
    log_path = OUT / f"training_seed_{seed}.csv"

    if checkpoint.exists():
        print("Loading existing checkpoint:", checkpoint)

        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu")
        )

        return model

    best_ric = -np.inf
    stale = 0
    logs = []

    rng = np.random.default_rng(seed)

    for epoch in range(1, EPOCHS + 1):
        model.train()

        order = rng.permutation(len(train))
        losses = []

        started = time.time()

        for j in order:
            x, y = batch(train[j])

            # Daily cross-sectional label normalization.
            # Trim extreme labels using daily 2%/98% quantiles.
            lo, hi = np.quantile(y, [0.02, 0.98])

            mask = (
                np.isfinite(y)
                & (y >= lo)
                & (y <= hi)
            )

            if mask.sum() < 30:
                continue

            x = x[mask]
            y = y[mask]

            y = (
                y - y.mean()
            ) / max(y.std(), 1e-6)

            xt = torch.from_numpy(x).to(DEVICE)
            yt = torch.from_numpy(
                y.astype(np.float32)
            ).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            pred = model(xt).reshape(-1)

            loss = torch.mean((pred - yt) ** 2)

            if not torch.isfinite(loss):
                continue

            loss.backward()

            torch.nn.utils.clip_grad_value_(
                model.parameters(), 3.0
            )

            optimizer.step()

            losses.append(loss.item())

        vic, vric, vloss = evaluate(
            model, valid
        )

        record = {
            "seed": seed,
            "epoch": epoch,
            "train_loss": np.mean(losses),
            "valid_loss": vloss,
            "valid_ic": vic,
            "valid_rankic": vric,
            "seconds": time.time() - started
        }

        logs.append(record)

        pd.DataFrame(logs).to_csv(
            log_path, index=False
        )

        print(
            f"Seed {seed} | "
            f"Epoch {epoch:02d} | "
            f"Loss {record['train_loss']:.5f} | "
            f"IC {vic:.5f} | "
            f"RankIC {vric:.5f} | "
            f"{record['seconds']:.1f}s",
            flush=True
        )

        if np.isfinite(vric) and vric > best_ric:
            best_ric = vric
            stale = 0

            torch.save(
                {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                },
                checkpoint
            )

        else:
            stale += 1

        if stale >= PATIENCE:
            print("Early stopping")
            break

    if not checkpoint.exists():
        raise RuntimeError(
            "Training failed to produce a valid checkpoint"
        )

    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu")
    )

    return model

def predict(model, samples, seed):
    model.eval()
    rows = []

    with torch.no_grad():
        for sample in samples:
            d, i, positions, names = sample

            x, y = batch(sample)

            xt = torch.from_numpy(x).to(DEVICE)

            pred = (
                model(xt).reshape(-1)
                     .detach().cpu().numpy()
            )

            rows.extend(
                (d, s, float(p))
                for s, p in zip(names, pred)
            )

    result = pd.DataFrame(
        rows,
        columns=["datetime", "instrument", "score"]
    )

    result.to_csv(
        OUT / f"predictions_seed_{seed}.csv",
        index=False
    )

    return result

all_predictions = []

for seed in SEEDS:
    print("\n" + "=" * 50)
    print("Training seed:", seed)
    print("=" * 50)

    try:
        model = train_one(seed)

    except RuntimeError as e:
        if DEVICE.type != "mps":
            raise

        print("MPS failed:", str(e))
        print("Switching to CPU")

        DEVICE = torch.device("cpu")

        gc.collect()
        model = train_one(seed)

    prediction = predict(
        model, test, seed
    )

    prediction["seed"] = seed

    all_predictions.append(prediction)

    del model
    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

# ============================================================
# 9. 五随机种子预测融合
# ============================================================

print("\n[8/9] Evaluating ensemble")

pred_all = pd.concat(
    all_predictions, ignore_index=True
)

# Rank normalization avoids differences in score scales.
pred_all["rank_score"] = (
    pred_all.groupby(["seed", "datetime"])["score"]
            .rank(pct=True)
)

ensemble = (
    pred_all.groupby(
        ["datetime", "instrument"],
        as_index=False
    )["rank_score"]
    .mean()
    .rename(columns={"rank_score": "score"})
)

ensemble.to_csv(
    OUT / "master_retrained_predictions.csv",
    index=False
)

daily = []

for d, g in ensemble.groupby("datetime"):
    g = g.copy()

    g["label"] = labels.loc[
        d, g["instrument"].tolist()
    ].to_numpy()

    g = g.dropna(subset=["label"])

    if len(g) < 30:
        continue

    g = g.sort_values(
        "score", ascending=False
    )

    daily.append({
        "date": d,
        "IC": corr(
            g["score"].values,
            g["label"].values
        ),
        "RankIC": corr(
            g["score"].values,
            g["label"].values,
            rank=True
        ),
        "Top30": g.head(30)["label"].mean(),
        "Bottom30": g.tail(30)["label"].mean(),
        "Universe": g["label"].mean()
    })

daily = pd.DataFrame(daily)

daily["Excess"] = (
    daily["Top30"] - daily["Universe"]
)

daily.to_csv(
    OUT / "daily_ic.csv",
    index=False
)

summary = {
    "IC": daily["IC"].mean(),
    "ICIR": daily["IC"].mean() / daily["IC"].std(),
    "RankIC": daily["RankIC"].mean(),
    "RankICIR": (
        daily["RankIC"].mean()
        / daily["RankIC"].std()
    ),
    "Top30_mean": daily["Top30"].mean(),
    "Universe_mean": daily["Universe"].mean(),
    "Top30_excess": daily["Excess"].mean()
}

pd.DataFrame([summary]).to_csv(
    OUT / "prediction_metrics.csv",
    index=False
)

print(pd.Series(summary))

# ============================================================
# 10. 投资组合回测
# ============================================================

print("\n[9/9] Running portfolio backtests")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

benchmark = pd.read_csv(
    MERGED / "CSI300.csv"
)

benchmark["date"] = pd.to_datetime(
    benchmark["date"]
)

benchmark = benchmark.set_index(
    "date"
)["close"].astype(float).sort_index()

returns = (
    close.ffill()
         .pct_change(fill_method=None)
         .fillna(0)
)

signals = {}

for d, g in ensemble.groupby("datetime"):
    i = date_pos[d]

    if i + 1 >= len(calendar):
        continue

    execution_day = calendar[i + 1]

    signals[execution_day] = (
        g.sort_values(
            "score", ascending=False
        )["instrument"].head(TOPK).tolist()
    )

dates = calendar[
    (calendar >= min(signals))
    & (calendar <= pd.Timestamp(TEST_END))
]

benchmark_nav = (
    benchmark.reindex(dates).ffill()
)

benchmark_nav /= benchmark_nav.iloc[0]

def can_trade(d, s):
    return (
        s in tradable.columns
        and bool(tradable.at[d, s])
    )

def backtest(period, cost):
    cash = np.full(
        period, INITIAL / period
    )

    holdings = [
        {} for _ in range(period)
    ]

    nav = []
    total_fees = 0.0
    total_turnover = 0.0
    blocked = 0

    for i, d in enumerate(dates):

        # Mark existing positions to today's close.
        for h in holdings:
            for s in list(h):
                r = (
                    returns.at[d, s]
                    if s in returns.columns
                    else 0.0
                )

                h[s] *= 1 + r

        before = (
            cash.sum()
            + sum(sum(h.values()) for h in holdings)
        )

        traded = 0.0

        if d in signals:
            k = i % period
            h = holdings[k]

            selected = signals[d]

            equity = cash[k] + sum(h.values())

            target = {
                s: equity / TOPK
                for s in selected
            }

            # Sell first.
            for s in list(h):
                desired = target.get(s, 0.0)
                sell = max(h[s] - desired, 0)

                if sell <= 1e-8:
                    continue

                if not can_trade(d, s):
                    blocked += 1
                    continue

                fee = sell * cost

                cash[k] += sell - fee
                h[s] -= sell

                total_fees += fee
                traded += sell

                if h[s] < 1e-8:
                    del h[s]

            # Buy within available cash.
            buys = {}

            for s, desired in target.items():
                amount = max(
                    desired - h.get(s, 0), 0
                )

                if amount <= 1e-8:
                    continue

                if not can_trade(d, s):
                    blocked += 1
                    continue

                buys[s] = amount

            needed = sum(buys.values()) * (1 + cost)

            scale = (
                min(1.0, max(cash[k], 0) / needed)
                if needed > 0 else 0
            )

            for s, amount in buys.items():
                amount *= scale

                fee = amount * cost

                cash[k] -= amount + fee
                h[s] = h.get(s, 0) + amount

                total_fees += fee
                traded += amount

        total_turnover += (
            traded / max(before, 1e-12)
        )

        equity = (
            cash.sum()
            + sum(sum(h.values()) for h in holdings)
        )

        nav.append(equity / INITIAL)

    return (
        pd.Series(nav, index=dates),
        total_fees,
        total_turnover * 252 / len(dates),
        blocked
    )

def metrics(nav):
    r = nav.pct_change().dropna()

    total = nav.iloc[-1] - 1

    annual = (
        nav.iloc[-1] ** (252 / len(nav)) - 1
    )

    vol = r.std() * np.sqrt(252)

    peak = nav.cummax().clip(lower=1.0)

    dd = (nav / peak - 1).min()

    sharpe = (
        r.mean() / r.std() * np.sqrt(252)
        if r.std() > 0 else np.nan
    )

    excess = (
        r - benchmark_nav.pct_change()
    ).dropna()

    ir = (
        excess.mean() / excess.std() * np.sqrt(252)
        if excess.std() > 0 else np.nan
    )

    return {
        "Total_Return": total,
        "Annual_Return": annual,
        "Annual_Volatility": vol,
        "Max_Drawdown": dd,
        "Sharpe": sharpe,
        "Calmar": annual / abs(dd) if dd < 0 else np.nan,
        "IR": ir
    }

navs = pd.DataFrame(
    {"CSI300": benchmark_nav}
)

results = []

for period in PERIODS:
    for cost in COSTS:
        name = (
            f"H{period}_Cost{round(cost * 10000)}bp"
        )

        nav, fees, turnover, blocked = backtest(
            period, cost
        )

        navs[name] = nav

        record = {
            "Strategy": name,
            **metrics(nav),
            "Annual_Turnover": turnover,
            "Total_Fees": fees,
            "Blocked_Trades": blocked
        }

        results.append(record)

        print(
            name,
            f"Return={record['Total_Return']:.2%}",
            f"MDD={record['Max_Drawdown']:.2%}",
            f"Sharpe={record['Sharpe']:.3f}"
        )

results.append({
    "Strategy": "CSI300",
    **metrics(benchmark_nav)
})

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUT / "backtest_results.csv",
    index=False
)

navs.to_csv(
    OUT / "backtest_nav.csv"
)

# ============================================================
# 11. 净值及最大回撤图
# ============================================================

plot_cols = [
    "CSI300",
    "H1_Cost10bp",
    "H4_Cost10bp",
    "H5_Cost10bp"
]

plt.figure(figsize=(13, 7))

for name in plot_cols:
    s = navs[name]

    plt.plot(
        s.index, s,
        label=f"{name} ({s.iloc[-1]-1:.2%})",
        linewidth=1.5
    )

plt.axhline(1, linestyle="--", alpha=0.4)
plt.title("Retrained MASTER: 2025-2026")
plt.ylabel("Portfolio NAV")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUT / "retrained_nav.png",
    dpi=180
)

plt.close()

plt.figure(figsize=(13, 6))

for name in plot_cols:
    s = navs[name]

    dd = (
        s / s.cummax().clip(lower=1.0) - 1
    )

    plt.plot(
        dd.index, dd * 100,
        label=name
    )

plt.title("Retrained MASTER: Drawdown")
plt.ylabel("Drawdown (%)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUT / "retrained_drawdown.png",
    dpi=180
)

plt.close()

# ============================================================
# 12. 分年度收益
# ============================================================

yearly = []

for year, g in navs.groupby(navs.index.year):
    for name in navs.columns:
        first_date = g.index[0]
        pos = navs.index.get_loc(first_date)

        base = (
            navs[name].iloc[pos - 1]
            if pos > 0 else 1.0
        )

        yearly.append({
            "Year": year,
            "Strategy": name,
            "Return": g[name].iloc[-1] / base - 1
        })

pd.DataFrame(yearly).to_csv(
    OUT / "yearly_returns.csv",
    index=False
)

config = {
    "train_end": TRAIN_END,
    "valid_start": VALID_START,
    "valid_end": VALID_END,
    "test_start": TEST_START,
    "test_end": TEST_END,
    "seeds": SEEDS,
    "epochs": EPOCHS,
    "patience": PATIENCE,
    "learning_rate": LR,
    "device": str(DEVICE),
    "topk": TOPK,
    "periods": PERIODS,
    "costs": COSTS,
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n" + "=" * 65)
print("MASTER RETRAINING COMPLETED")
print("Results:", OUT)
print("=" * 65)

print(result_df.to_string(index=False))

