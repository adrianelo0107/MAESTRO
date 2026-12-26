"""下载课程接口的全 A 股原始分钟线，按交易日分片并支持校验后续传。"""

import argparse
import atexit
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from arena_remote import RemoteResources
from arena_remote.environment import load_environment
from arena_remote.resources import RemoteConnectionError
from arena_sdk.data import DataRequest, _schema
from arena_sdk.errors import DataClientError


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("symbol", "trading_date", "date_time", "open", "high", "low", "close", "volume", "amount")
NUMERIC = list(FIELDS[3:])
MINUTES = set(pd.date_range("2000-01-01 09:30", "2000-01-01 11:30", freq="min").strftime("%H:%M:%S"))
MINUTES.update(pd.date_range("2000-01-01 13:01", "2000-01-01 15:00", freq="min").strftime("%H:%M:%S"))
CLIENT = None
CONNECTED_AT = 0


class DownloadError(RuntimeError):
    """只携带错误码，便于跨进程传递 SDK 查询失败。"""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def save_json(path, value):
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def save_parquet(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def close_client():
    global CLIENT
    if CLIENT is not None:
        try:
            CLIENT.close()
        except RemoteConnectionError:
            pass
        CLIENT = None


atexit.register(close_client)


def client():
    global CLIENT, CONNECTED_AT
    if CLIENT is not None and time.monotonic() - CONNECTED_AT > 600:
        close_client()
    if CLIENT is None:
        values = load_environment(ROOT / ".env")
        certificate = Path(values["ARENA_CA_FILE"])
        if not certificate.is_absolute():
            certificate = ROOT / certificate
        CLIENT = RemoteResources(
            values["ARENA_BASE_URL"], course_id=values["ARENA_COURSE_ID"],
            username=values["ARENA_USERNAME"], password=values["ARENA_PASSWORD"],
            ca_file=certificate.resolve(), timeout_seconds=180,
        )
        CONNECTED_AT = time.monotonic()
    return CLIENT


def query(resource, fields, start=None, end=None, symbols=None):
    """每个进程串行使用自己的会话，按 SDK 给出的重试延迟退避。"""
    schema = _schema._SCHEMAS[resource]
    for attempt in range(8):
        try:
            remote = client()
            result = remote.data.query(DataRequest(
                resource_id=resource, fields=tuple(fields), start_date=start,
                end_date=end, symbols=tuple(symbols) if symbols else None,
            ))
            with result.iter_batches() as batches:
                frames = list(batches)
            if frames:
                return pd.concat(frames, ignore_index=True)
            return pd.DataFrame({field: pd.Series(dtype=schema.dtype(field)) for field in fields})
        except DataClientError as error:
            code = error.error_info.code
            if code == "DATA_NOT_AVAILABLE":
                return pd.DataFrame({field: pd.Series(dtype=schema.dtype(field)) for field in fields})
            if code == "DATA_RESULT_TOO_LARGE":
                raise
            if not error.retryable:
                raise
            delay = error.retry_after_seconds
        except RemoteConnectionError as error:
            code = error.code
            if code in {"REMOTE_AUTHENTICATION_FAILED", "REMOTE_AUTHORIZATION_DENIED", "REMOTE_CONFIGURATION_INVALID"}:
                raise
            # 接入指南要求登录限流后等待 15 分钟，避免重复登录延长限流。
            delay = 900 if code == "REMOTE_RATE_LIMITED" else None
        close_client()
        if attempt == 7:
            raise DownloadError(code)
        seconds = max(delay or 0, min(60, 2 ** (attempt + 1)))
        print(f"retry pid={os.getpid()} date={start} code={code} wait={seconds}s", flush=True)
        remaining = seconds
        while remaining > 0:
            time.sleep(min(60, remaining))
            remaining -= min(60, remaining)


def minute_query(day, symbols):
    try:
        return query("market.stock.minute_bars", FIELDS, day, day, symbols)
    except DataClientError as error:
        if error.error_info.code != "DATA_RESULT_TOO_LARGE" or len(symbols) < 2:
            raise
        middle = len(symbols) // 2
        return pd.concat([
            minute_query(day, symbols[:middle]), minute_query(day, symbols[middle:])
        ], ignore_index=True)


def cached_query(path, resource, fields, start=None, end=None, symbols=None):
    if path.exists():
        return pd.read_parquet(path)
    frame = query(resource, fields, start, end, symbols)
    save_parquet(path, frame)
    print(f"metadata {path.name} rows={len(frame)}", flush=True)
    return frame


def is_a_share(symbol, exchange):
    if len(symbol) != 6 or not symbol.isdigit():
        return False
    prefixes = {"SSE": ("6",), "SZSE": ("0", "3"), "BSE": ("4", "8", "920")}
    return symbol.startswith(prefixes.get(exchange, ()))


def prepare(output, start, end, group_size):
    metadata = output / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    securities = cached_query(metadata / "securities.parquet", "reference.stock.securities",
                              _schema._SCHEMAS["reference.stock.securities"].columns)
    calendar = cached_query(metadata / "calendar.parquet", "reference.market.trading_calendar",
                           _schema._SCHEMAS["reference.market.trading_calendar"].columns)
    days = sorted({str(day) for day in calendar.loc[calendar["is_open"].eq("1"), "cal_date"]
                   if start <= day <= end})
    if not days:
        raise ValueError("目标区间没有交易日")
    active = securities.loc[
        securities["exchange"].isin(["SSE", "SZSE", "BSE"])
        & securities["listing_start_date"].le(end)
        & (securities["listing_end_date"].isna() | securities["listing_end_date"].ge(start))
    ].copy()
    universe = {row["symbol"]: {**row, "source": "securities", "first_seen": None, "last_seen": None}
                for row in active.to_dict("records") if is_a_share(row["symbol"], row["exchange"])}
    # 北交所的目录不完整，从整段期间的全市场涨跌停记录补入实际出现的股票。
    cursor = start.replace(day=1)
    while cursor <= end:
        following = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        left, right = max(start, cursor), min(end, following - timedelta(days=1))
        limits = cached_query(metadata / f"limits_{cursor:%Y-%m}.parquet", "market.stock.daily_limits",
                              ("symbol", "trading_date", "exchange", "asset_type"), left, right)
        for symbol, frame in limits.groupby("symbol", sort=False):
            exchange = str(frame["exchange"].iloc[0])
            # 该资源是股票资源，保留交易所返回的六位代码，包括 302、689 和 920。
            if not is_a_share(symbol, exchange):
                continue
            if symbol not in universe:
                universe[symbol] = dict(symbol=symbol, exchange=exchange, name=None,
                    listing_start_date=None, listing_end_date=None, source="daily_limits",
                    first_seen=None, last_seen=None)
            entry = universe[symbol]
            first, last = str(frame["trading_date"].min()), str(frame["trading_date"].max())
            entry["first_seen"] = min(entry["first_seen"] or first, first)
            entry["last_seen"] = max(entry["last_seen"] or last, last)
        cursor = following
    # 涨跌停更新可能滞后，额外查询当前北交所代码段以发现最新上市证券。
    for part in range(2):
        codes = [f"920{number:03d}" for number in range(part * 500, (part + 1) * 500)]
        latest = cached_query(metadata / f"bse_latest_{part}.parquet", "market.stock.minute_bars",
                              FIELDS, date.fromisoformat(days[-1]), date.fromisoformat(days[-1]), codes)
        for symbol in latest["symbol"].unique():
            if symbol not in universe:
                universe[symbol] = dict(symbol=symbol, exchange="BSE", name=None,
                    listing_start_date=None, listing_end_date=None, source="latest_minute_probe",
                    first_seen=days[-1], last_seen=days[-1])
    table = pd.DataFrame(sorted(universe.values(), key=lambda row: row["symbol"]))
    save_parquet(metadata / "universe.parquet", table)
    records = json.loads(table.to_json(orient="records", date_format="iso"))
    # 显式写 ISO 日期，避免 pandas 默认将 date 转为毫秒时间戳。
    for row, original in zip(records, table.to_dict("records")):
        for key in ("listing_start_date", "listing_end_date"):
            row[key] = str(original[key]) if pd.notna(original[key]) else None
    plan = dict(start_date=str(start), end_date=str(end), group_size=group_size,
                dates=days, securities=records, fields=FIELDS, resource_id="market.stock.minute_bars",
                created_at=datetime.now().astimezone().isoformat(), data_cutoff=str(client().data_cutoff))
    save_json(output / "plan.json", plan)
    close_client()
    print(f"universe={len(table)} exchanges={table.groupby('exchange').size().to_dict()} days={len(days)}", flush=True)
    return plan


def make_tasks(output, plan):
    # 固定分组保证重启时分片含义一致。已知上市区间外不发请求，未知日期保持查询。
    records = plan["securities"]
    size = plan["group_size"]
    tasks = []
    for day in plan["dates"]:
        for offset in range(0, len(records), size):
            symbols = [row["symbol"] for row in records[offset:offset + size]
                       if (row["listing_start_date"] is None or row["listing_start_date"] <= day)
                       and (row["listing_end_date"] is None or row["listing_end_date"] >= day)]
            if symbols:
                relative = f"bars/date={day}/part-{offset // size:03d}.parquet"
                record_path = output / "checks" / f"{day}_part-{offset // size:03d}.json"
                tasks.append(dict(day=day, symbols=symbols, path=str(output / relative),
                                  record_path=str(record_path)))
    return tasks


def inspect_frame(frame, task):
    if frame.duplicated(["symbol", "date_time"]).any():
        raise ValueError("返回数据存在重复主键")
    if not frame["symbol"].isin(task["symbols"]).all() or not frame["trading_date"].astype(str).eq(task["day"]).all():
        raise ValueError("返回数据超出请求范围")
    counts = {str(symbol): int(count) for symbol, count in frame.groupby("symbol", sort=False).size().items()}
    prices = frame[NUMERIC].to_numpy(dtype=float)
    return dict(
        rows=len(frame), symbols_observed=len(counts), bars_by_symbol=counts,
        symbols_without_rows=sorted(set(task["symbols"]) - counts.keys()),
        nonstandard_bar_counts={symbol: count for symbol, count in counts.items() if count != 241},
        null_counts={key: int(value) for key, value in frame.isna().sum().items()},
        nonfinite_values=int((~np.isfinite(prices)).sum()),
        negative_volume_rows=int(frame["volume"].lt(0).sum()),
        negative_amount_rows=int(frame["amount"].lt(0).sum()),
        zero_volume_rows=int(frame["volume"].eq(0).sum()),
        invalid_price_rows=int((frame["high"].lt(frame[["open", "close", "low"]].max(axis=1))
                                | frame["low"].gt(frame[["open", "close", "high"]].min(axis=1))).sum()),
        invalid_time_rows=int((~frame["date_time"].str[:10].eq(task["day"])
                               | ~frame["date_time"].str[11:].isin(MINUTES)).sum()),
    )


def completed_record(task, verify_hash=True):
    path = Path(task["path"])
    sidecar = Path(task["record_path"])
    if not path.exists() or not sidecar.exists():
        return None
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if record["day"] != task["day"] or record["symbols_requested"] != task["symbols"]:
            return None
        if path.stat().st_size != record["bytes"] or pq.read_metadata(path).num_rows != record["rows"]:
            return None
        if verify_hash and checksum(path) != record["sha256"]:
            return None
        return record
    except (OSError, ValueError, KeyError):
        return None


def download_task(task):
    started = time.monotonic()
    day = date.fromisoformat(task["day"])
    try:
        frame = minute_query(day, task["symbols"])
    except DataClientError as error:
        raise DownloadError(error.error_info.code) from None
    except RemoteConnectionError as error:
        raise DownloadError(error.code) from None
    quality = inspect_frame(frame, task)
    path = Path(task["path"])
    save_parquet(path, frame)
    record = dict(day=task["day"], symbols_requested=task["symbols"], **quality,
                  bytes=path.stat().st_size, sha256=checksum(path),
                  seconds=round(time.monotonic() - started, 2),
                  data_cutoff=str(client().data_cutoff),
                  completed_at=datetime.now().astimezone().isoformat())
    record_path = Path(task["record_path"])
    record_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(record_path, record)
    return record


def summarize(output, tasks, records, failures, started, initial_rows):
    rows = sum(record["rows"] for record in records)
    elapsed = time.monotonic() - started
    rate = (rows - initial_rows) / elapsed if elapsed else 0
    summary = dict(
        updated_at=datetime.now().astimezone().isoformat(), tasks_total=len(tasks),
        tasks_complete=len(records), tasks_failed=len(failures),
        rows=rows, bytes=sum(record["bytes"] for record in records),
        elapsed_seconds=round(elapsed, 1), rows_per_second=round(rate, 1),
        failures=failures,
    )
    save_json(output / "progress.json", summary)
    return summary


def quality_report(output, tasks, records, failures):
    symbols = {}
    days = {}
    bad_counts = []
    for record in records:
        day = record["day"]
        days[day] = days.get(day, 0) + record["rows"]
        for symbol, bars in record["bars_by_symbol"].items():
            entry = symbols.setdefault(symbol, dict(symbol=symbol, rows=0, days=0, first=day, last=day))
            entry.update(rows=entry["rows"] + bars, days=entry["days"] + 1,
                         first=min(entry["first"], day), last=max(entry["last"], day))
        bad_counts.extend(dict(symbol=symbol, day=day, bars=count)
                          for symbol, count in record["nonstandard_bar_counts"].items())
    pd.DataFrame(sorted(symbols.values(), key=lambda row: row["symbol"])).to_csv(
        output / "coverage_by_symbol.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([dict(day=day, rows=rows) for day, rows in sorted(days.items())]).to_csv(
        output / "coverage_by_date.csv", index=False, encoding="utf-8-sig")
    totals = {key: sum(record[key] for record in records) for key in (
        "nonfinite_values", "negative_volume_rows", "negative_amount_rows", "zero_volume_rows",
        "invalid_price_rows", "invalid_time_rows")}
    report = dict(
        download_complete=len(records) == len(tasks) and not failures,
        tasks_total=len(tasks), tasks_complete=len(records), failures=failures,
        rows=sum(record["rows"] for record in records), observed_symbols=len(symbols),
        observed_dates=len(days), first_date=min(days) if days else None,
        last_date=max(days) if days else None,
        requested_symbol_days=sum(len(task["symbols"]) for task in tasks),
        observed_symbol_days=sum(record["symbols_observed"] for record in records),
        no_rows_symbol_days=sum(len(record["symbols_without_rows"]) for record in records),
        nonstandard_bar_counts=bad_counts, **totals,
        null_counts={field: sum(record["null_counts"][field] for record in records) for field in FIELDS},
        notes=["无数据的证券日期保留在分片 JSON 中，可能涉及停牌、未知上市日期或接口缺口，未填造分钟线。",
               "原始价格未复权。241 根包含接口的 09:30 时间戳，保留原始口径。",
               "全市场范围以课程证券目录、期间每日涨跌停记录和最新北交所代码段查询的并集定义。"],
    )
    save_json(output / "quality_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--end-date", type=date.fromisoformat, default=date(2026, 11, 12))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=750)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--verify", action="store_true", help="离线复核所有分片的 SHA-256 和 Parquet 行数")
    args = parser.parse_args()
    if args.start_date > args.end_date or not 1 <= args.group_size <= 800 or not 1 <= args.workers <= 8:
        parser.error("日期、group-size 或 workers 超出允许范围")
    output = ROOT / "data" / "minute" / f"{args.start_date}_{args.end_date}"
    output.mkdir(parents=True, exist_ok=True)
    # 防止两个调度器同时覆盖分片和进度。进程退出会自动释放文件锁。
    import msvcrt
    with (output / "download.lock").open("a+b") as lock:
        lock.seek(0)
        if lock.read(1) == b"":
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.error("同一区间已有下载或校验进程，请等待其结束")
        plan_path = output / "plan.json"
        if args.verify and not plan_path.exists():
            parser.error("没有找到下载计划，无法执行离线校验")
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else prepare(
            output, args.start_date, args.end_date, args.group_size)
        if plan["group_size"] != args.group_size:
            parser.error("已有计划的分组大小不同，请沿用原 group-size")
        if args.prepare_only:
            return
        tasks = make_tasks(output, plan)
        started = time.monotonic()
        records, pending = [], []
        for task in tasks:
            record = completed_record(task)
            (records if record is not None else pending).append(record if record is not None else task)
        failures = []
        initial_rows = sum(record["rows"] for record in records)
        print(f"resume complete={len(records)} pending={len(pending)} tasks={len(tasks)} rows={initial_rows}", flush=True)
        if not args.verify and pending:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                iterator = iter(pending)
                active = {}
                for task in pending[:args.workers]:
                    next(iterator)
                    active[pool.submit(download_task, task)] = task
                last_print = 0
                while active:
                    done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
                    for future in done:
                        task = active.pop(future)
                        try:
                            records.append(future.result())
                        except Exception as error:
                            code = getattr(error, "code", type(error).__name__)
                            failures.append(dict(day=task["day"], path=task["path"], code=code))
                            print(f"failed day={task['day']} code={code}", flush=True)
                        following = None if (output / "stop.request").exists() else next(iterator, None)
                        if following is not None:
                            active[pool.submit(download_task, following)] = following
                    progress = summarize(output, tasks, records, failures, started, initial_rows)
                    if time.monotonic() - last_print > 30:
                        print(json.dumps(progress, ensure_ascii=False), flush=True)
                        last_print = time.monotonic()
        report = quality_report(output, tasks, records, failures)
        summarize(output, tasks, records, failures, started, initial_rows)
        print(json.dumps({key: value for key, value in report.items()
                          if key not in {"nonstandard_bar_counts", "notes"}}, ensure_ascii=False), flush=True)
        if not report["download_complete"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
