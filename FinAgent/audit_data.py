"""实测课程资源，保存精确请求、覆盖、字段类型与少量真实样例。"""

import argparse
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd

from arena_remote import RemoteResources
from arena_remote.environment import load_environment
from arena_remote.resources import RemoteConnectionError
from arena_sdk.data import DataRequest, _schema
from arena_sdk.errors import DataClientError


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs" / "data_audit_20261112"


def serialize(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def save_json(path, value):
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=serialize), encoding="utf-8")
    temporary.replace(path)


def inventory_requests():
    requests = []
    for name, schema in _schema._SCHEMAS.items():
        financial = name.startswith("fundamental.")
        fields = list(schema.keys) + [schema.value_fields[0][0]]
        symbols = ["000001", "600519", "300750"] if schema.supports_symbols else None
        if name.startswith("market.index.") and schema.supports_symbols:
            symbols = ["000001", "000300", "399006"]
        requests.append({
            "resource_id": name, "fields": fields, "symbols": symbols,
            "start_date": ("2026-09-30" if financial else "2026-11-10") if schema.date_field else None,
            "end_date": ("2026-09-30" if financial else "2026-11-10") if schema.date_field else None,
            "purpose": "inventory",
        })
    return requests


class Auditor:
    def __init__(self, output, refresh=False):
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "samples").mkdir(exist_ok=True)
        self.result_path = self.output / "queries.json"
        self.records = json.loads(self.result_path.read_text(encoding="utf-8")) if self.result_path.exists() else []
        self.cached = {record["query_hash"]: record for record in self.records}
        self.refresh = refresh
        self.values = load_environment(ROOT.parent / ".env")
        certificate = Path(self.values["ARENA_CA_FILE"])
        self.certificate = certificate if certificate.is_absolute() else ROOT.parent / certificate
        self.remote = None

    def close(self):
        if self.remote is not None:
            self.remote.__exit__(None, None, None)
            self.remote = None

    def connect(self):
        if self.remote is None:
            self.remote = RemoteResources(
                self.values["ARENA_BASE_URL"], course_id=self.values["ARENA_COURSE_ID"],
                username=self.values["ARENA_USERNAME"], password=self.values["ARENA_PASSWORD"],
                ca_file=self.certificate.resolve(),
            )
            self.remote.__enter__()

    def query(self, spec):
        request = {key: spec.get(key) for key in ("resource_id", "fields", "start_date", "end_date", "symbols")}
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        if digest in self.cached and not self.refresh:
            return self.cached[digest]
        record = {
            "query_hash": digest, "request": request, "purpose": spec.get("purpose", "coverage"),
            "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        }
        try:
            self.connect()
            record["session_data_cutoff"] = self.remote.data_cutoff.isoformat()
            result = self.remote.data.query(DataRequest(
                resource_id=request["resource_id"], fields=tuple(request["fields"]),
                start_date=date.fromisoformat(request["start_date"]) if request["start_date"] else None,
                end_date=date.fromisoformat(request["end_date"]) if request["end_date"] else None,
                symbols=tuple(request["symbols"]) if request["symbols"] else None,
            ))
            frames = []
            with result.iter_batches() as batches:
                for frame in batches:
                    frames.append(frame)
            schema = _schema._SCHEMAS[request["resource_id"]]
            frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame({
                field: pd.Series(dtype=schema.dtype(field)) for field in request["fields"]
            })
            date_field = schema.date_field
            if date_field is None and schema.date_key_fields:
                date_field = sorted(schema.date_key_fields)[0]
            record.update({
                "status": "OK", "rows": len(frame), "dtypes": {key: str(value) for key, value in frame.dtypes.items()},
                "null_counts": frame.isna().sum().to_dict(),
                "empty_string_counts": {key: int(frame[key].eq("").fillna(False).sum()) for key in frame.columns},
                "duplicate_keys": int(frame.duplicated(list(schema.keys)).sum()),
                "distinct_counts": {key: int(frame[key].nunique(dropna=True)) for key in frame.columns},
                "date_field": date_field,
                "first_date": str(frame[date_field].min()) if date_field and len(frame) else None,
                "last_date": str(frame[date_field].max()) if date_field and len(frame) else None,
            })
            if date_field and len(frame):
                record["rows_by_date"] = {str(key): int(value) for key, value in frame.groupby(date_field).size().items()}
            if request["resource_id"] == "reference.market.trading_calendar" and "is_open" in frame:
                record["open_dates"] = sorted({str(value) for value in frame.loc[frame["is_open"] == "1", "cal_date"]})
            minute_fields = {"open", "high", "low", "close", "volume", "amount"}
            if request["resource_id"] == "market.stock.minute_bars" and minute_fields.issubset(frame.columns) and len(frame):
                grouped = frame.sort_values("date_time").groupby(["symbol", "trading_date"])
                aggregates = grouped.agg(
                    bars=("date_time", "size"), first_time=("date_time", "min"), last_time=("date_time", "max"),
                    open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                    volume=("volume", "sum"), amount=("amount", "sum"),
                ).reset_index()
                record["daily_aggregates"] = aggregates.to_dict("records")
                record["zero_volume_rows"] = int(frame["volume"].eq(0).sum())
            sample = frame.head(5).copy()
            for key in sample.columns:
                if key in ("content", "text"):
                    sample[key] = sample[key].map(lambda value: str(value)[:300] if pd.notna(value) else None)
            sample = sample.astype(object).where(sample.notna(), None)
            record["sample"] = sample.to_dict("records")
            relative = f"samples/{request['resource_id']}_{digest[:10]}.csv"
            sample.to_csv(self.output / relative, index=False, encoding="utf-8-sig")
            record["sample_file"] = relative
        except DataClientError as error:
            record["status"] = error.error_info.code
            if record["status"] in ("DATA_STREAM_INTERRUPTED", "DATA_INTERNAL_ERROR"):
                self.close()
        except RemoteConnectionError as error:
            record["status"] = error.code
            self.close()
        self.records.append(record)
        self.cached[digest] = record
        save_json(self.result_path, self.records)
        print(request["resource_id"], request["start_date"], request["end_date"],
              record["status"], record.get("rows", ""), record.get("first_date", ""), record.get("last_date", ""), flush=True)
        return record


def summarize(output):
    """复算长历史分钟覆盖，并与本机已有原始日线交叉核对。"""
    records = json.loads((output / "queries.json").read_text(encoding="utf-8"))
    records = list({record["query_hash"]: record for record in records}.values())
    minute_records = [record for record in records if record["purpose"] == "continuous_minute_coverage"]
    failed = [record["request"] for record in minute_records if record["status"] != "OK"]
    aggregates = [row for record in minute_records if record["status"] == "OK"
                  for row in record.get("daily_aggregates", [])]
    minute = pd.DataFrame(aggregates)
    if minute.empty:
        raise ValueError("请先完成长历史分钟线查询。")
    if minute.duplicated(["symbol", "trading_date"]).any():
        raise ValueError("分钟取数分片存在重叠的股票日期键。")
    calendars = [record for record in records if "open_dates" in record]
    if not calendars:
        raise ValueError("请补充交易日历查询以核对预期交易日。")
    expected = {day for day in calendars[-1]["open_dates"] if "2025-01-01" <= day <= "2026-11-11"}
    coverage = {}
    for symbol, frame in minute.groupby("symbol"):
        observed = set(frame["trading_date"])
        coverage[symbol] = {
            "days": len(frame), "first": min(observed), "last": max(observed),
            "missing_calendar_days": sorted(expected - observed),
            "unexpected_calendar_days": sorted(observed - expected),
            "bar_counts": sorted(frame["bars"].unique().tolist()),
            "nonstandard_first_time": int((~frame["first_time"].str.endswith("09:30:00")).sum()),
            "nonstandard_last_time": int((~frame["last_time"].str.endswith("15:00:00")).sum()),
        }
    from cufel.config import load_settings
    from cufel.data import load_snapshot
    snapshot, manifest = load_snapshot(load_settings())
    prices = pd.read_parquet(snapshot / "raw_prices.parquet")
    prices = prices.loc[prices["symbol"].isin(coverage)].copy()
    prices["trading_date"] = prices["trading_date"].astype(str)
    joined = prices.merge(minute, on=["symbol", "trading_date"], how="left", suffixes=("_daily", "_minute"), validate="one_to_one")
    comparisons = {}
    for field, tolerance in (("open", 1e-8), ("high", 1e-8), ("low", 1e-8), ("close", 1e-8),
                             ("volume", 1e-4), ("amount", 0.1)):
        difference = (joined[field + "_daily"] - joined[field + "_minute"]).abs()
        comparisons[field] = {"different_rows": int(difference.gt(tolerance).sum()),
                              "max_absolute_difference": float(difference.max()),
                              "max_relative_difference": float((difference / joined[field + "_daily"].abs().replace(0, float("nan"))).max())}
    financial = [record for record in records if record["purpose"] in ("financial_sample", "financial_profile")]
    announcements = {record["request"]["resource_id"]: {
        "rows": record["rows"], "empty_DeclareDate": record["empty_string_counts"]["DeclareDate"],
        "empty_fraction": record["empty_string_counts"]["DeclareDate"] / record["rows"],
        "distinct_counts": record.get("distinct_counts", {}),
    } for record in financial}
    result = {
        "unique_query_count": len(records), "minute_query_failures": failed,
        "minute_rows": sum(record.get("rows", 0) for record in minute_records),
        "minute_duplicate_keys": sum(record.get("duplicate_keys", 0) for record in minute_records),
        "expected_calendar_days": len(expected), "minute_coverage": coverage,
        "minute_zero_volume_rows": sum(record.get("zero_volume_rows", 0) for record in minute_records),
        "daily_comparison_rows": len(joined), "missing_minute_joins": int(joined["bars"].isna().sum()),
        "daily_comparison": comparisons, "daily_snapshot_fingerprint": manifest["fingerprint"],
        "financial_announcements": announcements,
    }
    save_json(output / "assessment.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output.resolve())
        return
    if not args.inventory and args.plan is None:
        parser.error("请选择 --inventory 或 --plan")
    requests = inventory_requests() if args.inventory else json.loads(args.plan.read_text(encoding="utf-8"))
    schemas = {name: {
        "keys": schema.keys, "date_field": schema.date_field, "supports_symbols": schema.supports_symbols,
        "fields": [{"name": key, "dtype": schema.dtype(key), "nullable": key in schema.nullable_fields}
                   for key in schema.columns],
    } for name, schema in _schema._SCHEMAS.items()}
    auditor = Auditor(args.output, args.refresh)
    save_json(auditor.output / "schemas.json", schemas)
    try:
        for request in requests:
            auditor.query(request)
    finally:
        auditor.close()


if __name__ == "__main__":
    main()
