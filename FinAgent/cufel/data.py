"""将课程授权数据保存为作者 Dataset 能读取的逐股票 Parquet。"""

from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from arena_remote import RemoteResources
from arena_remote.environment import load_environment
from arena_sdk.data import DataRequest
from arena_sdk.errors import DataClientError

from cufel.config import Settings


class CourseDataError(ValueError):
    def __init__(self, code, resource, start, end):
        self.code = code
        super().__init__(f"课程资源 {resource}，区间 {start} 至 {end}，返回 {code}")


def _intervals(start: date, end: date, days: int):
    while start <= end:
        stop = min(end, start + timedelta(days=days - 1))
        yield start, stop
        start = stop + timedelta(days=1)


def _query(remote, resource, fields, start=None, end=None, symbols=None, news_pattern=None):
    try:
        result = remote.data.query(DataRequest(
            resource_id=resource, fields=fields, start_date=start, end_date=end,
            symbols=symbols,
        ))
        frames = []
        source_rows = 0
        with result.iter_batches() as batches:
            for frame in batches:
                source_rows += len(frame)
                if news_pattern is not None:
                    content = frame["content"].fillna("") if "content" in frame else ""
                    text = frame["title"].fillna("") + " " + content
                    frame = frame.loc[text.str.contains(news_pattern, regex=True)].copy()
                if not frame.empty:
                    frames.append(frame)
        output = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=fields)
        output.attrs["source_rows"] = source_rows
        return output
    except DataClientError as error:
        raise CourseDataError(error.error_info.code, resource, start, end) from None


def _request_description(settings: Settings) -> dict:
    return {
        "symbols": settings.symbols,
        "data_start_date": settings.data_start_date,
        "start_date": settings.start_date,
        "end_date": settings.end_date,
        "news_lookback_days": settings.news_lookback_days,
        "news_max_chars": settings.news_max_chars,
        "asset_aliases": settings.asset_aliases,
    }


def load_snapshot(settings: Settings, require_match: bool = True) -> tuple[Path, dict]:
    directory = settings.path(settings.dataset_dir)
    pointer_path = directory / "current.json"
    if not pointer_path.is_file():
        raise ValueError("请先运行 python run.py prepare 下载课程数据。")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    snapshot = (directory / pointer["snapshot"]).resolve()
    if not snapshot.is_relative_to(directory):
        raise ValueError("数据快照路径超出 dataset_dir。")
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    if require_match and manifest["request"] != _request_description(settings):
        raise ValueError("股票或数据区间配置已变化，请重新运行 prepare。")
    for relative, expected in manifest["files"].items():
        path = snapshot / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"数据文件校验失败，请重新 prepare，文件为 {relative}")
    return snapshot, manifest


def prepare_data(settings: Settings, force: bool = False) -> dict:
    directory = settings.path(settings.dataset_dir)
    previous = None
    if (directory / "current.json").is_file() and not force:
        snapshot, manifest = load_snapshot(settings, require_match=False)
        requested = _request_description(settings)
        if manifest["request"] == requested:
            return manifest
        old_request = dict(manifest["request"])
        new_request = dict(requested)
        old_end = date.fromisoformat(old_request.pop("end_date"))
        new_end = date.fromisoformat(new_request.pop("end_date"))
        if old_request == new_request and old_end < new_end:
            previous = snapshot, manifest

    environment = settings.path(settings.arena_env_file)
    values = load_environment(environment)
    certificate = Path(values["ARENA_CA_FILE"])
    if not certificate.is_absolute():
        certificate = environment.parent / certificate
    start = date.fromisoformat(settings.data_start_date)
    end = date.fromisoformat(settings.end_date)
    news_start = date.fromisoformat(settings.start_date) - timedelta(days=settings.news_lookback_days)
    symbols = tuple(settings.symbols)
    frames = {"prices": [], "factors": [], "limits": [], "news": []}
    if previous is not None:
        snapshot, previous_manifest = previous
        historical = pd.read_parquet(snapshot / "raw_prices.parquet")
        frames["prices"].append(historical.drop(columns=["adjustment_factor", "up_limit", "down_limit"]))
        frames["factors"].append(historical[["symbol", "trading_date", "adjustment_factor"]])
        frames["limits"].append(historical[["symbol", "trading_date", "up_limit", "down_limit"]])
        historical_news = pd.read_parquet(snapshot / "raw_news.parquet")
        historical_news.attrs["source_rows"] = previous_manifest["news_source_rows_scanned"]
        frames["news"].append(historical_news)
        start = date.fromisoformat(previous_manifest["request"]["end_date"]) + timedelta(days=1)
        print(f"已校验并复用已有快照，补充 {start} 至 {end}", flush=True)

    def connection():
        return RemoteResources(
            values["ARENA_BASE_URL"], course_id=values["ARENA_COURSE_ID"],
            username=values["ARENA_USERNAME"], password=values["ARENA_PASSWORD"],
            ca_file=certificate.resolve(),
        )

    with connection() as remote:
        securities = _query(remote, "reference.stock.securities", (
            "symbol", "exchange", "name", "listing_start_date", "listing_end_date"
        ), symbols=symbols)
        aliases = set(securities["name"].astype(str))
        for symbol in symbols:
            aliases.update(settings.asset_aliases.get(symbol, []))
        news_pattern = "|".join(re.escape(alias) for alias in sorted(aliases) if alias)
        for chunk_start, chunk_end in _intervals(start, end, 90):
            for key, resource, fields in (
                ("prices", "market.stock.daily_bars", (
                    "symbol", "trading_date", "open", "high", "low", "close",
                    "pre_close", "volume", "amount"
                )),
                ("factors", "market.stock.adjustment_factors", (
                    "symbol", "trading_date", "adjustment_factor"
                )),
                ("limits", "market.stock.daily_limits", (
                    "symbol", "trading_date", "up_limit", "down_limit"
                )),
            ):
                frames[key].append(_query(remote, resource, fields, chunk_start, chunk_end, symbols))
            print(f"行情与复权因子已读取 {chunk_start} 至 {chunk_end}", flush=True)
        cutoff = str(remote.data_cutoff)

    prices = pd.concat(frames["prices"], ignore_index=True)
    # 长假后的首笔交易依赖节前信号，新闻起点需要覆盖该信号日。
    signal_dates = [
        prices.loc[(prices["symbol"] == symbol) &
                   (pd.to_datetime(prices["trading_date"]) < settings.start_date), "trading_date"].max()
        for symbol in symbols
    ]
    if any(pd.isna(value) for value in signal_dates):
        raise ValueError("首个评估交易日前缺少信号日行情，请提前 data_start_date。")
    news_start = min(news_start, min(signal_dates))

    headline_only_intervals = list(previous[1].get("headline_only_intervals", [])) if previous else []
    unavailable_news_intervals = list(previous[1].get("unavailable_news_intervals", [])) if previous else []
    news_query_start = max(news_start, start) if previous else news_start
    for chunk_start, chunk_end in _intervals(news_query_start, end, settings.news_chunk_days):
        try:
            with connection() as remote:
                latest = _query(remote, "text.news.eastmoney_articles", (
                    "published_date", "document_id", "title", "content"
                ), chunk_start, chunk_end, news_pattern=news_pattern)
        except CourseDataError as error:
            if error.code == "DATA_NOT_AVAILABLE":
                latest = pd.DataFrame(columns=["published_date", "document_id", "title", "content"])
                latest.attrs["source_rows"] = 0
                unavailable_news_intervals.append({"start": str(chunk_start), "end": str(chunk_end), "reason": error.code})
                frames["news"].append(latest)
                print(f"{chunk_start} 至 {chunk_end} 新闻资源不可用，已记录缺口", flush=True)
                continue
            if error.code not in ("DATA_STREAM_INTERRUPTED", "DATA_RESULT_TOO_LARGE"):
                raise
            print(f"{chunk_start} 至 {chunk_end} 正文读取受限 {error.code}，重新连接并读取标题", flush=True)
            with connection() as remote:
                latest = _query(remote, "text.news.eastmoney_articles", (
                    "published_date", "document_id", "title"
                ), chunk_start, chunk_end, news_pattern=news_pattern)
            latest["content"] = ""
            headline_only_intervals.append({"start": str(chunk_start), "end": str(chunk_end), "reason": error.code})
        frames["news"].append(latest)
        print(f"新闻已读取 {chunk_start} 至 {chunk_end}，扫描 {latest.attrs['source_rows']} 篇，关联 {len(latest)} 篇", flush=True)

    factors = pd.concat(frames["factors"], ignore_index=True)
    limits = pd.concat(frames["limits"], ignore_index=True)
    nonempty_news = [frame for frame in frames["news"] if not frame.empty]
    news = pd.concat(nonempty_news, ignore_index=True) if nonempty_news else pd.DataFrame(
        columns=["published_date", "document_id", "title", "content"]
    )
    for frame in (prices, factors, limits):
        if frame.duplicated(["symbol", "trading_date"]).any():
            raise ValueError("课程行情返回了重复的股票日期键。")
    if news.duplicated(["published_date", "document_id"]).any():
        raise ValueError("课程新闻返回了重复的文档日期键。")
    prices = prices.merge(factors, on=["symbol", "trading_date"], validate="one_to_one")
    expected_rows = sum(len(frame) for frame in frames["prices"])
    if len(prices) != expected_rows:
        raise ValueError("部分行情缺少同日复权因子，请核对课程快照覆盖。")
    prices = prices.merge(limits, on=["symbol", "trading_date"], how="left", validate="one_to_one")
    price_fields = ["open", "high", "low", "close", "adjustment_factor"]
    if prices[price_fields].isna().any().any() or (prices[price_fields] <= 0).any().any():
        raise ValueError("行情或复权因子存在缺失值、非正数。")
    prices["timestamp"] = pd.to_datetime(prices["trading_date"])
    news["timestamp"] = pd.to_datetime(news["published_date"])
    news["title"] = news["title"].fillna("").astype(str)
    news["content"] = news["content"].fillna("").astype(str)

    directory.mkdir(parents=True, exist_ok=True)
    # 每次下载构造完整快照，验证完成后再切换 current 指针。
    with TemporaryDirectory(prefix=".download-", dir=directory) as temporary:
        staging = Path(temporary).resolve()
        assert staging.parent == directory
        (staging / "price").mkdir()
        (staging / "news").mkdir()
        assets = {}
        counts = {}
        for symbol in symbols:
            asset = securities.loc[securities["symbol"] == symbol]
            if len(asset) != 1:
                raise ValueError(f"证券信息中缺少唯一股票记录 {symbol}")
            company_name = str(asset.iloc[0]["name"])
            frame = prices.loc[prices["symbol"] == symbol].sort_values("timestamp").copy()
            before = frame.loc[frame["timestamp"] < settings.calibration_start_date]
            if len(before) < settings.look_back_days + 1:
                raise ValueError(f"{symbol} 的校准前历史不足，请提前 data_start_date。")
            if not frame["timestamp"].between(settings.start_date, settings.end_date).any():
                raise ValueError(f"{symbol} 在评估区间内没有行情。")
            frame["adj_close"] = frame["close"] * frame["adjustment_factor"] / frame["adjustment_factor"].iloc[0]
            frame.to_parquet(staging / "price" / f"{symbol}.parquet", index=False)
            aliases = {company_name, *settings.asset_aliases.get(symbol, [])}
            pattern = "|".join(re.escape(alias) for alias in sorted(aliases) if alias)
            related = news.loc[(news["title"] + " " + news["content"]).str.contains(pattern, regex=True)].copy()
            related = related.sort_values(["timestamp", "document_id"])
            related["text"] = related["content"].where(related["content"].str.len() > 0, related["title"])
            related["text"] = related["text"].str.slice(0, settings.news_max_chars)
            related["type"] = "news"
            related["source"] = "CUFEL/Eastmoney"
            related["source_document_id"] = related["document_id"]
            related.to_parquet(staging / "news" / f"{symbol}.parquet", index=False)
            assets[symbol] = {
                "companyName": company_name, "symbol": symbol,
                "exchange": str(asset.iloc[0]["exchange"]),
                "sector": "未提供行业分类", "industry": "未提供行业分类",
                "description": f"课程证券信息中的 A 股上市公司 {company_name}，代码 {symbol}。",
            }
            counts[symbol] = {
                "name": company_name, "price_rows": len(frame), "news_rows": len(related),
                "first_date": str(frame["timestamp"].min().date()),
                "last_date": str(frame["timestamp"].max().date()),
            }
        prices.to_parquet(staging / "raw_prices.parquet", index=False)
        news.to_parquet(staging / "raw_news.parquet", index=False)
        (staging / "assets.txt").write_text("\n".join(symbols) + "\n", encoding="utf-8")
        (staging / "asset_infos.json").write_text(json.dumps(assets, ensure_ascii=False, indent=2), encoding="utf-8")
        hashes = {
            path.relative_to(staging).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(staging.rglob("*")) if path.is_file()
        }
        fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        manifest = {
            "request": _request_description(settings), "data_cutoff": cutoff,
            "fingerprint": fingerprint, "stocks": counts, "files": hashes,
            "news_source_rows_scanned": sum(frame.attrs["source_rows"] for frame in frames["news"]),
            "news_start_date": str(news_start),
            "headline_only_intervals": headline_only_intervals,
            "unavailable_news_intervals": unavailable_news_intervals,
            "news_rule": "公司名称及配置别名在标题或正文中匹配；时间采用 published_date",
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        snapshot_name = "snapshot_" + fingerprint[:12] + "_" + uuid4().hex[:8]
        # 目标是已验证的 datasets/cufel 子目录，原有完整快照可继续读取。
        destination = directory / snapshot_name
        staging.rename(destination)
        pointer = directory / (".current_" + uuid4().hex + ".json")
        pointer.write_text(json.dumps({"snapshot": snapshot_name}), encoding="utf-8")
        os.replace(pointer, directory / "current.json")
    return manifest
