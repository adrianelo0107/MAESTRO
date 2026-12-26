"""复用作者 run_step，在课程数据上顺序运行五阶段 FinAgent。"""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import random
from uuid import uuid4
from zoneinfo import ZoneInfo

from mmengine.config import Config
import numpy as np
import pandas as pd

from finagent.asset import ASSET
from finagent.memory import MemoryInterface
from finagent.query import DiverseQuery
from finagent.tools import StrategyAgents
from tools.main import run_step

from cufel.config import ROOT, Settings
from cufel.data import load_snapshot
from cufel.environment import AShareEnvironment, CourseDataset, performance
from cufel.plots import CoursePlots, plot_equity
from cufel.provider import APIProvider, SmokeProvider


def _save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _configuration(settings, symbol, calibration_path, provider):
    config = {
        "root": str(ROOT), "selected_asset": symbol,
        "tool_use_best_params": False, "tool_params_dir": str(calibration_path),
        "trader_preference": settings.trader_preference,
        "latest_market_intelligence_summary": {"type": "LatestMarketIntelligenceSummaryTrading", "model": provider.chat_model},
        "past_market_intelligence_summary": {"type": "PastMarketIntelligenceSummaryTrading", "model": provider.chat_model},
        "low_level_reflection": {"type": "LowLevelReflectionTrading", "model": provider.vision_model},
        "high_level_reflection": {"type": "HighLevelReflectionTrading", "model": provider.vision_model},
        "decision": {"type": "DecisionTrading", "model": provider.chat_model},
    }
    for name in ("latest_market_intelligence_summary", "past_market_intelligence_summary",
                 "low_level_reflection", "high_level_reflection", "decision"):
        config["valid_" + name + "_template_path"] = f"res/prompts/template/valid/trading/{name}.html"
    return Config(config)


def _rule_action(strategy, strategies, environment, state):
    if strategy == 0:
        return "BUY" if environment.position == 0 else "HOLD"
    signals, _ = strategies.wrapper(strategy, state["price"])
    return str(signals[-1]).upper()


def _rule_backtest(dataset, symbol, settings, start, end, strategy):
    environment = AShareEnvironment(dataset, symbol, settings, start, end)
    strategies = StrategyAgents()
    state, _ = environment.reset()
    done = False
    while not done:
        action = _rule_action(strategy, strategies, environment, state)
        state, _, done, _, _ = environment.step(environment.action_map[action])
    return environment


def _calibrate(dataset, symbol, settings, directory):
    prices = dataset.prices[symbol]
    last = prices.loc[prices["timestamp"] < settings.start_date, "timestamp"].max()
    end = last.strftime("%Y-%m-%d")
    for strategy in range(5):
        environment = _rule_backtest(dataset, symbol, settings,
                                      settings.calibration_start_date, end, strategy)
        metrics = performance(environment)
        record = {
            "ARR": metrics["annualized_return"], "SR": metrics["sharpe"],
            "MDD": metrics["max_drawdown"],
            "period": settings.calibration_start_date + " through " + end,
        }
        base = directory / symbol / str(strategy) / "exp001" / "default"
        _save_json(base / "trading_record.json", record)
        _save_json(base / "best_result.json", record)


def run_experiment(settings: Settings, symbols=None, max_days=None,
                   smoke=False, output: Path | None = None) -> Path:
    snapshot, manifest = load_snapshot(settings)
    selected = symbols or settings.symbols
    if not set(selected).issubset(settings.symbols):
        raise ValueError("--symbols 应选择配置文件中的股票，新增股票后请重新 prepare。")
    if max_days is not None and max_days < 1:
        raise ValueError("--max-days 应为正整数。")
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    mode = "smoke" if smoke else "llm_backtest"
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    directory = output.resolve() if output else settings.path(settings.output_dir) / f"{mode}_{now}_{uuid4().hex[:6]}"
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("结果目录已有文件，请选择空目录或省略 --output 自动创建新目录。")
    provider = SmokeProvider() if smoke else APIProvider(
        settings.path(settings.model_env_file), settings.path(settings.output_dir) / "api_cache.sqlite",
        settings.vision_enabled,
    )
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "status": "RUNNING", "mode": mode, "settings": asdict(settings),
        "symbols": selected, "max_days": max_days,
        "data_fingerprint": manifest["fingerprint"],
        "upstream": json.loads((ROOT / "UPSTREAM.json").read_text(encoding="utf-8")),
        "purpose": "interface_smoke_test" if smoke else "A_share_finagent_evaluation",
    }
    _save_json(directory / "run.json", metadata)
    summaries = []
    try:
        ASSET.assets["asset_infos"].update(json.loads((snapshot / "asset_infos.json").read_text(encoding="utf-8")))
        dataset = CourseDataset(
            root=str(ROOT), price_path=str(snapshot / "price"), news_path=str(snapshot / "news"),
            assets_path=str(snapshot / "assets.txt"), workdir=str(directory), tag="dataset",
        )
        dataset.unavailable_news_intervals = manifest.get("unavailable_news_intervals", [])
        dataset.headline_only_intervals = manifest.get("headline_only_intervals", [])
        for symbol in selected:
            asset_directory = directory / symbol
            asset_directory.mkdir(parents=True, exist_ok=True)
            candidates = dataset.prices[symbol].loc[
                dataset.prices[symbol]["timestamp"].between(settings.start_date, settings.end_date), "timestamp"
            ]
            if max_days is not None:
                candidates = candidates.iloc[:max_days]
            end = candidates.iloc[-1].strftime("%Y-%m-%d")
            calibration = directory / "calibration"
            _calibrate(dataset, symbol, settings, calibration)
            cfg = _configuration(settings, symbol, calibration, provider)
            environment = AShareEnvironment(dataset, symbol, settings, settings.start_date, end)
            memory = MemoryInterface(
                root=str(directory), symbols=[symbol], memory_path="memory",
                embedding_dim=provider.get_embedding_dim(), max_recent_steps=5,
                workdir="", tag=symbol,
            )
            query = DiverseQuery(memory, provider, top_k=settings.top_k)
            plots = CoursePlots(asset_directory)
            strategies = StrategyAgents()
            keys = ("symbol", "day", "value", "cash", "position", "ret", "date", "price",
                    "discount", "kline_path", "trading_path", "total_profit", "total_return", "action", "reasoning")
            records = {key: [] for key in keys}
            decisions = []
            state, info = environment.reset()
            done = False
            with (asset_directory / "pipeline.log").open("w", encoding="utf-8") as log:
                while not done:
                    print(f"{symbol} 信号日 {info['date']}，运行五阶段分析", flush=True)
                    with redirect_stdout(log), redirect_stderr(log):
                        action = run_step(cfg, state, info, plots, memory, provider, query,
                                          strategies, str(asset_directory), records, mode="valid")
                    state, _, done, _, next_info = environment.step(environment.action_map[action])
                    execution = dict(environment.last_execution)
                    execution["reasoning"] = records["reasoning"][-1]
                    decisions.append(execution)
                    records["action"][-1] = next_info["action"]
                    for key in ("day", "value", "cash", "position", "ret", "date",
                                "discount", "total_profit", "total_return"):
                        records[key][-1] = next_info[key]
                    records["price"][-1] = execution["open"]
                    records["reasoning"][-1] = (
                        f"Signal {execution['signal_date']}, execution {execution['execution_date']}, "
                        f"requested {action}, executed {next_info['action']}, "
                        f"blocked {execution['blocked_reason']}. {execution['reasoning']}"
                    )
                    info = next_info
                    memory.save_local(memory_path=str(asset_directory / "memory"))
                    _save_json(asset_directory / "trading_records.json", records)
                    pd.DataFrame(decisions).to_csv(asset_directory / "decisions.csv", index=False)
                    pd.DataFrame(environment.equity_records).to_csv(asset_directory / "equity.csv", index=False)
                    log.flush()
            benchmark = _rule_backtest(dataset, symbol, settings, settings.start_date, end, 0)
            metrics = performance(environment)
            benchmark_metrics = performance(benchmark)
            metrics.update({
                "symbol": symbol, "mode": mode,
                "buy_hold_return": benchmark_metrics["total_return"],
                "excess_return": metrics["total_return"] - benchmark_metrics["total_return"],
            })
            _save_json(asset_directory / "metrics.json", metrics)
            benchmark_curve = pd.DataFrame(benchmark.equity_records)
            benchmark_curve.to_csv(asset_directory / "buy_hold_equity.csv", index=False)
            plot_equity(pd.DataFrame(environment.equity_records), benchmark_curve,
                        asset_directory / "equity.png", symbol, mode)
            summaries.append(metrics)
            pd.DataFrame(summaries).to_csv(directory / "summary.csv", index=False)
            print(f"{symbol} 已完成 {metrics['trading_days']} 个交易日，结果位于 {asset_directory}", flush=True)
        metadata["status"] = "COMPLETE"
    except BaseException as error:
        metadata["status"] = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
        metadata["error_type"] = type(error).__name__
        raise
    finally:
        metadata["provider_stats"] = provider.stats
        _save_json(directory / "run.json", metadata)
        provider.close()
    return directory
