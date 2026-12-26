"""集中读取实验参数，路径统一相对 FinAgent 目录。"""

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "cufel_a_shares.json"


@dataclass(frozen=True)
class Settings:
    arena_env_file: str
    model_env_file: str
    dataset_dir: str
    output_dir: str
    symbols: list[str]
    asset_aliases: dict[str, list[str]]
    data_start_date: str
    calibration_start_date: str
    start_date: str
    end_date: str
    look_back_days: int
    news_lookback_days: int
    news_chunk_days: int
    news_max_chars: int
    top_k: int
    initial_amount: float
    commission_rate: float
    minimum_commission: float
    stamp_duty_rate: float
    transfer_fee_rate: float
    lot_size: int
    vision_enabled: bool
    trader_preference: str
    seed: int

    def path(self, value: str) -> Path:
        return (ROOT / value).resolve()


def load_settings(path: Path = DEFAULT_CONFIG) -> Settings:
    settings = Settings(**json.loads(path.read_text(encoding="utf-8")))
    if not settings.symbols or len(set(settings.symbols)) != len(settings.symbols):
        raise ValueError("symbols 应包含互不重复的股票代码。")
    if any(re.fullmatch(r"\d{6}", symbol) is None for symbol in settings.symbols):
        raise ValueError("股票代码必须是六位数字字符串。")
    dates = [date.fromisoformat(getattr(settings, name)) for name in (
        "data_start_date", "calibration_start_date", "start_date", "end_date"
    )]
    if not dates[0] < dates[1] < dates[2] <= dates[3]:
        raise ValueError("日期顺序应为数据起点 < 校准起点 < 评估起点 <= 评估终点。")
    if settings.initial_amount <= 0 or settings.lot_size <= 0:
        raise ValueError("初始资金和整手数量应为正数。")
    if settings.look_back_days < 20 or settings.news_chunk_days < 1 or settings.top_k < 1:
        raise ValueError("技术指标需要至少 20 个历史交易日，新闻分片和检索数量应为正数。")
    fees = (settings.commission_rate, settings.minimum_commission,
            settings.stamp_duty_rate, settings.transfer_fee_rate)
    if any(value < 0 for value in fees):
        raise ValueError("费用参数应为非负数。")
    return settings
