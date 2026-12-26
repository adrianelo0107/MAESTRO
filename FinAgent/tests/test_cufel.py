"""覆盖本次适配中的成交时序、复权截止、整手和记忆回归问题。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from cufel.config import load_settings
from cufel.environment import AShareEnvironment
from cufel.provider import _validate_completion
from finagent.memory.basic_memory import BasicMemory
from finagent.memory.faiss import FAISS


class AShareTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2026-01-01", periods=45)
        self.prices = pd.DataFrame({
            "timestamp": dates, "open": 10.0, "high": 12.0, "low": 9.0,
            "close": 11.0, "adj_close": 11.0, "volume": 100000.0,
            "adjustment_factor": 1.0, "up_limit": 12.0, "down_limit": 8.0,
        })
        self.news = pd.DataFrame({"timestamp": [dates[32], dates[40]],
                                  "id": ["past", "future"], "title": ["past", "future"],
                                  "text": ["past", "future"], "type": "news", "source": "test"})
        self.settings = replace(load_settings(), look_back_days=30, initial_amount=10000,
                                commission_rate=0, minimum_commission=0,
                                stamp_duty_rate=0, transfer_fee_rate=0)

    def environment(self):
        dataset = SimpleNamespace(prices={"000001": self.prices.copy()},
                                  news={"000001": self.news.copy()},
                                  guidances=None, sentiments=None, economics=None)
        return AShareEnvironment(dataset, "000001", self.settings,
                                 str(self.prices["timestamp"].iloc[33].date()),
                                 str(self.prices["timestamp"].iloc[36].date()))

    def test_next_open_fill_and_close_mark(self):
        environment = self.environment()
        _, initial = environment.reset()
        _, reward, _, _, info = environment.step(1)
        self.assertEqual(environment.last_execution["open"], 10)
        self.assertGreater(environment.last_execution["execution_date"], initial["date"])
        self.assertEqual(info["position"], 1000)
        self.assertEqual(info["value"], 11000)
        self.assertAlmostEqual(reward, 0.1)

    def test_observations_exclude_future_prices_news_and_factors(self):
        first = self.environment()
        state, info = first.reset()
        self.prices.loc[40:, ["open", "high", "low", "close", "adjustment_factor"]] = 99999
        second = self.environment()
        changed, _ = second.reset()
        pd.testing.assert_frame_equal(state["price"], changed["price"])
        self.assertLessEqual(state["price"].index.max(), pd.Timestamp(info["date"]))
        self.assertNotIn("future", state["news"]["id"].tolist())

    def test_minimum_commission_can_prevent_one_lot(self):
        self.settings = replace(self.settings, initial_amount=1000, minimum_commission=5)
        environment = self.environment()
        environment.step(1)
        self.assertEqual(environment.position, 0)
        self.assertEqual(environment.cash, 1000)
        self.assertEqual(environment.last_execution["blocked_reason"], "CASH_BELOW_ONE_LOT")

    def test_upper_limit_blocks_purchase(self):
        self.prices.loc[33, "open"] = 12
        environment = self.environment()
        environment.step(1)
        self.assertEqual(environment.position, 0)
        self.assertEqual(environment.last_execution["blocked_reason"], "AT_UPPER_LIMIT")

    def test_same_day_sale_is_blocked(self):
        environment = self.environment()
        day = environment.prices_df.index[33]
        row = environment.prices_df.iloc[33]
        environment._execute(1, row, day)
        quantity, _, reason = environment._execute(-1, row, day)
        self.assertEqual(quantity, 0)
        self.assertEqual(reason, "T_PLUS_ONE")


class MemoryAndResponseTests(unittest.TestCase):
    def test_fast_memory_additions_have_distinct_keys(self):
        with TemporaryDirectory(prefix="cufel-memory-test-") as directory:
            self.assertEqual(Path(directory).resolve().parent, Path(gettempdir()).resolve())
            vectorstore = FAISS(embedding_dim=2, memory_path=directory)
            memory = BasicMemory(memory_path=directory, vectorstore=vectorstore)
            self.assertEqual(vectorstore.similarity_search([1.0, 0.0], 3), [])
            with patch("time.strftime", return_value="same-second"):
                memory.add({"id": "one", "embedding": [1.0, 0.0]}, "embedding")
                memory.add({"id": "two", "embedding": [0.0, 1.0]}, "embedding")
            self.assertEqual(len(memory.memory), 2)
            self.assertEqual(vectorstore.index.ntotal, 2)
            items, _ = memory.query({"embedding": [1.0, 0.0]}, "embedding", top_k=2)
            self.assertEqual({item["id"] for item in items}, {"one", "two"})

    def test_invalid_decision_is_rejected_before_api_cache(self):
        prompt = '<string name="action">BUY or SELL or HOLD</string>'
        with self.assertRaises(ValueError):
            _validate_completion('<output><string name="action">SHORT</string></output>', prompt)
        _validate_completion(
            '<output><string name="action">BUY</string><string name="reasoning">example</string></output>', prompt
        )


if __name__ == "__main__":
    unittest.main()
