"""下载器的离线回归检查，不连接课程接口。"""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

import download_minutes as download


class DownloadMinutesTests(unittest.TestCase):
    def test_a_share_universe_excludes_b_shares_and_keeps_special_codes(self):
        for symbol, exchange in [("000001", "SZSE"), ("302132", "SZSE"),
                                 ("600519", "SSE"), ("689009", "SSE"), ("920047", "BSE")]:
            self.assertTrue(download.is_a_share(symbol, exchange))
        for symbol, exchange in [("200011", "SZSE"), ("201872", "SZSE"),
                                 ("900901", "SSE"), ("900901", "BSE")]:
            self.assertFalse(download.is_a_share(symbol, exchange))

    def test_plan_uses_lifecycle_dates_and_queries_unknown_dates(self):
        plan = dict(group_size=750, dates=["2025-01-02", "2025-01-03"], securities=[
            dict(symbol="000001", listing_start_date="1991-04-03", listing_end_date=None),
            dict(symbol="001381", listing_start_date="2025-01-03", listing_end_date=None),
            dict(symbol="300114", listing_start_date=None, listing_end_date="2025-01-02"),
            dict(symbol="920047", listing_start_date=None, listing_end_date=None),
        ])
        tasks = download.make_tasks(Path("unused"), plan)
        self.assertEqual(tasks[0]["symbols"], ["000001", "300114", "920047"])
        self.assertEqual(tasks[1]["symbols"], ["000001", "001381", "920047"])

    def test_checksum_and_request_match_are_required_for_resume(self):
        frame = pd.DataFrame(dict(symbol=["000001"], trading_date=[date(2025, 1, 2)],
                                  date_time=["2025-01-02 09:30:00"], open=[10.0], high=[11.0],
                                  low=[9.0], close=[10.0], volume=[100.0], amount=[1000.0]))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "part.parquet"
            task = dict(day="2025-01-02", symbols=["000001"], path=str(path),
                        record_path=str(path.with_suffix(".json")))
            download.save_parquet(path, frame)
            record = dict(day=task["day"], symbols_requested=task["symbols"], rows=1,
                          bytes=path.stat().st_size, sha256=download.checksum(path))
            download.save_json(Path(task["record_path"]), record)
            self.assertEqual(download.completed_record(task)["rows"], 1)
            changed = {**task, "symbols": ["000002"]}
            self.assertIsNone(download.completed_record(changed))
            record["sha256"] = "invalid"
            download.save_json(Path(task["record_path"]), record)
            self.assertIsNone(download.completed_record(task))
            record["sha256"] = download.checksum(path)
            download.save_json(Path(task["record_path"]), record)
            path.write_bytes(path.read_bytes()[:-4])
            self.assertIsNone(download.completed_record(task))

    def test_raw_0930_volume_is_preserved_and_duplicates_are_rejected(self):
        times = pd.date_range("2025-01-02 09:30", "2025-01-02 11:30", freq="min").append(
            pd.date_range("2025-01-02 13:01", "2025-01-02 15:00", freq="min"))
        frame = pd.DataFrame(dict(
            symbol="000001", trading_date=date(2025, 1, 2), date_time=times.strftime("%Y-%m-%d %H:%M:%S"),
            open=10.0, high=11.0, low=9.0, close=10.0, volume=100.0, amount=1000.0,
        ))
        task = dict(day="2025-01-02", symbols=["000001"])
        quality = download.inspect_frame(frame, task)
        self.assertEqual(quality["rows"], 241)
        self.assertEqual(quality["invalid_time_rows"], 0)
        self.assertEqual(quality["nonstandard_bar_counts"], {})
        self.assertEqual(frame.volume.sum(), 24100)
        with self.assertRaises(ValueError):
            download.inspect_frame(pd.concat([frame, frame.iloc[:1]], ignore_index=True), task)


if __name__ == "__main__":
    unittest.main()
