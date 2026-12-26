"""CUFEL A 股 FinAgent 的独立命令入口。"""

import argparse
import json
from pathlib import Path
import sys

from cufel.config import DEFAULT_CONFIG, load_settings


def main():
    parser = argparse.ArgumentParser(description="CUFEL A 股 FinAgent")
    parser.add_argument("command", choices=("prepare", "check", "smoke", "run"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--max-days", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true", help="重新下载一个完整数据快照")
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.command == "prepare":
        from cufel.data import prepare_data
        manifest = prepare_data(settings, force=args.force)
        print(json.dumps(manifest["stocks"], ensure_ascii=False, indent=2))
    elif args.command == "check":
        from cufel.data import load_snapshot
        from cufel.provider import missing_model_settings
        _, manifest = load_snapshot(settings)
        print(json.dumps({
            "data": "PASS", "stocks": manifest["stocks"],
            "evaluation_period": [settings.start_date, settings.end_date],
            "headline_only_intervals": len(manifest.get("headline_only_intervals", [])),
            "unavailable_news_intervals": manifest.get("unavailable_news_intervals", []),
            "model_fields_to_fill": missing_model_settings(settings.path(settings.model_env_file)),
        }, ensure_ascii=False, indent=2))
    else:
        from cufel.runner import run_experiment
        max_days = args.max_days
        if args.command == "smoke" and max_days is None:
            max_days = 3
        directory = run_experiment(
            settings, symbols=args.symbols, max_days=max_days,
            smoke=args.command == "smoke", output=args.output,
        )
        print(f"结果目录 {directory}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
