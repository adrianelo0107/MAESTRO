"""Overlay course daily bars on the historical Qlib provider in a scratch directory."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


FIELDS = ("open", "high", "low", "close", "volume", "amount", "vwap")
FIRST, LAST = "2025-01-02", "2026-11-12"
SHARES_PER_LOT = 100
CNY_PER_AMOUNT_UNIT = 1000


def read_bin(path, length):
    result = np.full(length, np.nan, dtype="f4")
    if path.is_file():
        data = np.fromfile(path, dtype="<f4")
        start = int(data[0])
        result[start:start + len(data) - 1] = data[1:]
    return result


def main(source, output, raw):
    calendar = pd.Index((source / "calendars/day.txt").read_text().splitlines())
    lo, hi = calendar.get_loc(FIRST), calendar.get_loc(LAST) + 1
    frame = pd.read_parquet(raw)
    if frame.duplicated(["symbol", "date"]).any() or sorted(frame.date.unique()) != calendar[lo:hi].tolist():
        raise ValueError("Invalid course date/symbol coverage")
    frame["code"] = np.where(frame.symbol.str.startswith("6"), "sh", "sz") + frame.symbol
    groups = frame.groupby("code", sort=False)
    pattern = r"sh(?:60[0135]|68[89])\d{3}|sz(?:00[0123]|30[01])\d{3}"
    files = source / "features"
    names = sorted(p for p in files.iterdir() if re.fullmatch(pattern, p.name))
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("calendars", "instruments"):
        (output / folder).symlink_to(source / folder, target_is_directory=True)
    target = output / "features"
    target.mkdir()
    active = matching = replaced = missing_factor = missing_course = 0
    close_delta, volume_ratio, amount_ratio = [], [], []
    by_year = {}
    for stock in names:
        dest = target / stock.name
        dest.mkdir()
        for path in stock.glob("*.day.bin"):
            if path.name.split(".")[0] not in FIELDS:
                (dest / path.name).symlink_to(path)
        arrays = {key: read_bin(stock / f"{key}.day.bin", len(calendar)) for key in (*FIELDS, "factor")}
        factor = arrays.pop("factor")
        expected = np.isfinite(arrays["close"][lo:hi]) & (arrays["volume"][lo:hi] > 0)
        present = np.zeros(hi - lo, dtype=bool)
        if stock.name in groups.indices:
            group = groups.get_group(stock.name).set_index("date").sort_index()
            ids = calendar.get_indexer(group.index)
            present[ids-lo] = True
            valid = (factor[ids] > 0) & np.isfinite(factor[ids])
            missing_factor += int((~valid).sum())
            ids, group = ids[valid], group.iloc[valid]
            scale = factor[ids]
            prior_close, prior_vol, prior_amount = (arrays[key][ids] for key in ("close", "volume", "amount"))
            err = abs(group.close.to_numpy() - prior_close / scale)
            close_delta.extend(err[np.isfinite(err)])
            matching += int((err <= .011).sum())
            active += int(np.isfinite(err).sum())
            volume_ratio.extend((group.volume.to_numpy() / (prior_vol * scale))[prior_vol > 0])
            amount_ratio.extend((group.amount.to_numpy() / prior_amount)[prior_amount > 0])
            replaced += len(ids)
            for year, n in group.index.str[:4].value_counts().items():
                by_year[year] = by_year.get(year, 0) + int(n)
            for key, array in arrays.items():
                values = group[key].to_numpy()
                if key == "volume":
                    values = values / (scale * SHARES_PER_LOT)
                elif key == "amount":
                    values = values / CNY_PER_AMOUNT_UNIT
                else:
                    values = values * scale
                array[ids] = values
        missing_course += int((expected & ~present).sum())
        # Preserve Qlib observations for holes in the archived course tape.
        for key, array in arrays.items():
            valid = np.flatnonzero(np.isfinite(array))
            if len(valid):
                begin = valid[0]
                np.r_[begin, array[begin:valid[-1] + 1]].astype("<f4").tofile(dest / f"{key}.day.bin")
    for path in files.iterdir():
        if not (target / path.name).exists():
            (target / path.name).symlink_to(path, target_is_directory=True)
    def quantiles(values):
        sample = np.asarray(values)
        return np.quantile(sample[np.isfinite(sample)], [0.01, 0.5, 0.99]).tolist()
    with raw.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    audit = dict(course_first=FIRST, course_last=LAST, course_rows=len(frame), overlaid_rows=replaced,
                 course_rows_used_by_year=by_year, course_without_factor=missing_factor,
                 qlib_fallback_traded_rows=missing_course, close_comparable_rows=active,
                 close_matching_within_1_1_cents=matching, close_absolute_error_quantiles=quantiles(close_delta),
                 volume_course_to_qlib_quantiles=quantiles(volume_ratio),
                 amount_course_to_qlib_quantiles=quantiles(amount_ratio), daily_sha256=checksum,
                 shares_per_qlib_volume_unit=SHARES_PER_LOT, cny_per_qlib_amount_unit=CNY_PER_AMOUNT_UNIT)
    print(json.dumps(audit), flush=True)
    if (matching / active < .95 or
            not np.isclose(audit["volume_course_to_qlib_quantiles"][1], SHARES_PER_LOT, rtol=.01) or
            not np.isclose(audit["amount_course_to_qlib_quantiles"][1], CNY_PER_AMOUNT_UNIT, rtol=.01)):
        raise ValueError("Course data do not reconcile in price or amount units")
    (output / "course_overlay.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("raw", type=Path)
    options = cli.parse_args()
    main(options.source.resolve(), options.output.resolve(), options.raw.resolve())
