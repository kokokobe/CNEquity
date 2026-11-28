"""QMT historical ST ranges -> per-day ``trading_status`` rows (``source=qmt``).

Semantics pinned on 2026-11-19 against two exchange announcements:

* ranges are **left-closed, right-open** ``[start, end)`` — the ``end`` day no
  longer carries that label. 600747 announced "*ST -> ST effective 2018-05-10"
  and QMT's ``*ST`` range ends exactly at ``20180510``; 002089 announced
  "ST -> *ST effective 2023-01-18" and QMT's ``ST`` range ends at ``20230118``.
* ``20380119`` is QMT's "still in effect" sentinel (32-bit time ceiling), not a
  real end date, and is treated as +infinity.

The adapter only normalizes data. Persisting rows, checkpoints and receipts
stays with the ``trading_status`` step and ``cnequity.quality.st_coverage``.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Iterable, Mapping

import polars as pl

ST_QMT_SOURCE = "qmt"
QMT_OPEN_END = "20380119"
ST_LABELS = ("ST", "*ST")

# A name with a long, well-known ST history. An empty answer means the local
# terminal has not downloaded ST data, in which case every "never ST" verdict
# would be a fabrication — refuse the whole sweep instead.
ST_CANARY_CODES = ("000004.SZ",)


class QmtStSourceError(RuntimeError):
    """ST history is unavailable (as opposed to "this symbol never was ST")."""


def _parse_day(value: str) -> date:
    return datetime.strptime(str(value), "%Y%m%d").date()


def st_days(
    ranges: Mapping[str, Iterable[Iterable[str]]],
    *,
    start: date,
    end: date,
) -> dict[date, bool]:
    """Expand ST/*ST ranges into a flag for every day in ``[start, end]``."""
    if start > end:
        raise ValueError(f"ST window inverted: {start} > {end}")
    flags: dict[date, bool] = {}
    day = start
    while day <= end:
        flags[day] = False
        day += timedelta(days=1)
    for label in ST_LABELS:
        for pair in ranges.get(label) or ():
            begin, finish = pair
            first = _parse_day(begin)
            last = end + timedelta(days=1) if str(finish) == QMT_OPEN_END else _parse_day(finish)
            for day in list(flags):
                if first <= day < last:
                    flags[day] = True
    return flags


def _client(config: Any, client: Any | None) -> Any:
    if client is not None:
        return client
    from cnequity.adapters.qmt_bridge import _xtdata

    return _xtdata(config)


def fetch_st_ranges(client: Any, symbol: str) -> dict:
    try:
        payload = client.get_his_st_data(symbol)
    except Exception as exc:  # transport/terminal errors must not look like "no ST"
        raise QmtStSourceError(f"{symbol}: {type(exc).__name__}: {exc}") from exc
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise QmtStSourceError(f"{symbol}: unexpected ST payload {type(payload).__name__}")
    return payload


def fetch_st_rows(
    config: Any,
    symbols: Iterable[str],
    *,
    start: date,
    end: date,
    client: Any | None = None,
    canary: Iterable[str] = ST_CANARY_CODES,
    trading_days: Iterable[date] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """Return ``(rows, evidence_rows_by_symbol, failures)`` for the window.

    ``evidence_rows_by_symbol`` counts the evidence rows written per symbol and
    is what the ST checkpoint/``publish_st_coverage_receipt`` contract checks.
    """
    terminal = _client(config, client)
    for code in canary:
        if not fetch_st_ranges(terminal, code):
            raise QmtStSourceError(
                f"QMT ST data not downloaded: canary {code} returned no history"
            )

    days = tuple(trading_days) if trading_days is not None else _window_days(start, end)
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    failures: list[str] = []
    for symbol in symbols:
        try:
            ranges = fetch_st_ranges(terminal, symbol)
        except QmtStSourceError as exc:
            failures.append(str(exc))
            continue
        flags = st_days(ranges, start=start, end=end)
        for day in days:
            risk = bool(flags.get(day, False))
            rows.append(
                {
                    "symbol": symbol,
                    "trade_date": day,
                    "is_trading": True,
                    # ST 只影响 risk_warning；status 词表只有 normal/suspended/delisted
                    "status": "normal",
                    "risk_warning": risk,
                    "source": ST_QMT_SOURCE,
                }
            )
        counts[symbol] = len(days)
    return rows, counts, failures


def fetch_st_intervals(
    config: Any,
    symbols: Iterable[str],
    *,
    client: Any | None = None,
    canary: Iterable[str] = ST_CANARY_CODES,
) -> pl.DataFrame:
    """Return the raw ST/*ST intervals as ``symbol, label, start_date, end_date``.

    区间左闭右开；``end_date`` 为 None 表示仍在生效——QMT 哨兵 ``20380119``
    归一成 NULL，其余按 ``%Y%m%d`` 解析成 date。canary 空返回依旧视为
    本地终端未下载 ST 数据，整体拒绝。
    """
    terminal = _client(config, client)
    for code in canary:
        if not fetch_st_ranges(terminal, code):
            raise QmtStSourceError(
                f"QMT ST data not downloaded: canary {code} returned no history"
            )

    rows: list[dict[str, Any]] = []
    for symbol in symbols:
        ranges = fetch_st_ranges(terminal, symbol)
        for label in ST_LABELS:
            for begin, finish in ranges.get(label) or ():
                rows.append(
                    {
                        "symbol": symbol,
                        "label": label.lower(),
                        "start_date": _parse_day(begin),
                        "end_date": (
                            None if str(finish) == QMT_OPEN_END else _parse_day(finish)
                        ),
                    }
                )
    return pl.DataFrame(
        rows,
        schema={
            "symbol": pl.Utf8,
            "label": pl.Utf8,
            "start_date": pl.Date,
            "end_date": pl.Date,
        },
    )


def _window_days(start: date, end: date) -> tuple[date, ...]:
    days = []
    day = start
    while day <= end:
        days.append(day)
        day += timedelta(days=1)
    return tuple(days)
