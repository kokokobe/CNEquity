"""The THS link is the last fallback, and it can be down for everyone at once.

One blocked endpoint used to cost a full retry round per symbol: about ten seconds
each, over thousands of symbols, which turns a single outage into hours of noise.
The loop now gives up after a few consecutive failures and leaves the rest for the
next run.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from cnequity.steps.bars import gapfill


def _config():
    return SimpleNamespace(sources={"ths": True})


def test_repeated_failures_stop_after_the_limit(monkeypatch):
    symbols = [f"00000{i}.SZ" for i in range(1, 13)]
    keys = {(symbol, date(2026, 11, 20)) for symbol in symbols}
    tried: list[str] = []

    def always_fails(symbol, start, end, *, config):
        tried.append(symbol)
        raise RuntimeError("https://d.10jqka.com.cn/v6/line/hs_%s failed" % symbol)

    monkeypatch.setattr("cnequity.domain.market_profile.serves", lambda _source, _symbol: True)
    monkeypatch.setattr("cnequity.datasets.daily_bars.ths.fetch_stock_bars", always_fails)
    monkeypatch.setattr(gapfill, "_stage_daily_gap_batch", lambda *a, **k: 0)

    result = gapfill._gapfill_missing_keys_via_ths(
        _config(),
        "run-1",
        missing_keys=keys,
        start=date(2026, 11, 20),
        end=date(2026, 11, 20),
    )

    assert len(tried) == gapfill._THS_CONSECUTIVE_FAILURE_LIMIT
    assert len(result["failed_symbols"]) == gapfill._THS_CONSECUTIVE_FAILURE_LIMIT
    # 剩下的没有尝试过，交给下次运行，而不是继续对着同一个故障端点重试
    assert len(result["skipped_symbols"]) == len(symbols) - len(tried)
    assert result["source_outcomes"]["ths"]["status"] == "failed"


def test_a_success_resets_the_failure_run(monkeypatch):
    symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]
    keys = {(symbol, date(2026, 11, 20)) for symbol in symbols}
    outcomes = {"000001.SZ": True, "000002.SZ": False, "000003.SZ": True}

    def flaky(symbol, start, end, *, config):
        if not outcomes[symbol]:
            raise RuntimeError("blocked")
        return [{"symbol": symbol, "trade_date": date(2026, 11, 20), "close": 1.0}]

    monkeypatch.setattr("cnequity.domain.market_profile.serves", lambda _source, _symbol: True)
    monkeypatch.setattr("cnequity.datasets.daily_bars.ths.fetch_stock_bars", flaky)
    monkeypatch.setattr(gapfill, "_stage_daily_gap_batch", lambda *a, **k: 1)

    result = gapfill._gapfill_missing_keys_via_ths(
        _config(),
        "run-1",
        missing_keys=keys,
        start=date(2026, 11, 20),
        end=date(2026, 11, 20),
    )

    # 中间那只失败一次不算熔断，后面的照常尝试
    assert result["failed_symbols"] == {"000002.SZ": "RuntimeError"}
    assert result["skipped_symbols"] == []
