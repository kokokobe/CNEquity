"""A delist stamp the lake's own bars contradict is withdrawn, and nothing else."""

from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from cnequity.config import Config
from cnequity.domain.schemas import DATASET_SCHEMAS
from cnequity.storage.repairs.live_delist_stamps import (
    repair_bars_after_stamp,
    repair_live_delist_stamps,
)
from cnequity.storage.revisions import RevisionStore

D_STAMP = date(2026, 10, 24)
D_STAMP_LATE = date(2026, 10, 25)
D_LAST_PRINT = date(2026, 10, 23)
D_FILL = date(2026, 10, 30)
FETCHED = datetime(2026, 11, 15, 5, tzinfo=timezone.utc)

LIVE = "301660.SZ"
LIVE_LATE = "301718.SZ"
DEAD = "000002.SZ"


def _commit(cfg, dataset):
    return RevisionStore(cfg.meta_root, cfg.curated_root, cfg.derived_root).commit(
        dataset,
        run_id="seed",
        changed_files=sorted((cfg.curated_root / dataset).rglob("*.parquet")),
        schema_version=1,
        contract_fingerprint="contract",
    )


def _bar(symbol, day, volume=100, source="qmt_bridge"):
    return {
        "symbol": symbol,
        "trade_date": day,
        "open": 10.0,
        "high": 10.0,
        "low": 10.0,
        "close": 10.0,
        "pre_close": 10.0,
        "volume": volume,
        "amount": 1000.0,
        "source": source,
        "data_version": "v1",
        "fetched_at": FETCHED,
    }


@pytest.fixture
def lake(tmp_path):
    cfg = Config(data_root=tmp_path / "lake")
    inst = cfg.curated_root / "instruments"
    inst.mkdir(parents=True)
    pl.DataFrame(
        {
            "symbol": [LIVE, LIVE_LATE, DEAD, "000001.SZ"],
            "name": ["C粤芯", "通则康威", "退市样本", "平安银行"],
            "exchange": ["SZ", "SZ", "SZ", "SZ"],
            "asset_type": ["stock", "stock", "stock", "stock"],
            "list_date": [date(2026, 10, 13), date(2026, 10, 22), date(2019, 1, 2), None],
            "delist_date": [D_STAMP, D_STAMP_LATE, date(2026, 9, 1), None],
            "prev_symbol": [None, None, None, None],
            "source": ["tdx_protocol", "sina", "baostock", "baostock"],
            "data_version": ["v1", "v1", "v1", "v1"],
            "fetched_at": [FETCHED] * 4,
        },
        schema_overrides={
            "list_date": pl.Date,
            "delist_date": pl.Date,
            "fetched_at": pl.Datetime("us", "UTC"),
        },
    ).write_parquet(inst / "part.parquet")
    _commit(cfg, "instruments")
    bars = [
        _bar(LIVE, D_LAST_PRINT),
        _bar(LIVE_LATE, D_LAST_PRINT),
        _bar(DEAD, date(2026, 8, 31)),
        _bar("000001.SZ", D_LAST_PRINT),
    ]
    root = cfg.curated_root / "daily_bars" / "trade_date=2026-10"
    root.mkdir(parents=True)
    pl.DataFrame(bars, schema=DATASET_SCHEMAS["daily_bars"]).write_parquet(root / "part.parquet")
    _commit(cfg, "daily_bars")
    return cfg


def _tree(root: Path):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _fetched(symbols, start, end):
    return pl.DataFrame(
        [
            {
                "symbol": symbol,
                "trade_date": day,
                "open": 9.0,
                "high": 9.5,
                "low": 8.5,
                "close": 9.2,
                "volume": 500,
                "amount": 5000.0,
            }
            for symbol in symbols
            for day in (date(2026, 10, 26), D_FILL)
        ]
    )


def test_preview_plans_the_stamped_names_without_writing_or_calling_out(lake):
    before = _tree(lake.data_root)
    calls = []

    plan = repair_bars_after_stamp(
        lake,
        start=D_STAMP,
        end=D_FILL,
        fetch=lambda symbols, start, end: calls.append(list(symbols)),
    )

    assert _tree(lake.data_root) == before
    assert calls == []
    assert plan["applied"] is False
    assert plan["stamped_symbols"] == [LIVE, LIVE_LATE]
    assert plan["stamped_by_date"] == {LIVE: "2026-10-24", LIVE_LATE: "2026-10-25"}


def test_apply_writes_only_new_keys_for_names_carrying_a_stamp(lake):
    called = []

    def fetch(symbols, start, end):
        called.append((list(symbols), start, end))
        return _fetched(symbols, start, end)

    report = repair_bars_after_stamp(
        lake, start=D_STAMP, end=D_FILL, apply=True, fetch=fetch
    )

    assert report["applied"] is True
    assert called and called[0][0] == [LIVE, LIVE_LATE]
    assert called[0][1] == D_STAMP and called[0][2] == D_FILL
    written = pl.read_parquet(
        sorted((lake.curated_root / "daily_bars").rglob("*.parquet"))
    )
    fresh = written.filter(pl.col("source") == "eastmoney")
    assert sorted(set(fresh["symbol"].to_list())) == [LIVE, LIVE_LATE]
    assert set(fresh["trade_date"].to_list()) == {date(2026, 10, 26), D_FILL}
    # The existing 10-23 primary row survives untouched.
    kept = written.filter(
        (pl.col("symbol") == LIVE) & (pl.col("trade_date") == D_LAST_PRINT)
    )
    assert kept["source"].to_list() == ["qmt_bridge"]
    assert report["revision"] == 2


def test_a_later_print_withdraws_the_stamp_and_an_unproven_one_keeps_it(lake):
    repair_bars_after_stamp(
        lake, start=D_STAMP, end=D_FILL, apply=True, fetch=_fetched
    )

    # Only the name with a bar after its stamp is cleared.
    rows = pl.read_parquet(sorted((lake.curated_root / "instruments").rglob("*.parquet")))
    stamp = dict(zip(rows["symbol"], rows["delist_date"], strict=True))
    report = repair_live_delist_stamps(lake)
    assert report["rows"] == 2
    assert set(report["cleared"]) == {LIVE, LIVE_LATE}

    applied = repair_live_delist_stamps(lake, apply=True)
    assert applied["applied"] is True
    rows = pl.read_parquet(sorted((lake.curated_root / "instruments").rglob("*.parquet")))
    stamp_after = dict(zip(rows["symbol"], rows["delist_date"], strict=True))
    assert stamp_after[LIVE] is None
    assert stamp_after[LIVE_LATE] is None
    # A genuinely delisted name keeps its date: no bar contradicts it.
    assert stamp_after[DEAD] == stamp[DEAD] == date(2026, 9, 1)


def test_without_new_bars_nothing_is_cleared_and_no_revision_is_published(lake):
    plan = repair_live_delist_stamps(lake)
    assert plan["rows"] == 0
    assert plan["applied"] is False
    assert set(plan["kept"]) == {LIVE, LIVE_LATE, DEAD}
    assert repair_live_delist_stamps(lake, apply=True)["applied"] is False
