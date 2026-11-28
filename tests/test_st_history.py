#encoding:utf-8
"""st_history 区间参考数据集：适配器取数与数据集注册测试。"""

from datetime import date, datetime, timezone

import polars as pl
import pytest

from cnequity.adapters.qmt_st import QmtStSourceError, fetch_st_intervals
from cnequity.domain.canonical import dedupe_by_primary_key
from cnequity.domain.datasets import get_dataset
from cnequity.domain.schemas import DATASET_SCHEMAS, FETCHED_AT_DTYPE


class FakeClient:
    def __init__(self, payloads):
        self.payloads = payloads

    def get_his_st_data(self, symbol):
        value = self.payloads.get(symbol, {})
        if isinstance(value, Exception):
            raise value
        return value


def d(value):
    return date(int(value[:4]), int(value[4:6]), int(value[6:8]))


def test_fetch_st_intervals_normalizes_sentinel_and_keeps_right_open_end():
    client = FakeClient(
        {
            "000004.SZ": {"ST": [["19990427", "20010306"]], "*ST": []},
            "600001.SH": {
                "ST": [["19990427", "20010306"], ["20220506", "20380119"]],
                "*ST": [],
            },
        }
    )
    frame = fetch_st_intervals(
        None, ["600001.SH"], client=client, canary=("000004.SZ",)
    )
    assert frame.columns == ["symbol", "label", "start_date", "end_date"]
    assert frame.height == 2
    rows = frame.sort("start_date").to_dicts()
    assert rows[0] == {
        "symbol": "600001.SH",
        "label": "st",
        "start_date": d("19990427"),
        "end_date": d("20010306"),
    }
    # 20380119 是 QMT 的"仍在生效"哨兵，归一为 NULL
    assert rows[1]["start_date"] == d("20220506")
    assert rows[1]["end_date"] is None


def test_fetch_st_intervals_canary_blocks_empty_history():
    client = FakeClient({"600001.SH": {"ST": [["19990427", "20010306"]]}})
    with pytest.raises(QmtStSourceError, match="not downloaded"):
        fetch_st_intervals(None, ["600001.SH"], client=client, canary=("000004.SZ",))


# ---- Task 2：st_history 数据集注册 ----


def test_st_history_spec_is_registered_merge_style():
    spec = get_dataset("st_history")
    assert spec.support == "core"
    assert spec.primary_source == "qmt"
    assert spec.tier == "L1"
    assert spec.partition_col is None
    assert spec.watermark is False


def test_st_history_schema_has_seven_columns():
    assert DATASET_SCHEMAS["st_history"] == {
        "symbol": pl.Utf8,
        "label": pl.Utf8,
        "start_date": pl.Date,
        "end_date": pl.Date,
        "source": pl.Utf8,
        "data_version": pl.Utf8,
        "fetched_at": FETCHED_AT_DTYPE,
    }


def test_st_history_primary_key_dedupes_by_symbol_label_start():
    frame = pl.DataFrame(
        [
            {
                "symbol": "600001.SH",
                "label": "st",
                "start_date": d("20220506"),
                "end_date": d("20221231"),
                "source": "qmt",
                "data_version": "v1",
                "fetched_at": datetime(2026, 11, 20, tzinfo=timezone.utc),
            },
            {
                "symbol": "600001.SH",
                "label": "st",
                "start_date": d("20220506"),
                "end_date": None,
                "source": "qmt",
                "data_version": "v2",
                "fetched_at": datetime(2026, 11, 28, tzinfo=timezone.utc),
            },
            {
                "symbol": "600001.SH",
                "label": "*st",
                "start_date": d("20220506"),
                "end_date": None,
                "source": "qmt",
                "data_version": "v2",
                "fetched_at": datetime(2026, 11, 28, tzinfo=timezone.utc),
            },
        ]
    )
    out = dedupe_by_primary_key(frame, "st_history")
    assert out.height == 2
    kept = {
        (r["symbol"], r["label"], r["start_date"]): r["end_date"]
        for r in out.to_dicts()
    }
    assert kept[("600001.SH", "st", d("20220506"))] is None
    assert kept[("600001.SH", "*st", d("20220506"))] is None