#encoding:utf-8
"""st_history 区间参考数据集：适配器取数与数据集注册测试。"""

from datetime import date

import polars as pl
import pytest

from cnequity.adapters.qmt_st import QmtStSourceError, fetch_st_intervals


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