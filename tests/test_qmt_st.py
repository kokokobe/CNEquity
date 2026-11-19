"""QMT ST range normalization: right-open ranges, sentinel, canary."""

from datetime import date

import pytest

from cnequity.adapters.qmt_st import (
    QmtStSourceError,
    ST_QMT_SOURCE,
    fetch_st_rows,
    st_days,
)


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


def test_range_is_right_open():
    flags = st_days({"*ST": [["20250430", "20250623"]]},
                    start=d("20250429"), end=d("20250624"))
    assert flags[d("20250429")] is False
    assert flags[d("20250430")] is True
    assert flags[d("20250622")] is True
    assert flags[d("20250623")] is False
    assert flags[d("20250624")] is False


def test_open_ended_sentinel():
    flags = st_days({"ST": [["20250930", "20380119"]]},
                    start=d("20250929"), end=d("20260102"))
    assert flags[d("20250929")] is False
    assert flags[d("20260102")] is True


def test_st_and_star_st_union_on_transition_day():
    flags = st_days({"ST": [["20200101", "20201231"]],
                     "*ST": [["20201231", "20211231"]]},
                    start=d("20201230"), end=d("20220101"))
    assert flags[d("20201230")] is True
    assert flags[d("20201231")] is True
    assert flags[d("20211230")] is True
    assert flags[d("20211231")] is False


def test_canary_blocks_whole_sweep():
    client = FakeClient({"600000.SH": {}})
    with pytest.raises(QmtStSourceError, match="not downloaded"):
        fetch_st_rows(None, ["600000.SH"], start=d("20261117"), end=d("20261117"),
                      client=client, canary=("000004.SZ",))


def test_rows_and_counts():
    client = FakeClient({"000004.SZ": {"*ST": [["20261116", "20380119"]]},
                         "600000.SH": {}})
    days = [d("20261116"), d("20261117")]
    rows, counts, failures = fetch_st_rows(
        None, ["000004.SZ", "600000.SH"], start=days[0], end=days[-1],
        client=client, canary=("000004.SZ",), trading_days=days)
    assert not failures
    assert counts == {"000004.SZ": 2, "600000.SH": 2}
    keyed = {(r["symbol"], r["trade_date"]): r for r in rows}
    assert keyed[("000004.SZ", d("20261117"))]["risk_warning"] is True
    assert keyed[("600000.SH", d("20261117"))]["risk_warning"] is False
    assert {r["source"] for r in rows} == {ST_QMT_SOURCE}


def test_single_symbol_failure_is_isolated():
    client = FakeClient({"000004.SZ": {"ST": [["19990427", "20010306"]]},
                         "600001.SH": OSError("terminal gone")})
    rows, counts, failures = fetch_st_rows(
        None, ["600001.SH", "600000.SH"], start=d("20261117"), end=d("20261117"),
        client=client, canary=("000004.SZ",))
    assert len(failures) == 1 and "600001.SH" in failures[0]
    assert counts == {"600000.SH": 1}
