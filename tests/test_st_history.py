#encoding:utf-8
"""st_history 区间参考数据集：适配器取数与数据集注册测试。"""

import json
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from cnequity.adapters.qmt_st import QmtStSourceError, fetch_st_intervals
from cnequity.config import Config
from cnequity.domain.canonical import dedupe_by_primary_key
from cnequity.domain.datasets import get_dataset
from cnequity.domain.schemas import DATASET_SCHEMAS, FETCHED_AT_DTYPE
from cnequity.quality import st_history as st_history_mod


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


def test_fetch_st_intervals_lowercases_star_label():
    client = FakeClient(
        {
            "000004.SZ": {"ST": [["19990427", "20010306"]]},
            "600001.SH": {"*ST": [["20220506", "20380119"]]},
        }
    )
    frame = fetch_st_intervals(None, ["600001.SH"], client=client, canary=("000004.SZ",))
    assert frame.height == 1
    assert frame.to_dicts()[0]["label"] == "*st"


# ---- Task 3：digest / 收据 / 证据报告 / 读时合并 ----

ST_SCHEMA = {
    "symbol": pl.Utf8,
    "label": pl.Utf8,
    "start_date": pl.Date,
    "end_date": pl.Date,
    "source": pl.Utf8,
    "data_version": pl.Utf8,
    "fetched_at": FETCHED_AT_DTYPE,
}
FETCHED = datetime(2026, 11, 28, tzinfo=timezone.utc)


def _st_frame(rows, *, source="qmt", fetched_at=FETCHED):
    """把 (symbol, label, start, end) 区间写成 st_history schema 的帧。"""
    return pl.DataFrame(
        [
            {
                "symbol": symbol,
                "label": label,
                "start_date": start,
                "end_date": end,
                "source": source,
                "data_version": "v1",
                "fetched_at": fetched_at,
            }
            for symbol, label, start, end in rows
        ],
        schema=ST_SCHEMA,
    )


def _write_curated(tmp_path, dataset, frame):
    directory = tmp_path / "curated" / dataset
    directory.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(directory / "part-merged.parquet")


def _lake(tmp_path, *, st_rows=None, instruments=None, trading_status=None):
    """造一个最小 curated 湖；未给出的数据集不落盘。"""
    cfg = Config(data_root=tmp_path)
    if st_rows is not None:
        _write_curated(tmp_path, "st_history", _st_frame(st_rows))
    if instruments is not None:
        _write_curated(tmp_path, "instruments", pl.DataFrame({"symbol": instruments}))
    if trading_status is not None:
        _write_curated(tmp_path, "trading_status", trading_status)
    return cfg


VALID_ST_ROWS = [
    ("000004.SZ", "st", d("19990427"), d("20010306")),
    ("600001.SH", "*st", d("20220506"), None),
]


def test_st_history_rows_digest_is_order_and_provenance_independent():
    forward = _st_frame(VALID_ST_ROWS)
    backward = _st_frame(list(reversed(VALID_ST_ROWS)), source="backup", fetched_at=datetime(2020, 1, 1))
    assert st_history_mod.st_history_rows_digest(forward) == st_history_mod.st_history_rows_digest(
        backward
    )
    changed = _st_frame(
        [
            ("000004.SZ", "st", d("19990427"), d("20010307")),
            ("600001.SH", "*st", d("20220506"), None),
        ]
    )
    assert st_history_mod.st_history_rows_digest(changed) != st_history_mod.st_history_rows_digest(
        forward
    )


def test_read_st_history_returns_none_when_table_missing(tmp_path):
    _lake(tmp_path)
    assert st_history_mod.read_st_history(tmp_path) is None


def test_publish_rejects_incomplete_symbol_coverage(tmp_path):
    _lake(
        tmp_path,
        st_rows=[VALID_ST_ROWS[0]],
        instruments=["000004.SZ", "600001.SH"],
    )
    with pytest.raises(ValueError, match="missing"):
        st_history_mod.publish_st_history_receipt(Config(data_root=tmp_path))


def test_publish_rejects_empty_table(tmp_path):
    cfg = _lake(tmp_path)
    _write_curated(tmp_path, "st_history", _st_frame([]))
    with pytest.raises(ValueError, match="empty"):
        st_history_mod.publish_st_history_receipt(cfg)


def test_publish_writes_receipt_with_spec_fields(tmp_path):
    cfg = _lake(
        tmp_path,
        st_rows=VALID_ST_ROWS,
        instruments=["000004.SZ", "600001.SH"],
    )
    path = st_history_mod.publish_st_history_receipt(cfg)

    assert path.is_file()
    assert path.parent == cfg.meta_root / "quality" / "coverage" / "st_history"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["claim"] == "st_history"
    assert payload["schema_version"] == 1
    assert payload["source"] == "qmt"
    assert payload["universe"] == "all_a_sh_sz"
    assert payload["symbols_count"] == 2
    assert payload["intervals_count"] == 2
    assert payload["max_confirmed_end"] == "2001-03-06"
    assert payload["canary_symbol"] == "000004.SZ"
    assert payload["rows_sha256"] == st_history_mod.st_history_rows_digest(
        st_history_mod.read_st_history(tmp_path)
    )
    assert path.name == f"{payload['rows_sha256']}.json"
    datetime.fromisoformat(payload["imported_at"])  # 可解析的 UTC ISO


def test_report_verified_with_counts_and_receipt(tmp_path):
    cfg = _lake(
        tmp_path,
        st_rows=VALID_ST_ROWS,
        instruments=["000004.SZ", "600001.SH"],
        trading_status=pl.DataFrame(
            {
                "symbol": ["000004.SZ"],
                "trade_date": [d("19990427")],
                "risk_warning": [False],
            }
        ),
    )
    st_history_mod.publish_st_history_receipt(cfg)
    report = st_history_mod.st_history_evidence_report(cfg)

    assert report["verified"] is True
    assert report["reason"] is None
    assert report["symbols_count"] == 2
    assert report["intervals_count"] == 2
    # 快照显式 False 且区间覆盖 → 冲突披露（区间仍胜出）
    assert report["conflict_count"] == 1
    assert report["receipt"]["claim"] == "st_history"


def test_report_missing_when_table_absent(tmp_path):
    cfg = _lake(tmp_path)
    report = st_history_mod.st_history_evidence_report(cfg)
    assert report["verified"] is False
    assert report["reason"] == "st_history_missing"
    assert report["receipt"] is None


def test_report_missing_when_receipt_absent(tmp_path):
    cfg = _lake(tmp_path, st_rows=VALID_ST_ROWS, instruments=["000004.SZ", "600001.SH"])
    report = st_history_mod.st_history_evidence_report(cfg)
    assert report["verified"] is False
    assert report["reason"] == "st_history_missing"


def test_report_stale_when_instruments_grew_after_signing(tmp_path):
    cfg = _lake(
        tmp_path,
        st_rows=VALID_ST_ROWS,
        instruments=["000004.SZ", "600001.SH"],
    )
    st_history_mod.publish_st_history_receipt(cfg)
    # 新股进入 instruments，但 st_history 未重导/未重签
    _write_curated(
        tmp_path, "instruments", pl.DataFrame({"symbol": ["000004.SZ", "600001.SH", "600002.SH"]})
    )
    report = st_history_mod.st_history_evidence_report(cfg)
    assert report["verified"] is False
    assert report["reason"] == "st_history_stale"


def test_report_drift_when_table_changed_after_signing(tmp_path):
    cfg = _lake(
        tmp_path,
        st_rows=VALID_ST_ROWS,
        instruments=["000004.SZ", "600001.SH"],
    )
    st_history_mod.publish_st_history_receipt(cfg)
    _write_curated(
        tmp_path,
        "st_history",
        _st_frame(
            [
                ("000004.SZ", "st", d("19990427"), d("20010307")),
                ("600001.SH", "*st", d("20220506"), None),
            ]
        ),
    )
    report = st_history_mod.st_history_evidence_report(cfg)
    assert report["verified"] is False
    assert report["reason"] == "st_history_drift"


def test_apply_st_history_uses_right_open_intervals(tmp_path):
    _lake(tmp_path, st_rows=[VALID_ST_ROWS[0]])
    df = pl.DataFrame(
        {
            "symbol": ["000004.SZ", "000004.SZ", "000004.SZ"],
            "trade_date": [d("20010305"), d("20010306"), d("19990427")],
            "status": ["normal"] * 3,
            "risk_warning": [None, False, True],
            "source": ["tdx"] * 3,
        }
    )
    out = st_history_mod.apply_st_history(df, tmp_path)

    assert out.columns == df.columns
    rows = out.sort("trade_date").to_dicts()
    # [1999-04-27, 2001-03-06)：2001-03-05 覆盖 → True；2001-03-06 右开 → 保持 False
    assert rows[0]["risk_warning"] is True  # 1999-04-27
    assert rows[1]["risk_warning"] is True  # 2001-03-05（显式 NULL 被区间翻 True）
    assert rows[2]["risk_warning"] is False  # 2001-03-06
    assert rows[1]["status"] == "normal"
    assert rows[1]["source"] == "tdx"


def test_apply_st_history_flips_explicit_false_and_adds_missing_column(tmp_path):
    _lake(tmp_path, st_rows=[VALID_ST_ROWS[0]])
    df = pl.DataFrame(
        {
            "symbol": ["000004.SZ", "000004.SZ"],
            "trade_date": [d("20010305"), d("20010306")],
            "status": ["normal", "normal"],
            "risk_warning": [False, False],
        }
    )
    out = st_history_mod.apply_st_history(df, tmp_path)
    assert out.sort("trade_date")["risk_warning"].to_list() == [True, False]

    bare = pl.DataFrame(
        {
            "symbol": ["000004.SZ", "000004.SZ"],
            "trade_date": [d("20010305"), d("20010306")],
            "status": ["normal", "normal"],
        }
    )
    filled = st_history_mod.apply_st_history(bare, tmp_path)
    assert "risk_warning" in filled.columns
    assert filled.sort("trade_date")["risk_warning"].to_list() == [True, False]


def test_apply_st_history_returns_frame_unchanged_when_table_missing(tmp_path):
    _lake(tmp_path)
    df = pl.DataFrame(
        {
            "symbol": ["000004.SZ"],
            "trade_date": [d("20010305")],
            "risk_warning": [False],
        }
    )
    assert st_history_mod.apply_st_history(df, tmp_path).equals(df)


# ---- Task 4：读出口接线（scan / load 对 trading_status 应用合并） ----

STATUS_ROWS = {
    "symbol": ["000004.SZ", "000004.SZ", "000004.SZ", "600000.SH"],
    # 1999-04-27 区间起点（左闭）覆盖；2001-03-05 覆盖；2001-03-06 右开不覆盖。
    "trade_date": [d("19990427"), d("20010305"), d("20010306"), d("20010305")],
    "status": ["normal"] * 4,
    "is_trading": [True] * 4,
    # 一个 NULL、一个显式 False 被区间翻 True；区间外与其它标的保持原值。
    "risk_warning": [False, None, False, False],
    "source": ["tdx"] * 4,
    "data_version": ["v1"] * 4,
    "fetched_at": [FETCHED] * 4,
}


def _status_lake(tmp_path, *, with_st):
    """最小 curated 湖：trading_status 落盘，st_history 视需求落盘。"""
    _lake(
        tmp_path,
        st_rows=[VALID_ST_ROWS[0]] if with_st else None,
        trading_status=pl.DataFrame(
            STATUS_ROWS, schema_overrides={"trade_date": pl.Date}
        ),
    )


def _risk_map(frame):
    return {(r["symbol"], r["trade_date"]): r["risk_warning"] for r in frame.to_dicts()}


def test_scan_applies_st_history_merge(tmp_path):
    from cnequity.query import scan

    _status_lake(tmp_path, with_st=True)
    frame = scan("trading_status", data_root=tmp_path).collect()
    risk = _risk_map(frame)
    assert risk[("000004.SZ", d("19990427"))] is True
    assert risk[("000004.SZ", d("20010305"))] is True
    assert risk[("000004.SZ", d("20010306"))] is False
    assert risk[("600000.SH", d("20010305"))] is False


def test_load_applies_st_history_merge(tmp_path):
    from cnequity.query import load

    _status_lake(tmp_path, with_st=True)
    frame = load("trading_status", data_root=tmp_path)
    risk = _risk_map(frame)
    assert risk[("000004.SZ", d("19990427"))] is True
    assert risk[("000004.SZ", d("20010305"))] is True
    assert risk[("000004.SZ", d("20010306"))] is False
    assert risk[("600000.SH", d("20010305"))] is False


def test_scan_returns_frame_unchanged_without_st_history(tmp_path):
    from cnequity.query import scan

    _status_lake(tmp_path, with_st=False)
    frame = scan("trading_status", data_root=tmp_path).collect()
    assert _risk_map(frame) == {
        ("000004.SZ", d("19990427")): False,
        ("000004.SZ", d("20010305")): None,
        ("000004.SZ", d("20010306")): False,
        ("600000.SH", d("20010305")): False,
    }


def test_load_returns_frame_unchanged_without_st_history(tmp_path):
    from cnequity.query import load

    _status_lake(tmp_path, with_st=False)
    frame = load("trading_status", data_root=tmp_path)
    assert _risk_map(frame) == {
        ("000004.SZ", d("19990427")): False,
        ("000004.SZ", d("20010305")): None,
        ("000004.SZ", d("20010306")): False,
        ("600000.SH", d("20010305")): False,
    }
