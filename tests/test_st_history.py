"""st_history 区间参考数据集：适配器取数与数据集注册测试。"""

import json
import logging
from datetime import date, datetime, timezone

import polars as pl
import pytest

from cnequity.adapters.qmt_st import QmtStSourceError, fetch_st_intervals
from cnequity.config import Config
from cnequity.domain.canonical import dedupe_by_primary_key
from cnequity.domain.datasets import get_dataset
from cnequity.domain.schemas import DATASET_SCHEMAS, FETCHED_AT_DTYPE
from cnequity.quality import st_history as st_history_mod
from cnequity.quality.st_coverage import (
    build_st_scope,
    st_evidence_coverage_report,
    symbol_scope_hash,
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


def _lake(tmp_path, *, st_rows=None, instruments=None, trading_status=None, qmt=False):
    """造一个最小 curated 湖；未给出的数据集不落盘。"""
    cfg = Config(data_root=tmp_path, sources={"qmt": qmt})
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
    assert payload["symbols_sha256"] == symbol_scope_hash(["000004.SZ", "600001.SH"])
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


# ---- Task 5：st_evidence_coverage_report 的 qmt（沪深）分支改查表级收据 ----

REPORT_DAY = date(2024, 6, 27)


def _qmt_lake(tmp_path, *, instruments=("000004.SZ", "600001.SH")):
    return _lake(
        tmp_path,
        st_rows=VALID_ST_ROWS,
        instruments=list(instruments),
        qmt=True,
    )


def test_coverage_report_qmt_verified_by_table_receipt(tmp_path):
    cfg = _qmt_lake(tmp_path)
    st_history_mod.publish_st_history_receipt(cfg)

    report = st_evidence_coverage_report(cfg, REPORT_DAY, REPORT_DAY)

    assert report["verified"] is True
    assert report["reason"] is None
    assert report["source_coverage"]["qmt"]["verified"] is True
    assert report["source_coverage"]["qmt"]["required_symbols"] == 2
    assert report["source_coverage"]["qmt"]["scope_id"] == st_history_mod.st_history_rows_digest(
        st_history_mod.read_st_history(cfg)
    )


def test_coverage_report_qmt_missing_when_table_receipt_absent(tmp_path):
    cfg = _qmt_lake(tmp_path)

    report = st_evidence_coverage_report(cfg, REPORT_DAY, REPORT_DAY)

    assert report["verified"] is False
    assert report["reason"] == "st_history_missing"
    assert report["source_coverage"]["qmt"]["verified"] is False
    assert report["source_coverage"]["qmt"]["reason"] == "st_history_missing"


def test_coverage_report_qmt_stale_when_instruments_grew(tmp_path):
    cfg = _qmt_lake(tmp_path)
    st_history_mod.publish_st_history_receipt(cfg)
    # 新股进入 instruments，但 st_history 未重导/未重签
    _write_curated(
        tmp_path, "instruments", pl.DataFrame({"symbol": ["000004.SZ", "600001.SH", "600002.SH"]})
    )

    report = st_evidence_coverage_report(cfg, REPORT_DAY, REPORT_DAY)

    assert report["verified"] is False
    assert report["reason"] == "st_history_stale"
    assert report["source_coverage"]["qmt"]["reason"] == "st_history_stale"


def test_coverage_report_qmt_drift_when_table_changed_after_signing(tmp_path):
    cfg = _qmt_lake(tmp_path)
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

    report = st_evidence_coverage_report(cfg, REPORT_DAY, REPORT_DAY)

    assert report["verified"] is False
    assert report["reason"] == "st_history_drift"
    assert report["source_coverage"]["qmt"]["reason"] == "st_history_drift"


def test_coverage_report_qmt_ignores_legacy_window_receipts(tmp_path):
    """旧逐窗 qmt 收据是既成历史，不得再被闸门读取。"""
    cfg = _qmt_lake(tmp_path)
    group = ["000004.SZ", "600001.SH"]
    scope = build_st_scope(group, REPORT_DAY, REPORT_DAY, universe="all_a", source="qmt")
    legacy = {
        "schema_version": 1,
        "claim": "historical_st_evidence",
        "status": "complete",
        "scope": {key: value for key, value in scope.items() if key != "expected_symbols"},
        "completed_symbols": group,
        "completed_symbols_count": len(group),
        "completed_symbols_sha256": symbol_scope_hash(group),
        "evidence_rows": 0,
        "evidence_rows_by_symbol": {symbol: 0 for symbol in group},
        "published_at": datetime.now(timezone.utc).isoformat(),
    }
    path = (
        cfg.meta_root
        / "quality"
        / "coverage"
        / "historical_st_evidence"
        / f"{scope['scope_id']}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(legacy), encoding="utf-8")

    report = st_evidence_coverage_report(cfg, REPORT_DAY, REPORT_DAY)

    # 表级收据缺失 → missing；若仍读旧逐窗收据，这里会被它误判为 verified。
    assert report["verified"] is False
    assert report["reason"] == "st_history_missing"


# ---- Rider A：过滤后无沪深代码的基线必须 fail-closed ----


def test_report_stale_when_instruments_have_no_sh_sz_rows(tmp_path):
    cfg = _lake(tmp_path, st_rows=VALID_ST_ROWS, instruments=["000004.SZ", "600001.SH"])
    st_history_mod.publish_st_history_receipt(cfg)
    _write_curated(
        tmp_path,
        "instruments",
        pl.DataFrame(
            {
                "symbol": ["832317.BJ", "600001.SH"],
                "name": ["北交所标的", "认购款"],
            }
        ),
    )

    report = st_history_mod.st_history_evidence_report(cfg)

    assert report["verified"] is False
    assert report["reason"] == "st_history_stale"


def test_publish_rejects_instruments_without_sh_sz_rows(tmp_path):
    _lake(tmp_path, st_rows=VALID_ST_ROWS)
    _write_curated(
        tmp_path,
        "instruments",
        pl.DataFrame(
            {
                "symbol": ["832317.BJ", "600001.SH"],
                "name": ["北交所标的", "认购款"],
            }
        ),
    )

    with pytest.raises(ValueError, match="instruments"):
        st_history_mod.publish_st_history_receipt(Config(data_root=tmp_path))


# ---- Rider B：symbols= 覆写分支 ----


def test_report_symbols_override_verified_when_receipt_covers(tmp_path):
    cfg = _lake(tmp_path, st_rows=VALID_ST_ROWS, instruments=["000004.SZ", "600001.SH"])
    st_history_mod.publish_st_history_receipt(cfg)

    report = st_history_mod.st_history_evidence_report(cfg, symbols=["000004.SZ"])

    assert report["verified"] is True
    assert report["reason"] is None


def test_report_symbols_override_stale_when_symbol_not_covered(tmp_path):
    cfg = _lake(tmp_path, st_rows=VALID_ST_ROWS, instruments=["000004.SZ", "600001.SH"])
    st_history_mod.publish_st_history_receipt(cfg)

    report = st_history_mod.st_history_evidence_report(
        cfg, symbols=["000004.SZ", "600002.SH"]
    )

    assert report["verified"] is False
    assert report["reason"] == "st_history_stale"


# ---- 真湖验收缺陷：收据承载"已查询代码集"，从未 ST 不占行 ----

NEVER_ST_BASELINE = ["000004.SZ", "600001.SH", "600002.SH", "600003.SH"]


def test_publish_certifies_checked_set_though_never_st_symbols_have_no_rows(tmp_path):
    """表内只有曾经 ST 的区间行；checked 覆盖基线即应签收（无占位行）。"""
    cfg = _lake(tmp_path, st_rows=VALID_ST_ROWS, instruments=NEVER_ST_BASELINE)

    path = st_history_mod.publish_st_history_receipt(
        cfg, checked_symbols=list(NEVER_ST_BASELINE)
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["symbols_count"] == len(NEVER_ST_BASELINE)
    assert payload["symbols_sha256"] == symbol_scope_hash(NEVER_ST_BASELINE)
    assert payload["checked_symbols"] == sorted(NEVER_ST_BASELINE)
    # 表内行仍只有两只曾经 ST 的标的
    assert payload["intervals_count"] == 2


def test_publish_rejects_checked_set_missing_a_baseline_symbol(tmp_path):
    cfg = _lake(tmp_path, st_rows=VALID_ST_ROWS, instruments=NEVER_ST_BASELINE)

    with pytest.raises(ValueError, match="missing 1"):
        st_history_mod.publish_st_history_receipt(
            cfg, checked_symbols=["000004.SZ", "600001.SH", "600002.SH"]
        )


def test_publish_rejects_row_symbol_outside_checked_set(tmp_path):
    rogue = VALID_ST_ROWS + [("600009.SH", "st", d("20200101"), None)]
    cfg = _lake(
        tmp_path, st_rows=rogue, instruments=["000004.SZ", "600001.SH", "600002.SH"]
    )

    with pytest.raises(ValueError, match="outside the checked"):
        st_history_mod.publish_st_history_receipt(
            cfg, checked_symbols=["000004.SZ", "600001.SH", "600002.SH"]
        )


def test_publish_resign_reuses_prior_receipt_checked_symbols(tmp_path):
    """无 checked_symbols 的重签复用上一份收据清单，仍能识别新股。"""
    cfg = _lake(
        tmp_path, st_rows=VALID_ST_ROWS, instruments=["000004.SZ", "600001.SH"]
    )
    first = st_history_mod.publish_st_history_receipt(
        cfg, checked_symbols=["000004.SZ", "600001.SH"]
    )
    checked = json.loads(first.read_text(encoding="utf-8"))["checked_symbols"]

    second = st_history_mod.publish_st_history_receipt(cfg)

    payload = json.loads(second.read_text(encoding="utf-8"))
    assert payload["checked_symbols"] == checked

    # 新股进入基线：重签无 checked_symbols 也必须拒签（复用旧清单不含新股）。
    _write_curated(
        tmp_path,
        "instruments",
        pl.DataFrame({"symbol": ["000004.SZ", "600001.SH", "600002.SH"]}),
    )
    with pytest.raises(ValueError, match="missing 1"):
        st_history_mod.publish_st_history_receipt(cfg)


def test_report_verified_when_instruments_retired_after_signing(tmp_path):
    """退市让基线缩小：checked 仍 ⊇ 基线，不得误判 stale。"""
    cfg = _lake(
        tmp_path,
        st_rows=VALID_ST_ROWS,
        instruments=["000004.SZ", "600001.SH", "600002.SH"],
    )
    st_history_mod.publish_st_history_receipt(
        cfg, checked_symbols=["000004.SZ", "600001.SH", "600002.SH"]
    )
    _write_curated(
        tmp_path, "instruments", pl.DataFrame({"symbol": ["000004.SZ", "600001.SH"]})
    )

    report = st_history_mod.st_history_evidence_report(cfg)

    assert report["verified"] is True
    assert report["reason"] is None


def test_report_drift_when_table_rows_outside_receipt_checked_set(tmp_path):
    """表内行不在收据已查询集合内（篡改过的收据）→ drift。"""
    cfg = _lake(
        tmp_path, st_rows=VALID_ST_ROWS, instruments=["000004.SZ", "600001.SH"]
    )
    path = st_history_mod.publish_st_history_receipt(
        cfg, checked_symbols=["000004.SZ", "600001.SH"]
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["checked_symbols"] = ["000002.SZ"]
    payload["symbols_count"] = 1
    payload["symbols_sha256"] = symbol_scope_hash(["000002.SZ"])
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = st_history_mod.st_history_evidence_report(cfg)

    assert report["verified"] is False
    assert report["reason"] == "st_history_drift"


# ---- 真湖验收缺陷：compact 钩子签收据必须拿到本次导入的 checked 记录 ----


def _checked_hook_lake(tmp_path, *, checked):
    """curated 区间行 + instruments 基线，并按 run_id 记录导入查询集。"""
    cfg = Config(data_root=tmp_path, sources={"qmt": True})
    _write_curated(
        tmp_path, "instruments", pl.DataFrame({"symbol": NEVER_ST_BASELINE})
    )
    _write_curated(tmp_path, "st_history", _st_frame(VALID_ST_ROWS))
    st_history_mod.record_checked_symbols(cfg, "run-checked", checked)
    return cfg


def test_compact_hook_signs_receipt_with_the_import_checked_record(tmp_path):
    from cnequity.steps.compact_hooks import hooks_for

    cfg = _checked_hook_lake(tmp_path, checked=NEVER_ST_BASELINE)

    hooks_for("st_history").after_commit(cfg, "st_history", "run-checked")

    receipts = list((cfg.meta_root / "quality" / "coverage" / "st_history").glob("*.json"))
    assert len(receipts) == 1
    payload = json.loads(receipts[0].read_text(encoding="utf-8"))
    assert payload["checked_symbols"] == sorted(NEVER_ST_BASELINE)
    assert payload["symbols_count"] == len(NEVER_ST_BASELINE)


def test_compact_hook_warns_without_raising_when_receipt_unsignable(tmp_path, caplog):
    """覆盖不足（记录漏掉基线标的）只告警：compact 不得失败。"""
    from cnequity.steps.compact_hooks import hooks_for

    cfg = _checked_hook_lake(
        tmp_path, checked=["000004.SZ", "600001.SH", "600002.SH"]
    )

    with caplog.at_level(logging.WARNING):
        hooks_for("st_history").after_commit(cfg, "st_history", "run-checked")

    receipts = list((cfg.meta_root / "quality" / "coverage" / "st_history").glob("*.json"))
    assert receipts == []
    assert any(
        "st_history receipt not published" in record.getMessage()
        for record in caplog.records
    )


# ---- 终审修复 C1：区间 ST 必须接入宇宙排除路径 ----


UNIVERSE_DAY = d("19990428")


def _universe_lake(tmp_path):
    """最小宇宙湖：两只有效 A 股，一只仅凭 st_history 区间判 ST。"""
    cfg = Config(data_root=tmp_path, sources={"qmt": True})
    _write_curated(
        tmp_path,
        "instruments",
        pl.DataFrame(
            {
                "symbol": ["000004.SZ", "600001.SH"],
                "list_date": [d("19910129"), d("19970416")],
                "delist_date": [None, None],
            }
        ),
    )
    # 快照说 normal（显式 False）；区间表说 000004.SZ 在 1999-04-27..2001-03-06 是 ST。
    _write_curated(
        tmp_path,
        "st_history",
        _st_frame(VALID_ST_ROWS),
    )
    _write_curated(
        tmp_path,
        "trading_status",
        pl.DataFrame(
            {
                "symbol": ["000004.SZ", "600001.SH"],
                "trade_date": [UNIVERSE_DAY, UNIVERSE_DAY],
                "is_trading": [True, True],
                "status": ["normal", "normal"],
                "risk_warning": [False, False],
                "source": ["tdx"] * 2,
                "data_version": ["v1"] * 2,
                "fetched_at": [FETCHED] * 2,
            }
        ),
    )
    return cfg


def _bars_frame():
    return pl.DataFrame(
        {
            "symbol": ["000004.SZ", "600001.SH"],
            "trade_date": [UNIVERSE_DAY, UNIVERSE_DAY],
            "close": [10.0, 11.0],
        }
    )


def test_universe_filter_drops_symbol_st_only_through_interval(tmp_path):
    from cnequity.query.universe import apply_universe_filter

    cfg = _universe_lake(tmp_path)

    out = apply_universe_filter(_bars_frame(), cfg, universe="all_a_sh_sz")

    assert set(out["symbol"].to_list()) == {"600001.SH"}


def test_universe_filter_strict_path_drops_interval_st(tmp_path):
    from cnequity.query.universe import apply_universe_filter

    cfg = _universe_lake(tmp_path)
    st_history_mod.publish_st_history_receipt(cfg)

    out = apply_universe_filter(_bars_frame(), cfg, universe="all_a_sh_sz", strict=True)

    assert set(out["symbol"].to_list()) == {"600001.SH"}


def test_load_trading_status_merges_before_the_universe_reads_it(tmp_path):
    from cnequity.query import load

    cfg = _universe_lake(tmp_path)

    frame = load("trading_status", data_root=tmp_path)

    risk = _risk_map(frame)
    assert risk[("000004.SZ", UNIVERSE_DAY)] is True
    assert risk[("600001.SH", UNIVERSE_DAY)] is False


# ---- 终审修复 I4：未覆盖的 NULL 不得塌缩为 False ----


def test_apply_st_history_preserves_uncovered_null_and_false(tmp_path):
    _lake(tmp_path, st_rows=[VALID_ST_ROWS[0]])
    df = pl.DataFrame(
        {
            "symbol": ["000004.SZ", "000004.SZ", "000004.SZ", "000004.SZ"],
            "trade_date": [d("20010305"), d("20010306"), d("20010306"), d("20010305")],
            "risk_warning": [False, False, None, None],
        }
    )
    out = st_history_mod.apply_st_history(df, tmp_path)

    pairs = list(zip(out["trade_date"].to_list(), out["risk_warning"].to_list(), strict=True))
    assert pairs.count((d("20010305"), True)) == 2  # 显式 False / NULL + 覆盖 → True
    assert pairs.count((d("20010306"), False)) == 1  # 显式 False + 未覆盖 → False
    assert pairs.count((d("20010306"), None)) == 1  # NULL + 未覆盖 → NULL（ST 未知披露）
    assert out["risk_warning"].null_count() == 1


# ---- 终审修复 I5：就绪面改答表级收据 ----


def test_supported_window_answers_qmt_from_table_receipt(tmp_path):
    from cnequity.quality.st_coverage import st_evidence_supported_window

    cfg = _qmt_lake(tmp_path)
    st_history_mod.publish_st_history_receipt(cfg)

    supported = st_evidence_supported_window(cfg, universe="all_a")

    assert supported["missing_source"] is None
    assert supported["by_source"]["qmt"] == {"start": None, "end": None}


def test_supported_window_reports_missing_table_receipt_reason(tmp_path):
    from cnequity.quality.st_coverage import st_evidence_supported_window

    cfg = _qmt_lake(tmp_path)

    supported = st_evidence_supported_window(cfg, universe="all_a")

    assert supported["missing_source"] == "qmt"
    assert supported["missing_reason"] == "st_history_missing"
    assert supported["current_symbols"] == 2


# ---- 终审修复 I7：conflict_count 限幅与缓存 ----


def test_conflict_count_restricts_to_requested_symbols_and_caches(tmp_path):
    cfg = _lake(
        tmp_path,
        st_rows=VALID_ST_ROWS,
        instruments=["000004.SZ", "600001.SH"],
        trading_status=pl.DataFrame(
            {
                "symbol": ["000004.SZ", "600001.SH"],
                "trade_date": [d("19990427"), d("20220506")],
                "risk_warning": [False, False],
            }
        ),
    )
    st_history_mod.publish_st_history_receipt(cfg)

    both = st_history_mod.st_history_evidence_report(cfg)
    one = st_history_mod.st_history_evidence_report(cfg, symbols=["600001.SH"])

    assert both["conflict_count"] == 2
    assert one["conflict_count"] == 1
    # 两次调用都落进模块级缓存，缓存键按代码集区分。
    assert any(key[-1] == ("600001.SH",) for key in st_history_mod._conflict_count_cache)
    assert any(key[-1] is None for key in st_history_mod._conflict_count_cache)


# ---- 终审修复 I3：compact 提交后为导入的区间表签发收据 ----


def _instrument_row(symbol: str) -> dict:
    return {
        "symbol": symbol,
        "name": symbol,
        "exchange": symbol.rsplit(".", 1)[1],
        "asset_type": "stock",
        "list_date": d("19910129"),
        "delist_date": None,
        "prev_symbol": None,
        "source": "tdx_protocol",
        "data_version": "v1",
        "fetched_at": FETCHED,
    }


def _stage_and_compact(cfg, rows, *, run_id="run-st-history", trade_date=date(2026, 11, 28)):
    import cnequity.steps  # noqa: F401  (注册 compact 及其数据集)

    from cnequity.orchestrator.manifest import Manifest
    from cnequity.steps.finalize import step_compact
    from cnequity.storage import StagingWriter

    manifest = Manifest(cfg.manifest_path)
    writer = StagingWriter(cfg.staging_root)
    # 同一批次落 instruments 与 st_history：一次 catalog 事务提交两者，
    # after_commit 钩子读得到签名所需的 instruments。
    instruments = pl.DataFrame([_instrument_row("000004.SZ"), _instrument_row("600001.SH")])
    manifest.start_batch(run_id, "instruments", "instruments", "instruments")
    writer.write_batch("instruments", run_id, "instruments", instruments)
    manifest.finish_batch(run_id, "instruments", "success", rows_written=instruments.height)
    manifest.start_batch(run_id, "import", "st_history", "st_history")
    writer.write_batch("st_history", run_id, "import-20261128", _st_frame(rows))
    manifest.finish_batch(run_id, "import", "success", rows_written=len(rows))
    return step_compact(cfg, trade_date, run_id, {})


def test_compact_hook_signs_receipt_after_staged_import(tmp_path):
    cfg = Config(data_root=tmp_path, sources={"qmt": True})

    _stage_and_compact(cfg, VALID_ST_ROWS)

    receipts = list((cfg.meta_root / "quality" / "coverage" / "st_history").glob("*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text(encoding="utf-8"))["claim"] == "st_history"


def test_compact_hook_tolerates_unpublishable_table(tmp_path):
    cfg = Config(data_root=tmp_path, sources={"qmt": True})

    # 只导入一只：覆盖不足，签发应当拒签但不让 compact 失败。
    result = _stage_and_compact(cfg, [VALID_ST_ROWS[0]])

    assert result.get("status", "success") != "failed"
    receipts = list((cfg.meta_root / "quality" / "coverage" / "st_history").glob("*.json"))
    assert receipts == []


# ---- 追加修复：strict 宇宙读的 ReadContext 必须钉住 st_history ----

STRICT_DAY = UNIVERSE_DAY


def _strict_load_lake(tmp_path):
    """qmt 开启（湖内标记）时的 strict 宇宙读湖：区间表 + 收据齐备。"""
    cfg = Config(data_root=tmp_path)
    marker = cfg.meta_root / "state" / "st_sources.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"qmt": True}), encoding="utf-8")
    _write_curated(
        tmp_path,
        "instruments",
        pl.DataFrame(
            {
                "symbol": ["000004.SZ", "600001.SH"],
                "list_date": [d("19910129"), d("19970416")],
                "delist_date": [None, None],
            }
        ),
    )
    _write_curated(tmp_path, "st_history", _st_frame(VALID_ST_ROWS))
    _write_curated(
        tmp_path,
        "trading_status",
        pl.DataFrame(
            {
                "symbol": ["000004.SZ", "600001.SH"],
                "trade_date": [STRICT_DAY, STRICT_DAY],
                "is_trading": [True, True],
                "status": ["normal", "normal"],
                "risk_warning": [False, False],
                "source": ["tdx"] * 2,
                "data_version": ["v1"] * 2,
                "fetched_at": [FETCHED] * 2,
            }
        ),
    )
    _write_curated(
        tmp_path,
        "daily_bars",
        pl.DataFrame(
            [
                {
                    "symbol": symbol,
                    "trade_date": STRICT_DAY,
                    "open": 10.0,
                    "high": 11.0,
                    "low": 9.0,
                    "close": 10.5,
                    "volume": 1000,
                    "amount": 10_500.0,
                    "source": "tdx_protocol",
                    "data_version": "v1",
                    "fetched_at": FETCHED,
                }
                for symbol in ("000004.SZ", "600001.SH")
            ]
        ),
    )
    st_history_mod.publish_st_history_receipt(cfg)
    return cfg


def test_strict_universe_read_pins_st_history_dependency(tmp_path, monkeypatch):
    """qmt 证据闸门读表级收据时，strict 读的 ReadContext 必须含 st_history。

    旧依赖集只有 instruments/trading_status/trading_calendar：qmt 开启的真实
    湖上，闸门内 ``read_root(config, "st_history", read_context)`` 直接
    ``KeyError('st_history')``，根本走不到证据判定。
    """
    from cnequity.query import load
    from cnequity.quality import st_coverage as coverage_mod

    _strict_load_lake(tmp_path)

    seen: dict[str, set[str] | None] = {}
    original = coverage_mod.st_evidence_coverage_report

    def spy(config, *args, **kwargs):
        context = kwargs.get("read_context")
        seen["roots"] = set(context.roots) if context is not None else None
        return original(config, *args, **kwargs)

    monkeypatch.setattr(coverage_mod, "st_evidence_coverage_report", spy)

    frame = load(
        "daily_bars",
        data_root=tmp_path,
        universe="all_a_sh_sz",
        strict_universe=True,
        start=STRICT_DAY.isoformat(),
        end=STRICT_DAY.isoformat(),
    )

    assert seen["roots"] is not None and "st_history" in seen["roots"]
    # 闸门不是崩溃而是给出判定：表级收据 verified，区间 ST 被剔除。
    assert set(frame["symbol"].to_list()) == {"600001.SH"}
