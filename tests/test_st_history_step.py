"""`st_history` 步骤的注册、关闭语义与区间落 staging。"""

import json
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import polars as pl

from cnequity.config import Config
from cnequity.orchestrator.registry import get_step
from cnequity.steps.st_history import step_st_history


class FakeClient:
    def __init__(self, payloads):
        self.payloads = payloads

    def get_his_st_data(self, symbol):
        value = self.payloads.get(symbol, {})
        if isinstance(value, Exception):
            raise value
        return value


def test_step_is_registered_as_st_history():
    entry = get_step("st_history")
    assert entry.fn is step_st_history
    assert entry.outputs == ("st_history",)


def test_disabled_source_is_skipped_without_touching_lake():
    cfg = SimpleNamespace(sources={"qmt": False})
    out = step_st_history(cfg, None, "run", {})
    assert out["rows_written"] == 0
    assert out["status"] == "skipped"
    assert "disabled" in out["reason"]


def test_fake_client_run_stages_intervals_to_st_history_only(tmp_path):
    client = FakeClient(
        {
            "000004.SZ": {"ST": [["19990427", "20010306"]], "*ST": []},
            "600001.SH": {"*ST": [["20220506", "20380119"]]},
        }
    )
    cfg = SimpleNamespace(sources={"qmt": True}, staging_root=tmp_path / "staging")
    symbols = ["000004.SZ", "600001.SH", "830799.BJ"]
    with (
        patch("cnequity.steps.st_history.load_symbols", return_value=symbols),
        patch("cnequity.adapters.qmt_st._client", return_value=client),
    ):
        out = step_st_history(cfg, date(2026, 11, 28), "run1", {})

    assert out["status"] == "success"
    assert out["rows_written"] == 2
    assert out["intervals_count"] == 2
    assert out["symbols_count"] == 2  # .BJ 不进 ST 导入范围
    assert out["unresolved"] == []
    assert out["receipt_published"] is False

    staged = list((tmp_path / "staging").iterdir())
    assert [p.name for p in staged] == ["st_history"]
    files = list((tmp_path / "staging" / "st_history" / "run_id=run1").glob("*.parquet"))
    assert [f.name for f in files] == ["part-import-20261128.parquet"]

    frame = pl.read_parquet(files[0]).sort("start_date")
    assert frame.columns == [
        "symbol",
        "label",
        "start_date",
        "end_date",
        "source",
        "data_version",
        "fetched_at",
    ]
    rows = frame.to_dicts()
    assert rows[0]["symbol"] == "000004.SZ"
    assert rows[0]["label"] == "st"
    assert rows[0]["end_date"] == date(2001, 3, 6)
    assert rows[1]["end_date"] is None  # 20380119 哨兵已归一
    assert {r["source"] for r in rows} == {"qmt"}
    assert {r["data_version"] for r in rows} == {"v1"}


def test_step_reports_checked_symbols_and_records_run_scope(tmp_path):
    """步骤回报实际查询范围（输入域去掉 .BJ），并按 run_id 落一份原子记录。"""
    client = FakeClient(
        {
            "000004.SZ": {"ST": [["19990427", "20010306"]]},
            "600001.SH": {"*ST": [["20220506", "20380119"]]},
        }
    )
    cfg = Config(data_root=tmp_path, sources={"qmt": True})
    symbols = ["600001.SH", "000004.SZ", "830799.BJ"]
    with (
        patch("cnequity.steps.st_history.load_symbols", return_value=symbols),
        patch("cnequity.adapters.qmt_st._client", return_value=client),
    ):
        out = step_st_history(cfg, date(2026, 11, 28), "run1", {})

    assert out["status"] == "success"
    assert out["checked_symbols"] == ["000004.SZ", "600001.SH"]
    assert out["checked_symbols_count"] == 2

    record_path = (
        cfg.meta_root / "source_cache" / "st_history_checked" / "run1.json"
    )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["checked_symbols"] == ["000004.SZ", "600001.SH"]
    assert record["checked_symbols_count"] == 2


def test_step_prunes_checked_records_beyond_latest_five(tmp_path):
    client = FakeClient(
        {
            "000004.SZ": {"ST": [["19990427", "20010306"]]},
            "600001.SH": {"*ST": [["20220506", "20380119"]]},
        }
    )
    cfg = Config(data_root=tmp_path, sources={"qmt": True})
    symbols = ["000004.SZ", "600001.SH"]
    with (
        patch("cnequity.steps.st_history.load_symbols", return_value=symbols),
        patch("cnequity.adapters.qmt_st._client", return_value=client),
    ):
        for index in range(6):
            step_st_history(cfg, date(2026, 11, 28), f"run{index}", {})

    directory = cfg.meta_root / "source_cache" / "st_history_checked"
    names = sorted(path.name for path in directory.glob("*.json"))
    assert len(names) == 5
    assert "run0.json" not in names
    assert "run5.json" in names


def test_disabled_source_reports_empty_checked_set():
    cfg = SimpleNamespace(sources={"qmt": False})
    out = step_st_history(cfg, None, "run", {})
    assert out["checked_symbols"] == []
    assert out["checked_symbols_count"] == 0
