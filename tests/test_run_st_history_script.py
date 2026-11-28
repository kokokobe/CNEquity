"""`scripts/run_st_history.py` —— ST 区间导入器 + 表级收据签发。

脚本只做三件事：跑 ``st_history`` 单步作业（含 compact），成功后签发
表级收据，再打一份 JSON。作业与签发都被 mock，测试不触碰任何湖。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

from cnequity.config.bootstrap import path_for_toml
from cnequity.domain.market_time import shanghai_today
from cnequity.orchestrator.engine import JobEngine

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_st_history.py"


@pytest.fixture
def script():
    """把脚本当模块加载，便于 monkeypatch 其内部符号。"""
    spec = importlib.util.spec_from_file_location("run_st_history_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_config(tmp_path) -> str:
    cfg_path = tmp_path / "cnequity.toml"
    cfg_path.write_text(f'[data]\nroot = "{path_for_toml(tmp_path / "data")}"\n')
    return str(cfg_path)


def _patch_job(monkeypatch, *, status: str = "success") -> dict:
    """替换 ``JobEngine.run_job``，记录调用参数并返回假的作业结果。"""
    seen: dict = {}

    def fake_run_job(self, job_name, trade_date=None, **kwargs):
        seen.update(job_name=job_name, trade_date=trade_date)
        seen.update(kwargs)
        return {"run_id": "run-1", "status": status, "results": []}

    monkeypatch.setattr(JobEngine, "run_job", fake_run_job)
    return seen


def test_happy_path_signs_receipt_and_returns_zero(tmp_path, monkeypatch, script, capsys):
    cfg_path = _write_config(tmp_path)
    seen = _patch_job(monkeypatch)
    receipt = tmp_path / "receipt.json"
    monkeypatch.setattr(script, "publish_st_history_receipt", lambda cfg: receipt)

    code = script.main(["--config", cfg_path])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["st_receipt"] == str(receipt)
    assert payload["status"] == "success"
    # 单步作业 + compact，全历史回补，交易日记为今天。
    assert seen["job_name"] == "st_history"
    assert seen["steps"] == ["st_history", "compact"]
    assert seen["backfill"] is True
    assert seen["trade_date"] == shanghai_today()


def test_receipt_failure_reports_error_and_returns_nonzero(tmp_path, monkeypatch, script, capsys):
    cfg_path = _write_config(tmp_path)
    _patch_job(monkeypatch)

    def boom(cfg):
        raise ValueError("curated table is empty")

    monkeypatch.setattr(script, "publish_st_history_receipt", boom)

    code = script.main(["--config", cfg_path])

    assert code != 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"st_receipt_error": "curated table is empty"}


def test_start_and_end_are_accepted_but_ignored(tmp_path, monkeypatch, script, capsys):
    cfg_path = _write_config(tmp_path)
    seen = _patch_job(monkeypatch)
    receipt = tmp_path / "receipt.json"
    monkeypatch.setattr(script, "publish_st_history_receipt", lambda cfg: receipt)

    code = script.main(
        ["--config", cfg_path, "--start", "2020-01-01", "--end", "2020-12-31"]
    )

    assert code == 0, "--start/--end 仅为调用兼容，不得报错"
    payload = json.loads(capsys.readouterr().out)
    assert payload["st_receipt"] == str(receipt)
    # 区间表是全历史导入：作业交易日取今天，而不是 --end。
    assert seen["trade_date"] != date(2020, 12, 31)


def test_enable_qmt_turns_source_on_for_this_process_only(tmp_path, monkeypatch, script):
    cfg_path = _write_config(tmp_path)
    _patch_job(monkeypatch)
    monkeypatch.setattr(script, "publish_st_history_receipt", lambda cfg: tmp_path / "r.json")

    code = script.main(["--config", cfg_path, "--enable-qmt"])

    assert code == 0
    # 配置文件不被改写：重新加载后 qmt 仍处关闭。
    from cnequity.config import load_config

    assert load_config(cfg_path).sources.get("qmt", False) is False


def test_failed_job_returns_nonzero_even_with_receipt(tmp_path, monkeypatch, script, capsys):
    cfg_path = _write_config(tmp_path)
    _patch_job(monkeypatch, status="failed")
    monkeypatch.setattr(script, "publish_st_history_receipt", lambda cfg: tmp_path / "r.json")

    code = script.main(["--config", cfg_path])

    assert code == 1


def test_checked_symbols_from_job_result_reach_publish(tmp_path, monkeypatch, script, capsys):
    """导入步骤回报的 checked_symbols 必须原样传给收据签发。"""
    cfg_path = _write_config(tmp_path)

    def fake_run_job(self, job_name, trade_date=None, **kwargs):
        return {
            "run_id": "run-1",
            "status": "success",
            "results": [
                {
                    "step": "st_history",
                    "status": "success",
                    "checked_symbols": ["000004.SZ", "600001.SH"],
                    "checked_symbols_count": 2,
                },
                {"step": "compact", "status": "success"},
            ],
        }

    monkeypatch.setattr(JobEngine, "run_job", fake_run_job)
    seen: dict = {}

    def fake_publish(cfg, *, checked_symbols=None):
        seen["checked_symbols"] = checked_symbols
        return tmp_path / "receipt.json"

    monkeypatch.setattr(script, "publish_st_history_receipt", fake_publish)

    code = script.main(["--config", cfg_path])

    assert code == 0
    assert seen["checked_symbols"] == ["000004.SZ", "600001.SH"]
