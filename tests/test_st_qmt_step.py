"""`st_qmt` 步骤的注册与关闭语义。"""

from types import SimpleNamespace

from cnequity.orchestrator.registry import get_step
from cnequity.steps.st_qmt import step_st_qmt


def test_step_is_registered():
    entry = get_step("st_qmt")
    assert entry.fn is step_st_qmt


def test_disabled_source_is_skipped_without_touching_lake():
    cfg = SimpleNamespace(sources={"qmt": False})
    out = step_st_qmt(cfg, None, "run", {})
    assert out["rows_written"] == 0
    assert out["status"] == "skipped"
    assert "disabled" in out["reason"]
