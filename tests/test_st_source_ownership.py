"""QMT 作为沪深 ST 主源时的归属切换：不能出现双源双收据。"""

from types import SimpleNamespace

from cnequity.quality.st_coverage import st_evidence_source_symbols

SYMBOLS = ["600000.SH", "000001.SZ", "832317.BJ"]


def _cfg(qmt: bool):
    return SimpleNamespace(sources={"qmt": qmt})


def test_qmt_owns_sh_sz_and_leaves_bj_alone():
    owned = st_evidence_source_symbols(SYMBOLS, "qmt", config=_cfg(True))
    assert owned == ["000001.SZ", "600000.SH"]


def test_baostock_yields_to_qmt():
    assert st_evidence_source_symbols(SYMBOLS, "baostock", config=_cfg(True)) == []


def test_baostock_still_owns_sh_sz_when_qmt_disabled():
    owned = st_evidence_source_symbols(SYMBOLS, "baostock", config=_cfg(False))
    assert owned == ["000001.SZ", "600000.SH"]
    assert st_evidence_source_symbols(SYMBOLS, "qmt", config=_cfg(False)) == []
