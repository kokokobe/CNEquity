"""QMT 作为沪深 ST 主源时的归属切换：不能出现双源双收据。"""

from types import SimpleNamespace

from cnequity.quality.st_coverage import st_evidence_source_symbols

SYMBOLS = ["600000.SH", "000001.SZ", "832317.BJ"]


def _cfg(qmt: bool, meta_root):
    # _qmt_st_enabled 在 sources 为 False 时会去读 meta_root 下的切换标记；
    # 指向一个没有标记文件的目录，语义才是"未显式配置且湖内未声明"。
    return SimpleNamespace(sources={"qmt": qmt}, meta_root=meta_root)


def test_qmt_owns_sh_sz_and_leaves_bj_alone(tmp_path):
    owned = st_evidence_source_symbols(SYMBOLS, "qmt", config=_cfg(True, tmp_path))
    assert owned == ["000001.SZ", "600000.SH"]


def test_baostock_yields_to_qmt(tmp_path):
    assert st_evidence_source_symbols(SYMBOLS, "baostock", config=_cfg(True, tmp_path)) == []


def test_baostock_still_owns_sh_sz_when_qmt_disabled(tmp_path):
    owned = st_evidence_source_symbols(SYMBOLS, "baostock", config=_cfg(False, tmp_path))
    assert owned == ["000001.SZ", "600000.SH"]
    assert st_evidence_source_symbols(SYMBOLS, "qmt", config=_cfg(False, tmp_path)) == []
