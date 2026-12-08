"""cnequity_qmt —— QMT 桥数据源的独立 overlay 包。

目标：把 fork 的数据源定制从 ``cnequity`` 上游树里搬出来，让每次 upstream 合并
只剩下一层很薄的接缝（见 ``install``），而不是把分支重新贴回上游函数体。

- ``bridge``：BigQMT 桥取数（日线/指数/分钟/分笔/财报/股东/公司行为/复权因子）
- ``st``：ST 历史区间
- ``bars``：QMT 优先的指数与北交所修复步骤

旧路径 ``cnequity.sources.qmt_bridge`` / ``cnequity.sources.qmt_st`` /
``cnequity.steps.bars.qmt`` 保留为垫片，保证既有调用与测试不变。
"""

__version__ = "0.1.0"

__all__ = ["bars", "bridge", "st"]
