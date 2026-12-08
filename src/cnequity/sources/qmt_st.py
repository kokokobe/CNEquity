"""兼容垫片：真实实现在独立包 :mod:`cnequity_qmt.st`。

保留旧导入路径 ``cnequity.sources.qmt_st``；逻辑只维护在 ``cnequity_qmt`` 包里。
"""

import sys

from cnequity_qmt import st as _st

sys.modules[__name__] = _st
