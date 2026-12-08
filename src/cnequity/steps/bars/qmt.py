"""兼容垫片：真实实现在独立包 :mod:`cnequity_qmt.bars`。

保留旧导入路径 ``cnequity.steps.bars.qmt``；QMT 步骤逻辑只维护在 ``cnequity_qmt`` 包里。
"""

import sys

from cnequity_qmt import bars as _bars

sys.modules[__name__] = _bars
