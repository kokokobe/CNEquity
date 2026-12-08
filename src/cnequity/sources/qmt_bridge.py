"""兼容垫片：真实实现在独立包 :mod:`cnequity_qmt.bridge`。

保留旧导入路径 ``cnequity.sources.qmt_bridge``，让上游文件与既有测试无需改动；
逻辑只维护在 ``cnequity_qmt`` 包里，本文件不再承载任何实现。
"""

import sys

from cnequity_qmt import bridge as _bridge

sys.modules[__name__] = _bridge
