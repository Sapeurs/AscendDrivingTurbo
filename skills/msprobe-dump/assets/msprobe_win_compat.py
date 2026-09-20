# -*- coding: utf-8 -*-
"""msprobe Windows 兼容垫片 —— 必须在 `from msprobe... import ...` 之前 import。

用法(训练脚本导包区):
    import msprobe_win_compat  # noqa: F401   ← 复制本文件到训练脚本同目录
    from msprobe.pytorch import PrecisionDebugger, seed_all

msprobe 官方支持 Linux(CANN 环境),在 Windows 上跑 statistics/tensor 采集需绕过两处
Unix-only 依赖(均为实测确认,单进程场景下打桩是安全的):

1) fcntl(core/common/file_utils.py 顶层 import):
   仅用于 json 读写时的跨进程建议锁(flock)。单进程训练无竞争 → no-op 桩等价。
   多进程(torchrun)场景各 rank 写独立文件,同样无锁竞争。

2) FileCheckConst.FILE_VALID_PATTERN(core/common/const.py):
   原正则 `^[a-zA-Z0-9_.:/-]+$` 不允许反斜杠,但 Windows 下 os.path.realpath 会把
   路径变成 `E:\\...` 形式,导致所有 dump 文件/目录校验必然失败。
   放开 `\\`(冒号原本就允许,Windows 盘符可用)。

不修改 site-packages,重装/卸载 msprobe 不受影响;不需要时删除本文件与那行 import 即可。
"""
import sys
import types

if "fcntl" not in sys.modules:
    try:
        import fcntl  # noqa: F401  # Linux/macOS: 原生可用,什么都不做
    except ImportError:
        _fcntl = types.ModuleType("fcntl")
        _fcntl.LOCK_SH = 1
        _fcntl.LOCK_EX = 2
        _fcntl.LOCK_UN = 8
        _fcntl.flock = lambda file_obj, operation: None
        sys.modules["fcntl"] = _fcntl

from msprobe.core.common import const as _msprobe_const

_msprobe_const.FileCheckConst.FILE_VALID_PATTERN = r"^[a-zA-Z0-9_.:/\\-]+$"
