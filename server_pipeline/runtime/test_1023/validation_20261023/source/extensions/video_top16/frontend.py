"""隔离工作进程桥接：推理实现位于core/module_a_detection/runtime。

通过独立包名加载，避免提前导入主管线core，与冻结姿态算法的core命名空间冲突。
"""
import importlib.util
from pathlib import Path
import sys

_NAME = 'godseye_detection_runtime'
_DIRECTORY = Path(__file__).resolve().parents[2] / 'core/module_a_detection/runtime'
if _NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _NAME, _DIRECTORY / '__init__.py', submodule_search_locations=[str(_DIRECTORY)])
    _package = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = _package
    _spec.loader.exec_module(_package)
from godseye_detection_runtime.frontend import Frontend, native_observation
