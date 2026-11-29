"""Keep Qt-backed GUI tests out of a computational install.

``test_optional_gui.py`` is still collected. It checks that importing
NeuRosetta does not load PySide6, and that ``start_GUI()`` fails clearly
when PySide6 is missing.

The other modules in this directory import GUI submodules that import
PySide6 at module level (``QSettings``, ``PointSelector``, logging widgets).
A skip mark would run too late: collection imports the module first.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_NEEDS_QT = {
    "test_file_manager_scan.py",
    "test_mesh_overlay.py",
    "test_neuron_tools_flag.py",
    "test_renderer.py",
}


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    if collection_path.name not in _NEEDS_QT:
        return None
    if importlib.util.find_spec("PySide6") is None:
        return True
    return None
