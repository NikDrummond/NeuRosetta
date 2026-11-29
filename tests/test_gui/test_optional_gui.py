"""Computational imports must not load Qt. Missing GUI deps fail clearly."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest


def _run(script: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"exit {completed.returncode}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )


def test_import_does_not_load_pyside():
    # MPLBACKEND=Agg: if PySide6 is installed, matplotlib's default Qt backend
    # imports it. That is matplotlib, not neurosetta.gui.
    _run(
        textwrap.dedent(
            """
            import os
            os.environ["MPLBACKEND"] = "Agg"
            import sys
            import neurosetta as nr

            assert "neurosetta.gui.main" not in sys.modules
            assert "PySide6" not in sys.modules
            assert not any(name.startswith("PySide6.") for name in sys.modules)
            forest = nr.load_example_data()
            tree = forest[0]
            assert tree.count_nodes() == nr.count_nodes(tree)
            assert tree.count_nodes() > 0
            assert callable(nr.start_GUI)
            """
        )
    )


def test_missing_pyside_raises_actionable_error():
    _run(
        textwrap.dedent(
            """
            import os
            os.environ["MPLBACKEND"] = "Agg"
            import sys
            import tempfile
            from pathlib import Path

            blocker = tempfile.mkdtemp()
            package = Path(blocker) / "PySide6"
            package.mkdir()
            (package / "__init__.py").write_text(
                "raise ModuleNotFoundError(\\"No module named 'PySide6'\\", name='PySide6')\\n"
            )
            sys.path.insert(0, blocker)
            for name in list(sys.modules):
                if name == "PySide6" or name.startswith("PySide6."):
                    del sys.modules[name]

            import neurosetta as nr

            try:
                nr.start_GUI()
            except ImportError as exc:
                text = str(exc)
                assert "GUI dependencies are not installed" in text, text
                assert "pyside6" in text.lower(), text
                assert exc.__cause__ is not None
                assert getattr(exc.__cause__, "name", None) == "PySide6"
            else:
                raise SystemExit("start_GUI returned without PySide6")
            """
        )
    )


def test_gui_import_error_that_is_not_pyside_is_preserved():
    _run(
        textwrap.dedent(
            """
            import sys
            import types

            import neurosetta as nr

            sys.modules["neurosetta.gui.main"] = types.ModuleType("neurosetta.gui.main")
            try:
                nr.start_GUI()
            except ImportError as exc:
                assert "GUI dependencies are not installed" not in str(exc)
                assert "start_GUI" in str(exc)
            else:
                raise SystemExit("expected ImportError")
            """
        )
    )


def test_gui_module_imports_when_pyside_present():
    pytest.importorskip("PySide6")
    import neurosetta.gui.main as gui_main

    assert callable(gui_main.start_GUI)


def test_console_script_points_at_lazy_entrypoint():
    from importlib.metadata import entry_points

    matches = [ep for ep in entry_points(group="console_scripts") if ep.name == "run_neuro_GUI"]
    assert matches, "run_neuro_GUI is not installed; reinstall the package editable"
    assert matches[0].value == "neurosetta.gui:start_GUI"
