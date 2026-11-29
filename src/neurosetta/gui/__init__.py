"""Desktop interface.

Qt is imported only when :func:`start_GUI` is called. Importing
``neurosetta`` or ``neurosetta.gui`` does not require PySide6.
"""

from __future__ import annotations

__all__ = ["start_GUI"]

_MISSING_GUI = (
    "NeuRosetta GUI dependencies are not installed. "
    "Install the optional GUI dependencies to use the desktop interface.\n"
    "With graph-tool already installed from conda-forge:\n"
    "    mamba install -c conda-forge pyside6\n"
    "From a checkout, after the computational dependencies are installed:\n"
    "    python -m pip install 'neurosetta[gui]'\n"
    "pip does not install graph-tool. Create a conda environment with "
    "graph-tool before installing NeuRosetta. A plain "
    "`pip install neurosetta` is not a complete installation."
)


def _missing_pyside(exc: BaseException) -> bool:
    """True when *exc* is an import failure of PySide6 itself."""
    name = getattr(exc, "name", None)
    return isinstance(name, str) and (name == "PySide6" or name.startswith("PySide6."))


def start_GUI():
    """Launch the NeuRosetta desktop interface.

    Raises
    ------
    ImportError
        If PySide6 is not installed. Other import failures inside the GUI
        are re-raised unchanged.
    """
    try:
        from .main import start_GUI as _start
    except ImportError as exc:
        if _missing_pyside(exc):
            raise ImportError(_MISSING_GUI) from exc
        raise
    return _start()
