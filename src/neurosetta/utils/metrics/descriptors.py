"""Compatibility re-export.

:func:`neurosetta.describe` is implemented in
:mod:`neurosetta.analysis.descriptors`. This module remains so existing
imports of ``neurosetta.utils.metrics.descriptors`` keep working.
"""

from neurosetta.analysis.descriptors import (
    DEFAULT_SUMMARIES,
    describe,
    select_describe_definitions,
)

__all__ = [
    "DEFAULT_SUMMARIES",
    "describe",
    "select_describe_definitions",
]
