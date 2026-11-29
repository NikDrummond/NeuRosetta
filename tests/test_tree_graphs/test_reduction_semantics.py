"""Structural ``is_reduced()`` is not the ``metadata['isReduced']`` flag.

Cable on a reduced edge is stored ``Path_length``. The Euclidean chord is a
separate number. Expected lengths below are the coordinates, not a call to
the function under test.
"""

from __future__ import annotations

import numpy as np
import pytest

from neurosetta.testing import irregular_curve, multifurcation, straight_chain

pytestmark = pytest.mark.filterwarnings("ignore:.*units.*:UserWarning")


def test_branch_only_tree_is_structurally_reduced_without_reduction_history():
    tree = multifurcation()
    assert tree.is_reduced() is True
    assert tree.count_transitive_nodes() == 0
    assert tree.metadata["isReduced"] is False


def test_chain_with_degree_two_vertices_is_not_structurally_reduced():
    tree = straight_chain()
    assert tree.count_transitive_nodes() == 2
    assert tree.is_reduced() is False
    assert tree.metadata["isReduced"] is False


def test_update_reduced_copies_the_structural_predicate():
    tree = multifurcation()
    assert tree.metadata["isReduced"] is False
    tree.update_reduced()
    assert tree.metadata["isReduced"] is True
    assert tree.is_reduced() is True


def test_reduction_records_history_and_keeps_cable_not_the_chord():
    tree = irregular_curve()
    assert tree.is_reduced() is False
    assert tree.metadata["isReduced"] is False
    tree.get_reduced_tree(inplace=True)
    assert tree.is_reduced() is True
    assert tree.metadata["isReduced"] is True
    assert tree.count_edges() == 1
    stored = float(tree.graph.ep["Path_length"].a[0])
    assert stored == pytest.approx(3.5)
    ends = np.asarray(tree.get_node_coordinates(), dtype=float)
    chord = float(np.linalg.norm(ends[-1] - ends[0]))
    assert chord == pytest.approx(np.sqrt(1.0 + 4.0 + 0.25))
    assert float(tree.get_edge_length(bind=False)[0]) == pytest.approx(stored)
    recalculated = tree.get_edge_length(bind=False, recalculate=True)
    assert float(recalculated[0]) == pytest.approx(chord)
    assert float(recalculated[0]) != pytest.approx(stored, abs=1e-6)


def test_missing_cable_on_a_branch_only_tree_is_stored_as_euclidean():
    tree = multifurcation()
    for name in ("Path_length", "Euclidean_length"):
        if name in tree.graph.ep:
            del tree.graph.ep[name]
    tree.get_edge_length(bind=True)
    assert "Path_length" not in tree.graph.ep
    assert "Euclidean_length" in tree.graph.ep
    assert tree.metadata["isReduced"] is False


def test_missing_cable_on_an_unreduced_chain_is_stored_as_path_length():
    tree = straight_chain()
    del tree.graph.ep["Path_length"]
    tree.get_edge_length(bind=True)
    assert "Path_length" in tree.graph.ep
    assert float(np.sum(tree.graph.ep["Path_length"].a)) == pytest.approx(3.0)
