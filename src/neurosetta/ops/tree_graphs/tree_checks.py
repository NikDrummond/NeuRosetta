"""Various checks for tree graphs."""

from ...core import _Tree
from ...core.metadata import set_core_meta
from ...utils.graph_utils import count_transitive_vertices, g_has_property
from .._doc_helpers import enrich_tree_graph_docstrings


def check_reduced(tree: _Tree) -> bool:
    """Return whether the graph has no degree-2 vertices.

    This is a structural predicate: every vertex is a root, a branch point,
    or a leaf. It is true for a tree that was sampled that way, even when
    :func:`~neurosetta.ops.tree_graphs.tree_editing.reduce_tree` never ran.

    It is not ``metadata["isReduced"]``. That flag records reduction state.
    :func:`reduce_tree` sets it to ``True``. A branch-only tree that was
    never reduced can have ``is_reduced() is True`` and
    ``metadata["isReduced"] is False`` until :func:`update_reduced` copies
    this predicate into the flag.

    Cable length does not follow this predicate. Stored ``Path_length`` is
    section cable, including cable accumulated by reduction. The Euclidean
    chord between the current endpoints is ``get_edge_length(recalculate=True)``.
    On a reduced edge those two numbers differ when the collapsed path was
    not a straight line.

    Parameters
    ----------
    tree : _Tree
        Neuron tree.

    Returns
    -------
    bool
        True when the graph has no transitive (degree-2) vertices.
    """
    return count_transitive_vertices(tree.graph) == 0


def update_reduced(tree: _Tree) -> None:
    """Set ``metadata["isReduced"]`` from :func:`check_reduced`.

    This copies the structural predicate into the metadata flag. It does not
    run reduction, and it does not mean the tree passed through
    :func:`~neurosetta.ops.tree_graphs.tree_editing.reduce_tree`.

    Parameters
    ----------
    tree : _Tree
        Neuron tree.
    """
    set_core_meta(tree.metadata, "isReduced", check_reduced(tree))


def has_property(tree: _Tree, prop: str, level: str = "all") -> bool:
    """Check if the tree has a specific internal property.

    Parameters
    ----------
    tree : _Tree
        Neuron tree.
    prop : str
        String name of internal property map.
    level : str, optional
        Level to check: ``"all"``, ``"g"`` (graph), ``"v"`` (vertex), or
        ``"e"`` (edge). By default ``"all"``.

    Returns
    -------
    bool
        True if graph has property.

    Raises
    ------
    AttributeError
        If level is not None or one of ['g', 'v', 'e'].
    """
    return g_has_property(tree.graph, prop, level)


enrich_tree_graph_docstrings(globals())
