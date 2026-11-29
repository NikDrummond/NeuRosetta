# Tree checks

`check_reduced` / `Tree.is_reduced` report graph structure: no degree-2
vertices. `metadata["isReduced"]` is a separate flag. `update_reduced` writes
the structural result into that flag. It does not run reduction.

`get_edge_length` uses stored `Path_length` (section cable, including cable
kept by reduction) when that property exists. `recalculate=True` is the
Euclidean distance between the current endpoints.

```{eval-rst}
.. automodule:: neurosetta.ops.tree_graphs.tree_checks
   :members:
```
