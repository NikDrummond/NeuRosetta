# Changelog

## Unreleased

- Source distributions keep `docs/data` at that path so `python -m build`
  can build the wheel from the sdist. Example morphologies are still
  installed as `neurosetta/example_data`.
- PySide6 is an optional `gui` extra. `import neurosetta` does not import Qt.
  `nr.start_GUI()` and `run_neuro_GUI` raise `ImportError` with install
  instructions when PySide6 is missing. Qt-backed GUI tests are not collected
  when PySide6 is absent. `test_optional_gui.py` still runs.
- `describe()` orchestration lives in `analysis/descriptors.py`.
  `neurosetta.utils.metrics.descriptors` re-exports it.
- `tree.is_reduced()` is documented as a structural check (no degree-2
  vertices). `metadata["isReduced"]` remains the reduction-state flag.
  Behaviour is unchanged.
- Forest batch-method docstrings escape the `global_` parameter so Sphinx
  does not treat it as a link to a missing target. Calling convention is
  unchanged.
- `.nr` files are documented as a trusted format because graph-tool properties
  can contain pickled objects. Workspace checksums are documented as integrity
  checks, not as proof that an archive is trustworthy.
- Synapse root cable distance is unchanged by reduction on hashed graphs.
  `edge_index` is the graph-tool edge index, not the row order of
  `Graph.get_edges()`.
- `get_root_distance(bind=False)` and `get_vertex_degrees` return an owned
  NumPy array. They no longer return a view of a freed graph-tool map.
- Reduced section lengths are stored as float64.
- Reroot copies each segment's cable onto that same undirected segment.
- Metric method aliases live in `neurosetta.api_names` so the metric
  registry does not import `ops`.
- Reference morphologies and tests under `tests/test_validation/`.
- Synapse tutorial: cable check matches the implementation, and reciprocal
  `cleft_id`s are unique across the two neurons.

## 0.1.0

- Current development line. Not published on PyPI or conda-forge.
