# Software polish

Audit of commit `542d15f3350dd5a6453313e561511098bdd98e96` (`main`, clean
working tree) on 6 Nov 2026, and the changes made after that audit.
Python used for the baseline was 3.11.11 in the conda environment `nr`.
System `python` was 3.13 and was not used.

## Baseline, before edits

| Check | Result |
| --- | --- |
| `git status` | Clean |
| `pytest -q --no-cov` | 1089 passed |
| `ruff check src tests` | Passed |
| `python -m sphinx -b html docs /tmp/nr-docs-baseline` | Exit 0, with project errors |

Sphinx errors and warnings at that commit:

- `ERROR: Unknown target name: "global"` twice, on the Forest docstring built
  from `get_partition_asymmetry`. Napoleon emits `:param global_:`. Docutils
  reads the trailing underscore as a hyperlink to a target named `global`.
  The same parameter is injected into every Forest batch method. The rendered
  HTML showed the name as **global**, without the underscore.
- `duplicate object description` for `Synapses` attributes that were both in
  the class `Attributes` section and on the property.
- Warnings that were left alone: non-consecutive notebook headings in
  `example_data.ipynb`, and one code-block lexing failure (ellipsis
  characters) in `architecture.md`. The lexing failure is fixed. The notebook
  headings are not.
- InterSphinx inventories were not fetched (proxy). That is a network
  failure, not a documentation defect.

`.history/` is on disk and listed in `.gitignore`. It is not in the Git
index (`git ls-files .history` was empty). No pre-commit configuration file
exists. `CITATION.cff` and `CHANGELOG.md` already existed.

## Issues

### GUI dependency — present

PySide6 was a required dependency. `neurosetta/__init__.py` imported
`neurosetta.gui`, and `gui/__init__.py` imported `gui/main.py`, which imports
PySide6. `import neurosetta` could not succeed without Qt.

Files: `pyproject.toml`, `src/neurosetta/__init__.py`,
`src/neurosetta/gui/__init__.py`, `src/neurosetta/gui/main.py`.

Fix: move PySide6 to the `gui` extra. `start_GUI` imports Qt only when
called. A missing PySide6 raises `ImportError` whose message says how to
install it. Other import errors are not rewritten. The console script is
`neurosetta.gui:start_GUI`.

Compatibility: `nr.start_GUI()` and `run_neuro_GUI` keep their names. Users
who installed from an old `pyproject.toml` still have PySide6. Users who
install without the extra no longer get it, which is the point.

Tests: `tests/test_gui/test_optional_gui.py`. A subprocess checks that
`import neurosetta` does not load `PySide6` even when the package is
installed in the `nr` environment. Another subprocess puts a failing
`PySide6` package first on `sys.path`.

### Architectural exceptions — partly worth changing

`utils/metrics/descriptors.py` imported `api` and `ops` because `describe()`
calls Tree and Forest methods. That orchestration is not a graph utility.

Fix: move the module to `analysis/descriptors.py`. Leave
`utils/metrics/descriptors.py` as a re-export. The architecture test
allowlists that one file for the `analysis` import and forbids new
`utils` → `api` / `ops` imports. `describe()` behaviour is unchanged.
`from neurosetta.utils.metrics import describe` still works.

`core/tree.py`, `core/tree_helpers.py`, and `core/synapses.py` import `ops`
inside methods (synapses, meshes, units, plotting). Moving the algorithms
into `core` would put scientific code in the data layer. Left in place and
documented in `docs/development/architecture.md` and in the test.

`ops` constructed `Tree_mesh` and `Forest_mesh`. Those classes are the public
values of `tree.mesh`. Replacing them with a core type would change
`type(tree.mesh)`. The imports stay, and `ops` → `api` is now forbidden
except for `tree_mesh.py`, `forest_meshes.py`, and `plotting/viewer.py`.

### Reduction wording — present, behaviour already correct

`is_reduced()` is true when there is no degree-2 vertex.
`metadata["isReduced"]` is a flag `reduce_tree` sets, and `update_reduced`
overwrites from the structural predicate. `get_edge_length` returns stored
`Path_length` (section cable) and uses `recalculate=True` for the chord.
No numeric change. Docstrings, the overview, and
`tests/test_tree_graphs/test_reduction_semantics.py` state the distinction.

### Sphinx `global_` — present

`strip_signature_backslash = True` makes Napoleon emit `global\_`, which
renders as `global_`. A custom `__signature__` on the Forest wrappers was
tried and removed: Sphinx reads default values from the function source, and
the wrapper's `__wrapped__` target made that fail. Calling convention is
unchanged. Tree-specific arguments are still keyword-only through
`**func_kwargs` and are listed in the docstring.

The duplicate `Synapses` attribute docs came from the class `Attributes`
section plus `:members:`. The section was removed. `columns` and
`mapping_meta` gained the docstrings that section had been carrying.

### Packaging — gaps, not a broken build

Hatchling, Python `>=3.11,<3.13`, and the `docs/data` → `example_data` force
include were already correct. `pint` was in `pyproject.toml` but not in
`environment.yml`. `ipykernel` was listed twice. PySide6 was mandatory.
No wheel-install test existed.

`environment.yml` stays the full development environment and now includes
`pint`. `environment-headless.yml` is the computational environment without
Qt, pytest, or Sphinx. CI jobs `headless` and `package` use it.

### README — out of date

It described morphology and a GUI, and it said the GUI was part of getting
started. It did not describe synapses, connectivity, `describe()`, or the
reduction distinction. Rewritten. The biological citation is unchanged. No
software DOI was added.

### Repository junk — already handled

`.history/` is gitignored and untracked. Python caches, `docs/_build/`, and
coverage outputs are gitignored. No pre-commit file to rename. None was
added.

### Serialization — undocumented, checks already present

`.nr` uses graph-tool and can unpickle graph properties.
`.nrw` checks schema version, SHA-256, and ZIP paths, and it refuses NumPy
object arrays. Checksums do not establish trust. Documented in
`docs/api/io.md` and in `load()`.

## Not changed

- Metric definitions, reduction algorithm, synapse cable math, connectivity
  deduplication.
- Version number. Still `0.1.0`.
- graph-tool, Hatchling, Tree/Forest model.
- vedo. It is used by meshes and plotting, not only by the GUI.

## Verification, after the edits

Commands were run in conda env `nr` (Python 3.11.11) unless noted.
`MPLBACKEND` was left to that environment. Headless checks set
`MPLBACKEND=Agg`.

| Check | Result |
| --- | --- |
| `python -m pytest -q --tb=line --no-cov -p no:cacheprovider` | 1100 passed in 20.07s |
| `ruff check src tests` and `ruff format --check src tests` | Passed, including `tests/test_gui/conftest.py`. |
| Headless `pytest tests/test_gui` (`nr-headless-check`, no PySide6) | 4 passed, 1 skipped (`test_gui_module_imports_when_pyside_present`). The four Qt-backed modules were not collected. |
| `python -m sphinx -b html docs /tmp/nr-docs-final` | Exit 0. No `ERROR:`. Four warnings, all notebook heading levels in `example_data.ipynb`. HTML renders the Forest parameter as **global_**. |
| `python -m build` into `/tmp/nr-dist` | `neurosetta-0.1.0.tar.gz` and `neurosetta-0.1.0-py3-none-any.whl`. Wheel contains `neurosetta/__init__.py` and `neurosetta/example_data/` (4 `*.nr`). |
| Wheel smoke in `nr` (PySide6 present) | Installed wheel, imported from `/tmp`, 4 `*.nr`, 2010 nodes, `describe` shape `(1, 78)`. Editable install was restored afterwards (`pip install -e . --no-deps`). |
| Wheel smoke without PySide6 | Env `nr-headless-check`, Python 3.11, cloned from `nr` then `pyside6` removed. `importlib.util.find_spec("PySide6")` is `None`. After installing the wheel with `--no-deps`, `tqdm` and `python-dateutil` were missing because the clone did not keep pip-installed packages. They were installed from conda-forge. Smoke from `/tmp`: import from `site-packages`, 4 `*.nr`, 2010 nodes, `describe` `(1, 78)`, `start_GUI()` raised `ImportError` containing `GUI dependencies are not installed`. |
| Python 3.12 | Not executed. `python3.12` on this machine has no graph-tool. A conda-forge dry-run for a 3.12 scientific stack solved. It was not installed. |
| GUI desktop workflows | Not executed. `start_GUI()` calls `sys.exit`. `neurosetta.gui.main` imports when PySide6 is installed (`test_optional_gui.py`). |
| GitHub Actions | Workflows were edited. They were not run on GitHub. |

`example_data_dir()` returns the `nr/` subdirectory. The package CI smoke
checks `*.nr` there, not `*.swc`.

The headless env was a local verification clone, not `environment-headless.yml`.
CI creates `nr-headless` from that file, which already lists `tqdm`.
