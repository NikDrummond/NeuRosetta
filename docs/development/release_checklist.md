# Release checklist

Do not tag or publish until the maintainer has walked this list. Nothing in
the repository publishes a release on its own.

Version in this tree is `0.1.0` (`pyproject.toml`, `neurosetta.__version__`,
`CITATION.cff`, `docs/conf.py`). Change those together when the version
changes. Do not bump the version only because packaging or documentation
changed.

## Tests and checks

From the development environment (`environment.yml`, name `nr`):

```bash
mamba activate nr
python -m pytest
ruff check src tests
ruff format --check src tests
cd docs && make html
```

The documentation build must not report `ERROR:`. Intersphinx failures caused
by the network are warnings. They are not a reason to suppress a real
docutils error.

Headless environment (`environment-headless.yml`), from a clean directory
after installing the built wheel rather than the source tree:

```bash
python -c "import importlib.util, neurosetta as nr; assert importlib.util.find_spec('PySide6') is None; forest = nr.load_example_data(); tree = forest[0]; assert tree.count_nodes() == nr.count_nodes(tree)"
```

## Scientific validation

`tests/test_validation/` passed in the same run as the rest of the suite.
Do not delete those tests to make a release green. If a number changes, the
reason belongs in `docs/development/publication_readiness.md` and the
changelog.

## Installation

- `python -m build` produces one sdist and one wheel.
- The wheel contains `neurosetta/example_data/` (the bundled skeletons).
- Installing that wheel, with the repository not on `PYTHONPATH`, imports,
  loads an example morphology, and computes a metric.
- graph-tool is present in the environment before that install. It is not on
  PyPI.
- Python 3.11 is the version pinned in both environment files. Python 3.12 is
  declared in `requires-python`. Record which of the two you actually ran.
- `.[gui]` or `mamba install -c conda-forge pyside6` provides
  `run_neuro_GUI`. Without it, `nr.start_GUI()` raises `ImportError` and names
  the install command.

## GUI, checked by hand

Automated tests do not open the window.

- `run_neuro_GUI` starts.
- Load an example morphology.
- The neuron is visible.
- Reroot works.
- Subtree selection works.

## Metadata

- `CITATION.cff` matches the version and does not invent a software DOI.
- The biological citation remains Drummond, Zhao, and Borst, PLOS
  Computational Biology 2026, https://doi.org/10.1371/journal.pcbi.1014657.
- `CHANGELOG.md` separates `Unreleased` from tagged releases.
- `LICENSE` is LGPL-3.0-only, matching `pyproject.toml`.
- `README.md` install commands match the environment files.

## Reproducibility

Record the environment you released from:

```bash
mamba list --export > environment-lock.txt
python -c "import neurosetta, sys; print(neurosetta.__version__, sys.version)"
git rev-parse HEAD
```

`environment-lock.txt` is a local record. Do not commit a machine-specific
lock unless you mean to. Install a tagged commit with:

```bash
mamba env create -f environment-headless.yml
mamba activate nr-headless
python -m pip install "neurosetta @ git+https://github.com/NikDrummond/NeuRosetta.git@<tag>"
```

That command still needs graph-tool from the conda environment. It does not
install the GUI. For a development checkout of that tag, clone the tag and
`python -m pip install -e .` inside the same environment.

## Archive

When the maintainer decides to mint a DOI, archive the tag with Zenodo
(GitHub–Zenodo integration, or a manual upload of the sdist and wheel).
Do not upload from this repository automatically. Do not write a DOI into
`CITATION.cff` until Zenodo has issued one.

After the tag exists:

```bash
git tag -a vX.Y.Z -m "NeuRosetta X.Y.Z"
git push origin vX.Y.Z
```

Push the tag only when the maintainer asks.
