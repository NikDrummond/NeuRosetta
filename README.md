# NeuRosetta

[![Tests](https://github.com/NikDrummond/NeuRosetta/actions/workflows/tests.yml/badge.svg)](https://github.com/NikDrummond/NeuRosetta/actions/workflows/tests.yml)
[![Lint](https://github.com/NikDrummond/NeuRosetta/actions/workflows/lint.yml/badge.svg)](https://github.com/NikDrummond/NeuRosetta/actions/workflows/lint.yml)
[![Docs](https://github.com/NikDrummond/NeuRosetta/actions/workflows/docs.yml/badge.svg)](https://nikdrummond.github.io/NeuRosetta/)
[![Python](https://img.shields.io/badge/python-3.11%20|%203.12-blue)](https://www.python.org/)
[![License: LGPL v3](https://img.shields.io/badge/License-LGPLv3-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)

NeuRosetta is an open-source Python library for neuronal morphology and
connectivity analysis. It represents neurons as directed trees, computes
morphological measurements, maps synapses onto those trees, and builds
forest-level connectivity from the mapped synapses.

**Documentation:** [https://nikdrummond.github.io/NeuRosetta/](https://nikdrummond.github.io/NeuRosetta/)

The package is under active development (version 0.1.0). It is not yet
published on PyPI or conda-forge.

## Key capabilities

- **Tree and Forest** representations of neuronal skeletons, with a functional
  API and matching methods (`tree.count_nodes()` and `nr.count_nodes(tree)`).
- **Morphological metrics**, with domain, level, and invariance metadata.
  `nr.describe()` builds a table from the registered metrics.
- **Graph edits**: rerooting, subtree extraction, and reduction. Reduction
  keeps section cable on `Path_length`. That cable is not the Euclidean chord
  between the surviving nodes. `tree.is_reduced()` reports the absence of
  degree-2 vertices. `metadata["isReduced"]` records reduction state. They
  are not the same fact.
- **Synapse mapping** onto edges, and forest connectivity tables and graphs.
- **Meshes and neuropils**, including point-to-surface distances.
- **2D and 3D visualisation** with matplotlib and vedo. These do not require
  the desktop GUI.
- **Workspace archives** (`.nrw`) for a forest plus registered results.
- **Optional desktop GUI** (PySide6) for inspection, rerooting, and subtree
  selection.

## Installation

Supported Python versions are 3.11 and 3.12.

[graph-tool](https://graph-tool.skewed.de/) is required and is distributed on
conda-forge, not on PyPI. `pip install neurosetta` does not install it.

Install [Miniforge](https://github.com/conda-forge/miniforge) (includes
`mamba`) or [Miniconda](https://docs.anaconda.com/miniconda/).

### Headless computational install

No Qt. Enough for metrics, synapses, connectivity, and file I/O.

```bash
mamba env create -f environment-headless.yml
mamba activate nr-headless
python -m pip install -e .
```

### GUI-enabled install

```bash
mamba env create -f environment.yml
mamba activate nr
```

`environment.yml` is the development environment: runtime dependencies,
PySide6, tests, and the documentation tools. The editable install is included.

To add only the GUI extra to an existing computational environment:

```bash
mamba install -c conda-forge pyside6
```

Use the conda-forge PySide6 build on Linux. The PyPI wheel does not install
the system X11 cursor library.

### Development install

```bash
git clone https://github.com/NikDrummond/NeuRosetta.git
cd NeuRosetta
mamba env create -f environment.yml
mamba activate nr
```

If the conda dependencies are already installed:

```bash
python -m pip install -e ".[dev,docs]"
```

Add `gui` to the extras if PySide6 is not already in the environment.

## Quick start

```python
import neurosetta as nr

forest = nr.load_example_data()
tree = forest[0]
print(tree.ID, tree.count_nodes(), nr.count_nodes(tree))
```

Example skeletons are from the FlyWire reconstruction of the adult *Drosophila*
brain. See the documentation for attribution.

## Documentation

Full documentation: [https://nikdrummond.github.io/NeuRosetta/](https://nikdrummond.github.io/NeuRosetta/)

Build it locally from a development install:

```bash
cd docs
make html
```

## Development

From the repository root, with the `nr` environment active:

```bash
python -m pytest
ruff check src tests
ruff format --check src tests
```

Issues: [https://github.com/NikDrummond/NeuRosetta/issues](https://github.com/NikDrummond/NeuRosetta/issues)

Layer rules are in the
[architecture guide](https://nikdrummond.github.io/NeuRosetta/development/architecture.html).

## Citation

If you use NeuRosetta, cite the paper that introduced it:

Drummond N, Zhao A, Borst A (2026) Population morphology implies a common
developmental blueprint for Drosophila motion detectors. PLOS Computational
Biology 22(8): e1014657. https://doi.org/10.1371/journal.pcbi.1014657

That paper is a biological study. A separate software paper and a software
DOI do not exist yet. Do not invent one. Until they do, also cite the
repository:

https://github.com/NikDrummond/NeuRosetta

`CITATION.cff` records the same information.

## License

NeuRosetta is licensed under the GNU Lesser General Public License v3.0 only
(LGPL-3.0-only). See `LICENSE`.

## Example data

The bundled skeletons are from FlyWire and the associated publications:

1. Dorkenwald et al., 2024. Neuronal wiring diagram of an adult brain.
   https://doi.org/10.1038/s41586-024-07558-y
2. Schlegel et al., 2024. Whole-brain annotation and multi-connectome cell
   typing of *Drosophila*. https://doi.org/10.1038/s41586-024-07686-5
3. Zheng et al., 2018. A Complete Electron Microscopy Volume of the Brain of
   Adult *Drosophila melanogaster*. https://doi.org/10.1016/j.cell.2018.06.019
