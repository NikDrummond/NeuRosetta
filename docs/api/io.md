# I/O

## Which files to trust

SWC is text. A hostile file can be large or malformed. It does not execute
Python when NeuRosetta reads it.

Native ``.nr`` files are graph-tool archives. Graph properties can hold
pickled Python objects. Loading one unpickles those objects. Treat ``.nr``
as a trusted-file format. Do not load ``.nr`` files from sources you do not
trust. The extension does not make a file safe.

A workspace (``.nrw``) is a ZIP archive:

- ``manifest.json`` records the schema version (currently 1) and a SHA-256
  for each member.
- Tree members are ``.nr`` files, with the same pickle trust boundary as a
  standalone ``.nr``.
- Analysis results are JSON, non-object NumPy arrays (``allow_pickle=False``),
  or pandas tables. Object arrays and arbitrary pickles are rejected.
- Member names are checked for absolute paths and ``..`` traversal.

A matching checksum shows that the bytes match the manifest. It does not
show that the person who wrote the archive is trustworthy. Integrity checks
are not authentication.

```{eval-rst}
.. automodule:: neurosetta.io
   :members:
   :imported-members:
   :exclude-members: WorkspaceError, WorkspaceFormatError, WorkspaceIntegrityError, WorkspaceVersionError, save_workspace, load_workspace, inspect_workspace
```

## SWC

```{eval-rst}
.. automodule:: neurosetta.io.swc_utils
   :members:
```

## Native ``.nr``

```{eval-rst}
.. automodule:: neurosetta.io.nr_utils
   :members:
```

## Workspace ``.nrw``

Tutorial: {doc}`../tutorials/workspaces`.

```{eval-rst}
.. automodule:: neurosetta.io.workspace_utils
   :members: save_workspace, load_workspace, inspect_workspace
```

```{eval-rst}
.. automodule:: neurosetta.io.workspace_errors
   :members:
   :show-inheritance:
```

## Meshes

```{eval-rst}
.. automodule:: neurosetta.io.mesh_utils
   :members:
```

## Synapse tables

```{eval-rst}
.. automodule:: neurosetta.io.synapse_io
   :members:
```
