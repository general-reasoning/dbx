# datablocks

**Config-addressed, journaled data-experiment management for Python.**

[![PyPI](https://img.shields.io/pypi/v/datablocks)](https://pypi.org/project/datablocks/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

---

## Overview

`datablocks` (imported as `dbx`) is a framework for building reproducible data pipelines where every computation step is:

- **Config-addressed** — identified by a deterministic SHA-256 hash of its class name, configuration, and version.
- **Journaled** — every build writes a Parquet journal entry recording the full provenance (timestamp, git revision, config, hash).
- **Idempotent** — calling `build()` on an already-valid datablock is a no-op.
- **Storage-agnostic** — paths are resolved via [fsspec](https://filesystem-spec.readthedocs.io/), supporting local, S3, GCS, ADLS, and any other backend.

## Key Features

| Feature | Description |
|---|---|
| `Datablock` | Config-addressed unit of computation with topic-based output paths |
| `Datastack` | Orchestrates parallel builds of child Datablocks |
| `VAR` | Dataclass-based configuration schema with lazy evaluation and specline support |
| Journaling | Automatic Parquet-based provenance tracking for every build |
| `env()` | Relocatable environment variable references that stay symbolic in handles |
| Callable Executors | Pluggable parallelism: inline, threading, multiprocessing, Ray |
| Torch Executors | Device-aware executors that automatically move callables between CPU/GPU |
| Remote Execution | Ray-based remote `dbx` interpreter with transparent proxying |
| Slurm Integration | Launch Ray clusters on Slurm and execute pipelines remotely |

## Installation

```bash
pip install datablocks
```

With Ray support (for remote execution and `RayCallableExecutor`):

```bash
pip install datablocks[ray]
```

For development:

```bash
git clone https://github.com/dmitry-karpeyev/datablocks.git
cd datablocks
pip install -e ".[dev]"
```

## Quickstart

```python
import os, tempfile
from dataclasses import dataclass
import pandas as pd
from dbx import Datablock, write_frame, read_frame

class SampleDatablock(Datablock):
    """A minimal Datablock that generates a DataFrame."""

    TOPICFILES = {'output': 'data.parquet'}

    @dataclass
    class VAR(Datablock.VAR):
        n_rows: int = 10

    def __build__(self):
        df = pd.DataFrame({'x': range(self.var.n_rows)})
        write_frame(df, self.path('output', ensure_dirpath=True))
        return self

    def __read__(self, topic='output'):
        return read_frame(self.path(topic))

# Build and read
root = tempfile.mkdtemp()
os.environ['DBXGITREPO'] = ''  # skip git check for this example

dblk = SampleDatablock(url=root, spec=dict(n_rows=5))
dblk.build()
df = dblk.read('output')
print(df)
#    x
# 0  0
# 1  1
# 2  2
# 3  3
# 4  4
```

## Core Concepts

### Datablock

A `Datablock` is the unit of data: a class with `TOPICS` (its outputs), a
`VAR` (its configuration), `__build__` and `__read__`. What it is constructed
with is either identity -- its `spec`, which sets its hash and so its path --
or operation -- its `ops`, like `n_workers`, which change how it is built but
not what. See [DATABLOCKS.md](DATABLOCKS.md): writing one, `spec` vs `ops`,
where it is stored, `env()`, and `quote()` / `cite()`. A tree of datablocks is
named, configured by preset and journaled as a pipeline: see
[PIPELINES.md](PIPELINES.md).

### Datastack

A `Datastack` manages a collection of child Datablocks and builds them in parallel:

```python
class MyStack(Datastack):
    DATABLOCK = MyDatablock                  # the class its datablocks are (a Datatable's TABLET is its DATABLOCK)

    @dataclass
    class VAR(Datablock.VAR):
        n_items: int = 1000
        n_items_per_datablock: int = 100

    @property
    def n_datablocks(self):
        return math.ceil(self.var.n_items / self.var.n_items_per_datablock)

    def __datablock__(self, idx):
        return MyDatablock(url=self.root, spec=dict(idx=idx, ...))

stack = MyStack(url='/data', spec=dict(n_items=1000),
                parallelization='multithreading', n_workers=4)
stack.build()
```

See [DATASTACKS.md](DATASTACKS.md) for `__split__` / `__stack__`, shared state and multi-GPU.

### Datatablet & Datatable

`dbx.datatables` (needs the `torch` and `streaming` extras) adds a `Datablock` /
`Datastack` pair for datasets stored as parallel MDS streams — *slices* — that
can be zipped into one `torch.utils.data.Dataset` on demand:

```python
from dbx.datatables import Datatablet, Datatable            # or Datatablet, Datatable

class FrameTablet(Datatablet):
    SLICES = ('frames', 'annotations')
    def __build__(self):
        with self.slice_writers(COLUMNS) as writers: ...   # written in lockstep

class FrameTable(Datatable):
    TABLET = FrameTablet
    @property
    def n_tablets(self): return len(self.var.episodes)
    def __tablet__(self, idx): return super().__tablet__(idx, episode=self.var.episodes[idx])

table.build()
table.dataset('frames', 'annotations')   # zipped by index
table.dataset('annotations')             # annotations only — no image bytes fetched
table.datastream('frames')               # one slice, unzipped
table.data('annotations')                # every tablet's samples, concatenated
```

See [DATATABLES.md](DATATABLES.md), and [DATAPARTITION.md](DATAPARTITION.md) for
splitting a table into folds: partitions, parts and pieces.

### Data Terminology

Data in `Datatablet` / `Datatable` (and derived feature tables) follows a consistent structure:

- **Datapoints / Observations (`obs`)**: The individual atomic data items (e.g. single vectors, tiles, or frames).
- **Datapacks / Windows / Contexts / Sequences**: Datapoints are assembled into datapacks (also referred to as packs, windows, contexts, or sequences). A datapack can contain one or several datapoints. The length of the pack is fixed throughout the `Tablet` / `Table` by its `VAR` specification at build time. By default, single-datapoint packs are assumed (`pack_length = 1`).
- **Slices & Columns**: A datapoint is composed of columns organized into `SLICES`. Individual columns are addressed by `(slice, column)` pairs (for example `("features_final", "features_final")` or `("labels", "class_id")`).

### Callable Executors

Pluggable parallelism for any sequence of callables:

```python
from dbx import callable_executor

executor = callable_executor('multithreading', n_workers=8, tag='my-job')
results = executor.execute(list_of_callables)

# Available strategies: 'inline', 'multithreading', 'multiprocessing',
#   'ray', 'torch_multithreading', 'torch_multiprocessing'
```

### Journaling

Every `build()` writes journal entries (Parquet) recording the timestamp, git revision, config, and hash. Query them later:

```python
j = dblk.buildjournal()            # BuildJournalFrame (DataFrame subclass)
entry = j.get(0)               # BuildJournalEntry (Series subclass)
print(entry.hash, entry.anchor, entry.revision)
```

Datablocks don't choose where their journal entries go. Every entry is written
under the current `BuildJournal` session. To keep track of what a piece of code
wrote, open one around it:

```python
with BuildJournal() as dj:      # reads nothing; dj.session is fixed for its lifetime
    run_pipeline()             # every datablock it builds, however deep, and on dbx executors' workers
dj.written_entries()           # a reference to every entry written under dj.session
BuildJournal.read_refs(dj.written_entries())                # those entries, wherever they are filed now
BuildJournal.read('my.module.MyDatablock', event='build:end')   # read any anchor's journal
```

The innermost `with` wins. A `with` opened in the main thread is seen by every
thread; one opened in another thread is that thread's own. With none open,
entries go under `DEFAULT_BUILDJOURNAL`, one per process. Each `dbx.exec`
command runs inside its own scope, so all of its datablocks share one session. Its exec-journal row records that `session` and the
`buildjournal_entries` the command produced; `dbx.execjournal(iloc=0).buildjournal()`
reads them back as a `BuildJournalFrame`, `.constructed()` just the datablocks it
built, redirected or copied in (by anchor), and `.rerun()` runs the command again.

`dbx.buildjournal(anchor | cls | dblk)` reads a build journal and
`dbx.execjournal()` the exec journal; `dbx.journal()` picks one by whether it
is given an anchor.

Filter values are patterns: a substring, a regex (`id='^a6'`), or a glob
(`id='*a6*'`, `id='a6*'`).

See [JOURNALS.md](JOURNALS.md).

## CLI

The package installs several console entry points:

```bash
dbx 'module.function(arg1, arg2)'          # evaluate a dbx expression
dbx.exec 'module.function(arg1, arg2)'     # same as dbx
dbx.pprint 'module.function(arg1, arg2)'   # evaluate and pretty-print
dbx.slurm.exec 'module.function()'         # execute on a Slurm Ray cluster
```

For a datalake on another host or an Anyscale workspace, a Ray head on the
datalake's host, and Slurm, see [CLUSTERS.md](CLUSTERS.md).

The expression may be a sequence of statements separated by `;` (or newlines),
optionally ending in a `#` comment:

```bash
dbx.pprint "dblk = module.MyDatablock(spec={'x': 1}); dblk.build(); dblk.read()  # nightly refresh"
```

The statements share one namespace and the value of the last one is what is
printed. The comment is ignored when the command runs and recorded in the exec
journal's `comment` column, beside the string as it was typed:

```python
dbx.execjournal()[['exec', 'comment']]     # every dbx.exec/dbx.pprint invocation
dbx.execjournal(comment='nightly')         # ... filtered by what it was for
```

## hyp

dbx ships an app, `hyp`, as a package of its own: a datalake's pipelines --
or any texts -- embedded and laid out on the Poincaré disk, to navigate
hyperbolically and open.

```bash
DBX_DATALAKE=ssh://host/path/to/datalake hyp --journal            # its pipelines
DBX_DATALAKE=ssh://host/path/to/datalake hyp --journal pkg.Anchor # an anchor's datablocks
```

It installs with the `[hyp]` extra, which `[all]` -- and so `dbx.yml` --
includes. See [HYP.md](HYP.md).

## Running Tests

```bash
python -m pytest tests/ -x -q
```

### Pre-requisites for Remote Tests

Remote tests rely on **Ray**. If you are running tests in an environment with a git repository, the tests will fail if the repository has uncommitted changes (unless `DBXGITREPO` is unset).

## Environment Variables

Every one dbx reads is listed, with what it says, in `dbx.env.VARS`, and read there --
`dbx.env.DBX_RAY` is `$DBX_RAY` when it is accessed, or None.

| Variable | Description |
|---|---|
| `DBX_DATALAKE` | The datalake a datablock is stored in when not given `datalake=` |
| `DBX_STORAGE_OPTIONS` | fsspec options for every datalake path, `key=val;key=val`: see [CLUSTERS.md](CLUSTERS.md) |
| `DBX_GIT_REPO` | Path to the git repository for revision tracking |
| `DBX_USE_WORK_REPO` | `True`: run from a clone of the repos at HEAD (`False`: from the working tree) |
| `DBX_DIRTY_REPO_OK` | Set to skip the dirty-repo check |
| `DBX_DIRTY` | `True`: both of the above at once, `DBX_USE_WORK_REPO=False` and `DBX_DIRTY_REPO_OK=True`: run the working tree as it is |
| `DBX_LOG_INFO`, `DBX_LOG_DEBUG`, etc. | Control per-level log output |
| `DBX_LOG_SELECTION` | Comma-separated FQN list for `selected()` log filtering |
| `DBX_RAY` | The Ray cluster `dbx.remote` -- and `entry.originst()`, `dbx.gpu.run` -- connects to without `address=` or a `with dbx.Ray(...)`: `auto`, or an address |

## License

[MIT](LICENSE)
