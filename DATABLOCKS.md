# Datablocks

A `Datablock` is dbx's unit of data: a class that builds named outputs,
its *topics*, under a path it computes from what it is. Two datablocks with
the same class and the same configuration are the same datablock, wherever
and whenever they are constructed, so a build is done once and found again by
anyone who asks for it. A `Datastack` builds many datablocks in parallel:
see [DATASTACKS.md](DATASTACKS.md).

## Writing one

Subclass `Datablock` and give it:

- **`TOPICS`** -- its outputs, each a marker naming what is stored:
  `DATAFILE('features.parquet')`, `DATADIR(...)`, `DATASLICE(...)`, ...
- **`VAR`** -- a dataclass of its configuration fields, with defaults.
- **`__build__(self)`** -- writes each topic to `self.path(topic)`.
- **`__read__(self, topic)`** -- returns the data of the topic named.

```python
from dataclasses import dataclass
import pandas as pd
import dbx


class Features(dbx.Datablock):
    TOPICS = {'features': dbx.DATAFILE('features.parquet')}

    @dataclass
    class VAR(dbx.Datablock.VAR):
        n_rows: int = 3
        scale: float = 1.0

    def __build__(self):
        df = pd.DataFrame({'x': [i * self.var.scale for i in range(self.var.n_rows)]})
        df.to_parquet(self.path('features', ensure_dirpath=True))

    def __read__(self, topic):
        if topic == 'features':
            return pd.read_parquet(self.path('features'))
        return None


dblk = Features(datalake='/data', spec={'scale': 2.0}, n_workers=4)
dblk.build()                 # builds it, unless it is built already
dblk.read('features')        # the DataFrame
```

`spec` is the configuration, filled into `VAR`'s fields and read as
`dblk.var.scale`. `n_workers` is not a field: it is an op, below. The
[defining-pipelines](.claude/skills/defining-pipelines/SKILL.md) skill says
how a project lays out its datablocks and pipelines.

## Identity and operation: `spec` vs `ops`

Every argument a datablock is constructed with is one of two kinds, and
dbx keeps them apart everywhere -- in the hash, in the journal, in hyp:

```python
dblk.spec    # {'n_rows': 3, 'scale': 2.0}  -- identity: what it is
dblk.ops     # {'n_workers': 4}             -- operation: how it is built
```

| | **`spec`** -- identity | **`ops`** -- operation |
|---|---|---|
| Says | *what* data the datablock holds | *how* they are built: hardware, parallelism, logging |
| Declared in | the class's `VAR` dataclass; read as `dblk.var.scale` | `__init__` keywords `Datablock.__init__` does not declare, kept on the instance (`dblk.n_workers`) |
| Changes the hash, so the path | **yes** | no |
| Two datablocks that differ only in it | hold different data | are the same datablock, built differently |
| In the journal | the `spec` column (`entry.read('spec')`, `entry.pretty.spec`) | the `ops` column (`entry.read('ops')`, `entry.pretty.ops`) |
| `BuildJournalFrame.diff` mode | `signature`: the leaves of the spec (`spec.x`, `spec.up.spec.y`) | `ops` |
| Passed on by a pipeline | its `VAR` builds the tree's VARs | `Block(spec=..., **self.operational)` |

The test for which kind a setting is: if changing it should give you
different data, it is identity and goes in `VAR`; if the same data should
come out, just faster or on other hardware, it is an op. A batch size that
only changes speed is an op; one that changes training results is identity.

An op is declared by taking it as a keyword and handing it to
`Datablock.__init__`, which stores it on the datablock without touching the
hash:

```python
class MyBag(dbx.Datablock):
    def __init__(self, *args, device_batch_size: int = 64, device: str = "cuda", **kwargs):
        dbx.Datablock.__init__(self, *args, device_batch_size=device_batch_size, device=device, **kwargs)
```

Typical ops: `device`, `device_batch_size`, `n_gpus`, `n_workers`,
`parallelization`, `verbose`. Typical spec fields: sources (other
datablocks), model and data parameters.

## Where it is stored

Every datablock maps to a fixed directory:

```
{datalake}/{anchor}/{key}/{topic}/{file}
/data/myproj.features.Features/4d57c084/features/features.parquet
```

- **datalake** -- the storage root, a local path or an fsspec URL
  (`ssh://`, `gs://`, `abfss://`): `datalake=`, else `DBX_DATALAKE`.
- **anchor** -- the class's full name, unless the class sets `ANCHOR`.
- **key** -- from the hash and `VERSION`, as `keyby` says (by default the
  version and a short hash). The tag stays out of it unless `keyby` names it.
- **topic**, **file** -- the topic's directory, and the file its marker names.

## The other names

| Name | What it is | In the hash? |
|---|---|---|
| `VAR` | the dataclass declaring a class's spec fields, with defaults | its fields are |
| `var` | the instance's spec as that dataclass, defaults filled in | -- |
| `VERSION` | a class's version, bumped when what it builds changes without its spec changing | yes |
| `TOPICS` | the outputs a class declares | yes |
| `hash` | the sha256 of the type string: class, spec, `VERSION`, `TOPICS` | -- |
| `signature` | the spec's leaves, as a readable string; what a `signature` diff compares | -- |
| `tag` | a human label (`.set(tag='TRAIN')`, or a pipeline's `module.qualname:name`); kept in the journal, out of the path unless `keyby` names it | no |
| `description` | what the datablock is, in words (`description='...'`); kept in the journal and shown by hyp under the tag, out of the path, and out of `quote()` while `None` | no |
| `anchor`, `key` | the path, above | the key is from it |
| `env` | the environment the build ran in, recorded beside spec and ops | no |

**Old names.** Before the rename, the journal called ops `kwargs`; an older
entry's `kwargs` column is read as `ops`, and `Datablock.kwargs` is gone.
Entries from before November 2026 may also record a `dfn`, the full
definition with every parameter; dbx no longer writes one, as the quote, spec
and ops say all it did.

## Configuration across machines: `env()`

A path or setting that differs per machine is given by environment variable,
symbolically, so the datablock stays the same datablock everywhere:

```python
from dbx import env

dblk = Features(datalake=env('DATA_ROOT'), spec={'input_path': env('INPUT_DIR')})
# the datablock holds "$dbx.getenv('INPUT_DIR')", not the path it resolves to
```

Such a *specline* stays the line wherever it is configured -- in the spec or
as a `VAR` default -- in the datablock's hash, its `quote()` and its
`cite()`: the same configuration has the same hash on every machine.
`dblk.var.input_path` is what it resolves to here.

## As text: `quote()` and `cite()`

Two renderings of a datablock as text, with different jobs and one shared
guarantee:

- **`cite()` shows its identity at a glance.** Every nested datablock is
  expanded in place, indented, however deep; every `VAR` field is shown,
  defaults included; ops are left out, as they do not affect identity.
- **`quote()` remakes it exactly as it runs.** It is the evaluable specline
  that makes the datablock again, its ops and all, with nested datablocks
  written compactly.
- **Both make the same datablock wherever they are evaluated.**
  `dbx.eval(x.quote()).hash == dbx.eval(x.cite()).hash == x.hash`, and a
  specline such as `$dbx.getenv('ROOT')` stays the line, never what it
  resolved to on the machine that rendered it.

```python
x.cite()
# $pkg.Model(
#     spec={
#         'data': $pkg.Data(
#             spec={
#                 'root': "$dbx.getenv('ROOT')",
#             },
#             tag=None,
#         ),
#         'lr': 0.1,
#     },
#     tag='TRAIN',
# )
x.quote()
# "$pkg.Model(spec={'data': pkg.Data(spec={'root': dbx.getenv('ROOT')}, ...), 'lr': 0.1}, tag='TRAIN', n_workers=4, ...)"
```

## See also

- [PIPELINES.md](PIPELINES.md) -- trees of datablocks, named and journaled.
- [DATASTACKS.md](DATASTACKS.md) -- many datablocks built in parallel.
- [DATATABLES.md](DATATABLES.md) -- datasets as parallel streams, and
  [DATAPARTITION.md](DATAPARTITION.md) for splitting them.
- [JOURNALS.md](JOURNALS.md) -- what every build records, and reading it back.
- [SHIPPING.md](SHIPPING.md), [CLUSTERS.md](CLUSTERS.md) -- moving datablocks
  between machines, and building them on clusters.
