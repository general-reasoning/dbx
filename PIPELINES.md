# Pipelines

A **pipeline** names a tree of datablocks and the configuration it is built
with. You write it as a function that arranges the tree and returns its root,
the **entrypoint**. `@dbx.pipeline` turns that function into a `Pipeline`
class. How a project lays out its pipelines is in the
[defining-pipelines](.claude/skills/defining-pipelines/SKILL.md) skill.
Datablocks themselves are covered in [DATABLOCKS.md](DATABLOCKS.md).

## Quickstart

```python
# orchard.py -- Apples and Juice are datablocks, as in DATABLOCKS.md
import dbx
from orchard_datablocks import Apples, Juice


@dbx.pipeline                        # not journaled: a build asks, with journal=True
def juice(name, **ops):
    presets = {
        'orchard_small': dict(n=4, ratio=0.5, description='a few apples, half pressed: a smoke test'),
        'orchard_large': dict(n=400, ratio=0.25, description='the whole orchard, a quarter pressed'),
    }
    p = presets[name]
    dbx.describe_pipeline(p['description'])             # the pipeline's, not the datablocks'
    tag = dbx.entrypoint_tag(juice, name)               # 'orchard.juice:orchard_small'
    apples = Apples(spec={'n': p['n']}, tag=tag)
    return Juice(spec={'apples': apples, 'ratio': p['ratio']}, tag=tag, **ops)
```

```bash
dbx.pprint "orchard.juice('orchard_small')"                       # the pipeline: JuicePipeline
dbx.pprint "orchard.juice('orchard_small').entry.cite()"          # its tree
dbx.pprint "orchard.juice('orchard_large').entry.hash"            # a hash
dbx.pprint "orchard.juice('orchard_small', journal=True).entry.build_tree()"   # build it, journaled
dbx.pprint "orchard.juice('orchard_small').entry.read('juice')"   # 2.0

dbx.pprint "dbx.pipejournal()"                     # every journaled pipeline, newest first
dbx.pprint "dbx.pipejournal(journaled_entrypoints_only=True)"    # ... whose entrypoint has a journal entry
dbx.pprint "dbx.pipejournal(constructed_entrypoints_only=True, tag='orchard.juice')"   # ... or was built
```

## The name

The function's first argument, `name`, is a **readable stand-in for the
hash**: a short identifier that says which tree this is. Here it picks a
**preset**, a set of values for the tree's VARs. The pipeline's own VAR is
just that name, `JuicePipeline.VAR(name='orchard_small')`, so `juice(name)`
alone says what the tree is.

What a name means is up to you. `Pipeline` doesn't enforce it: a name is
just a VAR field, and dbx never checks it against presets. `@dbx.pipeline`
only treats a first argument called `name` specially, by appending it to the
tag. But other tools treat a name as **unique within its pipeline**:
- the tag `module.qualname:name` is what journal filters and hyp use to find
  a pipeline's runs and datablocks;
- hyp labels a pipeline point by that tag, and leaves out the `VAR.name` the
  tag already ends with.

So keep names unique among one pipeline's presets, and never give one name
to two different trees.

The datablocks hold the preset's values, not its name. Two presets with the
same values make the same datablocks, with the same hashes.

Other leading arguments and `var_*` keywords also become VAR fields
(`var_lr=` becomes `lr`). Any other keyword is an **op**: it is passed through
to the function, as `**ops`, and kept out of every hash.

The decorator also defines the class `<FnInCamelCase>Pipeline` (here
`JuicePipeline`) in the function's module, so a pipeline's quote evaluates
anywhere. Calls are cached per process by their arguments: the same call
returns the same pipeline.

## The entrypoint

`p.entry` (also `p.entrypoint`, `p.create()`) is the root of the tree.
`p.entrypath` is the root's path in the datalake, its `anchorkeypath`.
The pipeline stores nothing of its own: its one topic, `entrypoint`, is
synthetic. You build, read and ship the entrypoint:

```bash
dbx.pprint "orchard.juice('orchard_small', journal=True, n_workers=8).entry.build_tree()"
dbx.pprint "orchard.juice('orchard_small', journal=True).runner('<cluster>').build_tree()"   # on a cluster: CLUSTERS.md
```

## The tag

Every call is tagged `module.qualname:name`, here
`orchard.juice:orchard_small`. Use `dbx.entrypoint_tag(fn, name)` to give the
datablocks the same tag. Then one filter finds the pipeline, its datablocks,
and their journal entries and hyp points: `tag='orchard.juice'`, or just
`tag='orchard_small'`, since a tag filter matches by containment.

The function must not take a `tag` parameter of its own: the decorator
already passes the tag to the pipeline class. A tag is a label, not part of
the path, so tagging a datablock that is already built does not move it.

## The description

A tag names a pipeline; a **description** says what it is, in words. Give
each preset a `description` and say it with `dbx.describe_pipeline`, as
`juice` does. It is not a VAR field. It describes the pipeline only: the
entrypoint and the rest of the tree don't get it. A call may give its own,
`juice('orchard_small', description='...')`, which comes first; the function
never receives it. The pipeline's `create` entry records the description, in
its `description` column, and hyp shows it under the tag. Asking for
`p.description` creates the tree, as `p.entry` does: the function says it.

Every datablock takes `description=` too, `None` by default: operational,
like the tag -- out of the hash and the path -- and recorded in each journal
entry (`entry.description`). A datablock's description is its own, set
where it is constructed; a pipeline's preset never sets it.

## The session

- **`DBX_DATALAKE`** says where everything is built and journaled. Set it in
  your shell profile, never in code. A datalake on another host is an
  `ssh://` URL, with `DBX_STORAGE_OPTIONS` for its ssh config: see
  [JOURNALS.md](JOURNALS.md#quickstart) and [CLUSTERS.md](CLUSTERS.md).
- **Machine-specific paths** (data roots, checkpoints) come from the
  project's `env` module, which reads environment variables. Presets name
  `env.X`, never a literal path.
- **Run commands through `dbx.pprint` or `dbx.exec`.** Each command is then
  one **session**: everything it writes is recorded under that session. That
  includes the pipeline's `create` entry, the datablocks' builds, its workers'
  entries, and any cluster run it launches. `dbx.execjournal()` leads from
  the command to all of it.

## Journaled and constructed entrypoints

A journaled pipeline writes a `create` entry when something asks for its
tree, whether or not anything is then built. That entry records the
entrypath. The entrypoint's own journal then says how far it got:

| the entrypoint is | when its own journal has | `dbx.pipejournal(...)` | hyp |
|---|---|---|---|
| **journaled** | any build journal entry, whatever its event: a build begun, failed or finished, a note, a clear, a ship | `journaled_entrypoints_only=True` | `--pipelines-with-journaled-entrypoints-only` |
| **constructed** | `build:end`, `UNSAFE_redirect`, `UNSAFE_copy_from:END`, `update`, `touch` or `note` | `constructed_entrypoints_only=True` | the default; `--pipelines-all` shows every pipeline |

A pipeline whose entrypoint is not even journaled only had its tree computed.
Constructed does not mean *valid*: whether the data are there now is
`dblk.valid()`, which the journal cannot answer.
`extra_construction_events=('ckpt',)` also counts a still that checkpointed
without finishing. More in
[JOURNALS.md](JOURNALS.md#pipelines-journal).

## Journaling: asked for by the builds

Journaling is **off by default**: asking for a tree or a hash writes
nothing. Most calls do only that, and an entry is worth writing only for a
build you will look for again, in `dbx.pipejournal()` and hyp. So a build
asks for it with the op **`journal=True`**:

```bash
dbx.pprint "orchard.juice('orchard_small', journal=True).entry.build_tree()"
```

`journal=` is the pipeline's own: it never reaches the function, and it
leaves the hash, the tree and the entrypath unchanged.

`@dbx.pipeline(journal=True)` (or `JOURNAL = True` on a `Pipeline`
class) makes journaling the default for every call of that pipeline,
including every `.entry`, `.entrypath` and `.entry.hash`. A hash check or a
preset survey over such a pipeline must then pass `journal=False` to each
call, and run with `DBX_DATALAKE` on a scratch datalake to catch what still
writes: one unguarded survey wrote 60,000 `create` entries, which compaction
cannot drop, since each is a pipeline of its own. Leave the decorator's
default alone. See the
[surveying-pipelines](.claude/skills/surveying-pipelines/SKILL.md) skill.
