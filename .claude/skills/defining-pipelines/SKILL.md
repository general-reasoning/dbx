---
name: defining-pipelines
description: How a project defines its dbx pipelines and implements their Datablocks - one XXXPipeline(dbx.Pipeline) class plus one xxx(name, **ops) function per pipeline, presets keyed by name feeding a flat XXXPipeline.VAR, @dbx.pipeline on the entrypoint function, one qualified tag module.qualname:name shared by the pipeline and its datablocks (dbx.entrypoint_tag), preset names prefixed with what they are built over, a description on every preset (dbx.describe_pipeline, the pipeline's alone, shown by hyp), the tree's VARs built from the pipeline VAR only, every VAR and TOPICS spelled out in its own class (VAR subclasses Pipeline.VAR or Datablock.VAR directly, every field written), **ops reserved for runtime behavior and handed on with self.operational, imports from dbx only, machine-specific defaults in the project's env module, no datalake handling in code, __build__ resuming topic by topic (every topic checked before it is built), and __read__ returning the data of one explicitly named topic (no default, no fallthrough, never a path, None when nothing sensible to read). Load when writing or reviewing a project's pipelines or Datablocks, adding a preset, or deciding whether a setting is identity (VAR) or operational (ops).
---

# Defining pipelines

A pipeline names a tree of Datablocks and the configuration it is built with.
Each pipeline is **two definitions**, side by side in the project's
`pipelines.py`:

1. **`XXXPipeline(dbx.Pipeline)`**: its `VAR` is the whole configuration of
   the tree, and its `__create__` builds the tree from that VAR and returns
   the root, which is the *entrypoint*.
2. **`xxx(name, **ops)`**: a function that holds the named **presets** and
   returns an `XXXPipeline`. For example, `sc_representation()` returns an `SCRepresentationPipeline`.

The Datablock classes the pipelines build live in the project's
`datablocks.py`, which `pipelines.py` imports from. `pipelines.py` holds only
the pipeline classes, their functions and preset helpers.
- A datablock's lake directory is named by its class's `module.Name`
  (`sctx.datablocks.SCScenery/<hash>`). So moving or renaming a Datablock
  class moves its datablocks, even when the hash stays the same. Don't move the
  lake's directories, and **don't touch anchoring**: no `ANCHOR` on a class,
  no `anchor=` on a datablock. Reach the old builds with a specialization pointing
  at the old anchor, declared in `pipelines.py` and passed as
  `SPECIALIZATIONS=` where `__create__` constructs the datablock:

  ```python
  SCENERY_SPECIALIZATIONS = [
      Datablock.Specialization(spec={}, topics=SAME, anchor='sctx.pipelines.SCScenery',
                               note="SCScenery moved from sctx.pipelines to sctx.datablocks unchanged"),
  ]
  ```

  The full chain -- specialize, fix dbx for a generic miss, redirect manually
  for a corner case, and who decides -- is the skill `reaching-existing-builds`.

```python
from dataclasses import dataclass

from dbx import Pipeline

from sctx import env
from sctx.datablocks import SCRepresentation, SCScenery


class SCRepresentationPipeline(Pipeline):
    """querious-v2 SR over a scenery: an SCRepresentation rooted on the SCScenery it takes as input."""

    @dataclass
    class VAR(Pipeline.VAR):
        # SCScenery
        dataroot: str = env.SCENES_DATAROOT
        splits: tuple = ('val',)
        # SCRepresentation
        split: str = 'val'
        checkpoint: str = None

    def __create__(self):
        v = self.var
        scenery = SCScenery(spec={'dataroot': v.dataroot, 'splits': v.splits}, tag=self.tag)
        return SCRepresentation(spec={'scenery': scenery, 'split': v.split, 'checkpoint': v.checkpoint},
                     tag=self.tag, **self.operational)


"""
dbx.pprint "sctx.pipelines.sc_representation('nuscenes_08-14-2026_stage3_val')"
dbx.pprint "sctx.pipelines.sc_representation('nuscenes_08-14-2026_stage3_val').entry.cite()"
dbx.pprint "sctx.pipelines.sc_representation('nuscenes_08-14-2026_stage3_val_smoke', journal=True).entry.build_tree()"
dbx.pprint "sctx.pipelines.sc_representation('nuscenes_08-14-2026_stage3_val', journal=True, n_gpus=2).entry.build_tree()"
"""
def sc_representation(name, **ops) -> SCRepresentationPipeline:
    val_scenery = dict(dataroot=env.SCENES_DATAROOT, splits=('val',))
    stage3 = dict(checkpoint='checkpoints/stage3.pt')
    presets = {
        'nuscenes_08-14-2026_stage3_val': dict(**val_scenery, **stage3, split='val',
                                               description='Stage-3 SR over the nuScenes val split'),
        'nuscenes_08-14-2026_stage3_val_smoke': dict(**val_scenery, **stage3, split='val', max_scenes=2,
                                                     description='the same, over 2 scenes: a smoke test'),
    }
    preset = dict(_preset_(presets, name))
    description = preset.pop('description')    # not a VAR field
    # This explicit form constructs the pipeline itself, so the description goes to it directly; under
    # @dbx.pipeline the pipeline exists before the function runs, and the function calls describe_pipeline.
    return SCRepresentationPipeline(spec=preset, tag=f"{__name__}.sc_representation:{name}",
                                    description=description, **ops)
```

## The rules

- **`name` is a short, unique tag for a set of VARs.** The VARs define the
  pipeline, the pipeline defines the Datablock tree, and `.entry` is the
  tree's root. So `xxx(name)` alone identifies the whole tree;
  `xxx(name, **ops)` adds how to build it.
- **The entrypoint examples: one `"""` block directly above each pipeline
  function.** "The entrypoint examples" (of `xxx()`) means this block, and an
  example in it is a `dbx.pprint "pkg.pipelines.xxx(name, ...)"` line unless
  explicitly said otherwise. It covers the presets and the common calls: the
  pipeline itself, `.entry.cite()`, `.entry.build_tree()` (with the ops you'd
  actually use), and `.entry.read(topic)`. Each line should run as written from
  a shell.
  - **A run worth repeating gets its own example, as run**: one per model,
    dataset or preset, with the ops and runner arguments it was built with
    (its build journal records them), not one line and a comment naming the
    others.
  - **Layout:** a blank line before each new group (a model, a dataset), its
    comment one short line, the model first (`# Cosmos3-Nano, hard nuPlan set,
    as run`); shell variables (`Q="..."`) name a pipeline once for the lines
    that follow.
  - **No references to the CHANGELOG** (or other status documents): the
    examples say what a run is, not where its results were written up.
  - **No lake paths or hashes.** Name every datablock by its preset and take
    its paths from it -- `dblk.path(topic)`, `dblk.anchorkeypath` -- never a
    `/mnt/.../datalake/<class>/version=N/<hash>` written out: a hash moves
    with any VAR or VERSION, and the example then points at the wrong build,
    or none. E.g. a redirection to a sibling's data:
    `...UNSAFE_redirect(paths={t: <sibling>.entry.path(t) for t in (...)}, ...)`.
- **The pipeline VAR, and only it, defines the tree's VARs.** Every value that
  reaches a datablock's `spec` in `__create__` comes from `self.var`. Don't read
  the environment, module globals, files or `ops` there. A pipeline is then
  reproduced exactly by its own quote, which is what the `PipeJournal` records.
- **The pipeline VAR is flat: one field per VAR of the tree.** Each preset of
  `sc_representation` is one set of VARs. Some define the upstream `SCScenery.VAR`, the
  rest the `SCRepresentation.VAR`, and `SCRepresentation.VAR` takes the upstream `SCScenery` as an
  input VAR. A value that two datablocks share is one field, passed to both. Group
  the fields by the datablock they feed, with a comment per group.
  - Don't hold a preset *name*, or another pipeline, in a VAR. The VAR holds
    the values themselves.
- **Presets live inside the function**, as a dict keyed by `name`; each value
  is a dict that becomes `XXXPipeline.VAR`.
  - Presets that share a datablock's VARs build them from one local dict
    (`val_scenery` above) and splat it into each preset.
  - An unknown name should fail by listing the presets that exist.
- **`**ops` is runtime behavior only**: parallelization, `n_workers`,
  `n_devices`/`n_gpus`, batch sizes that don't change results, verbosity.
  - These settings change how the tree is built, never what it is. Changing
    one must not change any datablock's hash.
  - The function passes `ops` to the pipeline, and `__create__` hands them on
    with `**self.operational`, only to the datablocks that use them.
    `dbx.Pipeline.operational` is the pipeline's undeclared keyword
    arguments.
  - Every keyword argument a Datablock doesn't declare stays out of its hash,
    kept as a parameter and shown in its `quote()`. The datablock reads it in
    `__build__` as `getattr(self, 'n_gpus', <default>)`, and passes it on to
    whatever does the work, e.g. the code that makes the Ray call. That code
    takes these as arguments and has no defaults of its own hidden elsewhere.
- **Identity or operational?** If changing the setting could change any
  output byte, apart from nondeterministic numerics, it belongs in the VAR.
  Otherwise it's an op. When unsure, put it in the VAR: a hash that moves too
  often costs a rebuild, while a hash that should have moved but didn't
  silently serves stale data.
  - Identify inputs by content where their path could be reused for
    different content: e.g. a checkpoint's `checkpoint_sha256` as a VAR,
    checked in `__build__`.
  - Give a datablock a `VERSION` and bump it when the code that writes its output
    changes what it writes, and with every structural change to its VAR -- a
    field added, removed, renamed or retyped -- together with the specialization
    that adopts the old builds: see the skill versioning-datablocks.
- **Tags: one qualified tag per preset, never the bare preset `name`.**
  Several projects write to one journal, and a bare
  `'nuscenes_08-14-2026_stage3_val'` says neither which project nor which
  pipeline. The pipeline and its datablocks carry the same tag,
  `<module>.<function>:<name>`, e.g.
  `sctx.pipelines.sc_representation:nuscenes_08-14-2026_stage3_val`. A tag of
  the function alone would conflate all of its presets.
  - `@dbx.pipeline` tags the pipeline so when the function's first argument
    is `name` (see below).
  - The function tags the datablocks it constructs, the root and those upstream
    of it, with `dbx.entrypoint_tag(fn, name)`, the same string.
- **Preset names say what they are built over.** Prefix a preset with the
  presets or the dataset upstream of it (`nuscenes_08-14-2026_stage3_val`, not
  `stage3_val`), so that the same model over another scenery doesn't take the
  same name. Renaming a preset moves nothing: the name only selects values, and
  datablocks are keyed by class, version and hash.

  A tag filter matches by containment, so `tag='nuscenes_08-14-2026_stage3_val'` still finds
  them. A tag is only a label: tagging a datablock that is already built doesn't
  move it or change its hash.
- **Every preset has a `description`.** A sentence or two saying what the preset
  is for and what sets it apart from its neighbours -- the tag names it, the
  description explains it. The function takes it out of the preset (it is not a
  VAR field) and says it with `dbx.describe_pipeline(description)` -- or, in the
  explicit form, where the function constructs the pipeline itself, passes it as
  the pipeline's `description=`. It is the pipeline's alone: its `create` entry
  records it and hyp shows it under the tag. Never pass the preset's description
  to the entrypoint or any datablock of the tree: a datablock's `description=` is
  its own, for what that datablock is, and one datablock may serve many presets.
  A call may override the pipeline's, `sc_x(name, description='...')`; the
  function never receives that one. (dbx 2026-12-07 and later.)
  - **Composed presets.** Where presets are built from shared parts
    (`dict(**recordings, **clips, **model)`), give a `description` to at most one
    part -- or to none, composing it from the parts' fields in a helper -- so
    the parts' dicts don't collide on the key. Call `describe_pipeline` once per
    entrypoint, in the entrypoint itself: the last call during a pipeline's
    creation wins, so a helper that also calls it overrides the entrypoint's.
    A pipeline nested in the tree (`g(...).entry`) describes itself, and leaves
    the outer one's description alone.
- **Journal the builds, not the class.** Leave `JOURNAL` off, as it is by
  default, and pass the op `journal=True` where a pipeline is built to be
  looked up again: `sc_representation(name, journal=True).entry.build_tree()`.
  A class that journals writes a `create` entry on every `.entry` and
  `.entry.hash`, and asking for trees and hashes is far commoner than
  building them.

## Imports, environment and the datalake

- **Import from `dbx`, the single point of import:**
  `from dbx import DATADIR, DATAFILE, Datablock, Pipeline`, not
  `from dbx.datablocks import ...`. `dbx` re-exports everything, and project
  code shouldn't depend on which dbx module defines a name.
- **Machine-specific defaults live in the project's `env` module** (e.g.
  `sctx/env.py`): module-level names, each read from the environment
  variable of the same name, with a default when it isn't set:

  ```python
  SCENES_DATAROOT = os.environ.get('SCENES_DATAROOT', '/mnt/.../nuscenes')
  ```

  Presets and VAR defaults name `env.SCENES_DATAROOT`, never a literal path.
  Processes started elsewhere (Ray workers) don't inherit this environment,
  so the launcher forwards the `env` module's resolved values to them, once
  (e.g. as Ray `runtime_env` `env_vars`). Never prefix individual commands
  with `VAR=...`.
  No other module computes paths from `__file__`, the home directory or
  another root. That keeps the code relocatable: moving it, or running on
  another machine, means setting an environment variable, not editing code.
- **Don't handle the datalake in code.** Every datablock resolves `DBX_DATALAKE`
  itself; don't pass `datalake=` or read the variable. It is the user's to
  set, in their shell profile; never set, export or override it for them
  (not in a venv's `activate`, not in a script). If it isn't set, dbx
  files exec journals under `./dbx` in the current directory, and that
  directory then shadows the `dbx` package for `python -c` run from there.
- **A dependency that isn't a package** (a research checkout that imports its
  own modules by bare name) is isolated in one module of the project that
  puts it on `sys.path` (e.g. `sctx.qv2`). Its location comes from the
  `env` module, and everything that uses the dependency imports that module
  first. Import it inside `__build__` when it is heavy, so building a tree
  doesn't import it.
- **The project is a package**, with a `pyproject.toml` whose dependencies
  come from its `requirements.txt`, installed with `pip install -e .` into
  the env that runs it. Commands run as `python -m pkg.module`, not by script
  path.

## Implementing `__build__`: resume topic by topic

dbx skips a whole datablock that is already valid, but not the topics inside one.
A build that died part way leaves some topics written and others not, so
`__build__` must handle that itself:

- **Build the topics in dependency order**: a topic after the topics it reads.
- **Check each topic's validity before building it, and skip it when it is
  valid.** Every topic, with no exceptions. Use `self.valid_topic(t)` for a
  file topic. A directory topic exists as soon as its first item is written,
  so `valid_topic` alone says nothing there: check that every item it should
  hold is present (every expected file, one per split or per scene).
- **Use `self.path(topic)` for every topic.** It returns the file for a
  `DATAFILE` and the directory for a `DATADIR`, and `ensure_dirpath=True`
  creates what is needed for writing. Don't switch to `dirpath()` by topic
  type.
- **Call Python steps as Python, never through a shell.** A step written in
  Python is a function the datablock calls, on remote workers too (a Ray task
  calling the function in the project's interpreter, through
  `runtime_env={'py_executable': sys.executable}`). Running it as a
  subprocess command loses its exceptions, tracebacks and return values,
  and leaves only an exit code. A script's CLI is a thin `main()` around the
  function.
- **Write each item atomically** (to `x.tmp`, then `os.replace`), so an item
  that exists is complete and the check above can trust it.
- **Write a summary topic last** (e.g. `config`, with the resolved settings and
  counts). Then the datablock is valid only once everything before it is.
- **Bracket each long step with `self.log.section(...)`**, so the log shows
  which step a failed build died in.
- **Imports go at module level, all of them.** A project's own modules, and
  the packages it depends on (torch, ray, a module that puts a checkout on
  `sys.path`), are imported at the top, even when only `__build__` uses them.
  The python-style exceptions (a circular import, a genuinely optional
  dependency) are rare in project code. "Only the build needs it" is not one
  of them.

## Implementing `__read__`: the data, one topic at a time

```python
def __read__(self, topic):
    if topic == 'config':
        return dbx.read_yaml(self.path('config'))
    if topic == 'sr':
        return {p.stem: dict(np.load(p)) for p in self._scene_files_()}
    if topic == 'viz':
        return None
    raise ValueError(f"{type(self).__name__} has no topic {topic!r}")
```

- **No default topic.** `__read__(self, topic)`: a reader always names the
  topic.
- **One explicit branch per topic, and no fallthrough.** A final `return`
  shared by several topics makes it hard to tell which topic a call reads.
  End with a `raise` for a name that isn't a topic.
- **Return the data, never its path.** `read('cache')` returns what the cache
  holds, not the directory. Paths are `path(topic)` and `dirpath(topic)`.
- **Return `None` when there is nothing to read, or reading makes no sense**
  (videos meant to be watched, a marker file).
- **Read it even when it is large.** Whether something is too big to load is
  the caller's call. Say so in the topic's `doc=`, e.g.
  `DATADIR(doc='~7 MB per scene, and read() loads every scene')`.

## Say what each topic holds

Declare the shape of a topic, not only where it is, and say in words what it
holds -- a reader then knows the data from `dblk.pretty.topics(doc=True)`, or a
journal entry's, without opening a file or reading `__build__`:

```python
TOPICS = {
    'config': DATADICT('config.yaml',
                       n_scenes='int',
                       cameras='list',
                       doc='what the build resolved'),
    'scenes': DATAFRAME('scenes.parquet',
                        split='str',
                        scene_name='str',
                        doc='one row per scene'),
    'sr': DATADIR({'{split}': DATAFILE('{scene}.npz', doc='one scene of SR')},
                  over={'split': VAR.splits, 'scene': 'the scenes of the split'},
                  doc='the scenes, by split'),
    'logs': DATADIR,
}
```

- **Spell TOPICS out, in the class body, every time**: they are the datablock's
  self-documentation, read where the class is read. Never build them in a
  helper -- `TOPICS = _topics_(VAR.logs)` -- even when two classes differ only
  in an `over=` binding: write both out in full. Repetition is the price of
  each class saying what it holds on its own page. (An instance-dependent
  declaration is a `forward_property`, and still spells out its class value.)
- **No side definitions inside a declaration either**: no module constant for
  a topic's marker (`_PLOTS_INDEX_`) or for a nested schema (`log=_PLANNER_`).
  The journal and hyp render the expanded marker, but the source must read on
  its own: a reader learns what a topic holds where the topic is declared,
  without jumping to another definition. Two classes holding the same index
  each write it out. Spell a nested DATADICT's keys out in place to their
  leaves (`scores=dict(mean='float', median='float')`); when the same shape
  repeats under keys that are data -- planners, commands -- write it once in
  place with a comprehension over those keys, the keys named in it:
  `**{planner: {group: dict(n='int', ...) for group in ('all', 'TURN LEFT')}
  for planner in ('log', 'mpc')}` (sctx SCVPlanOpenLoop `summary`, 2026-12-17).
- **A doc names every key or column, one per line**: where its keys are not
  documented in place (next rule), `doc=` of a DATADICT or DATAFRAME says what
  each key or column is -- its meaning, units, signs,
  allowed values, null -- one item per `\n`-ended line, not a paragraph
  ("recording, end, why it was chosen" says nothing about `why`). A column
  holding strings of set forms lists the forms. A count is `n_<things>`
  (naming-counts), never the bare plural (`clips='int'`).
- **Document a key where it is declared**: a DATADICT key, at any depth, or a
  DATAFRAME column whose name does not speak for itself gets its doc on the key,
  `n=Annotated['int', dbx.Doc("the group's clips")]`; a nested key the same
  way, `de_5s=Annotated[dict(mean='float', median='float'), dbx.Doc("distance
  from LOG at 5 s, metres")]` -- `dbx.Annotated`, which takes a nested dict as
  typing's does not -- and inside a comprehension too. Like `doc=` it reaches no
  identity, is journaled with the TOPICS and shown by hyp under its docs
  toggle. The marker's `doc=` then says what the file is as a whole, and
  leaves out what the keys' docs say. A key whose name says it all needs none.
- **Nested types spell the shape**, in a DATADICT key or a DATAFRAME column
  (a JSON-lines table of structs): a struct `dict(...)`, a list of them
  `[dict(...)]`, one that may be absent or null `dbx.Nullable[...]`, a dict
  whose keys are data `dbx.Map['float']` or `dbx.Map[dict(...)]`; an array or
  a list of scalars stays a dtype string, `'float[50,3]'`, `'list[str]'`. The
  shape is identity: declaring or changing it re-keys (bump VERSION).
- **Spell VAR out too, every field, in every class**: a pipeline's VAR
  subclasses `Pipeline.VAR`, a datablock's `Datablock.VAR`, and lists every
  field it has -- never `class VAR(OtherPipeline.VAR): pass`, nor another
  class's VAR extended by a few fields. A reader learns what a pipeline is
  configured by, or what a datablock's identity is made of, from its own page,
  without walking a chain of classes. Group a pipeline's fields by the
  datablock they feed, a comment per group. Keep the fields' order when
  spelling out an inherited VAR: a datablock's identity follows them, so check
  its hash is unchanged (sctx, 2026-11-18: every pipeline and QA datablock VAR,
  no hash moved).
- **Document a VAR field with `Annotated[type, dbx.Doc("...")]`**, not a comment
  over it: `split: Annotated[str, dbx.Doc("the scenery split to represent")] = 'val'`.
  `dbx.var_docs` reads it, every journal entry records it (`vardocs`), and hyp
  shows it beside the field's value in the spec. Like `doc=`, it reaches no
  identity: reword it freely. `dbx.Doc` is `typing_extensions.Doc`. A comment
  over a group of fields, naming the datablock they feed, stays a comment.
- **One entry per line** when a declaration does not fit on one: each key of a
  DATADICT, each column of a DATAFRAME, each child, `over=` and `doc=` of a
  DATADIR on its own line, aligned under the first (python-style).

- **`doc=` is documentation and reaches no identity**: reword it freely. The
  older `note=` renders into the hash and is deprecated; a datablock declared
  with one keeps it until it is migrated, with a
  `Specialization(spec={}, topics=<the noted declaration>)` to reach what was
  built. Its parents need nothing: a nested datablock enters a parent's identity
  by its spec alone, never its topics.
- **Prose is never positional**: `doc=` and `note=` are keywords on every
  marker. A note recorded positionally -- `DATAFILE('x', 'a note')`, as notes
  render -- still reads back from a journal.
- **The shape does reach it**: `DATADICT` keys, `DATAFRAME` columns, a
  `DATADIR`'s declared files and levels. Declaring them re-keys, as the note
  did; do it when a datablock is migrated anyway.
- **A `{placeholder}` in a name is a pattern**: any number of entries named
  so. `over=` says what it ranges over -- `VAR.field` (`dbx.VAR`, recorded and
  never read at declaration; declare TOPICS before `class VAR`), literal
  values, or words. Also documentation, out of the identity.
- **Detail where readers need it**: a bare `DATADIR` stays valid -- logs and
  videos rarely need more.

## Use `@dbx.pipeline` for the entrypoint function

`dbx.pipeline` turns the preset function into the pipeline: it builds the
`<FnInCamelCase>Pipeline` class, tags each call `module.qualname:<name>`,
and journals a call that passes `journal=True`. Use it, and tag the datablocks with
`dbx.entrypoint_tag`, which gives the same string:

```python
@dbx.pipeline
def sc_representation(name, **ops):
    presets = {...}                      # as above
    v = dict(_preset_(presets, name))
    dbx.describe_pipeline(v.pop('description'))   # every preset has one: the pipeline's, not a VAR field
    tag = dbx.entrypoint_tag(sc_representation, name)
    scenery = SCScenery(spec=..., tag=tag)
    return SCRepresentation(spec=dict(scenery=scenery, ...), tag=tag, **ops)
```

- The function's leading arguments become the pipeline's VAR, so here the
  VAR is `{'name': 'nuscenes_08-14-2026_stage3_val'}`. That is the exception to "no preset name
  in a VAR": the pipeline is identified by the preset, and the datablocks by the
  values the preset holds. Their hashes don't depend on the name.
- `**ops` are operational: passed to the function, out of every hash. Hand
  them to the datablocks that use them as `**ops`.
- Don't declare a `tag` parameter: the decorator passes one to the pipeline
  class, and a second would arrive in `**ops`. Nor a `description` parameter:
  the description comes from the preset, and one given to the call is the
  pipeline's own.
- Calls are cached per process by all their arguments, so a pipeline other
  pipelines nest is created, and journaled, once.

The explicit form above, a hand-written `XXXPipeline` plus a function
returning it, is equivalent, but its `__create__` doesn't see the preset
name. It sets the qualified tag on the pipeline by hand
(`tag=f"{__name__}.sc_representation:{name}"`), and `__create__` passes
`self.tag` to its datablocks. Use one form or the other within a project, not both.

## Running a pipeline on a cluster

Don't write job scripts or YAML for a pipeline. A pipeline runs itself --
made with `journal=True`, so that the run's `create` entry puts it in `dbx.pipejournal()` --
`p.runner('<target>').build_tree()` runs `dbx.eval(<p.quote()>).entry.build_tree()`
there and journals the submission on the pipeline, in the PipeJournal (`CLUSTERS.md`); the same
`Runner` lists (`runs`, which prints as their dash, row `i` being `runs()[i]`) and cancels
(`cancel`, or `runs()[i].cancel()`) its runs, and
`dbx.runner(<Datablock class or anchor>)` those of every datablock of a class.
In a one-liner, wait and check:

```bash
dbx.pprint "(p := <pipeline>).runner('<target>', ...).build_tree().wait() and p.entry.valid()"
```

That puts two requirements on the definition:

- **The quote must rebuild the pipeline there.** Keep everything that decides
  the tree in its VAR and its operational kwargs, and read paths through the
  project's env module (above), not from the submitting shell's state.
  `runner(..., dry_run='cluster')` checks exactly this: same hash there as here.
- **The project defines its targets, not the pipeline.** Clusters are values
  (`dbx.kube.KubeCluster`) in a module of their own, passed at call time
  (`p.runner(LAMBDA)`); nothing is registered. For names in one-liners, the
  module's dict of them is a `dbx.clusters` entry point in the project's
  packaging. A pipeline module never defines or names a cluster.

## Surveys and hash checks

A script that asks many pipelines for their trees and builds none -- a hash
check, a preset survey, a rename check -- passes the operational
`journal=False` to every pipeline, and, when it only computes hashes, runs with
`DBX_DATALAKE` on a scratch datalake. Otherwise every `.entry` writes a `create`
entry into the real journal. See the surveying-pipelines skill.

*This skill is meant to grow: record new conventions here as the pipelines
that use it settle them.*
