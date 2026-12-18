# Journals

dbx records what it does in three journals, all Parquet files under the
datalake, all read back as pandas frames:

| journal | one row is | read with |
|---|---|---|
| **exec** | one command run by `dbx.exec` / `dbx.pprint` | `dbx.execjournal()` |
| **pipelines** | one `Pipeline`, with the entry datablocks it created | `dbx.pipejournal()` |
| **datablocks** (build) | one entry of one datablock: a build, a redirection, a note | `dbx.buildjournal(anchor)` |

They are linked by the **session**: every entry written while a command runs
is written under the command's session, so a command leads to everything it
built. [hyp](HYP.md) shows the pipelines and datablocks journals as maps.

## Quickstart

From the shell: `dbx.exec "..."` runs Python and records it in the exec
journal; `dbx.pprint "..."` does the same and prints the result. A trailing
`# comment` is kept with the command, to find it by later.

```bash
# Run something: the command is journaled, and so is what it builds
dbx.exec "demo_datablocks.Apple(spec={'n': 2}).build()  # two apples"
dbx.pprint --capture-output "my.Stack(spec={'n': 8}).build()  # nightly"   # keeps its output too

# Commands: newest first
dbx.pprint "dbx.execjournal()"
dbx.pprint "dbx.execjournal(comment='two apples', iloc=0).constructed()"   # {anchor: entries} it built
dbx.pprint "dbx.execjournal(comment='nightly', iloc=0).output()"           # what it printed
dbx.pprint "dbx.execjournal.UNSAFE_compact(dry_run=True)"                  # compact: its files into one

# Pipelines: one row each, newest first
dbx.pprint "dbx.pipejournal()"
dbx.pprint "dbx.pipejournal(journaled_entrypoints_only=True)"               # those whose entry datablocks left an entry
dbx.pprint "dbx.pipejournal(anchor='Train', iloc=0)['entrypaths']"
dbx.pprint "dbx.pipejournal.UNSAFE_compact(dry_run=True)"     # compact: each pipeline class's files into one

# Datablocks: one row per entry, newest first
dbx.pprint "dbx.buildjournal('demo_datablocks.Apple')"
dbx.pprint "dbx.buildjournal('demo_datablocks.Apple', event='build:end', date='2026-09-28')"
dbx.pprint "dbx.buildjournal('demo_datablocks.Apple', hash='2e3e', iloc=0).pretty.paths()"   # {topic: path}
dbx.pprint "dbx.buildjournal('demo_datablocks.Apple', hash='2e3e', iloc=0).read('spec')"     # {'n': 2}
dbx.pprint "dbx.buildjournal('demo_datablocks.Apple').diff(['2e3e', '3c29'])"                # two hashes side by side
dbx.pprint "dbx.buildjournal.UNSAFE_compact('demo_datablocks.Apple', dry_run=True)"           # compact: the anchor's files into one
dbx.pprint "dbx.buildjournal.UNSAFE_compact(dry_run=True, n_workers=32)"                       # ... every anchor, 32 at a time
```

- **Compacting** rewrites a journal's many small entry files as one, which
  reads far faster over `ssh://` or `gs://`. `dry_run=True` checks it and
  changes nothing; without it, it asks first. See
  [Storage](#storage-compacting).
- **A datalake on another host** is an `ssh://` URL: the host as an ssh
  config names it -- its `HostName`, `User`, `IdentityFile`, `ProxyJump` --
  and the datalake's path there, the directory holding `.journal`. The ssh
  config is `~/.ssh/config`, unless `DBX_STORAGE_OPTIONS` names another, as
  `config=<file>`; then only that file is read:

  ```ssh-config
  # ~/.dbx/lake.ssh.config -- the datalake's host, kept out of ~/.ssh/config
  Host lakehost
      HostName 10.0.0.12
      User me
      IdentityFile ~/.ssh/id_ed25519
      ProxyJump bastion.example.com
  ```

  ```bash
  export DBX_DATALAKE=ssh://lakehost/data/lake
  export DBX_STORAGE_OPTIONS="config=$HOME/.dbx/lake.ssh.config"
  dbx.pprint "dbx.pipejournal(journaled_entrypoints_only=True)"
  ```

  `DBX_STORAGE_OPTIONS` goes with whatever `DBX_DATALAKE` names, so one left
  from another datalake -- an Anyscale workspace's `config=...`, say --
  replaces `~/.ssh/config` for this one too: unset it for a host defined
  there. Both variables can be given for one command alone,
  `DBX_DATALAKE=... DBX_STORAGE_OPTIONS=... dbx.pprint "..."`. The command's
  own exec-journal row is written to that datalake too. On the datalake's own
  host, give the plain path, `/data/lake`; the URL would have it ssh into
  itself. More in [CLUSTERS.md](CLUSTERS.md#a-datalake-on-another-host-over-ssh).
- **Queries are commands too.** Each `dbx.pprint` above is itself recorded in
  the exec journal, once it ends, so `dbx.execjournal(iloc=0)` is the command
  before it. Filter by `comment=` to find one command.
- **Names import themselves.** A dotted name -- `demo_datablocks.Apple`,
  `my.Stack` -- is imported from its module; `dbx` is always there.
- **Wide frames.** `dbx.exec "dbx.execjournal().show(full=True)"` prints
  every column and value in full; select columns with `[['exec', 'comment']]`.
- **The same calls work in Python**, without the quotes, on the frames and
  entries they return.

Every reader takes **filters** as keyword arguments, `column=pattern`: a
substring, a regex, a glob, or `key=value` inside a dict -- see
[Filters](#filters). And every frame is a pandas DataFrame, so ordinary pandas
works on it.

## Exec journal: the commands

`dbx.exec` and `dbx.pprint` -- from Python or the shell -- record every
command they run, whether it returns or raises, with its comment, its timing,
its exception, its session and the journal entries it wrote. They are kept in
`<datalake>/.exec/.journal/`, where `datalake` is `DBX_DATALAKE`, whatever
datalake the command's datablocks use.

```python
dbx.exec("a = Apple(spec={'n': 1}); a.build()  # one apple")

e = dbx.execjournal(comment='one apple', iloc=0)
e['exec'], e['success'], e['session']
e.buildjournal()          # the entries the command wrote, as a BuildJournalFrame
e.constructed()           # those that built something, by anchor
e.rerun(Apple=Apple)      # run it again, as a new command, against today's code
```

A command's entries include those of its workers, threads, processes or Ray
tasks, and of any process it starts. Run with `capture_output=True` or
`--capture-output`, it also keeps its stdout and stderr, read back with
`e.output()`. A datablock that was already built writes nothing when built
again, so a command that found everything built lists no entries.

The columns, what a frame shows and what its methods do, what is and is not
listed, and captured output: [Appendix: the exec journal](#appendix-the-exec-journal).

**Compacting:** `dbx.execjournal.UNSAFE_compact()` rewrites the exec journal's
entry files as one; no command is dropped. See [Storage](#storage-compacting).

## Pipelines journal

A `Pipeline` is a tree of datablocks defined flat: its `__create__()` builds
the tree from the pipeline's `VAR` and returns the root, its **entrypoint**
(see [PIPELINES.md](PIPELINES.md)). A journaled pipeline records a `create`
entry each time an instance creates its tree, with `entrypath`, the
entrypoint's `anchorkeypath`. A pipeline is journaled when its call says
`journal=True`, as a build does (`juice(name, journal=True).entry.build_tree()`),
else when its class says `JOURNAL = True`; by default it is not.

`dbx.pipejournal()` reads them and returns **one row per pipeline**, its newest
entry, with `entrypaths`: every distinct entrypath it has recorded, newest
first. A pipeline has more than one when its `__create__` changed between
revisions. The rows are numbered 0..N-1, newest first; `loc=` and `iloc=` are
positions.

```python
dbx.pipejournal(loc=None, *, iloc=None, constructed_entrypoints_only=False, journaled_entrypoints_only=False,
                extra_construction_events=(), datalake=None, **filters)
```

A pipeline is recorded as soon as anything asks for its tree, built or not:
its `create` names its entry datablock, which writes nothing to its own journal
until something is done with it. Two options keep only the entrypaths whose
entry datablock got further, read from each one's own journal, and drop a
pipeline left with none:

| | an entrypath is kept when its datablock's journal has | its entry datablock is |
|---|---|---|
| `journaled_entrypoints_only=True` | any entry at all: a build begun, failed or finished, a note, a clear, a ship... | journaled |
| `constructed_entrypoints_only=True` | `build:end`, `UNSAFE_redirect`, `UNSAFE_copy_from:END`, `update`, `touch` or `note` | constructed |

A pipeline dropped by `journaled_entrypoints_only` never did anything with what it created.
Constructed is stricter, but it is still not *valid*: whether a datablock has
its data now -- not cleared since, nor its build failed -- is answered only by
the datablock itself, `dblk.valid()`, which needs it instantiated, and is not
asked here. `extra_construction_events` adds events that count for
`constructed_entrypoints_only`: `'ckpt'` takes a still that has checkpointed without finishing
its build. `journaled_entrypoints_only` counts every event already. Given both,
`constructed_entrypoints_only` decides.

**Reading a journaled pipeline's `entrypoint`, `entry` or `entrypath` writes an
entry**, since each creates the tree: the entry's `datetime` moves to the read,
and the pipeline becomes the newest. That is why journaling is asked for by
the builds, not set on the class. Where a class does set it, a script that
only computes entrypoints or hashes -- of every preset, say -- passes the
operational `journal=False` (`sc_x(name, journal=False).entry.hash`,
`Train(spec=..., journal=False)`): its creations write no entry, and its
hashes are the same. Run it with
`DBX_DATALAKE` on a scratch datalake too: one such survey wrote 60,000 entries
of 47,000 pipelines, which compaction then spent a quarter of an hour removing.

A pipeline's entries are laid out as a datablock's are, but under
`<datalake>/.pipelines/<anchor>/<key>/.journal/`, so every pipeline in a
datalake is found by scanning one directory. `dbx.pipejournal()` is
`PipeJournal.collect()`.

**Compacting:** `dbx.pipejournal.UNSAFE_compact()` rewrites each pipeline
class's journal as one file. It keeps the newest `create` entry per
entrypath, and every run's `job:*` entry, so `dbx.pipejournal()` returns the
same rows before and after. See [Storage](#storage-compacting).

## Datablocks journal

Every datablock keeps a journal under its anchor, `<datalake>/<anchor>/`. Each
**instance** writes one entry file and rewrites it as it goes, so a `build()`
shows as its last event: `build:end`, `build:exception` if it raised,
`build:start` if it never finished. A redirection, a copy and a note write
their own entries.

```python
dbx.buildjournal(what, loc=None, *, iloc=None, datalake=None, **filters)
```

`what` is an anchor name, a `Datablock` class, a datablock -- whose
`datalake` becomes the default -- or a DataFrame to wrap. The result is a
`BuildJournalFrame` of every entry of every hash of the anchor, newest first,
indexed by `id`. `loc=` (an id, or a prefix of one) or `iloc=` (a position)
returns one `BuildJournalEntry`. `dblk.buildjournal(**filters)` is the same
journal, numbered from 0.

The columns that matter most:

| column | holds |
|---|---|
| `anchor`, `hash`, `key`, `tag`, `version` | which datablock |
| `description` | what the datablock is, in words: its `description=`; a pipeline's, its preset's (`dbx.describe_pipeline`) |
| `event` | `build:end`, `build:exception`, `UNSAFE_redirect`, `note`, ... |
| `datetime` | when, as a datetime |
| `revision`, `gitrepo` | the code it was built with |
| `session`, `tree`, `pipeline` | the command, the build tree within it, and the pipeline's `create` entry |
| `cluster`, `run` | where it ran: a cluster and a Kube Job |
| `topics`, `paths` | `{topic: file}` and `{topic: path}` |
| `manifest`, `spec`, `ops`, `quote`, `cite`, `signature`, `identity`, `repr`, `note` | **paths** to these renderings; `entry.read(name)` reads one |
| `log` | the output capture open while it was built |

`spec` and `ops` are the datablock's identity and how it was built: see
[DATABLOCKS.md](DATABLOCKS.md#identity-and-operation-spec-vs-ops).
`identity` is the text a datablock's hash is the sha256 of, and nothing
else: its signature (its spec), its version, its topics and, for a stack or
a table, its `DATABLOCK` or `TABLET`. The chain is one way:
`Datablock.identity()` is that as a dict, `identitystr()` renders the
dict, and `hash` is the sha256 of the text. Where a datablock is read from
-- a redirection's paths -- is not in it. Entries written before 2026-12-08 record it as `type`,
before 2026-08-27 as `signature` or `hashstr`, and on 2026-12-08 as
`manifest`; it reads as `identity` from all of them.

`manifest`, since 2026-12-07, is who the datablock is, what it is and what
it is made of: its identity unpacked, with its anchor and hash
(`dbx.journals.manifest`, `entry.pretty.manifest`):

```
anchor: sctx.dbx.datablocks.SCVQATrain
hash: 9b1fd03e...
VERSION: '12'
TOPICS: {...}            # each topic's declaration, as text
spec:                    # every VAR field, defaults included, as the identity has them
  clips:                 # a nested datablock: its own manifest
    anchor: sctx.dbx.datablocks.SCClips
    hash: ...
    VERSION: ...
    TOPICS: {...}
    spec: {...}
  views: front3
```

It holds everything the identity does -- a stack's `DATABLOCK` or a table's
`TABLET` after `TOPICS`, where it has one --
and the anchor and hash, of the datablock and of each nested one: a parent
names each child by its hash. Nothing operational. `spec` is the spec as
given, each nested datablock in it as its manifest too. Entries written
on 2026-12-08 record it as `passport`, and their identity as `manifest`: a
recorded `manifest` is whichever it reads as, a manifest starting with its
`anchor:`. Those written before 2026-12-07 have none, and their `spec` holds yaml's dump of a
nested datablock object -- every kwarg, `SPECIALIZATIONS`, `storage_options`
-- which `entry.read('spec')` makes again.

**Compacting:** `dbx.buildjournal.UNSAFE_compact(Apple)` moves the entries
from each of the anchor's datablocks' own `.journal/` into one file in the
anchor's `.journal/`; no entry is dropped. See [Storage](#storage-compacting).

### An entry

| call | returns |
|---|---|
| `entry['event']`, `entry.anchor` | a column's value |
| `entry.read('spec')`, `entry.read('quote', 'note')` | what a path column holds: YAML parsed, text as text; several names give a dict |
| `entry.pretty` | the datablock **as recorded**, with `Datablock`'s methods: `paths()`, `topics()`, `quote()`, `cite()`, `ls(topic)`, `size(topic)`, ... |
| `entry.inst()` | the datablock again, by evaluating its recorded `quote` here |
| `entry.rinst()` | the same on a Ray worker at the entry's `revision`, so its hash is the recorded one |

`inst()` runs against the dbx already imported here. If dbx's rendering has
changed since, its hash and paths differ from the recorded ones; `rinst()`
gives the datablock as it was.

**The environment an entry was written in** -- every variable, a secret's
value withheld -- is `entry.read('env')`. It is the same for every entry a
process writes, and about 17 KB: kept in each entry it was most of a journal's
bytes. So a session writes it once, to
`<datalake>/.sessions/<session>/env/env-<sha>.yaml`, named by its content, and
`entry['env']` is that file's path. An entry from before holds the YAML
itself; `read('env')` reads either.

### Comparing hashes

`dj.diff(hashes, mode='signature')` puts datablocks side by side: a column per
hash, matched as a [filter](#filters) on `hash` is, so a prefix will do, and a
row per difference. The first rows are always `tag`, `VERSION` and `TOPICS`,
the topics' names; then each spec leaf that differs (`spec.n`,
`spec.up.spec.y`); with `mode='ops'`, each op; with `mode='topics'`, each
topic whose declaration differs, as recorded: its marker, file, columns or
schema, children, `over=` and `doc=`. `N/A` is a key one hash lacks.

```python
dbx.buildjournal(Apple).diff(['2e3ec8ff', '3c293846'])
#              2e3ec8ff  3c293846
# signature
# tag               N/A       N/A
# VERSION             1         1
# TOPICS           (x,)      (x,)
# spec.n              2         1
```

`dj.list('spec')` is one row per hash, a column per spec field.

### Across anchors

`dbx.constructed(anchor=None, **filters)` is the entries that constructed a
datablock -- `build:end`, `UNSAFE_redirect`, `UNSAFE_copy_from:END`, `update`,
`touch`, `note` -- of one anchor, or of every anchor in the datalake. Pass
`event=None` for every entry.

```python
dbx.constructed(Apple)                  # every Apple built, redirected or copied in
dbx.constructed(date='2026-09-28')      # everything constructed that day
```

## Filters

All the readers -- `execjournal`, `pipejournal`, `buildjournal`,
`constructed`, and the frames' and entries' `constructed()` -- take
`column=pattern` filters, and keep the rows whose value matches:

| pattern | matches |
|---|---|
| `'a6'` | as a substring, anywhere |
| `'^a6'`, `'a6.*'` | as a regex (`re.search`) |
| `'a6*'`, `'*e3'` | as a glob, the whole value: has `*` or `?`, and no other regex character |
| `'x=1'`, `'x:1'` | a `key=value` pair inside the text, as in a spec |
| `re.compile(...)`, a callable | its `.search`; `f(value)` is truthy |
| `[p, q]` / `(p, q)` | any of them / all of them |

`date=` matches the rows whose `datetime` falls on that day; `datetime=`
matches exactly. `var=` is `spec=`: `var='name=orchard_small'` keeps the rows
whose spec -- the VAR's fields -- has `name` `orchard_small`. A filter on a column the frame lacks returns an **empty**
frame; it does not raise. On pipelines, the rows are filtered before they are
grouped.

## Storage: compacting

Each entry is a small file, and a journal read over the network -- `ssh://`,
`gs://` -- pays per file. Compacting rewrites a journal as **one Parquet file
that its readers read as they read the entry files**, then removes the files
it replaced:

| | compacts | into |
|---|---|---|
| `dbx.execjournal.UNSAFE_compact()` | the exec journal | `<datalake>/.exec/.journal/exec-compacted.parquet` |
| `dbx.pipejournal.UNSAFE_compact(anchors=None)` | each pipeline class's journal, every class by default | one file per class, under `.pipelines` |
| `dbx.buildjournal.UNSAFE_compact(anchors=None)` | each anchor's journal -- an anchor, a class or a datablock, or a list -- every anchor by default | one file under the anchor, `.journal/<anchor>/journal/<anchor>-journal-compacted.parquet` |

An anchor's entries start out spread over its datablocks, each in the
datablock's own `.journal/`. Compacting moves them all into the one file in
the anchor's `.journal/`, and the datablocks' own `.journal/` directories go:

```
before:  <datalake>/<anchor>/<key>/.journal/<anchor>/journal/<hash>/<entry>.parquet   (one per datablock)
after:   <datalake>/<anchor>/.journal/<anchor>/journal/<anchor>-journal-compacted.parquet
```

Compaction hangs off the readers, not the frames they return. A frame has
already read every entry file, which is what compacting saves, and a
filtered frame would suggest only its rows are compacted, when the whole
journal is. The same calls are `ExecJournal`'s, `PipeJournal`'s and
`BuildJournal`'s `UNSAFE_compact`.

- **Nothing is lost.** No datablock or exec entry is dropped, and the side
  files (spec, ops, quote, ...) are not touched. Reading a journal, its rows
  are the same before and after.
- **Pipelines drop what `pipejournal()` would drop anyway:** of each
  pipeline's `create` entries, the newest per entrypath stays; every run's
  `job:*` entry stays. `unjournaled=True` also removes the `create` entries of
  classes whose `JOURNAL` is now False, but those named in `spare=`.
- **It is checked before anything goes.** The file is written aside, read
  back and compared with the rows in memory, 10,000 rows at a time; a mismatch
  raises and leaves the journal as it was. Then it replaces the old compacted
  file in one move.
- **One large journal at a time.** An anchor or pipeline class of more than
  5,000 entry files compacts alone, whatever `n_workers`; smaller ones go on
  beside it. Its table and the copies compacting makes can be gigabytes.
- **Removing is shown and threaded.** Each journal shows `READING`, `REMOVING
  N file(s)` and `REMOVING N dir(s) if emptied`, with its path. The emptied
  directories go a level at a time, deepest first, on 16 threads; each is
  removed only if empty, so a file written meanwhile keeps its directory.
- **`dry_run=True`** writes and checks the file, then removes it, and
  removes nothing else. Otherwise, without `OVERRIDE=True`, it asks first.
- **Run it with `DBX_DB` set** (`source` the file `dbx.db init` wrote, the
  server up: `dbx.db status`). A compaction holds its journal's lock
  exclusive for the whole run, and every entry written holds it shared, so no
  entry lands while it runs, to be removed unread. Without `DBX_DB` that lock
  is a no-op and writers are not held off: so a compaction refuses, but a dry
  run, or one passed `allow_unlocked=True` -- the caller's word that nothing
  writes to the journal meanwhile.
- **Stopped part way, it loses nothing.** Up to the move of its file nothing
  has changed; after it, before every file it read is removed, the entries
  left are in the compacted file too -- read twice until the next compaction,
  which keeps each `id` once.
- **Compact again whenever you like.** The compacted file is read as one more
  entry file, so the next compaction folds in what was written since -- and,
  for pipelines, drops the `create` entries that have piled up again.

- **An unreadable entry file** -- empty, say -- is left as it is, as reading
  skips it, and counted in `unreadable`.

Each returns a frame of what it did: one row per anchor, with `verified` among
its columns (the exec journal's, a dict) and `unreadable`, the files left as
they are. They run on `parallelization=`,
`'multithreading'` by default, with `n_workers=`, 8 by default: anchors at a
time, or the exec journal's files read at a time.

To compact the whole datalake -- every anchor's journal, the pipelines', the
exec journal -- check first, then run:

```bash
dbx.pprint "dbx.buildjournal.UNSAFE_compact(dry_run=True, n_workers=32)"   # every anchor, checked, nothing changed
dbx.pprint "dbx.buildjournal.UNSAFE_compact(n_workers=32)"                 # asks once, then compacts them all
dbx.pprint "dbx.pipejournal.UNSAFE_compact()"
dbx.pprint "dbx.execjournal.UNSAFE_compact()"
```

"Every anchor" is `dbx.anchors()`: the datalake's top-level directories, but
those starting with a dot, so `.pipelines` and `.exec` -- the pipelines' and
the exec journal -- are left to their own calls. `OVERRIDE=True` skips the
question, in a script. Before running for real, check that `verified` is
True on every row of the dry run.

**Over ssh.** Compaction reads every entry file once -- over ssh, the slow
read it saves every reader afterwards. It runs faster on the datalake's own
host, with `DBX_DATALAKE` the plain path, but works from any machine:

```bash
export DBX_DATALAKE=ssh://lakehost/data/lake
export DBX_STORAGE_OPTIONS="config=$HOME/.dbx/lake.ssh.config"     # as in the Quickstart
dbx.pprint "dbx.buildjournal.UNSAFE_compact(dry_run=True, n_workers=32)"
```

## Appendix: the exec journal

### Columns

| column | holds |
|---|---|
| `datetime`, `exec:start:datetime` | when it started, as a string |
| `exec` | the command verbatim, its trailing `# comment` included |
| `exec:end:datetime` | when it finished, raised or not |
| `exception`, `traceback` | what it raised, as `'<Type>: <message>'`, and where; None if it returned |
| `success` | whether it returned |
| `id` | the row's uuid, also the index; `index=None` numbers the rows instead |
| `session` | the session every datablock in the command wrote under |
| `buildjournal_entries` | the entries its own process wrote or got back from workers (the session index has them all) |
| `output_captures` | its captured output files, the master first |
| `comment` | the trailing `# comment` alone: what the command was *for* |

### `ExecJournalFrame` and `ExecJournalEntry`

| call | on | returns |
|---|---|---|
| `ej.get(id)`, `ej(id)` | frame | the entry, by id or a prefix of one; `ej(id)` drops null columns |
| `ej.show(width=, max_colwidth=, full=False)` | frame | prints it wider, or with `full=True` every value as held |
| `x.dataentries()` | both | a list of `BuildJournalEntry`, every entry written, in order |
| `x.buildjournal()` | both | the same entries as a `BuildJournalFrame`; an entry's adds `journal_entry_path`, the journal file each was read from (`entry_path` until 2026-12-07; a frame with the old name is read under the new one) |
| `x.anchors()` | both | the anchors written to |
| `x.constructed(anchor=None, **filters)` | both | `{anchor: BuildJournalFrame}` of the constructed entries, or one anchor's frame; `event=None` for every entry |
| `e.rerun(**names)` | entry | runs `exec` again through `dbx.exec`, as a new command, with *names* bound |
| `e.output(idx=0)`, `e.output(basename=...)` | entry | prints a capture: by position, or by a regex at the start of its file name |

A frame **shows less than it holds**: ids and sessions to 8 characters,
times to the second, lists as counts, and no `id` or `traceback` columns.
Indexing and filtering see the full values; `ej.show(full=True)` prints them. A
frame derived from one -- a selection, a filter, a sort -- is still an
`ExecJournalFrame`, with the same methods, as a `BuildJournalFrame`'s is.

```python
dbx.execjournal(comment='nightly').buildjournal()     # every entry every nightly run wrote
dbx.execjournal(date='2026-09-28').constructed()     # {anchor: frame} built that day
```

### What a command's entries include

Its entries are read **live**, from the session index under
`<datalake>/.sessions/<session>/` -- where the session also keeps its captured
output (`output/`) and the environment its entries were written in (`env/`,
see below): what is in those files now, with a
cleared path skipped with a warning. Whatever writes an entry also writes its
index marker, so the command lists:

- the entries of a dbx executor's workers -- threads, processes, Ray tasks --
  which take the session with the work, including a worker that died;
- the entries of any process started while it runs, which inherits the
  session as `DBX_SESSION` and writes under it; a `dbx.exec` there joins it;
- the entries written before it raised, if it raised.

It does not list those of a process outside dbx's executors that does not
inherit the environment (a Ray actor you make yourself), nor those written in a
`with BuildJournal()` of your own, which is a session of its own. A worker on
another host must be able to write to the command's datalake.

`build()` on a datablock already built writes no entry, and neither does a
`build_tree(deep=True)` that finds it built. A `build_tree()` writes
`build_tree:<var>:begin` and `:end` into each datablock's one entry, so after
one that skipped its own build the entry holds the last var's `end`.

### Captured output

```bash
dbx.pprint --capture-output "my.Stack(spec={'n': 8}).build()  # nightly"
```

```python
dbx.exec("my.Stack(spec={'n': 8}).build()", capture_output=True)
```

The command's stdout and stderr -- file descriptors 1 and 2, so C extensions
and subprocesses too -- are copied to files under
`<datalake>/.sessions/<session>/output/`, and still reach the
terminal:

- **the master capture**, `output_captures[0]` (`master-<host>-<pid>-<datetime>.log`):
  the process that ran the command, its threads, and the processes it forked
  or spawned;
- **a worker's capture** (`worker-...log`), one per callable a dbx executor
  sends to a worker process or Ray task, brought back with its result, raised
  or not;
- a nested `dbx.exec` joins the open capture.

`e.output(basename=...)` must match one capture, or it raises `LookupError`
listing them. It searches the whole directory, so it finds the capture of a
worker that died. A datablock's `log` column is the path of the capture open
while it was built, written when that capture closes.
`Datablock(capture_output=...)` is accepted, so that old records still
reconstruct, and ignored.

## Appendix: reading the datablocks journal

- **Listing first.** `BuildJournal.list(anchor)` lists an anchor's entry files
  and `BuildJournal.read_frame(files, **filters)` reads them, so a caller knows
  how many there are first. `read`, `list`, `read_frame` and `pipejournal` take
  `progress=`, called as `progress(desc, done, total)`; `total` is None while
  listing. If it raises, the reads not yet started are cancelled and the
  exception reaches the caller: that is how a reader is interrupted.
- **Older rows** have their `identity` and `signature` resolved per row, so a
  filter means the same on every row. `unnormalized=True` gives the columns as
  recorded. An entry's renamed or missing column reads as None through
  `BuildJournalEntry.column(entry, name)`; an older entry's `kwargs` reads as
  `ops`.
- **Any frame of entries** -- hyp's, or a pipeline journal's -- diffs once
  wrapped: `BuildJournalFrame(rows).diff(hashes)`. `BuildJournal.diff(hashes,
  mode, anchor=...)` diffs over an anchor's whole journal. `.transpose()` puts
  the hashes in the rows; without a list of hashes, `diff` is pandas'.
- **`dj.list(column, take='last'|'first'|'all', sortby=None)`** reads a path
  column per hash.
- **A missing anchor** raises `FileNotFoundError`; an id prefix matching
  none or several raises `KeyError`, listing the matches.
- **`dbx.journal(what=None, ...)`** is the older single reader: `buildjournal`
  with `what`, `pipejournal` with `'pipelines'`, `execjournal` without. New code
  should call the one it means.
