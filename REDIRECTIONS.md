# Redirections

A datablock reads its topics from its own directory,
`{datalake}/{anchor}/{key}/{topic}`. A **redirection** points some or all of its
topics at data stored somewhere else: a build of another hash, a copy, a
class's old anchor. Nothing is copied or rebuilt. The datablock reads through
the redirection and builds only the topics it still owns.

There are two ways to get one, and one way to get rid of it:

| | what it does | when |
|---|---|---|
| **specialize** | the class declares how its old self differed; dbx works out the old hash, finds that build in the journal, and redirects to it | a class grew a VAR field or a topic, bumped `VERSION`, renamed a field or topic, or moved |
| **redirect** | you name the target -- a journal filter or the topic paths -- and dbx records it | a one-off the class cannot describe |
| **consolidate** | the redirected data is linked or copied to the datablock's own paths, and the redirection cleared | to stop depending on where the data came from |

Every redirection is recorded twice: in the datablock's hidden topic
`{anchorkeypath}/.redirection/paths.yaml`, which reads cheaply, and in its
journal as an `UNSAFE_redirect` entry, which says what was redirected where,
and by which specialization. A redirection can always be traced and undone.

Never move data into place by setting `anchor=` or a class's `ANCHOR`, or by
moving lake directories. The journal would not see the move, and nothing could
undo it.

## Quickstart

A class, `my.Spectra`, built at version 1 with one topic:

```python
class Spectra(dbx.Datablock):
    TOPICS = {'spectra': dbx.DATAFILE('spectra.parquet')}

    @dataclass
    class VAR(dbx.Datablock.VAR):
        n_rows: int = 3
```

Version 2 adds a VAR field and a topic. Every hash moves, so every datablock
would rebuild `spectra` for nothing. A specialization says that at
`window='hann'` the `spectra` of version 2 *are* those of version 1:

```python
class Spectra(dbx.Datablock):
    TOPICS = {'spectra': dbx.DATAFILE('spectra.parquet'),
              'peaks': dbx.DATAFILE('peaks.parquet')}

    @dataclass
    class VAR(dbx.Datablock.VAR):
        n_rows: int = 3
        window: str = 'hann'

    SPECIALIZATIONS = [
        dbx.Datablock.Specialization(
            spec={'window': 'hann'},                               # the new field, at the value that agrees
            topics={'spectra': dbx.DATAFILE('spectra.parquet')},   # version 1's TOPICS, as it declared them
            note="hann was the only window before the field existed",
        ),
    ]

    def __build__(self):
        if 'spectra' in self.owedtopics():   # not owed when spectra is redirected
            ...
        ...                                  # peaks
```

```bash
# Find: what each specialization resolves to, or why not. Nothing is written.
dbx.pprint "my.Spectra(spec={'n_rows': 4}).specializations()"       # one row each, with its why
dbx.pprint "my.Spectra(spec={'n_rows': 4}).find_specialization()"   # what build() would adopt, or None

# Look before adopting: the proposed redirection, and whether its data is there
dbx.pprint "my.Spectra(spec={'n_rows': 4}).UNSAFE_specialize(dry_run=True, dry_validate=True, OVERRIDE=True)"

# Adopt: build() installs the specialization, then builds only what is left (peaks)
dbx.exec "my.Spectra(spec={'n_rows': 4}).build()  # v2 over v1's spectra"
dbx.exec "my.Pipeline(spec=...).entry.try_specialize_tree()  # a whole tree: adopt what resolves, build nothing"

# See what is installed
dbx.pprint "my.Spectra(spec={'n_rows': 4}).specialization"      # the Specialization it reads through, or None
dbx.pprint "my.Spectra(spec={'n_rows': 4}).redirection.paths"   # {topic: where it is read from}
dbx.pprint "my.Spectra(spec={'n_rows': 4}).ownedtopics()"       # what it builds itself: ['peaks']
dbx.pprint "dbx.buildjournal('my.Spectra', event='UNSAFE_redirect')"    # every redirection recorded
dbx.pprint "dbx.BuildJournal.redirection_references()"                  # every redirected datablock in the lake

# Redirect by hand: name the target
dbx.pprint "my.Spectra(spec={'n_rows': 5}).UNSAFE_redirect(filter={'hash': '901962a0'}, topics=['spectra'], dry_run=True, dry_validate=True, OVERRIDE=True)"
dbx.exec   "my.Spectra(spec={'n_rows': 5}).UNSAFE_redirect(paths={'spectra': '<lake>/my.Spectra/901962a0/spectra/spectra.parquet'}, topics=['spectra'], validate=True, OVERRIDE=True)"
dbx.exec   "my.Spectra(spec={'n_rows': 5}).UNSAFE_clear_redirection(OVERRIDE=True)  # undo it; no data is touched"

# Consolidate: make redirected data the datablock's own
dbx.pprint "my.Spectra(spec={'n_rows': 4}).UNSAFE_consolidate_redirection(dry_run=True)"
dbx.pprint "dbx.UNSAFE_consolidate_redirections()"                            # every redirected datablock: a dry run by default
dbx.exec   "dbx.UNSAFE_consolidate_redirections(dry_run=False, OVERRIDE=True)  # consolidate them all"
dbx.pprint "dbx.consolidation_reports()"                                      # what consolidating did, newest first
```

`UNSAFE_*` methods ask for confirmation unless they are given `OVERRIDE=True`.
`dry_run=True` writes nothing and needs no confirmation.

## Specializing

### Declaring a specialization

`SPECIALIZATIONS` is a list of `Datablock.Specialization`s on the class. Each
one describes a narrower datablock, the one this class used to be, completely:
its spec, its topics and its version. dbx reconstructs that datablock's hash
from them, so its build can be found in the journal.

| field | what it says about the old datablock |
|---|---|
| `spec` | `{field: value}`: the VAR fields it never had, each at the value where the two computations agree. Also a condition: the specialization applies only to a datablock whose fields hold these values |
| `topics` | its `TOPICS` declaration, spelled as it declared them, in its order; or `dbx.SAME` when it declared exactly what this class does |
| `version` | its `VERSION`; left out, this class's |
| `anchor` | the anchor it was built under, typically the class's full name before a move or rename; left out, this datablock's own |
| `redirect_vars` | `{current field: old field}`: a VAR field renamed. A dotted current name moves an entry out of a nested field |
| `redirect_topics` | the topics to take, or `{current topic: old topic}`: a topic renamed |
| `tag` | the tag it was filed under, when it differs |
| `legacy` | `'signature'`, `'typing'`, `'containers'`, `'children'` or `'all'`: hash it as an older dbx did. `'children'` is tried by dbx on its own: see [Nested datablocks](#nested-datablocks-how-specializations-compose) |
| `determined` | `{field: (fields that determine it)}`: a new field no pin can name, fixed by others |
| `note` | why the two agree. Nothing else records it, and no reader can check it from the code |

The topics a specialization names are read from the old build. The rest are
the datablock's own, `ownedtopics()`, and its `__build__` builds them. A
`__build__` that can be asked for part of its topics checks `owedtopics()`.

Common declarations:

```python
# A VAR field added, its old behavior at one value
Specialization(spec={'window': 'hann'}, topics={'spectra': DATAFILE('spectra.parquet')})

# The class moved to another module: nothing changed but the anchor
Specialization(spec={}, topics=SAME, anchor='old.module.Spectra')

# A VAR field renamed
Specialization(spec={}, topics=SAME, redirect_vars={'n_rows': 'nrows'})

# A VERSION bump that changed one topic and not the other
Specialization(spec={}, topics=SAME, version=1, redirect_topics=['spectra'])
```

When several specializations match and resolve, the one whose build was
recorded most recently is used; ties go to declaration order.

### Finding one

All three of these read the journal and write nothing:

| call | answers |
|---|---|
| `dblk.specializations()` | one `SpecializationRow` per declared specialization: the old `hash`, whether it `matches`, the journal `entry` it resolved to, the `paths` it would read, the `topics` it reads (printed as `reads`) and those it `builds`, and `why` when it did not resolve |
| `dblk.find_specialization()` | the one `build()` would install, or None |
| `dblk.UNSAFE_specialize(dry_run=True, dry_validate=True, OVERRIDE=True)` | the proposed `Redirection`, and for each topic whether its data is there |

A row is truthy when it resolved, so `[r for r in dblk.specializations() if not r]`
lists the misses. Its `why` is specific: a pin that does not hold
(`it is for window='hann' and this datablock has window='hamming'`), no journal
entry with the reconstructed hash, or an entry whose data has since been
removed.

A build counts only if its journal holds a `SPECIALIZATION_EVENTS` entry
(`build:end`, `UNSAFE_copy_from:END` or `UNSAFE_redirect`) recording paths,
for every topic the specialization names, that are still there. Data copied in
from another lake with `UNSAFE_copy_from` is adopted like a build.

### Adopting one

| call | does |
|---|---|
| `dblk.build()`, `dblk.build_tree()` | install what resolves, recorded in the journal, then build what is left |
| `dblk.specialize()` | install what resolves, and build nothing |
| `dblk.UNSAFE_specialize(OVERRIDE=True)` | the same, and say what was installed or why nothing was |
| `entry.try_specialize_tree()` | `specialize()` every datablock of the tree, bottom up, and build nothing; returns `{anchorkey: ('valid' or 'not-valid', owed topics)}` |

Construction alone installs nothing. `use_specializations=` on a datablock
overrides the class's `USE_SPECIALIZATIONS`:

| value | effect |
|---|---|
| `True` (default) | install and record in the journal |
| `'memory'` | install on this instance only, writing nothing |
| `False` | do not look; `find_specialization()` still says what would be installed |

### Seeing what is installed

| call | answers |
|---|---|
| `dblk.redirected()` | whether it is redirected, from `.redirection/paths.yaml` alone |
| `dblk.specialization` | the `Specialization` it reads through, or None (for a manual redirection, too) |
| `dblk.redirection` | the `Redirection`: `paths`, `topics`, the journal `entry` it resolved to, the `filter`, the `specialization` |
| `dblk.ownedtopics()`, `dblk.owedtopics()` | the topics it builds itself, and those of them not built yet |
| `dbx.buildjournal(anchor, event='UNSAFE_redirect')` | every redirection recorded under the anchor; the `redirection` column holds the `filter`, `topics`, `paths` and `specialization` |
| `dbx.BuildJournal.redirection_references(anchors=None)` | `{anchorkeypath: {topic: path}}` for every redirected datablock in the lake, from the `.redirection` topics |

hyp's datablock window shows the same entries: `hyp --journal my.Spectra`
([HYP.md](HYP.md)).

## Redirecting by hand

When no specialization can describe the old datablock, name the target
yourself. `UNSAFE_redirect` takes it in one of four ways:

| argument | target |
|---|---|
| `filter={'hash': '901962a0'}` | the newest journal entry the filter matches, under this datablock's anchor (or the `journal=` given); its recorded paths |
| `paths={'topic': path}` | exactly these paths. The journal is not consulted to find or check them; a redirection at those paths is followed |
| `specialization=sp` | one of the class's `SPECIALIZATIONS`, resolved as above |
| `redirector=fn` | `fn(dblk, journal=...)` returns any of the above as a dict |

- **`topics=[...]`** redirects only those topics. The others are built as
  usual.
- **`topic_map={'topic': 'old_topic'}`** reads a topic from one the target
  recorded under another name.
- **`dry_run=True`** prints and returns the proposed `Redirection` and records
  nothing. Add **`dry_validate=True`** to check that the data is there: the
  return becomes `(Redirection, Validation)`.
- **`validate=True`** checks the data after a real redirection is installed.

A redirected datablock does not build: `build()` leaves the redirected topics
alone and builds only `ownedtopics()`. To build one anyway, clear the
redirection or construct it with `redirect=False`.

### Undoing one

`dblk.UNSAFE_clear_redirection(OVERRIDE=True)` removes `.redirection` and
journals an `UNSAFE_clear_redirection` entry that supersedes the redirection.
No data is touched, neither the datablock's nor the target's. Deleting
`.redirection/paths.yaml` by hand is not the same: the journal still records
the redirection, and the journal is read first.

A specialized datablock that is built again will find its specialization
again. Construct it with `use_specializations=False` to keep it reading its
own.

## Consolidating

A redirection depends on its target staying put. Consolidating makes the data
the datablock's own: each redirected topic's data, at the end of any chain of
redirections, is put at the topic's own path, and then the redirection is
cleared. The datablock is valid on its own afterwards.

```python
dblk.UNSAFE_consolidate_redirection(dry_run=True)   # the report, nothing done
dblk.UNSAFE_consolidate_redirection(OVERRIDE=True)
```

| option | default | does |
|---|---|---|
| `link` | True | hard-link where source and destination are on one local filesystem: no bytes written, no disk spent. Otherwise, copy |
| `overwrite` | False | replace data already at the datablock's own paths. Without it, such a datablock is skipped |
| `clear` | False | also remove the source data, unless another redirection in the lake reads it |
| `redirect_back` | False | with `clear`: first redirect the datablock the data came from to its new place, so it stays reachable under its old identity |
| `dry_run` | False | report only |

Nothing is written unless every redirected topic's data is there and no own
path is in the way. A skip says why.

`clear` is the unsafe part. Every redirection in the lake is consulted, and
data another datablock reads is kept. Readers no redirection records are not
seen: a specialization not yet installed, or code pinned to an older revision
looking for the older datablock. `redirect_back` keeps those working.

### The whole lake

```python
dbx.UNSAFE_consolidate_redirections()                      # anchors=None: every anchor; a dry run by default
dbx.UNSAFE_consolidate_redirections('my.Spectra', dry_run=False, OVERRIDE=True)
dbx.consolidation_reports()                                # what was done, newest first
```

Each redirected datablock is found by its `.redirection` topic and
constructed from its newest journal entry's quote, at this revision. One that
does not construct, constructs as another datablock (its class renamed, its
rendering changed), has data missing, or is locked by another process, is
skipped and says why. The returned frame and `consolidation_reports()` have
one row per datablock: `anchor`, `hash`, `anchorkeypath`, `status`
(`consolidated`, `skipped`, `not redirected`, `dry run`), `why`, and per topic
where its data came `from`, went `to` and `how`. With `clear`, they also list
`cleared`, `kept` and `redirected_back`. Each outcome is journaled on its
datablock, as `UNSAFE_consolidate_redirection` or
`UNSAFE_consolidate_redirection:SKIPPED`.

## Nested datablocks: how specializations compose

A datablock E whose `VAR` holds another datablock M -- directly, or in a list,
tuple or dict -- **nests** it. This section is how E finds a past build when
it or M has changed.

### Complete identities

E's identity is complete: in E's signature M renders as its **identity**, not its
spec alone:

```python
E.signature()['spec']['model'] == {'spec': {'n': 1}, 'version': '2', 'topics': ('topic:weights=...',)}
```

M's spec, `VERSION` and `TOPICS`, and so on down M's own nested datablocks.
So any change to M -- a field, a `VERSION` bump, a topic -- moves E's hash,
and every hash above it. A build of E is filed under a hash that pins exactly
which M it was computed from. The signature is a dict of literals
(`ast.literal_eval` reads its text back); a dotted name in a specialization,
`model.n`, follows into M's fields; a signature diff shows what moved under
E, `spec.model.version`.

### What E tries

When E is not built, `build()`, `build_tree()`, `specialize()` and
`find_specialization()` look for a past of it, each a complete hash:

1. **Each of E's own specializations** -- pins, renames, an old `VERSION`,
   old topics, an old anchor -- with M rendered **as it is now**: its current
   identity.
2. **Each of those again with M rendered as one of M's own declared pasts.**
   M's `SPECIALIZATIONS` -- composed with its own nested datablocks' in turn
   -- say how M was before and that its old builds hold. Only those: E's
   pins never pick an older M on their own.
3. E **as it is**, with M as one of its declared pasts: E unchanged, M
   changed in a way M vouches for.

Each is a hash, looked up in E's journal (`SPECIALIZATION_EVENTS`, data still
there). The decision is **local**: E's journal, and E's and M's class
declarations. M's journal is read only to leave out pasts of M it never
recorded, which keeps the compositions few and changes no answer
(`MAX_SPECIALIZATION_VARIANTS` caps them). Each class vouches for its own past:
a rename is declared once, by the class whose field it is, and every datablock
holding one of its instances finds what it built before.

The combinations are `_specialization_variants_()`; `specializations()` lists
the declared ones only, and `find_specialization()` says which, of all, a
build would install.

### An example

```python
class M(Datablock):
    VERSION = '1'
    TOPICS = {'weights': DATAFILE('w.pt')}
    @dataclass
    class VAR(Datablock.VAR):
        n: int = 1

class E(Datablock):
    VERSION = '1'
    TOPICS = {'scores': DATAFILE('scores.csv')}
    @dataclass
    class VAR(Datablock.VAR):
        model: M = None
        k: int = 1
```

| day | what happens |
|---|---|
| 1 | `E(model=M(n=1)).build_tree()`: M builds Y1, E builds X over it. X is filed under a hash naming M version 1 |
| 2 | a bug is fixed in M: `VERSION` `'1'` -> `'2'`, and no specialization, since version 1's weights were wrong |
| 3 | E gains `batch: int = 32` and `VERSION = '2'`, declaring `Specialization(spec={'batch': 32}, topics=SAME, version='1')` -- with batch 32, version 2 computes what version 1 did |
| 4 | `E(model=M(n=1)).build_tree()` |

On day 4:

1. M, bottom up first: not built at version 2, and no specialization, so it
   builds Y2.
2. E's own hash names M version 2: not built.
3. E's specialization drops `batch`, takes E version 1 -- and renders M as it
   is now, version 2. Not X's hash.
4. With M as one of its pasts: M declares none.
5. Nothing found: E builds XX over Y2. X stays where it is, under its own
   hash.

Had day 2 been a refactor that changes nothing M computes, M would declare
`Specialization(spec={}, topics=SAME, version='1')`. Step 4 renders M as
version 1, the hash is X's, and E adopts X: correct, since M vouches that its
version 1 builds hold.

Without day 3 it is the same: E's hash moved with M's on day 2, nothing is
found under it, and E is built again.

### Old identities: builds from before dbx 2026-12-08

Before dbx 2026-12-08, M rendered in E's signature by its spec alone. Every
build from then is filed under E's **old identity**, which says nothing of
which `VERSION` or `TOPICS` M had: in the example, X's old hash is the same
whichever M version it was computed from, and the day-4 adoption above goes
through -- E's declaration is true of E, and the stale X is adopted. Without
day 3, E simply reads as valid over X.

So E can also try its **old identities**: each of the hashes above with nested
datablocks rendered by spec alone (`Specialization(legacy=['children'])`), with
no declaration. Only when asked -- `build()`, `build_tree()`, `specialize()`,
`try_specialize_tree()`, `find_specialization()` and `UNSAFE_specialize()` take
`old_identities=True`, False by default -- because the check below reads other
datablocks' journals and can take minutes over a large tree. Ask once per tree:
what is adopted is recorded, and later constructions read it with no search.
Without it, a datablock whose only builds are under old identities is built
again. A build X found there is adopted only when each nested
datablock it read has **journal records** -- a `build:end`, a copy, or an
`UNSAFE_redirect` -- under its current identity, or a past its own
specializations declare, dated no later than when X's data was computed:

- X's first build, or copy;
- when X was itself adopted -- its first record an `UNSAFE_redirect`, a
  rename say -- the build that adoption points to, followed through the paths
  it recorded.

In the example: X's data was computed on day 1, and M version 2's first
record is day 2. X read version 1, which nothing vouches for: it is stale, not
adopted, and E builds XX. Had M declared that version 1 holds, its version 1
record from day 1 would vouch, and X would be adopted.

This check is the one non-local step, and it is there only for builds filed
under old identities: a complete hash needs none. Where it is blind, it is
blind toward rebuilding: a nested datablock with no `TOPICS` has no journal
records, and lets the build through; missing records refuse it.

## Locks

With `DBX_DB` set, `UNSAFE_redirect`, `UNSAFE_clear_redirection` and
`UNSAFE_consolidate_redirection` take an exclusive lock on their datablock and
fail at once with `dbx.db.LockHeld` if another process holds one. `wait=True`
waits instead. A specialization found while building a tree is adopted only if
the datablock is not locked. See [CLUSTERS.md](CLUSTERS.md#datablock-locks-across-processes-and-clusters-dbxdb).

## See also

- [DATABLOCKS.md](DATABLOCKS.md): what a datablock is, its hash, and where it
  is stored.
- [JOURNALS.md](JOURNALS.md): reading the journal that redirections are
  recorded in.
- [SHIPPING.md](SHIPPING.md): `UNSAFE_ship` redirects the shipped topics to
  where they landed.
