---
name: writing-dashboards
description: How a project writes its job dashboard - a markdown file of its cluster jobs (`dbx/DASHBOARD.md` in the project) that `hyp --journal --dashboard` opens over the journals, turning its hashes and dbx sessions into links - in format 4 - the header comment (`<!-- dbx-dashboard: 4`, `datalake`, `datalakes`, `anchor_prefix`), job tables found by their `pipeline hash` or `entrypoint hash` and `entrypoint` columns, each job's pipeline hash, entrypoint hash and dbx session in backticks, twins as `a` / `b`, the hidden per-row comment `<!-- dbx: lake= hash= entrypoint= session= -->` with the full values, the Shipments table's `datablocks` classes with their `datablock hash` hashes in the same order; what hyp ignores, how a location carries `|storage options`, `DBX_DASHBOARD`, and the words (agent vs dbx session). Load before creating, converting or editing a dashboard, adding a column or table to one, or when hyp shows a dashboard's hashes unlinked.
---

# Writing a dashboard hyp can read

A project that runs jobs on clusters keeps a **dashboard**: one markdown file that always describes *now* -- what runs,
what is queued, what finished or failed, what moved between lakes. People read it as markdown; `hyp` reads it too
(`hyp --journal --dashboard`), and turns its hashes and dbx sessions into links into the journals. That only works if
the file keeps the format below exactly. The parser is `hyp/dashboard.py`; its module docstring is the reference, this
skill is how to write to it.

## Where it lives, and how hyp finds it

- In the project, at **`dbx/DASHBOARD.md`** (e.g. `acme/acme/dbx/DASHBOARD.md` for a package `acme`): `hyp --journal`
  opens `dbx/DASHBOARD.md` under the current directory without being asked.
- Elsewhere, or from another machine: `hyp --journal --dashboard PATH`, or `DBX_DASHBOARD=PATH`. A PATH can be an
  fsspec URL with its own storage options after a `|`, quoted in a shell:
  `DBX_DASHBOARD='ssh://ws/home/me/acme/acme/dbx/DASHBOARD.md|key_filename=~/.ssh/id_ws'`.
- A datalake path in the header is read on the dashboard's own host: a dashboard opened over `ssh://ws/...` finds its
  `/data/me/datalake` there.
- A datalake may also be named by its NFS share, `nfs://server/export/path` -- what a journal entry records as its
  `datalake` since dbx 2026-12-17 (`dbx.nfs`). hyp reads it where hyp itself runs, at wherever that machine mounts
  the share, never on the dashboard's host; on a machine that does not mount it, it fails rather than read the same
  path there. Write a plain path or an `sftp://` URL for a lake hyp reaches only through another host -- another
  cluster's, in `datalakes` -- and don't paste an entry's `nfs://` datalake there.
- With `DBX_DATALAKE` unset, hyp takes the header's `datalake` (so placed, with the dashboard's `|options`) as the
  journal it shows; each row's links still go to that row's own lake.

## The header

The file **starts** with an HTML comment holding YAML; nothing may come before it:

```markdown
<!-- dbx-dashboard: 4
datalake: /data/me/datalake
datalakes:
  west: sftp://sftp-west/data/me/datalake
anchor_prefix: acme.dbx.datablocks.
-->
# DASHBOARD
```

- `4` is the format's version (since 2026-12-18). Converting: format 2's one `dbx hash` column is `pipeline hash` in a job table and `datablock hash` in Shipments; format 3's job-table `datablock hash` and its comment's `datablock=` are `entrypoint hash` and `entrypoint=`. hyp reads only the version it knows: a dashboard of another version shows as plain
  markdown, with no links, and the status line says which version it found. Bump it only together with `hyp/dashboard.py`.
- `datalake`: the home datalake, where every hash lives unless a row says otherwise.
- `datalakes`: the other clusters' own datalakes, by a short name. A job's row names its cluster; a cluster whose name
  is a key here (any case) builds in that lake. A path or URL may carry `|options`; an `nfs://` URL only where hyp
  runs on a machine mounting that share.
- `anchor_prefix`: the package of the bare datablock class names in the Shipments table (`FooTrain` is
  `acme.dbx.datablocks.FooTrain`).

## Job tables

Any table whose header row has an **`entrypoint`** and a **`pipeline hash`** or **`entrypoint hash`** column is a job table -- Running, Queued,
Proposed, Finished, Failed, as many as the project likes. Columns are found **by name**, so order and extra columns are
free; the names must be exactly these:

```markdown
| cluster | job | agent | entrypoint | pipeline hash | entrypoint hash | dbx session | when | comment |
|---|---|---|---|---|---|---|---|---|
| East | `3f9a1` | train | `acme_eval('fleet_val_tiny_tuned', n_gpus=2)` | `4d4259cc` | `9d1c0ffe` | `7a65493b` | since 12-16 ~13:00 | ... <!-- dbx: lake=home hash=4d4259cce8a0...d018 entrypoint=9d1c0ffe...77ab session=7a65493b-... --> |
| East + West | `109bd` / `4b887` | train | `acme_eval('fleet_val_tiny_det', n_gpus=4)` | `b4393e6c` | `e0f1a2b3` | `5c1e2f00` / `9d8a7b11` | queued | twins <!-- dbx: lake=home hash=... entrypoint=... session=... --><!-- dbx: lake=west hash=... entrypoint=... session=... --> |
```

- **`entrypoint`**: the call as it would be typed, preset and all. It names the pipeline, so no class column is
  needed.
- **`pipeline hash`**: the **pipeline's own hash** -- `p.hash` of the pipeline the entrypoint creates -- its first
  eight hex characters, **in backticks**. hyp looks it up in the pipeline journal, which holds every pipeline. `--`
  when there is none (a Proposed row whose preset does not exist yet).
- **`entrypoint hash`**: the pipeline's **entry datablock's** hash -- `p.entry.hash`, what the job built -- the same way. hyp finds its
  anchor by the pipeline journal's entrypaths, then the datablock in its anchor's build journal. Each in its own
  column: a datablock's hash under `pipeline hash` finds no pipeline. Either column may be left out.
- **`dbx session`**: the dbx session the job was submitted in (`DBX_SESSION`, readable from the job's pod env), first
  eight characters, in backticks. Twins -- one run submitted to two clusters -- give both, `` `a` / `b` ``, in the
  order of the `cluster` cell (`East + West`). `--` when unknown.
- **`cluster`**: one name, or twins joined by ` + ` or ` / `. A name that is a `datalakes` key sends that job's links
  to that lake; any other name (`East`) means home.
- Everything else -- `job`, `agent`, times, comments -- hyp shows as written.

Get the pipeline hash from the entrypoint, without journaling a `create` entry (see the skill `surveying-pipelines`):

```python
import acme.dbx.pipelines as P
p = P.acme_eval('fleet_val_tiny_tuned', journal=False)
p.hash          # the pipeline hash column (first 8)
p.entry.hash    # the entrypoint hash column (first 8)
```

### The hidden row comment

The visible cells keep 8-character prefixes; the full values go in a comment at the **end of the row's last cell**,
one per job, twins two, in the `cluster` cell's order:

```
<!-- dbx: lake=<home|a datalakes key> hash=<full pipeline hash> entrypoint=<full entry datablock hash> session=<full DBX_SESSION> -->
```

hyp hides it when it shows the text, and uses it to complete a prefix (`hash=`, `entrypoint=` and `session=` -- in Shipments, `datablock=` -- whose value
starts with the cell's prefix). `lake=` overrides the `cluster` cell; a value `--` is ignored. Without the comment a row still
links, by prefix and by cluster.

## The Shipments table

Data moved between lakes, laid out like a job table. Its header has a **`datablocks`** and a **`datablock hash`**
column, and no `entrypoint`:

```markdown
| direction | datablocks | datablock hash | what | size | dbx session | state | comment |
|---|---|---|---|---|---|---|---|
| East → West | FooTrain, FooClips | `79fc7add`, `38ff5840` | the 1-epoch training and its clips | 12 GiB | `1b2c3d4e` | done | |
```

- **`datablocks`**: the moved datablocks' bare classes (anchors), comma-separated, not backticked -- `anchor_prefix`
  completes each (`FooTrain` is `acme.dbx.datablocks.FooTrain`).
- **`datablock hash`**: their hashes, 8 lower-case hex or more each, in backticks, comma-separated, **in the same order** as
  `datablocks`: the n-th hash is the n-th class's. `--` in both for a shipment of no datablock.
- A row's links all go to its first comment's `lake=`, else home (the table has no `cluster`). Full hashes may go
  in comments' `datablock=`, one comment per datablock; each completes the hash it begins with, whatever its order. These link to each datablock's own journal, not the pipeline
  journal.

## What hyp ignores

Every other table and all prose: notes, conventions, "data staged" lists, legends. A table hyp should not read must
simply have neither `pipeline hash` or `entrypoint hash` with `entrypoint` (a job table) nor `datablock hash` with `datablocks` (Shipments). Hashes in prose stay plain text.

## Words

- **agent**: the Claude Code session that submitted or owns a row. Never "session" alone.
- **dbx session**: a dbx run's journal id (`DBX_SESSION`).
- **pipeline hash**: a pipeline's hash. **entrypoint hash**: a job's entry datablock's. **datablock hash**: in Shipments, a moved datablock's, beside its class in `datablocks`.
- Say "datablock", never "block".

## Checking it

```bash
hyp --journal --dashboard path/to/DASHBOARD.md
```

The dashboard opens over the journal with every link it found drawn as a link; a cell that should link but is
plain text breaks a rule above (a column name, the backticks, lower-case hex of 8 or more). A hash that does not open
says "not in the pipeline journal" in the status line -- most often a
pipeline built only on another cluster (its row needs that cluster's lake), a datablock hash put in `pipeline hash`, or a
typo. After a format change, every row's hashes are recomputed from its `entrypoint`, not edited by hand.

## Why

The dashboard first had one `hash` column holding the entry datablock's hash, beside the entrypoint. Readers took it
for the pipeline's, and hyp could not link it to the run that made it. Format 2 (2026-12-16) gives the pipeline's own
hash, found by hash alone in the pipeline journal, and drops the class column: the entrypoint already names it.
