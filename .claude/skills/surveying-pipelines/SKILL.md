---
name: surveying-pipelines
description: How to write a script that surveys pipelines without building them - a hash check, a survey of presets, a comparison of hashes before and after a rename, a reachability or rename check, anything that calls `P.sc_x(name).entry`, `.hash`, `.entrypath` or `create()` over many presets - which must pass the operational `journal=False` to every pipeline and, when it only computes hashes, run with `DBX_DATALAKE` on a scratch datalake as well, because every `.entry` of a journaled pipeline writes a `create` entry into the real datalake's pipeline journal. Load before writing or running a hash check, a preset survey, a rename check or a hash comparison, in dbx or a project on it (sctx).
---

# Surveying pipelines: hash checks, preset surveys, rename checks

A survey asks many pipelines for their trees and builds none of them: it
computes hashes, walks preset trees, compares hashes across a rename, or checks
which old builds a new tree can reach. Asking a pipeline for its tree --
`p.entry`, `p.entrypoint`, `p.entrypath`, `p.create()`, and so `p.entry.hash`
-- creates it, and a journaled pipeline records every creation as a `create`
entry in its datalake's pipeline journal, `<datalake>/.pipelines/`. By default
only a call that passes `journal=True` is journaled, as a build does; but a
class that says `JOURNAL = True` (`@pipeline(journal=True)`, as older project
code has it) journals every call that does not pass `journal=False`. A survey of
every preset of such a pipeline therefore writes one entry per preset, per run, into the real journal, each
under a directory tree of its own.

## Do both

1. **Pass `journal=False` to every pipeline.** It is operational: the hash,
   the tree and the entrypath are the same, and the creation writes no entry.
   `@pipeline` entrypoint functions take it and never pass it on to the function
   (dbx `c305f93` and later; an older dbx refuses the keyword).
2. **Run with `DBX_DATALAKE` on a scratch datalake**, when the script only
   computes hashes -- e.g. `$TEAM/.claude/scratch/<session>/lake`. A hash does
   not depend on the datalake, so the answers are the same, and anything that
   still writes -- a pipeline built without `journal=False`, a nested pipeline
   another entrypoint creates, a session index -- writes there.

```bash
mkdir -p $TEAM/.claude/scratch/vqa/lake
DBX_DATALAKE=$TEAM/.claude/scratch/vqa/lake python survey.py
```

```python
import sctx.dbx.pipelines as P

hashes = {name: P.sc_vqa_eval(name, journal=False).entry.hash for name in names}
```

A check that must look at the real datalake's builds -- whether a tree is
valid, which old builds a specialization adopts -- cannot move the datalake:
its datablocks would look in the scratch one and find nothing. It still passes
`journal=False`, and only reads.

`journal=False` turns off one pipeline's own `create` entry. A nested pipeline
that an entrypoint function creates with its own call (`leaf(name).entry` inside
`root`) is a separate pipeline, and journals unless it is given `journal=False`
too. The scratch datalake catches those.

## Why

On 2026-12-03 and 2026-12-04 the hash checks for the SCRecordings rename
(`$TEAM/tmp/hashcheck-recordings` and runs from other directories) called
`getattr(P, fn)(name).entry` over every preset, in dozens of sessions. They
wrote well over 100,000 `create` entries into the real datalake's pipeline
journals, 60,744 of them into ScVqaEvalPipeline's alone, for 47,424 distinct
presets. Compacting the pipeline journals then took about 40 minutes and 13 GB
of memory, a quarter of an hour of it removing the 129,000 directories those
entries had made under ScVqaEvalPipeline. Afterwards 115,299 of the entries were
deleted by hand. Compaction keeps the newest `create` of each pipeline, so it
cannot drop them: each is a pipeline of its own.
