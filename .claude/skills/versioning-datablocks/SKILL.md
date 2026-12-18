---
name: versioning-datablocks
description: Every structural change to a Datablock's spec or TOPICS carries a VERSION bump in the same commit - adding, removing or renaming a VAR field, or changing a field's type or meaning; adding, removing or renaming a topic, or changing what a topic declares or what __build__ writes into it - together with the Specialization (version= the old VERSION; for TOPICS, the old declaration and redirect_topics of the unchanged topics) that adopts the old builds when they stay valid, checked before committing; what does not count (a changed default, docstrings, operational args such as description=); what a nested datablock's bump does and does not move in its parents, and what to do about them; and the commit message, which names the old and the new VERSION. Load before adding, removing, renaming or retyping a VAR field, before changing what a field means or what __build__ computes from it, before changing a TOPICS declaration or what a topic holds, before bumping a VERSION, and when reviewing such a change, in dbx or a project on it (sctx).
---

# Versioning datablocks: a structural change bumps VERSION

**Every structural change to a Datablock's spec or its TOPICS carries a VERSION
bump, in the same commit.** The bump says, in the class itself, that what its hashes name
has changed. A reader of the class, a diff or a journal can then see the
change, and attribute every moved hash to it at once (reaching-existing-builds,
"When a hash moves").

## What is structural

A change is structural when it changes what a hash names, or when old builds
could only be adopted through a specialization:

- adding a VAR field, even with a default that reproduces the old behaviour;
- removing a VAR field (`removed_vars` in the specialization);
- renaming a VAR field (`redirect_vars` in the specialization);
- changing a field's type, its units, or what it means -- the same name and
  value now asking for a different computation. Here the hash may not move at
  all, so the bump is the only signal there is;
- changing `TOPICS`: adding, removing or renaming a topic, or changing what a
  topic declares -- a `DATADICT`'s keys, a `DATAFRAME`'s columns, a `DATADIR`'s
  members;
- changing what `__build__` writes into a topic while its declaration stays
  the same.

Not structural, and no bump:

- **a changed default.** The hash of every datablock left at that default moves
  by itself, onto a new computation, and the old builds are still reached by
  passing the old value explicitly. Nothing about the class's structure changed;
- docstrings, comments, a topic's `doc=` (out of the hash since dbx eac47cb);
- operational arguments -- `n_workers`, `journal=`, `description=` -- which are
  outside every hash;
- a Pipeline's VAR: a pipeline stores nothing, so there is nothing for a
  VERSION to re-key. Its datablocks follow this skill.

A change to what `__build__` computes, with the spec unchanged, already needed a
bump before this rule. It still does.

## The bump and the specialization: one commit, in this order

1. **Before the change**, note the hashes and validity of a few built presets
   that use the class. Use `journal=False` (surveying-pipelines). This check
   reads the real datalake's builds, so it keeps the real `DBX_DATALAKE`.
2. **Change the VAR and bump `VERSION`**, e.g. `'1'` to `'2'`.
3. **If the old builds stay valid under the new code**, declare the
   specialization that reaches them. It names the old VERSION and pins the new
   field at the value that reproduces the old computation:

   ```python
   SPECIALIZATIONS = [Datablock.Specialization(spec={'pulp': False}, topics=SAME, version='1',
                                               note="VERSION 2 added pulp; False is what VERSION 1 built")]
   ```

   For a rename, use `redirect_vars={'new': 'old'}`. For a removed field, name
   it at the value the old builds held, `removed_vars={'components': ('images',)}`:
   the past rendering puts it back in its sorted place. Only for builds made at
   that value -- one specialization per value that still holds. If the old builds are no
   longer right -- the field changes what is computed for every value -- declare
   none. The old builds are then unreachable, as they should be.

   **For a TOPICS change**, give the old declaration explicitly: `topics=SAME`
   means today's TOPICS, which no old build has. Name `version=` the old VERSION,
   and list in `redirect_topics` only the topics whose content is unchanged. A
   build then adopts those and writes the changed ones afresh; the `builds`
   column of `dblk.specializations()` lists what it will still write.

   Every specialization the class already had that says `topics=SAME` now means
   the new TOPICS, so rewrite each with the old declaration too. A helper mapped
   over the list is the usual way (see the example below).

   **A bump that re-makes a topic drops it from EVERY specialization**, not
   just the newest. Each specialization is a claim checked against the current
   VERSION: its `redirect_topics` says those topics of that old build are what
   today's code writes. The bump makes that false for every older VERSION that
   granted the topic, and only editing each says so. Leaving the topic out of
   the newest specialization withholds nothing. A datablock is filled from
   every past that resolves, newest first, so an older specialization still
   naming the topic supplies the very files the bump meant to replace, and the
   datablock comes out valid. A class whose older VERSION grants a topic that
   a newer one does not is warned when it is defined
   (`SpecializationGrantWarning`, naming the topic and both VERSIONs). Filter
   the warning only where the newer builds lack the topic for another reason,
   such as partial copies.
4. **Check that the old builds still reach their data** before committing:
   - the hash moved: new hash != old hash;
   - `dblk.find_specialization()` finds the old build, and `dblk.specializations()`
     says why for each one;
   - `p.entry.try_specialize_tree()` adopts it, and `valid()` is True afterwards.

   A build copied in only in part -- say, a Lambda evaluation stopped before its
   videos -- is journaled `UNSAFE_copy_from:PARTIAL`. A specialization adopts
   from it only the topics it copied, and only when it names no others: give
   such builds a specialization whose `redirect_topics` leaves out what was not
   copied (the videos), and the build at the new VERSION writes those afresh. A
   specialization that also names an uncopied topic does not adopt it, and its
   `why` in `specializations()` says "a partial copy". The entry's `copied`
   column names what it brought (since dbx 2026-12-07); an older entry is read
   as every topic but those its note says were skipped, and a topic whose path
   is not there is never adopted. A partial copy found under a datablock's old
   identity as it is (`old_identities=True`, nested datablocks by spec alone)
   needs no declaration: it is adopted for what it copied, the rest built in
   place by the same code.
5. **Commit** the VAR change, the bump and the specialization together.

## Nesting

A nested datablock enters its parent's hash by its **identity**: in the parent's
signature it renders as `{'spec': ..., 'version': ..., 'topics': ...}`, its own
nested datablocks so in turn (dbx 2026-12-08; before, by its spec alone). So any change to the child -- a field, a VERSION
bump, a TOPICS change -- moves every hash above it, and the parents need no
bump of their own.

- **When the child's old builds stay valid**, its specialization says so
  (`version=` the old VERSION, the pins, the old TOPICS), as above. dbx
  composes it into each parent's (`_specialization_variants_`): the parents
  need no specialization of their own, and `try_specialize_tree()` adopts the
  whole tree.
- **When they do not**, declare none: the child and everything above it are
  built again, as they should be. Never bump the child without deciding which.

Check with `p.entry.walk_tree()` hashes before and after, and
`try_specialize_tree()`.

A build from before dbx 2026-12-08 is reached with no declaration, but only
with `old_identities=True` (`build_tree`, `try_specialize_tree`, ...; off by
default, as it is slow), and only if each child it read has journal records,
as it is now or as a past its own specializations declare, by when that build
was computed.

Datablocks in a VAR list, tuple or dict -- recursively -- are nested the
same way (dbx 2026-12-07): each by its spec, composed by its path
(`nested={'evals[1]': ...}`), walked as `evals[0]`, `models['base']`, ... A
build of such a field from before then was hashed from their repr -- tag, ops,
datalake and all -- and is reached only by
`Specialization(..., legacy=['containers'])`, and only while they still
construct as they did.

## Example

```python
class Juice(Datablock):
    VERSION = '2'                     # was '1'
    SPECIALIZATIONS = [Datablock.Specialization(spec={'pulp': False}, topics=SAME, version='1',
                                                note="VERSION 2 added pulp; False is what VERSION 1 built")]

    @dataclass
    class VAR(Datablock.VAR):
        apples: Apples = None
        ratio: float = 0.5
        pulp: bool = False            # new
```

A TOPICS change, sctx b018209: SCVQAEval VERSION 7 -> 8, whose `summary`
`DATADICT` gained `mean` and `table`, and each question's chance and label
shares. `_before_summary_scores_` maps each existing specialization to VERSION
7's TOPICS and VERSION, with `redirect_topics` naming every topic but `summary`
and `config`. A rebuild adopts the responses and writes only those two:

```python
def _before_summary_scores_(sp):
    return dataclasses.replace(sp,
                               topics=_VQA_EVAL_7_TOPICS_ if sp.topics is SAME else sp.topics,
                               version='7' if sp.version is ABSENT else sp.version,
                               redirect_topics=('questions', 'responses', 'logs', 'viz'))

VQA_EVAL_SPECIALIZATIONS = [_before_summary_scores_(sp) for sp in [...]]
```

The case that prompted this rule: sctx 6988ac9 gave SCClips the field `command`
(default False), with a specialization but no VERSION bump. Every SCClips hash
moved, and those of the VQA evaluations and detection labels nested over them.
Finding the cause took a bisection.

## Commit message

Name the class, the old and new VERSION, the structural change, and what adopts
the old builds:

```
Juice VERSION 1 -> 2: VAR field pulp: bool = False added; Specialization(spec={'pulp': False}, version='1') adopts the VERSION 1 builds
```

When nothing adopts them, say so: `...; no specialization: VERSION 1 builds are stale`.
