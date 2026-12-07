---
name: versioning-datablocks
description: Every structural change to a Datablock's spec carries a VERSION bump in the same commit - adding, removing or renaming a VAR field, or changing a field's type or meaning - together with the Specialization (version= the old VERSION) that adopts the old builds when they stay valid, checked before committing; what does not count (a changed default, docstrings, operational args such as description=); what a nested datablock's bump does and does not move in its parents, and what to do about them; and the commit message, which names the old and the new VERSION. Load before adding, removing, renaming or retyping a VAR field, before changing what a field means or what __build__ computes from it, before bumping a VERSION, and when reviewing such a change, in dbx or a project on it (sctx).
---

# Versioning datablocks: a structural spec change bumps VERSION

**Every structural change to a Datablock's spec carries a VERSION bump, in the
same commit.** The bump says, in the class itself, that what its hashes name
has changed. A reader of the class, a diff or a journal can then see the
change, and attribute every moved hash to it at once (reaching-existing-builds,
"When a hash moves").

## What is structural

A change is structural when it changes what a hash names, or when old builds
could only be adopted through a specialization:

- adding a VAR field, even with a default that reproduces the old behaviour;
- removing a VAR field;
- renaming a VAR field (`redirect_vars` in the specialization);
- changing a field's type, its units, or what it means -- the same name and
  value now asking for a different computation. Here the hash may not move at
  all, so the bump is the only signal there is.

Not structural, and no bump:

- **a changed default.** The hash of every datablock left at that default moves
  by itself, onto a new computation, and the old builds are still reached by
  passing the old value explicitly. Nothing about the class's structure changed;
- docstrings, comments, topic `doc=` (out of the hash since dbx eac47cb);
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

   For a rename, use `redirect_vars={'new': 'old'}`. If the old builds are no
   longer right -- the field changes what is computed for every value -- declare
   none. The old builds are then unreachable, as they should be.
4. **Check that the old builds still reach their data** before committing:
   - the hash moved: new hash != old hash;
   - `dblk.find_specialization()` finds the old build, and `dblk.specializations()`
     says why for each one;
   - `p.entry.try_specialize_tree()` adopts it, and `valid()` is True afterwards.
5. **Commit** the VAR change, the bump and the specialization together.

## Nesting

A nested datablock enters its parent's hash by its **spec alone, never its
VERSION**. That gives two cases.

- **A structural change to the child moves the parents' hashes with it.** The
  new field is rendered into the child's spec, so every parent hash moves.
  dbx composes the child's specializations into each parent's
  (`_specialization_variants_`). The parents need no bump and no
  specialization of their own: `try_specialize_tree()` adopts the whole tree.
  This was checked on 2026-12-07 with a child given a field and VERSION 1 -> 2:
  the parent's hash moved, and both were adopted.
- **A VERSION bump of the child alone moves no parent hash.** That is a
  behaviour change with the spec unchanged. The parents keep their hashes, still
  read as valid, and their outputs were computed from the child's old
  behaviour. Do one of these:
  - put the change in the child's VAR, as a field whose new value moves every
    hash above it (preferred: the change is then a structural spec change and
    the first case applies). For example, sctx 2ac8ef8 put the lane-closure
    rule's numbers into the scenarios' VAR;
  - or bump every datablock that consumes the child's output too, in the same
    commit.

  Check either way with `p.entry.walk_tree()` hashes, before and after.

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
