---
name: python-style
description: The Python style rules in this repo that are not about class layout - one entry per line in a dict or keyword call that spans lines, and one parameter per line in a def whose parameters span lines; blank lines as PEP 8 has them, never more: two around a top-level definition, one between methods; a Datablock instance is named dblk or datablock, never block, in code and in prose, including what is said to the user; the dbx-free code and data structures a Datablock wraps are its backend, backblock or backend datablock, always with a lower-case d; imports go at module level, except to break a circular import or to defer a heavy or questionable dependency like torch or ray; strings are formatted with f-strings, not % or .format(), except for a named template filled elsewhere; a section of computation is bracketed in log lines with Datalog.section(), not hand-written BEGIN/END lines; dbx commands are run through dbx.exec or dbx.pprint, even from Python, so that the exec journal records them; and docstrings and comments carry no reStructuredText or Sphinx markup - no :meth:/:func:/:class: roles (name it in single backticks), no double backticks, no :: before an example, no #: comments; a string meant to hold backticks, as a Markdown fence, is not a docstring and stays. Load when writing or reviewing any Python in dbx or hyp, writing a docstring or comment, adding an import, formatting a string, logging the start and end of a step, or running a dbx command. For member order and private naming, load class-layout.
---

# Python style

Eight rules, and the few exceptions each one allows. Member order and naming
inside a class are covered in class-layout. This skill covers everything else
in a Python file.

## Imports go at module level

Every import goes at the top of the module, not inside a function or
method. That way a reader can see everything a module depends on in one
place, and a missing package fails when the module is imported, not halfway
through a build.

An import moves out of the header only for a specific reason, and the reason
has to apply to that import:

1. **A circular import.** Two dbx modules need each other, and importing one
   at module level would run before the other has finished defining its
   names. Import inside the function that needs it, and add a comment saying
   which module causes the cycle.
2. **A heavy or questionable dependency**, such as torch, ray or
   google.cloud: one that is slow to import, not always installed, or that
   has side effects on import. The repo handles these in two ways:

   - A **guarded module-level import** when the module uses the package in
     many places and can run without it:

     ```python
     try:
         import torch
         _TORCH_AVAILABLE = True
     except ImportError:
         _TORCH_AVAILABLE = False
     ```

     Code that uses the package checks the flag. Do not import the package
     again inside the function.
   - An **import inside the function** when only one or two paths need the
     package (`import ray` in the ray executor, `from google.cloud import
     storage` on the GCS path). A user who never takes that path never pays
     for the import.

Neither exception covers the standard library or packages the repo always
installs: `pprint`, `json`, `argparse`, `yaml`, `numpy`, `pandas`, `fsspec`.
Those go at the top. Some existing code imports them inside functions. That
is not a precedent: when you edit a function like that, move the import to
the top of the module.

**Watch the names a module-level import adds.** `dbx/__init__` star-imports
`databits`, `datablocks`, `journals` and the other modules that have no
`__all__`, so every name imported at the top of one of them becomes a `dbx`
name too. A later module can replace an earlier one's name. `import pprint`
in `datablocks` replaced `dbx.pprint`, the function from `databits`. `from
tqdm import tqdm` replaced `dbx.tqdm`, the module, with the function. Import
in a form that adds no clashing name, such as `from pprint import pformat`,
`import tqdm` called as `tqdm.tqdm(...)`, or `databits.eval` through `from .
import databits`, and compare `dir(dbx)` before and after. A private alias
also works, because a star import skips names that start with an underscore:
`databits` imports `pprint as _pprint_`.

Moving an import to the top also changes what a test's `monkeypatch` sees:
`from .store import Store` binds the class when the module is imported, so a
test that patches `hyp.store.Store` no longer reaches it. Import the module
and call `store.Store(...)`, rather than editing the test.

A test module follows the same rule. A missing optional dependency is
handled as described in running-tests, not by importing inside the test.

## Call a Datablock instance `dblk` or `datablock`, never `block`

A variable, parameter or attribute holding a Datablock instance is named
`dblk` (or `datablock`, where a longer name reads better), and so are the
words for it in docstrings, comments, messages, docs, commit messages and
anything said to the user: "the datablock", not "the block". `block` is too
generic -- a code block, a block of rows, a blocking call, a Kube or Ray
resource -- and a reader cannot tell from the name that it
is the thing with a hash, an anchor and a journal.

```python
def runs(dblk, *, open=None): ...
for dblk in pipeline.walk(): ...
```

A Datablock *class* is `cls` or `dblk_cls`. A name built on it says `datablock`
in full: `Datastack.datablock(i)`, `n_datablocks`, `valid_datablocks`,
`__datablock__`, a stack's `DATABLOCK`, `_datablock_record_`. Every such name
was renamed from its `block` form on 2026-12-08; the public ones keep the old
name as a delegate (`Datastack._RENAMED_`), and a subclass declaring an old
one is warned and taken as declaring the new, so do not write the old forms
in new code. "block" stays only where it is not a Datablock: a transformer
block (`capture_blocks`), an API's content block, a markdown block, a chunk of
bytes, an SSH `Host` block, `ray start --block`, a blocking call. A run of
consecutive sample indices is a **chunk** (`chunk_size`), never a block.

### A Datablock's dbx-free side is its backend

The dbx-free code and data structures a Datablock wraps -- the module it calls
to build and read (a class's `BACKEND`, e.g. `sctx.models.qwen_vl`), and the
plain class over its topics' files (e.g. `sctx`'s `Recordings`) -- are its
**backend**, also called its **backblock** or **backend datablock**, in code,
docs and anything said to the user. Lower-case "datablock" there, always:
a backend datablock is not a dbx `Datablock` and must not read as one. A
capital D means dbx's class and nothing else. "Backblock" is the one
"-block" word allowed; a Datablock is still never a "block".

## Format strings with f-strings

Build strings with f-strings, not `%` and not `.format()`:

```python
raise ValueError(f"{self.__class__.__name__}: no entry for {key!r}")
```

The value is written where it appears in the output, so a reader does not
have to match up positions in an argument list.

This includes log messages: write `self.log.info(f"Saved checkpoint:
{filename}")`, not `self.log.info("Saved checkpoint: %s", filename)`.

One exception:

- **A named template filled in somewhere else.** If a format string is a
  constant defined once and filled at several call sites, it cannot be an
  f-string, because an f-string is evaluated where it is written. Name the
  fields and use `.format()` with keywords:
  `cls.COMPACTED.format(anchor=anchor)`, `SYSTEM.format(root=..., tools=...)`.
  Never use positional `{}` in a template like that.

Format codes that are not string formatting are not affected:
`time.strftime('%Y-%m-%dT%H:%M:%S')`, `squeue -o %t`, and similar arguments
passed to other programs stay as they are.

## No reStructuredText or Sphinx markup in docstrings and comments

This repo does not build its docs with Sphinx, so reStructuredText markup in a
docstring or comment only makes it harder to read where it is actually read:
in the source. None of it:

- **No roles.** Not `:meth:`, `:func:`, `:class:`, `:attr:`, `:mod:`, `:data:`,
  `:exc:` or `:obj:`. Name a function, method, class or attribute in plain
  backticks:

  ```python
  """`UNSAFE_clear_redirection` undoes it, and is the only thing that does."""
  ```

- **No double backticks.** A literal value, command or path goes in single
  backticks, the same as a name: `DBX_LOG_TREE=1`, `dbx.pprint "..."`,
  `{datalake}/.hyp`.
- **No `::` before an example.** End the sentence with a colon and indent the
  example under it:

  ```python
  """A line reads:

      main:-------- 2026-10-01T12:03:44.123456: VERBOSE: anchor/key: message
  """
  ```

- **No `#:` comments.** A comment above an attribute is a plain `#` comment.

All of these were converted in passes on 2026-10-22 and 2026-11-04 -- the second
with the tokenizer, touching docstrings and comments only -- so any you find came
back in a later edit. Fix it when you see it, and never write one: `:meth:` included. The numpydoc headings
(`Parameters`, `Returns` or `Example` underlined with `-------`) are still in
about 68 docstrings, and were left for a separate pass.

## One entry per line in a dict or keyword call that spans lines

A dict literal, a `dict(...)`, a topic marker's call (`DATADICT`, `DATAFRAME`,
`DATADIR`, `DATAFILE`, `DATASLICE`) -- any call that is a list of named
entries -- puts each entry on its own line once it does not fit on one, aligned
under the first. A leading positional (a marker's filename) stays on the
opening line:

```python
paths = dict(databases=self.path('databases', ensure_dirpath=True),
             sr=self.path('sr', ensure_dirpath=True),
             cameras_dirpath=self.path('cameras', ensure_dirpath=True))

'config': DATADICT('config.yaml',
                   version='str',
                   scenery=dict(hash='str', anchorkeypath='str'),
                   scenes='int',
                   doc='what the run resolved'),
```

An entry is found by scanning down one column, not by reading a paragraph of
`key=value, key=value` wrapped wherever 120 characters fell. Short ones that
fit on one line stay there -- `dict(hash='str', anchorkeypath='str')`, a
two-key `over=`. A long string inside an entry may run past 120 rather than be
split mid-phrase. The pass on sctx (2026-11-13) was made with an AST-checked
rewrite: the syntax tree before and after must be identical.

## One parameter per line in a def whose parameters span lines

A `def` whose parameters do not fit on one line puts **each parameter on its own
line**, aligned under the first, the same rule as a dict's entries above. The
bare `*` (and `/`) gets a line of its own, and the return annotation follows the
closing parenthesis on the last parameter's line:

```python
def train(model: vqa.VQAProtocol,
          *,
          clips,
          adapter_dirpath,
          views: str = 'front3',
          n_epochs: int = 1,
          lr: float = 1e-4,
          log=print) -> dict:
```

not a paragraph of parameters wrapped wherever 120 characters fell:

```python
def train(model: vqa.VQAProtocol, *, clips, adapter_dirpath, views: str = 'front3', n_epochs: int = 1,
          lr: float = 1e-4, log=print) -> dict:
```

A signature that fits on one line stays on one line. A reader looks for a
parameter, its type and its default by scanning down one column; and a diff
adding or changing one parameter touches one line. The pass on sctx
(2026-12-03) was made with an AST-checked rewrite, like the dicts': the syntax
tree before and after must be identical.

## Blank lines: two around a top-level definition, one between methods, never more

As PEP 8 has them: **two** blank lines before and after a top-level `def` or
`class`, **one** between the methods of a class, and at most one inside a
function, to separate its steps. Never three or more anywhere: a run of blank
lines is what is left where code was deleted, and it reads as a gap where
something is missing. When you delete a function or a block, delete the blank
lines that went with it, so that what remains is spaced as above.

A section banner (`# ----` lines naming a part of a module) counts as a
top-level definition: two blank lines before it and after it.

## Bracket a section of computation with `Datalog.section`

To log where a step starts and ends, use `section` on the log, not a
hand-written pair of BEGIN and END lines:

```python
with self.log.section(f"Copying files from {anchorkeypath}"):
    ...
```

It writes `>>>--- text` before the body and `<<<--- text` after it, at
VERBOSE by default. Pass the level as the second argument, for example
`self.log.section("Forming var from spec", 'detailed')`. The closing line is
written however the body ends, and reads `<<<--- text: raised ValueError`
when it raises. A hand-written END line is skipped by an exception, and a log
where a step opens and never closes cannot be read for where it failed.

For a `log=` argument, which may be any object with the level methods, use
`log_section(log, text, level)` from `dbx.journals` instead.
`Datalog.section` calls it.

`section` lines are ordinary lines at their level, under the view's name. The
build of a subtree has its own banners, `Datalog.subtree`, at the TREE level.
Use those only for that.

## Run dbx commands through `dbx.exec` or `dbx.pprint`

Run a dbx command through `dbx.exec` or `dbx.pprint`, from the shell or from
Python, not by calling the datablocks directly. `exec` writes one row to the exec
journal for each command, when the command finishes or fails. The row holds
the command's text, its trailing `# comment`, and the build session every
datablock it builds writes under. `pprint` runs through `exec` and also prints
the result. A build called directly from Python leaves no row, so the
journal cannot say what produced the datablock or why.

```bash
dbx.pprint "dblk = pkg.MyDatablock(spec={'x': 1}); dblk.build(); dblk.read()  # why it was run"
```

```python
dbx.exec("dblk = pkg.MyDatablock(spec={'x': 1}); dblk.build()  # why it was run")
dbx.pprint("pkg.MyDatablock(spec={'x': 1}).read()")
```

Add `--capture-output` (or `capture_output=True`) to keep what the command
printed, too. `dbx.eval` only resolves a `@`, `$` or `#` term and writes
nothing to the journal, so run a term inside `exec` or `pprint` when the run
has to be recorded.
