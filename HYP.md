# hyp

`hyp` is a map of texts by meaning. Each text is a point on a disk, and texts
that say similar things land near each other, so a datalake's thousands of
pipeline runs, or a directory's notes, can be browsed as clusters instead of
lists. It has two main modes:

- **`--journal`**: a dbx datalake, read from its journals -- every pipeline
  created in it, every datablock of one class, or every `dbx.exec` command.
- **`--think`**: a directory's files -- markdowns, pdfs, code, any text --
  and the Claude conversations you have about them.

hyp ships with dbx as a package of its own. Nothing in dbx imports `hyp`;
`hyp` imports dbx only to read a datalake.

## Quickstart

```bash
brew install ollama          # once: the local model server hyp embeds with; hyp starts it itself

hyp --journal                                   # the pipelines in DBX_DATALAKE with an entry datablock built, redirected or copied in
hyp --journal --filter 'tag=^myproj\.'          #   only those whose tag starts with myproj.
hyp --journal --filter 'tag=^myproj\.' --ece ckpt   #   a checkpointed still counting as built
hyp --journal --pipelines-with-journaled-entrypoints-only   # those with an entry datablock that wrote any build journal entry
hyp --journal --pipelines-all                   # every pipeline created, built or not
hyp --journal myproj.models.Classifier          # every datablock of a Datablock class (its full class name)
hyp --journal myproj.models.Classifier --filter 'event=build:end'
hyp --journal exec                              # every dbx.exec command, labeled by its # comment
hyp --journal exec --filter 'success=False'     #   only those that failed

hyp --think                   # the .md and .pdf files under the current directory (or --dir DIR)
hyp --think --dir DIR --claude-login   # once per DIR: log in the Claude Code of DIR's sessions, in DIR/.claude

hyp                          # a small demo set of texts, to try the interface
```

Add `--fg` to keep hyp in the terminal (and see its output there), `--reset`
to throw away what hyp stored and start over.

| Do this | To |
|---|---|
| hover; hold Shift | see a point's 5 nearest neighbors; name what separates it from each ([Arrows](#arrows)) |
| left click | open the point's window (a pipeline, datablock or document); in the demo, center it |
| right click | a pipeline's entry datablocks, a datablock's session-mates, a document's placement; on empty disk, type something new |
| drag; scroll; the Home key (fn+← on a Mac), or a double click off the disk | move around; zoom; back to the starting view, centered and unzoomed |
| top bar: **journal**, **filter**, **pipelines**, **qualified names** | switch journal, filter it, show the pipelines whose entry datablocks were constructed (the default), journaled, or all of them; label points by their full tags |
| top left: **reload**, **re-embed** | read the source again; embed everything afresh |
| Esc while loading | stop the load |

## How it works

A **point** is one text: a pipeline's spec, a datablock's journal entry, a
document. hyp turns each into a vector with an **embedding model** --
`nomic-embed-text` by default, an open text-embedding model by Nomic AI that
Ollama runs on this machine, so your texts never leave it -- and lays the
vectors out on the Poincaré disk with UMAP's hyperbolic embedding. The
hyperbolic disk has room at its edge for many clusters at once; zooming and
dragging move through it.

Embedding is the slow part, so hyp keeps what it has done. A **corpus** is
one source's points, their vectors and their layout, stored together. Each
launch reads the source, embeds only what is new or changed, and shows the
rest at once. A datalake's corpora live in the datalake (`{DBX_DATALAKE}/.hyp`),
so whoever opens it next reuses them. `--reset` discards a corpus;
**re-embed** rebuilds it. Where each corpus lives is in the
[Appendix](#where-corpora-are-stored).

## `--journal`: a datalake

hyp reads the datalake dbx uses, `DBX_DATALAKE` (and `DBX_STORAGE_OPTIONS`),
as every datablock resolves it. There are three journals to look at, all
built from dbx's journal rows and drawn the same way, but each answering a
different question:

- **pipelines**, `hyp --journal`: what have we run, across every project?
- **datablocks**, `hyp --journal ANCHOR`: what has been built of this one class?
- **exec**, `hyp --journal exec`: what commands were run, and what did each do?
  See [below](#the-dbxexec-commands-hyp---journal-exec).

The first two side by side:

| | **Pipelines**: `hyp --journal` | **Datablocks**: `hyp --journal ANCHOR` |
|---|---|---|
| The question | what have we run, across every project? | what has been built of this one class? |
| Read from | the pipeline journal, `dbx.pipejournal()` | ANCHOR's build journal: ANCHOR is a Datablock class's full name (`myproj.models.Classifier`), the directory its datablocks are stored under |
| One point per | pipeline -- every run of it with the same spec folded together, listing every entry datablock (entrypoint) it created | datablock -- its newest journal entry |
| Labeled | the tag without its module, `qualname:name`; its description, below it; the spec's `VAR.name` where the tag does not end with it; the version; the datetime | the tag without its module; the full tag; the description, below it; the datetime |
| `--filter` matches | each `create` entry, before the runs are folded | each journal entry, before the newest is taken -- so `event=build:end` shows each datablock's last finished build |
| Narrow by entrypoint | the **pipelines** menu: constructed entry datablocks (the default), journaled, or all | -- |
| Left click | the pipeline's window: its spec, its runs, its entry datablocks, **diff** against other runs | the datablock's window: its journal events, newest entry, and its data (**ls**, **read**, **view**, slices) |
| Right click | its entry datablocks, to open | the other datablocks its `dbx.exec` session journaled |

The two connect: a pipeline's window opens its entry datablocks' windows,
the same window a datablock point opens. The **journal** menu in the top bar
switches between the pipelines, the `dbx.exec` commands and any anchor of the
datalake (`dbx.anchors()`), each kept in its own corpus.

### The `dbx.exec` commands: `hyp --journal exec`

A third journal, `exec` (or `.exec`): every command run through `dbx.exec` or
`dbx.pprint`, read from `dbx.execjournal()`, one point each, newest first.
A point is labeled by the command's trailing `# comment`, or by the command
itself where it has none, and embedded by both, so commands run for the same
reason lie together. `--filter` matches the exec journal's columns:
`comment=nightly`, `success=False`, `exec=UNSAFE_`.

- **Left click**: the command's record -- the command as typed, when it ran
  and how long, whether it succeeded, its session, exception and traceback --
  with **session datablocks**, the datablocks its session journaled, each
  opening a datablock's window, and **output**, what the command printed
  when it ran with `capture_output`.
- **Right click**: the session's datablocks, to open.

The name `exec`, like `pipelines`, hides an anchor of that name: an anchor is
reached by its full name, and dbx anchors are classes' full names.

### Choosing what to show

Three settings narrow the view. Only `--filter` applies to every journal,
and it applies differently to each: in the exec journal it matches each
command's row; in the other two, as below.

| Setting | **Pipelines** | **Datablocks** |
|---|---|---|
| `--filter`, the **filter** field | *every* `create` entry is matched; each pipeline is shown with the runs that match, or not at all | *every* journal entry is matched; each datablock is shown as of its newest entry that matches, or not at all |
| the **pipelines** menu, `--pipelines-all`, `--pipelines-*-entrypoints-only` | which pipelines, by their entry datablocks: constructed by default | -- (set it here, and it applies when you switch to the pipelines) |
| `--ece EVENT ...` | adds events that count as *constructed* | -- |

All three apply before anything is embedded, so a narrow view of a big
datalake comes up quickly; the whole journal is still read from the datalake
each time. What they leave out is not embedded, and what was embedded before
keeps its embedding for when it is shown again.

The line at the bottom of the window is the dbx call that reads the same
rows as a dataframe, one per point, and it follows every change to the three
settings. A click copies it. For example,
`hyp --journal pipelines --filter tag=sctx.dbx.pipelines.sc_vqa --pipelines-with-constructed-entrypoints-only`
shows
`dbx.pipejournal(constructed_entrypoints_only=True, tag='sctx.dbx.pipelines.sc_vqa')`.

#### `--filter`

`--filter 'key=pattern, ...'` at the start, or the **filter** field in the
top bar, which shows the filter in effect: click it, edit, and press Enter to
reload with it, or Esc to leave it as it was. Picking another journal from
the **journal** menu clears it.

Each *key* is a journal column, and every key must match. Each *pattern*
matches a value that contains it, or that a regular expression finds in it:
`tag=train` contains, `tag=^myproj\.` starts with, `event=build:end|note`
alternates. A pattern with `*` or `?` and no regex characters is a glob,
matched against the whole value: `tag=myproj.*` is a regex, `tag=myproj*` a
glob. Inside a dict column, `spec=lr=0.1` matches a spec whose `lr` is 0.1;
`var=` is the same as `spec=`, so `var=name=nuplan-v1.1_test_traffic` finds a
pipeline by its preset name. A key the journal has no column for shows
nothing: there is no `name` column. A comma splits only before
another `key=`.

What that means in each journal:

- **Pipelines.** Every `create` entry is matched first, and then the runs
  that match are folded into one row per pipeline: its newest matching run,
  plus their entrypaths. So `session=...` shows the pipelines a session
  created, with that session's runs only. Useful keys: `tag`, `anchor` (the pipeline
  class), `hash`, `version`, `spec`, `ops`, `session`, `revision`. `event`
  is `create` in every row, so it filters nothing.
- **Datablocks.** Every build-journal entry is matched first, and then each
  datablock's newest matching entry is its point. So `event=build:end` shows
  each datablock as of its last finished build -- one whose newest entry is
  a note still shows, from that build -- and a datablock with no finished
  build is left out. Useful keys: `event`, `tag`, `hash`, `session`, `spec`,
  `ops`, `revision`.

`spec` and `ops` are recorded in the entry itself since November 2026; an
older entry records only the path of a side file, which a `spec=` pattern
does not look inside.

#### Which pipelines, by their entry datablocks

Pipelines only. The pipelines menu in the top bar, or a flag at the start;
constructed by default:

| Menu | Flag | Keeps a pipeline whose entry datablock's own journal has |
|---|---|---|
| pipelines with constructed entrypoints | none, or `--pipelines-with-constructed-entrypoints-only` | built, redirected, copied in, updated, touched, noted, or an `--ece` event |
| pipelines with journaled entrypoints | `--pipelines-with-journaled-entrypoints-only` | any build journal entry, whatever its event: a build begun, failed or finished, a note, a clear, a ship -- what `dbx.pipejournal(journaled_entrypoints_only=True)` keeps |
| all pipelines | `--pipelines-all` | -- (every pipeline created, whether or not anything was built) |

It is checked after `--filter`, so only the pipelines the filter keeps have
their entry datablocks' journals read. Each pipeline kept lists only those
entry datablocks. A pipeline without a journaled entrypoint never did anything
with what it created: its tree was only computed, for a hash or a survey, say. Neither says whether a datablock has its data now: that
is `dblk.valid()`, which would mean instantiating every entry datablock.
Neither can see a datablock that reaches an earlier build only by
**specialization**: specialization writes nothing to the datablock's own
journal, so knowing needs the class itself, instantiated with its project.

**`--ece EVENT ...`** (`--extra-construction-events`): events that also
count as *constructed* -- `--ece ckpt` counts a still that checkpointed
(`ckpt=<tag>`). They never count as *valid*.

### A pipeline's window

Its `spec` -- what the pipeline is, its identity -- and its `ops` -- how it
was run, the operational kwargs, which do not change its hash
([DATABLOCKS.md](DATABLOCKS.md#identity-and-operation-spec-vs-ops)) -- as dicts,
then its topics and paths, under a title of tag, `VAR.name` and datetime.
(Entries from before November 2026 may also show a `dfn`.) Its header:

- **the title** -- a menu of every run with that tag, to switch to;
- **constructed entry datablocks** -- each opens that datablock's window;
- **session datablocks** -- every datablock journaled by the same `dbx.exec`
  command (`BuildJournal.session_entries`); none for one run outside it. Its
  last items put a group of them **on a disk of their own**, colored by
  class: the session's; this pipeline's, those whose entries record its
  `pipeline` id; and this tree's, those one `build_tree` wrote, sharing a
  `tree` id. A group of fewer than two has no disk. A click on a point opens
  that datablock's window;
- **tree datablocks** -- in a datablock's window, those of its session that
  share its `tree` id, laid out as the tree they make: each under the one
  whose spec nests it, found by the hash its manifest names it by (or, in an
  entry from before manifests, by its anchor and spec); one nested in two
  under both. Then, for two or more, their disk;
- **diff entry datablocks** -- with two or more constructed: how they differ,
  in a diff window whose **hashes** menu picks each in or out;
- **diff** -- a menu of the other hashes of the same pipeline class in the
  journal, this tag's first, newest first: pick one, and a window shows how
  it and this run differ, side by side (`BuildJournalFrame.diff`). Its last
  item, **several**, starts with every hash of this tag picked instead. In
  the diff window, pick the mode -- `signature`, what the pipeline is; `ops`,
  how it was run; `topics`, each topic's declaration -- whether to keep to
  this tag, and which hashes take part.
  `tag`, `VERSION` and `TOPICS` always come first;
- **output** -- the captured stdout and stderr of the process that ran it,
  its last 1 MB, once that command has ended;
- **quote**, **cite** -- a bash line to copy that remakes the datablock,
  `dbx.pprint "dbx.eval(\"\$myproj.Model(spec={...}, ...)\")"`, or prints its
  cite. Run it as is: only `dbx.eval` reads the nested datablocks back as they
  were. `[ ] --revision=` pins it to the commits the run was made at.

### What an entry shows

An entry's recorded texts come in this order: **cite**, **manifest** (or,
before it was recorded, **spec**), **ops**,
**quote** (laid out as the cite is, a keyword a line), **signature**,
**identity** (an entry's `type` before 2026-12-08, its `manifest` on 2026-12-08), **repr**, **env**. Then where it ran and was read from: a
pipeline's `cluster`, `run` and `log`; `python`
and `host`, the interpreter and machine that wrote it; `gitrepo` and
`wrkrepo`; and `journal_entry_path`, the journal file the entry was read
from (an `ssh://` url for a datalake on another host). Its `datalake` is
shown as that url too, with the path its host recorded under it: on
the datalake's host the datalake is a local path, which means nothing here.
The status line starts with `DBX_DATALAKE=...`, the datalake hyp reads.
An entry's **manifest** -- anchor, hash, VERSION, TOPICS and the whole spec,
each nested datablock as its own manifest -- follows its cite, in place of
its spec. An entry from before 2026-12-07 has none, and shows its spec, each
nested datablock as its anchor and spec alone (that dump holds no TOPICS or
VERSION), never its whole state.
A recorded text longer than 16,000 characters is cut short there, at a
line that says so: click it, or pick the text from **read**, to open all of
it in a window of its own. **read** lists those texts first, then the
topics; a pipeline's window has it too. The captured **output**, shown by
its last 1 MB, and a topic's **read**, by its first 200,000 characters,
say what they left out at a line that opens all of it the same way.
`topics` shows each marker's `doc=` -- commentary, in no hash -- only with
**topic docs** on, in **settings**; `over=`, the range of a placeholder, is
always shown. `redirection` and `topics` fold
by level, as dicts do.

### A datablock's window

Its journal's events, then its newest entry as a pipeline's is shown, with
**session datablocks**, **output**, **quote** and **cite** as above; a
**diff** menu as a pipeline's, of the other hashes of its anchor, read from
the anchor's build journal the first time it is opened; and its data:

- **ls** -- what is at each topic's recorded path, listed over ssh. Nothing
  is instantiated.
- **read** -- the topic's data, read where they are. hyp starts a Ray head on
  the datalake's host (`dbx.SshRay`), with `--remote-python`, and instantiates
  the datablock there at the commits its entry records, through `trueinst()`.
  The first read takes about a minute, later ones seconds. Ray must be the
  same version here and there.
- **view** -- a `DATADICT` of the datablock's -- a topic of its own, or a
  file in a `DATADIR` -- or all of them, read from its recorded path (yaml,
  json or npz) and laid out by what it holds, keys in the order its schema
  declares them. Scalars, short lists and small nested dicts make a table of
  key and value (`val.first.loss`); a list of dicts, a table with a column
  per key, the one naming each row first; a dict too large to table, its
  yaml, last. A 1-D numeric array, or a list of more than 16 numbers, is
  plotted against `<prefix>_step` when the file has one of its length
  (`train_loss` against `train_step`); a 2-D one, a line per column against
  its prefix's step, labelled by the 1-D string array of as many entries
  (`val_accuracy_by_question` by `questions`), or a heatmap past 24 columns.
  All of it is inferred from names and shapes: a hint in the schema would be
  in the datablock's hash. Nothing is instantiated.

  What **view** and **read** wait on before anything can be shown -- a
  DATADIR listed over ssh, a datablock instantiated, a table's or a
  gallery's page -- veils the window with a card in its middle, as loading
  the journal does: what it is doing, a bar with counts where there are
  any (a gallery's page, picture by picture), the time taken and left.
  **Esc** interrupts it.

  **view** also lists, read the same way from the recorded paths:
  - **`<topic>   table`** -- a `DATAFRAME` (a topic, or a file in a
    `DATADIR`; a pattern's file picked from those there): its `.jsonl`,
    `.parquet` or `.csv` rows, 50 a page, **previous** / **next** at the top.
    A column per declared column, in the schema's order; a struct's keys
    flattened (`scores.mean`); a list, a map or a nullable non-struct as its
    compact json, cut at 80 characters; an undeclared column last. Each
    documented column's doc (`Annotated[..., Doc(...)]`) is listed above the
    table.
  - **`<topic>/ …   gallery`** -- a `DATADIR`'s pictures, 24 a page as one
    contact sheet of numbered thumbnails, and under it each picture's number,
    name and placeholder values (`camera=front, frame=024`, by the names the
    `DATADIR` declares) as a link that opens it whole. The listing is read
    once; a page reads only its own pictures (7,206 PNGs list in a second, a
    page in about one).
- **data**, **labels**, **rows**, **tablets**, **workers** -- where the entry
  records `slices` (`DATASLICE(...)` columns): pick a column as data and one
  as labels, and **hyp** samples the table on the datalake's host (64 tablets
  and 4,000 rows by default) and lays the sample out on a disk of its own,
  colored by label.

### A remote datalake

[CLUSTERS.md](CLUSTERS.md) says how to set `DBX_DATALAKE` for a datalake on
an ssh host or an Anyscale workspace, and what to do when connecting fails.

```bash
export DBX_DATALAKE=ssh://wheelbarrow/home/t-9dkarp/datalake    # a Host in ~/.ssh/config
unset DBX_STORAGE_OPTIONS
hyp --journal
```

A typical mistake is a host's path given as if it were local:

```
hyp: cannot open the corpus /home/t-9dkarp/datalake/.hyp (from DBX_DATALAKE; read as a local path):
     OSError: [Errno 45] Operation not supported: '/home/t-9dkarp'
```

Give `DBX_DATALAKE` as the `ssh://` URL instead. Over ssh, a journal is
listed with one `find` on the host and read on `--n-workers` threads (16).

### How a journal point is embedded

Each point's text puts its label -- the tag without its module,
`qualname:name` -- on the first line, and its anchor, spec and signature after it. The label is
turned into a vector of its letter triples (so `gigapath_probe` and
`gigapath_probe_partition` are close), weighted 3 to 1 against the rest,
which the embedding model reads. The result: runs that share a label always
form one cluster, and their specs arrange them within it
(`LabelFirstEmbedder`, `dbxpipelines.entry`). Changing the weight or the
model re-embeds the corpus.

## `--think`: a directory

```bash
hyp --think                        # the current directory
hyp --think --dir ssh://host/notes # any directory, local or an fsspec url
```

Every `.md`, `.markdown` and `.pdf` under `--dir` is a point, and so is every
other file of text -- `solver.py`, `kernel.cpp`, a `Makefile` -- up to 1 MB:
images, archives, binaries and the like are not, nor is a file found to hold
no text. Each is embedded by its name and the start of its text (a pdf's
first 30 pages). Hidden directories,
`node_modules`, `__pycache__`, `site-packages`, `venv`, `env`, `build` and
`dist` are skipped, and at most 5,000 files are taken. An unchanged file is
not read again. hyp writes nothing into the directory except the files and
Claude sessions you make or upload there.

Every directory under `--dir` is a point too, an empty one included,
embedded by its path and the names of the files under it. The disk shows
the directory open -- `--dir` at first -- and only what is in it: its own
files, each labeled by its name, and its own directories, each by its name
and a `/`; what is deeper is not shown. The three kinds of point look apart:
a file is a circle, a directory a square, a turn of a Claude conversation a
diamond.

- a **click on a directory** opens it. The top bar shows where you are as a
  path, `THINK / qm / meas`: a click on any part of it goes back up to that
  directory, `THINK` to `--dir`;
- **hide Claude** / **show Claude**: the Claude conversations' turns, shown
  wherever you are, hidden or shown again.
- **commit** (where `--dir` is the cloud's repository): everything under
  `--dir` committed as it is -- added, changed and deleted -- not pushed.
  A box opens with a message saying what changed, `hyp: 2 changed
  (a.md, b.py), 1 added (c.agda)`: Enter commits with it, or edit it, or
  write your own; Esc cancels.
- **push**: the commits GitHub has not got, pushed -- what a cloud session
  sees. What another computer pushed is brought in first (fetched, and
  yours rebased onto it); where both changed the same lines, nothing is
  changed and the status names the files, to merge by hand.

- **left click** opens a document, filling the window;
- **right click** places it on a 3×3 grid (quarters, halves, center), or
  **edit it** opens a markdown or any other file of text to edit (saved at
  Cmd+S and as its window closes, and then, changed, checked in -- a file
  changed on disk since it was opened is not written over: Cmd+S again
  writes over it, **reload** takes it as it is, and a close sets yours
  aside as `_<name>` (`__<name>`, …, if taken); **reload** discards what is not saved, asking
  first), or
  **ask Claude about it** starts a conversation about it, or **delete …**
  deletes it -- a conversation's turn, the whole conversation and every
  branch going on from it. A menu asks again first, saying what goes and
  whether git can bring it back: where `--dir` is the cloud's repository
  and the file is committed, its deletion is committed (not pushed), and the
  status line gives the `git checkout` that restores it; otherwise it warns
  that it **cannot** be brought back. A conversation in the cloud, or open
  in a window, is not deleted: take it back, or close it, first;
- **right click on empty disk**:
  - **Claude**, a new conversation;
  - **File**, a new file to write in, in the directory open: type its name
    with its extension -- `solver.py`, `kernel.cpp`, `notes.md` -- or a path
    to one, `path/to/solver.py`, its directories made as needed (a leading
    `/`: from `--dir` rather than the directory open); or, for a markdown,
    its first line, which names it. Cmd+S saves and embeds it; a markdown's
    **preview** shows it rendered beside its source;
  - **Directory**, a new one, empty, in the directory open -- `results`, or
    `ml/vae`, its parents made -- and opened. In the cloud's repository it
    holds an empty `.gitkeep`, checked in, as git keeps no empty directory;

  To upload a file of this computer's, drag it onto the window: it is copied
  into the directory open. A file of that name already there is not written
  over: the upload is refused.

  Where `--dir` is the repository conversations are handed off to the cloud
  from (its `.hyp-github`, below), a file made here is committed as its
  window closes, and an uploaded one at once -- committed, not pushed:
  **push** sends them to GitHub, as a hand-off to the cloud does, so a
  cloud conversation can read them, change them and commit the change,
  which **take back** brings here.

Any file of text other than a markdown is shown as code.

Markdowns are rendered -- headings, lists, quotes, code, tables, links, and
` ```mermaid ` diagrams if `mmdc` is installed
(`npm install -g @mermaid-js/mermaid-cli`). Pdfs are rendered page under page.

**In a document's window**, viewed or edited, **Cmd+F** finds: type, and
each match, without regard to case, is selected and scrolled to in turn --
Enter or Cmd+G the next, Shift+Enter or Cmd+Shift+G the one before; Esc
closes the find bar. Scroll with the wheel, arrows or Page Up/Down;
zoom with + and - (Cmd+ and Cmd- in a Claude window), 0 resets; select text
by dragging, Cmd+C copies it; × or Esc closes. Right-click the title bar to
move the window to another slot.

**Layers.** The disk, the placed windows and the center window are three
layers; the front-most one under the mouse gets the clicks. Bring one
forward with the **layers** menu (top left), Tab, or a click where it shows.

### Claude sessions

A conversation with Claude opens in a window in the middle: the transcript
above, a box below. Enter sends, Shift+Enter is a new line. Claude can read,
list and search the documents in `--dir` (`Read`, `Glob`, `Grep`), and
change nothing.

**It runs Claude Code under your own login.** Each turn is one
`claude -p` call, so a Claude subscription covers it; no API key is needed.
hyp keeps its own Claude Code login per directory (its `.claude`, or
`--claude-config-dir`), so these sessions can use a different account than
Claude Code elsewhere. Log it in once with `hyp --think --dir DIR
--claude-login [EMAIL]`, the same `--dir` as the runs it is for (without
one, the current directory) -- a claude.ai account, which handing off to the
phone needs. When a turn says the login expired, run it again.

- **model** (beside the box) switches between the default, `opus`,
  `sonnet` and `haiku`. Under the title: the account, the tokens used and
  their cost at API rates, and what is left of the plan's 5-hour and 7-day
  quota.
- **web access** (settings, off by default) also lets Claude search the web
  and fetch pages. It is off because a session that reads your documents and
  fetches pages could be led to leak one into a URL.

**Each conversation is a markdown** in `--dir` (or `--claude-dir`), saved
after every turn as `claude-session-<started>-<id>.md`. Click its title to
rename it. **Each turn is a point**, labeled `<title> › <what it is about>`
(Claude names the turns in the background), and joined to the turn before
by a faint arrow, so a conversation is drawn as the tree it is. Linked turns
are laid out near each other.

**Branching.** Left-click any turn to open the conversation up to it.
Writing from its last turn goes on; writing from an earlier one starts a new
branch, a markdown of its own, and Claude Code forks the conversation there,
leaving the original as it was. A conversation opened on another machine is
shown, but Claude there does not remember it.

#### Continuing on the phone

**remote**, at the window's top, hands a conversation off, so you can go on
in the Claude app or at claude.ai/code; opening it in hyp again brings what
was said there back.

- **To the cloud** (the default): everything under `--dir` is committed and
  pushed -- a menu asking first, saying what, where that is more than the
  conversation itself: other changes, or commits not pushed yet; a window
  closing hands off its conversation alone, asking nothing -- and a
  cloud session starts on the repository with the whole
  conversation as its first message. Scan the QR code to open it. `--dir`
  must be a git repository whose remote is the GitHub repository named in
  its `.hyp-github`, with the Claude GitHub app installed and `.claude/`
  ignored:

  ```bash
  cd ~/THINK
  echo you/hyp-cloud-think > .hyp-github
  echo .claude/ >> .gitignore
  git init && git remote add origin git@github.com:you/hyp-cloud-think.git
  git add -A && git commit -m notes && git push -u origin main
  ```

  Taking it back stashes your uncommitted work, brings the session and any
  branch it pushed here (`claude --teleport`), merges and pushes, restores
  the stash, and adds the cloud's turns to the file. If both sides went on,
  the cloud's turns come back as a branch. **all to the cloud** (top bar)
  hands off every branch at once.
- **Two computers** on one repository -- each `--dir` a clone of it --
  keep out of each other's way through GitHub. Who has each conversation
  -- a computer, by its host name (or `HYP_MACHINE`), or the cloud -- is
  kept in a ref of its own, `refs/hyp/owner/…`, claimed by a push GitHub
  takes only if no other computer claimed it first: a window opened says
  where the conversation is open elsewhere too, and a conversation in the
  cloud is taken back by one computer only, the other told which. Closing
  a window gives it up. Where another computer has it -- or a hyp that
  stopped left it claimed -- opening it, or handing it off by hand, offers
  **Take it anyway**. Every minute hyp asks GitHub what changed: the
  status says when another computer pushed, and **push** brings it in.
- **Begun on the phone**: a cloud session started in the Claude app on the
  repository, not handed off from hyp, becomes one of hyp's conversations.
  hyp writes a block into the repository's `CLAUDE.md` (between
  `<!-- hyp: begin` and `<!-- hyp: end -->`, rewritten by hyp; the rest is
  yours) and a script, `.hyp/cloud-conversation.py`, and commits both, as
  it first polls: the block tells such a session to run the script once,
  which writes the conversation's file -- its title, its cloud session's
  id, no turns yet -- and to push its branch. hyp's poll finds the file on
  the session's `claude/…` branch, commits it here, and shows it as a point
  saying *begun in the cloud*: open it, and the conversation is brought
  home, as a take-back brings any.
- **Renamed in the cloud**: ask the cloud session to rename the
  conversation -- "call this *Twin primes*" -- and, as `CLAUDE.md` tells
  it, it runs `.hyp/cloud-conversation.py --rename`, which retitles the
  conversation's file, and pushes its branch; taken back, the conversation
  comes home under the new title (unless it was renamed in hyp
  meanwhile). The app's own rename button does not reach hyp: Claude Code
  offers no way to read a cloud session's name. The other way round, a
  conversation renamed in hyp asks its cloud session to rename itself as
  it is next handed off -- one message from hyp, with any turns to catch
  up on.
- **By Remote Control** (setting **hand off to the cloud** off): hyp keeps
  the session running in a hidden terminal and connects it to the phone.
  It lives only while hyp runs, at about 250 MB a session. If Claude Code
  asks its one-time questions, run `claude --remote-control` once in the
  directory and answer them.

With **sessions on remote** (settings, on by default), every session is
handed off as its window closes, so all but the one open in hyp can be
continued on the phone. A Claude window has two ×s: the **right** one (and
Esc) closes and hands off -- drawn thick and red, in a red ring, whenever
it will -- and the **left** one only closes: saved, kept here, and reopened
at once. A conversation taken back from the cloud keeps its cloud session
to go on in, but is not teleported again as it reopens: what was said there
meanwhile comes home as it is next handed off.

Closing hyp itself hands off every conversation here -- open, or closed
and not away -- to the cloud first, a bar in the middle saying which, so
none is left on a Mac that may sleep (with **sessions on remote** and
**hand off to the cloud** on). Esc stops it, and hyp quits with what was
sent; closing again quits at once. Where it fails -- the push meets
another computer's changes, say -- hyp stays open, says why, and closing
it again quits as it is.

On the disk, a conversation away -- in the cloud or on the phone -- is drawn
hollow and faint; one here, solid; the one open in a window, ringed. The
**points** menu marks them the same way: a hollow, dim diamond for away, a
solid one for here, bright for open.

## Arrows

Hovering a point draws arcs to its 5 nearest neighbors. Each arc is a
direction in meaning -- from this point toward that one. Hold Shift and each
arc is labeled with what that direction means, for example `Test split
toward train split; probe outputs toward raw data-pipeline stages`, over the
evidence: `the same move in 5 other pairs · cos up to 0.97`.

The label isn't read off the two endpoints, whose own labels already say how
they differ. hyp finds where else in the corpus the same direction occurs --
other neighbor pairs that differ the same way, and the points furthest along
it at each end -- and asks Claude (`claude -p`, no tools) to name what they
have in common, in one line. Names are kept with the corpus, so a hover asks
once. In a journal most directions turn out to be a split or a variant; in
documents, a change of subject.

## Controls

| Input | Effect |
|---|---|
| left click | open the point's window; on a Claude turn, go on from it; in the demo, slide the point to the center |
| right click on a point | a pipeline's entry datablocks; a datablock's or a `dbx.exec` command's session datablocks; a document's placement; in the demo, its text |
| right click elsewhere | type a new text -- in `--think`, a Claude question or a new note |
| drag | move the plane; the point grabbed stays under the cursor |
| scroll | zoom |
| hover | the label in full, and arcs to the 5 nearest neighbors (nearest in meaning, so an arc may cross the disk) |
| Shift, while hovering | name each arc's direction |
| the Home key (fn+← on a Mac), or a double click off the disk | back to the starting view: the corpus centered, zoom 1 |
| **reload** (top left) | read the source again and embed what changed |
| **re-embed** | embed everything afresh, dropping points the source no longer has |
| **journal**, **filter**, **pipelines** (top bar) | see [Choosing what to show](#choosing-what-to-show) |
| the line at the bottom | the dbx call that reads what is shown, as a dataframe -- `dbx.pipejournal(...)`, `dbx.buildjournal(...)` or `dbx.execjournal(...)` with the journal, filter and pipelines menu in effect; it changes with them, and a click copies it |
| **qualified names** (top bar; also in **settings**) | label each point by its full tag, `module.qualname:name` -- what a `tag=` filter matches -- rather than `qualname:name`; it only changes the labels drawn, so nothing is re-embedded |
| **points** (top right) | every point, alphabetically: pick one to center it |
| **settings** (top right) | what shows under labels (tags, names, versions, datetimes); line numbers; window title colors; in `--think`, handoff and web access |
| while loading | a card shows the stage, a bar, and the time left; Esc stops it at the next step |
| in a text window | scroll; Left/Right step through the title menu; the triangle by a line, or 1–9, folds nested lines, 0 unfolds; drag, Cmd+A, Cmd+C copy; × or Esc closes |
| lower left | a spinner while loading; an error in red for 15 s (in full in the [log](#running-in-the-background-and-the-log)) |

## Options

```
--journal [pipelines|exec|ANCHOR]          the pipelines, the dbx.exec commands, or ANCHOR's datablocks
--filter 'key=pattern, ...'                filter the journal (regex, matched anywhere in the column)
--pipelines-all                            every pipeline created, built or not
--pipelines-with-journaled-entrypoints-only       only pipelines with an entry datablock that wrote a build journal entry
--pipelines-with-constructed-entrypoints-only   only pipelines with a constructed entry datablock: the default
--ece EVENT ...                            also count these events as constructed (`ckpt`)
--remote-python PATH                       the python on the datalake's host that read runs in
                                           (default $HYP_REMOTE_PYTHON, else the one the entry recorded)
--n-workers N                              threads reading the datalake (16)
--think [--dir DIR]                         a directory's documents (default: the current one)
--claude-dir REL                           save Claude sessions in DIR/REL
--claude-config-dir DIR                    the Claude Code login hyp uses
                                           (default $HYP_CLAUDE_CONFIG_DIR, else --dir's .claude, else ~/.claude)
--claude-login [EMAIL]                     log that Claude Code in, and exit
--fg                                       stay in the terminal
--reset                                    discard the corpus
--data DIR                                 store the corpus somewhere else
--embedder deepseek                        embed with DeepSeek-R1-Distill-Qwen-1.5B (pip install -e '.[hyp-deepseek]')
--embed-model M, --summary-model M         other Ollama models
--seed N                                   the layout's random seed
```

Changing the embedding model re-embeds the corpus.

## Appendix

### Setup

`hyp` runs in dbx's env: `dbx.yml` installs `-e .[all]`, which includes the
`[hyp]` extra; into another env, `pip install -e '.[hyp]'`. The first run
pulls `nomic-embed-text` and `deepseek-r1:1.5b` (one-line summaries) through
Ollama.

### Running in the background, and the log

Started from a terminal, hyp gives the terminal back once its window is up,
and keeps running until you close the window; closing the terminal or Ctrl+C
does not stop it. Its output -- progress, warnings, and the full traceback of
every error the window shows only briefly -- goes to a log instead:

```bash
ls -t ~/.hyp/logs | head -1                                 # the newest
tail -f ~/.hyp/logs/$(ls -t ~/.hyp/logs | head -1)          # follow it while hyp runs
```

The newest 20 logs are kept. An error before the window is up is printed in
the terminal anyway. `--fg` keeps hyp in the terminal instead, its output
there and Ctrl+C stopping it, and so does running it from a script or pipe.

### Where corpora are stored

| Source | Corpus |
|---|---|
| `hyp` (the demo texts, `hyp/seeds.py`) | `~/.hyp/seeds` |
| `hyp --journal` | `{DBX_DATALAKE}/.hyp` |
| `hyp --journal exec` | `{DBX_DATALAKE}/.hyp/exec` |
| `hyp --journal ANCHOR` | `{DBX_DATALAKE}/.hyp/anchors/ANCHOR` |
| `hyp --think` | `~/.hyp/think/<hash of the directory>` |

Each holds `points.jsonl` (the texts), `embeddings.npy`, `layout.npy`, and
`meta.json` naming the embedding model; `notes.json` keeps the arrows'
names, and `--think` corpora `words.json`, the turns' names. `--data`
puts it elsewhere.

A `--journal` corpus is **slim**: its `points.jsonl` keeps of each point only
its key, the text it was embedded from, and its link -- what its vector and
place are made of -- as the journal gives the rest again at every load. It is
written only when a point is added or changes, never for a filter. A corpus
written whole before is rewritten slim once (a datalake's pipelines: 523 MB
to 21 MB).

### Specializing

`hyp.app.Hyp` is the app; a subclass overrides its hooks only: `__source__`,
`__default_data__` and `__data_origin__` (where the corpus comes from),
`__open_point__`, `__submit_text__` and `BOX_HINT` (a text typed on empty
disk), `__wants_text__`, and `__point_label__`, `__point_datetime__`,
`__point_tooltip__`. `hyp.dbxpipelines.HypDbxJournal` is the example.

### Tests

`tests/test_hyp_*.py`, run with the rest of the suite (see Running Tests in
the README).
