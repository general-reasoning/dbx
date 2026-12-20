# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Changed

- **`--claude-login` says where the login goes.** `--help`, HYP.md and the
  window's not-logged-in hint give `hyp --think --dir DIR --claude-login`: the
  login is kept in DIR/.claude, so it takes the same `--dir` as the runs.
- **`hyp --docs` is now `hyp --think`.** Same mode, new flag name; `--docs` is gone.

### Fixed

- **hyp: a right click on a document no longer crashes hyp as the mouse
  moves.** The disk asked every popup for a scrollbar drag, which only a
  menu has.
- **hyp --think: Claude Code's errors read as it wrote them.** Its screen
  places words by moving the cursor; those moves are spaces again, and the
  message is kept to 400 characters, not cut to its last 160.
- **hyp --think: a handoff from a --dir spelled in another case.** On macOS
  `--dir ~/think` is the repository git calls `~/THINK`; the handoff's
  `git add` was given `../think/...`, outside it, and failed. The repository
  is now spelled as `--dir` is.
- **hyp: a diff no longer says "no difference" where the hashes differ in identity.** `tag`, `VERSION` and `TOPICS`
  are the identity a signature is weighed beside, and the table and tree dropped them from the verdict: four hashes
  of one signature but two VERSIONs read as "no difference in signature among these 4". Now a layout says that only
  where every field agrees, the headers among them, and where it does it adds that their hashes differ all the same,
  so the other modes are where to look (`diff_agree`, `diff_nothing`).
- **hyp: the picture window no longer crashes when the mouse is over its x** -- its rect kept the name that became
  the method letting go of the decoder, so pygame was handed a bound method.
- **A datablock an older entry recorded as its `__repr__` is read as its spec.** `Datablock.__repr__` writes the whole
  state -- every operational keyword -- and each spec value as the repr of the value, and entries before 2026-12-07
  recorded a nested datablock that way. Read back as a signature, such a text was split at its first `=`, which lands
  inside `spec=`: `diff` grew a leaf keyed by half a class name, and every other hash read `N/A` against it. One, or a
  tuple of them, is now structured as its spec alone, each value read back (`_signature_datablock_spec_`), so it lines
  up with the same field recorded as a spec.
- **hyp: a `cite` and a `quote` are laid out from the spec the entry records**, as the `spec` section is (`cite_text`,
  `specline_text`), rather than parsed back out of their own text -- which held each nested datablock as one long
  `__repr__` and, past a certain depth, was shown raw. A quote keeps its operational keywords, each a line after the
  spec: it is the line that runs the build again. Both are still embedded in a point as recorded, so no point moves.
- **hyp: text longer than its window has a scrollbar down the right**, dragged, with a click on the track jumping to it.
  It is wrapped to one width a frame: wrapping it twice -- full, then a strip narrower for the bar -- dropped the
  selection at every redraw, so no text in a window taller than itself could be dragged over, selected with Cmd+A, or
  clicked as a link, which is what the "cut short" line is.

### Added

- **hyp --think: renamed in hyp, the cloud session is asked to follow.**
  A conversation keeps the title its cloud session last knew
  (`cloud_title`, in its front matter); handed off again under another, the
  session is asked in one message from hyp to rename itself -- ahead of the
  turns to catch up on, where there are any.
- **hyp --think: rename a conversation from the cloud by asking.**
  `CLAUDE.md` tells a cloud session asked to rename its conversation to run
  `.hyp/cloud-conversation.py --rename "<title>"` (`--file` for a hyp
  conversation whose file has no cloud id yet), commit and push; a
  take-back adopts the title -- the file's, or, newer, the one on a cloud
  session's `claude/*` branch, which `claude --teleport` does not always
  check out (`claude.cloud_title`) -- unless renamed here and not yet saved
  (`CloudHandoff._adopt_title_`).
- **hyp --think: closing hyp hands off everything here, with a bar.**
  Every conversation here, open or closed and not away, is pushed and
  handed off to the cloud as hyp is closed: one job, "handing off before
  quitting", a conversation at a time; Esc stops it, closing again quits.
  A failure keeps hyp open, saying why. `Hyp.__before_quit__`, for a
  specialization's last work.
- **hyp --think: where each conversation is, at a glance.** On the disk a
  conversation away (cloud or phone) is hollow and faint, one here solid,
  the one open ringed (`Hyp.__points_emphasis__`); the points menu marks
  them alike (`Dropdown(styles=)`, `Hyp.__points_styles__`).
- **hyp --think: two closes, and fast reopens.** A Claude window's left ×
  closes it and nothing more; the right × (and Esc) closes and hands off,
  drawn thick and red in a red ring where it will. Reopening a conversation
  that is here, its cloud session only kept, no longer teleports it -- a
  slow `claude --teleport` at every reopen; what was said in the cloud
  meanwhile comes home at its next hand-off.
- **hyp --think: a conversation begun on the phone.** hyp writes a block
  into the repository's `CLAUDE.md`, and `.hyp/cloud-conversation.py`,
  telling a cloud session hyp did not start to write its conversation's
  file -- its id read from `CLAUDE_CODE_REMOTE_SESSION_ID`, `cse_…` as
  `session_…` -- and push it. hyp's poll finds such files on the cloud
  sessions' `claude/*` branches, commits them, and shows each as a point,
  *begun in the cloud*; opened, it is taken back.
- **hyp --think: take it anyway.** A conversation another computer has --
  or one a hyp that stopped left claimed -- is offered to take anyway, by
  a menu, as its window opens and as it is handed off by hand
  (`claude.claim(force=True)`); a take-back from the cloud never is.
- **hyp --think: two computers on one repository, coordinated through
  GitHub.** **push**, and every hand-off's push, brings in what another
  computer pushed first, rebasing onto it, and stops, naming the files,
  where both changed the same lines. Who has each conversation -- a
  computer or the cloud -- is a ref on GitHub, `refs/hyp/owner/…`, claimed
  by a push with `--force-with-lease`: a window opened claims it and says
  where it is open elsewhere too; a hand-off claims it for the cloud; a
  take-back claims it from the cloud, so only one computer takes it back;
  closing a window gives it up. hyp polls GitHub every minute and says
  when another computer pushed.
- **hyp --think: a window closed hands off its conversation alone,** asking
  nothing; only a hand-off by hand asks first, where it would push more.
- **hyp --think: push, apart from commit; a hand-off commits and pushes
  everything, asking first.** **commit**, and every check-in of hyp's own
  -- a file's window closed, a file dropped, a directory made, a deletion
  -- commits without pushing; **push** sends the commits to GitHub. A
  hand-off to the cloud, and **all to the cloud**, commit and push
  everything under `--dir` first, as a cloud session sees only what GitHub
  has: where that is more than the conversations, a menu says what, and
  asks.
- **hyp --think: a commit button.** Everything under `--dir` committed as
  it is and pushed, with a message saying what changed -- each kind counted,
  the first few named -- to keep, edit, or replace with one's own.
- **hyp --think: reload, and no save over a file changed elsewhere.** An
  edited file's window has **reload**, the file as it is on disk -- unsaved
  changes discarded on a second click. A save finds a file changed on disk
  since it was opened and does not write over it: Cmd+S again does, reload
  takes theirs, and a close sets yours aside as `_<name>` (`__<name>`, …, if taken).
- **hyp --think: edit any file, and find in it.** A right click on a
  markdown or any other file of text offers **edit it**: opened as a new
  file is, saved at Cmd+S and as it closes, and checked in then, if it
  changed. **Cmd+F** finds in a document's window, viewed or edited:
  Enter, Cmd+G and Shift+Enter step through the matches.
- **hyp --think: delete a file or a conversation.** A right click on a
  point offers **delete …**: a menu asks again, naming what goes -- a
  conversation's branches with it -- and whether git can bring it back.
  Committed, the deletion is committed and pushed and the status line
  gives the `git checkout` that restores it; not, it warns it cannot be
  undone. Refused for a conversation in the cloud or open in a window.
  **Upload** leaves the menu: a file dropped on the window is uploaded.
- **hyp --think: a new directory.** A right click on empty disk offers
  **Directory**: made empty in the directory open (`ml/vae`, its parents
  too) and opened; in the cloud's repository, a `.gitkeep` checked in to
  keep it. An empty directory is a point too.
- **hyp --think: the directory tree on the disk.** Each directory is a
  point of its own. The disk shows the directory open and only what is in
  it -- its own files and directories, named there -- a click on a
  directory opening it; the top bar shows where you are as a path,
  `THINK / qm / meas`, each part a click back up to it. A file is drawn a
  circle, a directory a square, a Claude turn a diamond. **hide Claude**
  hides the conversations' turns, shown otherwise wherever you are. A new
  file -- `path/to/solver.py`, its directories made -- and a dropped file
  land in the directory open.
- **hyp --think: files of any kind, and uploads.** Every file of text under
  `--dir` is a point -- code too, shown as a code block -- not only markdowns
  and pdfs. A right click on empty disk offers **File** -- a name with its
  extension (`solver.py`) makes that file to write in; anything else, a
  markdown, as before -- and a local file dropped on the window is copied into `--dir`,
  refused if one of its name is there.
  Where `--dir` is the cloud handoff's repository, each is committed and
  pushed (a written file as its window closes), for cloud conversations to
  read and change.
- **`--claude-login` goes on to open `--think`.** Logged in, it opens the
  window instead of exiting; the Claude Code session for Remote Control's
  one-time questions opens only on a yes (default no -- the cloud handoff,
  the default, does not need them).
- **A class is warned when an older VERSION's specialization grants a topic a newer one does not**
  (`SpecializationGrantWarning`, when the class is defined, naming the topic and both VERSIONs). Each specialization
  is checked against the current VERSION, and a datablock is filled from every past that resolves, newest first: a
  topic left out of the newest specialization only, after a bump re-made it, was supplied by an older one -- the
  very files the bump meant to replace -- and the datablock came out valid. A VERSION's topics are the union of its
  specializations', so a second one for partial copies hides nothing. versioning-datablocks says to drop such a
  topic from every specialization.
- **A Kube Job is named after the preset it runs.** A pipeline's run is `<user>-<fn>-<preset>-<5 hex>`, from its
  tag (`module.fn:preset`), the preset losing its beginning to fit 63 characters -- its end tells presets apart --
  and the class and method following only if they fit; the full tag annotates the Job (`dbx/tag`), with its
  expression (`dbx/expression`), and is in the run's record. `Runs`' printout, `Runs.dash()` and
  `KubeCluster.jobs()` / `dbx.kubejobs` show it, read from an older run's expression. Untagged runs are named as
  before; existing runs, and their resubmissions, keep their names.
- **A still's checkpoints by step.** `StillBase.find_ckpt(step=None, *, pull=False)` is the checkpoint at that step,
  through the topic's redirection -- with `pull=True` a local copy, intact-checked, raising when it is not -- and
  the latest for None (`CheckpointBuilder.find_ckpt` too); `ckpt_steps` lists the steps. A subclass's VAR declaring
  `ckpt_builder_step: int | None` warm-starts from its `ckpt_builder`'s checkpoint at that step rather than the
  latest; read only where declared, so no other still's hash moves.
- **`Run.resubmit(**overrides)`, `Runs.resubmit`: launch a journaled run again.** Exactly what its `job:submit`
  record holds -- cluster, command and expression, revision pinned, image, venv, env, resources, a Kube Job's whole
  manifest -- as a new run with a new id, under this session, with only the overrides its kind takes (Kube:
  `deadline_hours`, `ttl_days`, `priority`, `env`); workdirs are not synced again. Journaled `job:submit` where the
  first was, on the pipeline of the hash it had then, whatever today's code makes it, with `resubmit_of` in its
  record. So a pinned run stopped by its deadline resumes at its revision. `BuildJournal.write_as` (and
  `PipeJournal`'s, which files under `.pipelines`) takes `note=`, `cluster=` and `run=`.
- **A diff lists every field when asked**: `BuildJournalFrame.diff(hashes, mode=..., differing=False)`, and
  `BuildJournal.diff`, keep a row per leaf whether or not the hashes agree on it, so what they share reads beside what
  they do not. hyp's diff window has it as a toggle, in every layout.
- **hyp: a diff lays its fields out as a foldable tree.** A third layout, `tree` (`diff_tree`): the table transposed --
  a row per field, a column per hash -- with each field nested under what holds it, `spec.up.spec.n` four rows deep,
  so one nested spec or topic folds away together. The field column stays in view as the tree scrolls across.
- **hyp: a hash in a diff opens its datablock.** Wherever a layout names one -- a table row's first column, the tree's
  heading, the list's legend and values -- it is a link to that datablock's own window (`diff_links`). Part of a line
  is a link where `TextViewer.link_spans` says so, drawn and clicked in its own columns, as a whole line is by `link`.
- **hyp: view a DATADIR's pictures and videos.** The **view** menu offers each DATADIR that declares a picture or a
  video file -- `DATAFILE('{case}.jpg')`, `DATAFILE('{case}.mp4')` -- and picking one lists what is at its recorded
  path, to pick a file from; the file opens in a window of its own (`mediaview.MediaViewer`): a picture scaled to the
  window, a video played at its own rate, worked by the buttons under it -- its start, a frame back, play or pause, a
  frame on -- by Space, Left, Right and Home, and by the bar beside them, dragged to scrub. The list of files stays up
  until its x is clicked (`Dropdown(pinned=True)`, which a click off it neither closes nor takes from the window under
  it), and each file picked takes the open window's place, so one after another can be looked at.
  Videos are decoded by ffmpeg, which joins the `hyp` extra as
  `imageio-ffmpeg`; a window says so where it is not installed. There is no sound.
- **hyp: view a datablock's DATADICTs.** A **view** menu in a datablock's window lays out each `DATADICT` -- a topic,
  or a file in a `DATADIR` -- read from its recorded path: scalars and small dicts as a key/value table, a list of
  dicts as a table, a large dict as its yaml; 1-D arrays plotted against their `<prefix>_step`, 2-D ones as a line per
  column labelled by the matching string array (a training's loss and per-question accuracy curves). Inferred from
  names and shapes, never declared, since a schema hint would be in the hash. Markdown documents in hyp draw an image
  alone in its paragraph from the images they are given (`MarkdownDoc(images=)`); `thinkview.DocViewer` puts a document
  window among a `Hyp`'s viewers. matplotlib joins the `hyp` extra.
- **A `topics` diff mode**: `BuildJournalFrame.diff(hashes, mode='topics')`, and `BuildJournal.diff`, compare each
  topic's declaration as recorded -- marker, file, columns or schema, children, `over=`, `doc=` -- a row per topic
  that differs; the `TOPICS` header row names them only. hyp's diff windows offer it.
- **A partial copy is adopted for what it copied.** An `UNSAFE_copy_from:PARTIAL` entry now names the topics it
  brought whole, `copied`, and a specialization naming only those -- its `redirect_topics`, or its topics -- adopts
  them from it (`Datablock.PARTIAL_SPECIALIZATION_EVENTS`). A specialization naming any topic the copy did not bring
  does not, and says why. An entry from before is read as its recorded topics but those its note says it skipped. So
  an evaluation copied back without its videos stays reachable after a VERSION bump.
- hyp: **diff entry datablocks**, in a pipeline's window with two or more: how they differ, each picked in or out,
  whatever their classes.
- hyp: a **session datablocks** menu ends with disks of their own: the session's datablocks, this pipeline's (its
  `pipeline` id) and this tree's (its `tree` id), each of two or more. Their newest entries are embedded and laid
  out as the main disk's points, colored by class; a click on a point opens its datablock's window.
- hyp: a **topic docs** setting, off at first: a window's `topics` without each marker's `doc=` -- commentary, in no
  hash -- unless it is on; `over=`, the range of a placeholder, is always shown. It changes only what is drawn.
- **`description=`: what a datablock is, in words.** Every Datablock takes it, `None` by default; operational, as
  `tag` is -- out of the hash, the path and `ops`, and out of `quote()` while `None` -- and recorded in every journal
  entry, in the `description` column (`entry.description`). A pipeline preset carries one, which the entrypoint
  function says with `dbx.describe_pipeline(description)`: the pipeline's alone, never its entrypoint's or any
  datablock's of its tree. A call's own (`sc_x(name, description='...')`, never passed to the function) comes first;
  the `create` entry records it. hyp shows it under the tag (setting **descriptions**), its first line on the map and
  the whole of it in full. See PIPELINES.md.
- hyp `--journal`: a line at the bottom of the window gives the dbx call
  that reads what is shown, as a dataframe -- e.g.
  `dbx.pipejournal(constructed_entrypoints_only=True, tag='...')` -- and
  follows the journal, filter and pipelines menu. A click copies it.
- **hyp: qualified names.** A toggle in the top bar, and in **settings**, labels each point by its full tag,
  `module.qualname:name` -- what a `tag=` filter matches -- rather than `qualname:name`. It changes only the labels
  drawn: nothing is re-embedded.
- **PIPELINES.md: pipelines, briefly.** A quickstart with `@dbx.pipeline`, then a pipeline's name (its preset), its
  entrypoint, its tag (`module.qualname:name`, `dbx.entrypoint_tag`), the session it runs in, created and constructed
  entrypoints, and journaling, asked for by the builds: `juice(name, journal=True).entry.build_tree()`.
- **`journal=False`: a pipeline whose creation writes no `PipeJournal` entry.** Operational -- out of the hash and
  out of `Pipeline.operational`, so no datablock of the tree gets it -- and taken by `@pipeline` entrypoint
  functions too (`sc_x(name, journal=False).entry.hash`). For a script that only computes entrypoints or hashes:
  one survey of every preset wrote 60,000 entries of 47,000 pipelines into a datalake's journal.
- **Compaction from the readers: `dbx.execjournal.UNSAFE_compact()`, `dbx.pipejournal.UNSAFE_compact()`,
  `dbx.buildjournal.UNSAFE_compact(anchors)`** -- the `ExecJournal`, `PipeJournal` and `BuildJournal` calls, reached
  as each journal is read. `BuildJournal.UNSAFE_compact` and `PipeJournal.UNSAFE_compact` take anchors as
  `buildjournal` does: an anchor name, a Datablock class or a datablock, one or a list.
- **DATABLOCKS.md: what a datablock is, and its names.** Writing one (`TOPICS` with markers, `VAR`, `__build__`,
  `__read__`, an example that runs), `spec` (the `VAR` fields, in the hash) set against `ops` (operational keywords,
  outside it), where it is stored, the other names -- `VAR`, `var`, `VERSION`, `TOPICS`, `hash`, `signature`, `tag`,
  `anchor`, `key`, `env`, the old `kwargs` and `dfn` -- `env()`, and `quote()` / `cite()`. The README's Datablock
  basics moved there, updated from `TOPICFILES` to `TOPICS` markers; DATASTACKS.md's "VAR vs Runtime Parameters"
  points there.
- **`dbx.pipejournal(journaled_entrypoints_only=True)`: the pipelines whose entry datablocks left a journal entry.** Looser than
  `constructed_entrypoints_only`: an entrypoint counts for any entry at all in its own journal -- a build begun, failed or finished,
  a note, a clear, a ship -- so a pipeline dropped by it never did anything with what it created. Also
  `PipeJournal.collect(journaled_entrypoints_only=True)`. It replaces `valid_only` and `PipeJournal.VALID_EVENTS`: whether a
  datablock has its data is `dblk.valid()`, which a journal cannot answer.
- **hyp: the `dbx.exec` commands, `hyp --journal exec`.** Every command in `dbx.execjournal()` is a point, labeled
  by its `# comment` and embedded by it and the command; its window shows its record, the datablocks its session
  journaled (each opening a datablock's window) and its captured output. The **journal** menu lists `exec` after
  `pipelines`, and `--filter` matches the exec journal's columns. Its corpus is `{DBX_DATALAKE}/.hyp/exec`.
- **hyp: a diff menu in a pipeline's window and a datablock's.** It lists the other hashes of the anchor, the
  window's tag first: picking one opens how the two differ (`BuildJournalFrame.diff`), and **several** opens the diff
  window with every hash of the tag picked, as the **diff** button did. A datablock's are read from its anchor's
  build journal, once.
- **hyp: pipelines by their entry datablocks.** `hyp --journal --pipelines-with-journaled-entrypoints-only` (an entry
  datablock that wrote any build journal entry; `dbx.pipejournal(journaled_entrypoints_only=True)`) and
  `--pipelines-with-constructed-entrypoints-only`, and the **all pipelines** menu in the top bar, show only the
  pipelines with a journaled, or constructed, entry datablock -- checked after `--filter` and before anything is
  embedded. They replace `--pipelines-valid-entrypoints-only` and `--pipelines-constructed-entrypoints-only`.
  `--filter` now filters the pipelines too, and `--ece` is taken with any `--journal`. HYP.md is rewritten: a
  quickstart, and the pipelines and datablocks journals contrasted.
- **A build holds shared locks on its inputs; writers lock what they write; a ship locks a cluster's copy as its pods
  do (`dbx.db`).** With `DBX_DB` set, `build()` holds a shared lock on every Datablock in its VAR subtree -- not what
  `TREE_SKIP_*` exempts -- for the whole build, taken first in the order of their keys. `UNSAFE_clear`,
  `UNSAFE_copy_from` (its source shared), `UNSAFE_redirect`, `UNSAFE_clear_redirection`,
  `UNSAFE_consolidate_redirection` and a still's `UNSAFE_done` lock their datablock exclusive, and `UNSAFE_ship` its
  targets; each fails fast with `dbx.db.LockHeld`, naming the holder, unless `wait=True`. `KubeCluster.mount_sources`
  says what a cluster's pods see mounted, and `KubeCluster.lock_key(path)` is the key a pod there locks *path* by:
  `UNSAFE_ship(targets, cluster=...)` and `UNSAFE_copy_from(url, cluster=...)` lock by it. `dbx.db.lock(key=,
  wait=)`, `dbx.db.lock_many`, `dbx.db.storage_key(path, mounts=)`, `dbx.db.enabled()`; `KubeCluster.path(url)`, the
  inverse of `url`.
- **`dbx.Ray`: the Ray cluster this process is connected to, current as a journal is.** `with dbx.Ray('ray://h:10001'):`
  names the cluster `dbx.remote` -- and `entry.originst()` -- and `dbx.gpu.run` connect to; outside one, `DEFAULT_RAY`'s,
  `DBX_RAY`. A process holds one Ray connection, and connecting to another cluster ends what lives on it, so
  `Ray.connect` refuses it -- `RayReconnectError` -- while a Remote is alive on the old one, or when the old one is not
  dbx's.
- **`dbx.env`: every environment variable dbx reads, in one place.** `dbx.env.VARS` lists them with what each
  says, and `dbx.env.DBX_DATALAKE` -- any of them -- is the variable as it is when accessed, or None when unset or
  empty; dbx reads them there. Called, it is still the specline function: `dbx.env('KEY')`.
- **`DBX_RAY`: the Ray cluster `dbx.remote` connects to when given no `address=`** -- and so `entry.originst()`,
  `rinst()` and `inst(remote=True)`. `DBX_RAY=auto` joins the cluster this host is in, as `address='auto'` does;
  unset, `ray.init()` finds or starts one, as before.

### Changed

- **A nested datablock is in its container's identity by its identity, not its spec alone.** In the signature, in its
  place, it renders as `{'spec': {...}, [its identity entries,] 'version': ..., 'topics': (...)}` (`_typed_identity_`), its
  own nested datablocks so in turn; its tag and ops still are not in it. The signature is a dict of literals, read
  back with `ast.literal_eval`; a dotted name in a pin or rename follows into a nested datablock's fields, and a
  signature diff shows what moved under a container (`spec.model.version`). So a child's
  VERSION bump or TOPICS change moves every hash above it: no container reads as valid over what an earlier version
  of its child computed, and versioning a child no longer means bumping its consumers by hand. **This moves the hash
  of every datablock holding a nested datablock.** With `old_identities=True` -- to `build()`, `build_tree()`, `specialize()`,
  `try_specialize_tree()`, `find_specialization()`, `UNSAFE_specialize()`; False by default, as it is slow -- such a
  datablock also tries its old identity -- nested datablocks by spec alone, what every earlier build is filed under --
  and each of its specializations' so, with no declaration (`Specialization(legacy=['children'])`). Without it, a
  datablock whose builds are all under old identities is built again: run `try_specialize_tree(old_identities=True)`
  over a tree once, and what it adopts is recorded. It adopts a build found there only when each nested datablock it read has
  a journal record -- a build, copy or adoption, under its current identity or any of its pasts (its own
  specializations, its nested datablocks' composed in: `_nested_pasts_`), in either identity -- dating data computed
  by when that build's was: its first build, and each adoption followed to the build it redirects to, an adoption
  recorded later counting by when what it adopted was computed -- a rename's adoption, the day after the builds that
  read it (`_nested_held_`). A build over a child bumped since, with no
  specialization saying its old builds hold, is stale, and is built again. A partial copy
  (`UNSAFE_copy_from:PARTIAL`) found under a datablock's old identity as it is -- its VERSION, TOPICS, every topic --
  is adopted for the topics it copied, the rest built in place: that identity is the datablock's own code, so they
  are what the copy would have held. A declared specialization still adopts from one only when it names no others.

- **Datablocks in a VAR list, tuple or dict are nested, each by its path.** Recursively -- a dict's values by key --
  each enters its container's hash by its spec alone, as a field holding one datablock does, not as its repr, which
  carried its tag, its ops and its datalake. The tree walks (`walk_tree`, `build_tree`, `try_specialize_tree`,
  `valid_var`, `valid_tree`), a build's shared locks and `TREE_SKIP_*` reach them, as `evals[0]`, `models['base']`,
  `runs['a'][1]`, ...; specializations compose per datablock (`Specialization(nested={'evals[1]': ...})`), so a
  container finds its past build when one's hash moved. A container holding no datablock renders as before. **This
  moves the hash of every datablock with such a field.** `Specialization(spec={}, topics=SAME, legacy=['containers'])`
  reconstructs the identity from before -- their repr as they are constructed now -- which reaches an old build
  whose datablocks still construct as they did.
- **A diff goes inside a tuple of specs.** `BuildJournalFrame.diff` (and hyp's diff windows) entered dicts only, so
  one change inside a field holding a tuple of specs -- a comparison's `evals` -- showed the whole tuple for every hash.
  A list or tuple holding a dict is now entered item by item, `spec.evals[1].adapter.lr`, and only the leaves that
  differ are rows. A sequence of plain values, `('q_proj', 'k_proj')`, is still one value.
- **A stack's datablocks are its datablocks, never its blocks.** Every name meaning a Datablock says so
  (2026-12-08): `Datastack.datablock(i)`, `datablocks()`, `n_datablocks`, `__datablock__`, `valid_datablock(s)`,
  `build_datablocks`, `find_datablocks`, `validate_datablock(s)`, `specialize_datablocks`,
  `get_datablock_redirections`, `find_datablock_specializations`, `UNSAFE_clear_datablock(s)`,
  `UNSAFE_copy_datablocks_from`, `UNSAFE_redirect_datablocks`, `DATABLOCK`, `DATABLOCK_SPECIALIZATIONS`,
  `CROSS_CHECK_DATABLOCKS`, `use_datablock_specializations=`, `cross_check_datablocks=`, `InvalidDatablocksError`,
  `Datastack.Specialization(DATABLOCK=)`, `with_datablock=`, and the private helpers and locals (`dblk`). The old
  public names still answer, calling the new ones by name (`Datastack._RENAMED_`); a subclass declaring an old one
  (`BLOCK`, `__block__`, `n_blocks`, `BLOCK_SPECIALIZATIONS`, ...) is warned and declares the new; the old keywords and
  `Specialization(BLOCK=)` are taken. New entries write the new event names (`build_datablocks:end`,
  `UNSAFE_redirect_datablocks:end`, ...). "Block" stays where it is not a Datablock: transformer blocks, API content
  blocks, markdown blocks, bytes, an SSH `Host` block, `ray start --block`; a run of sample indices is a chunk.
- **A stack's identity names its `DATABLOCK=`, not its `BLOCK=`.** This moves the hash of every Datastack that is not
  a Datatable (a table's is `TAB=`, unchanged), and of nothing else: a nested stack enters its parents by its spec.
  `Datastack.Specialization(spec={}, topics=<its TOPICS>, legacy=['BLOCK'])` renders the old name and reaches what was
  built before; a stack declares one to adopt its builds. dbx declares no plain stack; sctx's need one each.
- **A stack's roll**, the record of its datablocks last found valid that `validation='cross_check'` vouches by, is
  `.datablocks/roll` (header `n_datablocks=`), was `.blocks/manifest`: read still where there is no other, and
  removed when the roll is recorded again or forgotten.
- **`identity` -> `identitystr` -> `hash`, one way.** `Datablock.identity()` is the datablock's spec (its
  `signature()`), `version`, `topics` and, for a stack or table, its `DATABLOCK` or `TAB`: exactly the parts of the
  text the hash is the sha256 of, and nothing else. `identitystr()` renders that dict (`_render_identity_`), and the
  signature's text renders `signature()`'s dict; they no longer compute their parts separately. A redirection's
  `paths`, never in the hash, are gone from `identity()` and from the recorded `manifest`; `entry.pretty.identity()`
  has them only where an identity recorded long ago does. Under LEGACY_NORM, `signature()` now has the root kwargs its
  text always had. `tp`, `tpstr`, `CallableTp` and `CallableType`, aliases nothing called, are dropped. No hash moves:
  the whole suite was run checking every identity text against the old code's.
- **`type` is `identity`.** `Datablock.identity()` and `identitystr()` -- the text `hash` is the sha256 of -- are
  `type()` and `typestr()` renamed, with `get_identity`, `get_identitystr`, `specialization_identities` and
  `specialization_identitystrs`; the old names still answer. An entry records it as `identity`, was `type`; its
  `manifest` (`dbx.journals.manifest`, `entry.pretty.manifest`) is recorded as before. Entries written on 2026-12-08,
  under the names of a day (`manifest` for the identity, `passport` for the manifest), read as these: a recorded
  `manifest` is whichever it reads as. hyp shows the identity where the type was. No hash moves.
- **hyp: tree datablocks laid out as their tree.** The **tree datablocks** menu shows each datablock under the one
  whose spec nests it, indented: by the hash a manifest names a child by, or, for an entry from before manifests, by
  the child's anchor and spec. A datablock nested in two is shown under both.

- **An entry records its datablock's `manifest`.** What the datablock is and what it is made of: anchor, hash,
  VERSION, TOPICS -- and a stack's BLOCK, a table's TABLET, its own paths -- and its spec, every VAR field as `type`
  has it, each nested datablock as its own manifest (`dbx.journals.manifest`, `entry.pretty.manifest`). Everything
  `type` holds, and the anchor and hash of the datablock and each nested one. An entry's `spec` records a nested
  datablock as its manifest too, not as yaml's dump of the object -- its every kwarg, `SPECIALIZATIONS` and
  `storage_options`. hyp shows the manifest after the cite, in place of the spec; a spec recorded before, each nested
  datablock as its anchor and spec alone, embedded as recorded so no point moves. hyp: a **tree datablocks** menu in
  a datablock's window, beside **session datablocks**.
- **hyp: tooltips wrap; an entry's spec follows its cite.** A point's tooltip wraps each line at 560 pixels (less in a
  narrow window), so a long description runs down rather than off the screen. An entry window shows **cite**, then
  **spec**, then **ops** and **quote**; a pipeline's `cluster`, `run` and `log` are listed at the bottom, just above
  `python`. A recorded text cut short at 16,000 characters ends at a line that is a link: a click opens all of it in
  a scrollable window of its own, as does its item in **read**, which a pipeline's window now has as well. So does
  the line saying what a captured **output** (its last 1 MB) or a topic's **read** (its first 200,000 characters)
  left out. Text
  windows take clickable lines generally (`TextViewer.link`).

- **hyp `--journal` shows the pipelines with a constructed entry datablock by default**, as
  `--pipelines-with-constructed-entrypoints-only` did: built, redirected, copied in. **`--pipelines-all`** shows every
  pipeline created, as hyp did by default before.

- **`entry_path` is now `journal_entry_path`**: the journal file a row was read from, added on read, never
  stored. Its old name read as the entrypoint's path. A frame that still has `entry_path` is read under the new
  name.
- Journal frames put `python` and `host` beside `env`, `gitrepo` and `wrkrepo`, at the back.
- hyp: an entry shows cite, ops, quote, spec, signature, type, repr, env; the quote laid out as its cite is
  (embedded as recorded, so no point moves); then `python`, `host`, `gitrepo`, `wrkrepo`, `journal_entry_path`.
  Its `datalake` shows as the url it is read through, with the path its host recorded under it; the status line
  starts with `DBX_DATALAKE=...`.

- hyp `--journal pipelines`: `--filter` matches every `create` entry before
  the runs are folded, as `dbx.pipejournal(**filters)` does, rather than each
  pipeline's newest run. A pipeline shows with its matching runs only.
- **A call's `journal=True` journals a pipeline its class does not.** `journal=`, when a call gives it, decides
  whether its creation is journaled, over the class's `JOURNAL` (still False by default) -- before, a class that did
  not journal ignored it. So a pipeline is defined plain, `@dbx.pipeline`, asking for a tree or a hash writes nothing,
  and a build asks: `juice(name, journal=True).entry.build_tree()`. PIPELINES.md, JOURNALS.md and the
  defining-pipelines and surveying-pipelines skills say so.
- **Sessions are under `<datalake>/.sessions/<session>/`, were `<datalake>/.journal/sessions/<session>/`** --
  their index, captured output and now their environment (`BuildJournal.SESSIONS`). An entry or capture path
  recorded before still names the old place, which is copied, not moved.
- **An entry's `env` is the path of its session's environment file**, written once per session as
  `.sessions/<session>/env/env-<sha>.yaml`, not 17 KB of YAML in every entry -- most of a journal's bytes:
  1.05 of the 1.23 GB a pipeline class's compacted journal took in memory. `read('env')` reads either kind.
- **`UNSAFE_compact` holds less in memory and removes faster, and says what it is doing.** Per-file frames
  are let go once concatenated, the pipelines' deduplication works on the few columns it needs, the written
  file is checked 10,000 rows at a time, and a journal of more than 5,000 entry files compacts alone whatever
  `n_workers` (8 at once had filled a 32 GiB container). Emptied directories go a level at a time on 16
  threads, removed outright on a local filesystem (`rmdir` keeps a non-empty one) -- never a subtree at
  once. Each journal logs `compacting <path>` and shows `READING`, `REMOVING N file(s)` and `REMOVING N
  dir(s) if emptied` bars with its path.
- **The exec journal is under `<datalake>/.exec/.journal/`, was `<datalake>/.journal/exec/`** -- as the pipelines'
  is under `.pipelines/.../.journal/`. `ExecJournal.ANCHOR` is `.exec`; `ExecJournal.dirpath`,
  `write_exec_journal`, `read_exec_journal` and `ExecJournal.UNSAFE_compact` all go there. An exec journal at the
  old place is not read: copy its files to the new one.
- **`UNSAFE_compact`'s results: `unreadable`, was `kept`; a pipeline class not importable here is plain
  `compacted`.** `ExecJournal`, `BuildJournal` and `PipeJournal` -- the last newly -- count the entry files left as
  they are because they could not be read in `unreadable`; `kept` read as if no entry had been kept. A pipeline
  class that does not import here -- renamed, removed, or importable only at a pinned revision -- was reported as
  `compacted: class no longer imports`, as if its entries were dropped for it; it is `compacted`, and with
  `unjournaled=True` its row's new `note` says `not importable here; JOURNAL unchecked`.
- **`construct_only` is `constructed_entrypoints_only`**, in `dbx.pipejournal` and `PipeJournal.collect`, as hyp's
  `--pipelines-with-constructed-entrypoints-only` says it. The old name, and `valid_only` and `built_only`, raise a
  `TypeError` saying what replaced them, rather than pass on as a column filter that matches nothing.
- **`Datastack` has a module of its own, `dbx.datastacks`, and DATASTACK.md is DATASTACKS.md.** `Datastack`,
  `InvalidBlocksError` and the callables a stack hands its executor (`UNSAFE_clear_block_callable`, the
  `Datablock*Checker`s, ...) move out of `dbx.datablocks`, which keeps `Datablock`. `dbx.Datastack` is unchanged, and
  `from dbx.datablocks import Datastack, InvalidBlocksError` still works, as do pickles made before the move. No hash
  moves: a stack's hash is its own class's, not `Datastack`'s.
- **The pin shim's source is `dbx/_pin_.py`, was `dbx/_pinshim_.py`.** It is still shipped to Ray workers as
  `dbxpinshim.py`, its hook `dbxpinshim.setup`.
- **One module for stills: `dbx.still_base` is merged into `dbx.stills`, and `BaseStill`, `BackendStill` are
  `StillBase`, `StillBackend`.** `from dbx.stills import StillBackend`. Importing `dbx.stills` now needs neither torch
  nor lightning, which is what the separate module was for: `Still` imports them when it trains, its Lightning
  classes (`StillDataModule` and the training callbacks) are made on first use and pickle by reference as before, and
  its `Sampler`, `Loader`, `split_indices` and `DataModule` are imported when first read. `dbx.stills` still offers
  `ChunkShuffleSampler`, `ResumableDataLoader` and the split helpers by name. No still's hash moves.
- **`dbx.image` is `dbx.container`.** The module that builds a container image of a venv's code -- `build`,
  `write_layer`, `acr_login` -- is named for the container, not the picture: `dbx.container.build(venv, ...)`.
- **`dbx.env` is a module, and still makes speclines.** `dbx.env.DBX_RAY` reads a variable (see Added); called,
  `dbx.env('KEY')` is the specline `$dbx.getenv('KEY')`, as it was.
- **One Ray connection for every `Remote`; each pinned by its own actor.** `dbx.remote` connects once and every Remote
  after rides that connection: a Remote's pins -- env vars, the shim's setup hook -- are its actor's runtime_env, not the
  job's, so a Remote at another revision is another worker beside the first, not a new connection that ends it. The
  shim reaches every worker as the job's `py_modules`; the job's `working_dir` is the workspace on Anyscale, as
  `dbx.gpu.run` gives it, else Ray's own -- so a pinned Remote's workers get the workspace too, as an unpinned one's
  always did -- and `pin_mode='pin_root'`'s pins are put first by the shim, ahead of the driver's directory Ray puts on
  a worker's path, where an empty working_dir used to displace it. `dbx.gpu.run` connects the same way, its interpreter
  and env each task's own.
- **A pinned worker checks its pin, and fails loudly.** `check_pinned`: dbx must be imported from a checkout at the
  pinned dbx commit, and a checkout at the pinned project commit be on `sys.path`, or the worker raises
  `PinMismatchError` -- which `dbx.remote` raises where the Remote is asked for. A pin that did not take (a setup hook
  Ray ignored, a path the node cannot see) no longer passes for one that did.
- **Journal compaction removes the directories it empties.** `BuildJournal.UNSAFE_compact` and
  `PipeJournal.UNSAFE_compact` remove, after the entry files, each directory under the anchor those leave empty --
  deepest first, never the anchor's own, never one holding anything else. Their rows gain `dirs`, how many.
- **`dbx.remote(revision=...)` pins by the shim wherever Ray has the setup hook, on this host or not.** `pin_mode='auto'`
  took a temporary `pin_root` whenever no `address` was given -- right only when the worker is on this node, which a Ray
  on this host does not promise: an Anyscale workspace's head offers Ray no CPU, so the worker is on another node, where
  those clones are not, and came up unpinned. Now each worker clones the revision for itself, from the original repos,
  once per node; a `pin_root` passed still means `pin_root`, and a Ray without the hook still falls back to it.
- **`PipeJournal.UNSAFE_compact()` compacts: each pipeline class's journal as one parquet file.** As before it drops
  every `create` entry but the newest per pipeline and entrypath, with their side files, and keeps every `job:*`
  entry; now the entries it keeps are written to the class's compacted file, checked against them first, and the
  entry files are removed -- `SCQAEvalPipeline`'s 11,912 files become 31: that file, and the side files its kept
  entries name. Compacting again merges what was written since and drops its duplicates. Its rows gain `entries` and
  `dropped`.
  `read_hash` finds a pipeline's entry in that file, so `read_refs` does not read the whole journal for it.
- **`dbx.cluster` is `dbx.clusters`; `dbx.cluster('crusoe')` is the cluster.** The module of clusters, runners and runs
  is `dbx.clusters`, and its `cluster()` -- the one typed most -- is re-exported, beside `runner()`: `dbx.cluster(name)`
  for `dbx.cluster.cluster(name)`. The rest is reached through the module (`dbx.clusters.runs`, `dbx.clusters.Runner`,
  `dbx.clusters.clusters()`, which a re-export would have shadowed the module with). A Job evaluates
  `dbx.clusters.run(...)`; a run's record from before names `dbx.cluster.run`.
- **`Datablock.kwargs` is `Datablock.ops`, in the journal too.** A datablock's operational keyword arguments -- those
  its `__init__` does not declare, outside its identity -- are its `ops`: they are options, how it is built, and
  `kwargs` named every keyword argument of a call where these are only a subset. The journal's column is `ops`
  (`entry.read('ops')`); a journal's `kwargs` column, from before, is read as `ops` -- merged, row by row, where a
  journal spans the rename -- and compaction still keeps the `kwargs` side files older entries name. `Pretty` gains
  `spec` and `ops`, the recorded dicts, as `Datablock`'s.

### Removed
- **"subsig", the old name for the signature.** `subsignaturestr`, `subsignature`, `subsig`, `subsigstr`,
  `diffsubsignature` and `diffsubsig` are gone: use `signaturestr`, `signature`, `sigstr`, `diffsignature`/`diffsig`.
  `Datablock.Diff` names its first part `signature`, not `subsig`. `entry.read('subsignature')` and the
  `subsignature=` journal filter are gone too; `entry.read('signature')` still finds a signature recorded in an old
  `subsignature` or `norm` column.

### Fixed

- **Two runs unpacking one shipped topic no longer kill one of them.** `UNSAFE_ship(pack=True)`'s archive is unpacked by
  the first check that finds it, under a lock on `<archive>.lock`; the lock's file was removed afterwards, so a run
  waiting on it held a file that was gone -- `OSError: [Errno 116] Stale file handle` on Lambda's NFS. The file now
  stays, unpack directories are named uniquely across hosts, and an `ESTALE` or `ENOENT` while locking or unpacking
  is taken for another process at it: the archive gone, it has unpacked it; else tried again (`UNPACK_RETRIES`).

- hyp: **diff entry datablocks** could not compare them -- `time data "2026-12-07 10:19:36.087322" doesn't match
  format` -- given the window's rows, every value a string: it is given them as read.

- **By-hash journal reads on an ssh datalake found nothing.** sshfs's `ls` and `cat_file` take no `ssh://host/...`,
  the form dbx has kept paths in since 2026-10-12, and raised FileNotFoundError: every `BuildJournal.read_hash`
  then read the anchor's whole journal. Listed and read by their bare paths now; `fs_full_path` leaves a path
  already in full as it is. `read_refs` reads its blocks in parallel, and the compacted-journal cache is
  thread-safe. A 141-entry session's datablocks: 154 s before, 20 s after.
- hyp: **session datablocks** no longer read a session's pipeline `create` entries, each one compaction dropped
  sought through its pipeline's whole journal; the status line says what is being read. A `redirection` is
  laid out a key a line, so it folds.

- hyp: a datablock's entries read from its anchor's compacted journal named the file `ssh:///...`, without the
  host; they are read through `dbx.fs_full_path`, which keeps it.
- **hyp: a window's session datablocks, from a `dbx.exec` session's index of references.** The index has held
  references to entries (anchor, hash, id) since they replaced paths, and hyp read them as files' paths: every one
  was skipped, and no session datablock was listed. They are read with `BuildJournal.read_refs`, which finds an entry
  wherever it is filed now, a compacted anchor's included.
- **hyp: a compacted datablock's window shows its entries,** read from its anchor's compacted journal.
- **hyp: a filter no longer rewrites the corpus.** Every load wrote the whole corpus back to the datalake, 560 MB
  over ssh for one's pipelines, under "computing hyperbolic UMAP layout"; it is written only when a point is added
  or changes, as "saving the corpus". A `--journal` corpus is slim, too: of each point it keeps only its key,
  embedding text and link, as its journal gives the rest at every load -- 523 MB of points to 21 MB.
- **hyp: a pipeline's label keeps a preset name with dots in it.** The label cut the tag at its last `.`, so
  `sctx.dbx.pipelines.sc_clips:nuscenes-v1.0_val` read `0_val`; it now cuts the module off before the `:` only, and
  reads `sc_clips:nuscenes-v1.0_val`. The line under it no longer repeats the preset name the label ends with.

### Added
- **`BuildJournalFrame.diff(hashes, mode=...)`: datablocks side by side.** `dblk.buildjournal().diff([h1, h2, ...])`
  is a frame with a column per hash: first its `tag`, `VERSION` and `TOPICS`, always, then a row per leaf that
  differs, of the recorded `signature` or `ops`. A hash is a pattern, as a filter on `hash` is: truncated, a regex or
  a glob, matching one hash. `.transpose()` puts the hashes in the rows. Without a list of hashes it is pandas'
  `diff`. `BuildJournal.diff(hashes, mode, anchor=...)` reads an anchor's journal for it. See JOURNALS.md.
- **`DBX_DIRTY=True`: the working tree, as it is.** One variable for the pair a dirty run needs,
  `DBX_USE_WORK_REPO=False` and `DBX_DIRTY_REPO_OK=True`; set when `dbx.databits` is imported, so every reader and
  every child process sees them, and it overrides a `DBX_USE_WORK_REPO=True` a shell profile exports.
- **hyp --think: the phone shows a conversation whole; the tree, its way.** A
  cloud session's first message is the conversation itself, every turn
  written out as it was said, and Claude replies only "Ready." -- not a
  summary; the Mac's turns since are given it the same way (past 200,000
  characters, the files are pointed to instead). Each line joining two turns
  on the disk has an arrowhead, from a turn to the one after it.
- **hyp --think: a turn labeled by its conversation and what it is about.**
  A turn's label is its root conversation's title, cut at a word, then
  `›` and a few words Claude names the turn by -- from what was asked and the
  start of what was answered, not the question alone -- kept in words.json by
  both. Labels on the disk run to 48 characters (`Hyp.LABEL_CHARS`). A
  handoff, to the cloud or by Remote Control, is named as its turn is labeled
  (`claude -n`), so the phone's list says what each session is, not "Hyp
  session handoff". A turn cut short -- `[Request interrupted by user]` -- is
  no turn of its own.
- **hyp --think: a conversation handed off to the cloud, by default.** The
  directory's `.hyp-github` names the GitHub repository its notes are pushed
  to. A handoff commits and pushes the conversation's files and begins a
  Claude Code cloud session on the repository (`claude --cloud`), told to
  read them as the conversation so far; the Mac is free to sleep. Its url is
  a QR code in the window, and kept in the conversation's front matter.
  Reopened -- after a restart too -- it is taken back: `claude --teleport`,
  what is not committed set aside and put back, the cloud's changes merged
  and pushed, and its turns added (`claude.CloudHandoff`). A conversation
  records which Claude Code conversations hold which of its turns (`start`,
  `earlier`), so a branch forks the right one. hyp's own messages begin
  `[hyp]` and are no turns; a message queued while Claude answered is one.
  The setting **hand off to the cloud** off, handoffs go by Remote Control,
  as before. **all to the cloud** hands off every branch on the disk, whole,
  a cloud session each, named by its first turn's label and its last turn's
  name. A branch keeps its cloud session after it is taken back, and goes on
  in it: opened or handed off again, what was said there comes home first
  (`CloudHandoff.sync`); the Mac's turns since are told the cloud in a
  message; and where both went on, the cloud's turns come as a branch of
  their own, which keeps the cloud session.
- **hyp --think: a conversation, turn by turn, a tree.** Every turn of a
  Claude conversation is a point of its own, keyed `<file>#<n>`, embedded by
  what was asked and answered in it alone, labeled by a few words Claude
  names its question by -- asked in the background, 40 at a time, and kept
  in the corpus's `words.json` -- and joined by a line to the turn before
  it. A click on a turn opens the conversation up to it, the box beneath:
  sent from there, it goes on after it, a new branch unless it is its
  branch's last. A branch's first turn forks Claude Code's conversation
  there (`--resume-session-at`, `--fork-session`). A branch is a markdown of
  its own turns only, naming its parent's file and the turns it keeps
  (`parent`, `fork`), its earlier turns assembled from its parents as it is
  opened (`Session.branch`, `Session.path`), and its first turn joined to
  the turn it goes on from. A point's `link` -- another's key -- draws the
  two together in the layout, not the embeddings: their distance shortened
  (`layout.LINK_PULL`), each in the other's neighbor graph, and the linked
  point kept within reach of the other (`layout.LINK_REACH`); a new point
  slides in from the one it is linked to, and points that come and go no
  longer reset the view. The points a source gives are laid out from where
  they were, not afresh, when it gives fewer than are stored.
- **hyp --think: web access.** A setting, off by default and kept with the
  corpus (its `settings.json`), that gives a session's Claude `WebSearch`
  and `WebFetch` besides its read-only tools, from the next turn on and in
  handoffs to the phone; the system prompt and the window say so. Settings
  toggled reach a specialization through `__setting_changed__`.
- **hyp: the Claude Code it runs has a login of its own.** `--claude-config-dir
  DIR`, else `$HYP_CLAUDE_CONFIG_DIR`, else `--think`'s `<dir>/.claude`, is the
  `CLAUDE_CONFIG_DIR` of every Claude Code hyp runs, so a directory's sessions
  -- and the phone they are handed to -- can be on another account than Claude
  Code elsewhere. A session begun under another login is carried over as it
  is resumed. `hyp --think --claude-login [EMAIL]` logs it in -- `claude auth
  login --claudeai` there -- and answers its one-time questions for remote
  handoffs. The window shows the account first, and says how to log in
  there. The phone button is **remote**.
- **hyp: a session handed to the phone shows it whole.** A handoff resumes
  the conversation and types `/remote-control` at its prompt once the screen
  has settled: started with `--remote-control`, the phone was shown only what
  came after. A conversation that has a claude.ai session already -- which a
  resume reconnects to, and which has only what came after it began -- goes
  as a fresh copy without it.
- **hyp --think: a Claude session handed to a phone, and back.** Remote
  Control needs a session that stays, and hyp runs one turn at a time, so a
  session handed off is resumed interactively -- `--resume <id>
  --remote-control` -- in a pseudo-terminal of hyp's own (`claude.Handoff`),
  its screen read for the session's url, shown as a QR code (segno). It is
  saved first. **take back** ends it there and adds the turns made on the
  phone, from Claude Code's own `<id>.jsonl`, to the session's markdown.
  Every session not open in hyp is on remote (**sessions on remote**): handed
  off as hyp starts and as its window closes; opening it in hyp takes it back.
  Handed off before, or begun under another account, it goes as a fresh copy
  of its conversation -- its claude.ai session's records and history
  suppression left out, its chain mended -- so the phone has all of it.
  Closing a session's window hands it off, reopening
  it takes it back; reopened after a quit, what was said since its save comes
  in all the same.
- **hyp gives the terminal back.** Run from one, it goes on in the
  background once its window is up -- a session of its own, its output in
  `~/.hyp/logs` -- and what goes wrong before then is said in the terminal,
  with the exit status. `--fg` keeps the terminal.
- **hyp --think: a markdown, written in place.** A right click on empty disk
  offers Claude or Markdown. Markdown's box, on Enter, begins a new markdown
  -- saved at once as `<first line>.md` in the directory scanned, embedded --
  and opens it in the middle, a Claude session's size, to go on writing
  (`hyp.notes`): Enter a new line, Cmd+S to save, closed saved. Its title,
  its file's name, edits in place as a Claude session's does and renames
  the file, never over another (`EditableTitle`, which both windows now
  share); **preview** splits it, the markdown -- mermaid too -- rendered
  above as it is written below, the bar between them dragged.
- **hyp: a window's title bar places it; Cmd and + or - zoom.** A right click
  on a window's title bar is the place picker for it -- a quadrant, a half,
  or the middle, which expands it to fill the window, a Claude session's
  too, whose window opens at a third. Cmd+= (or +), Cmd+- and Cmd+0 zoom a
  window's text, a Claude transcript's among them.
- **hyp: a re-embed button.** Beside reload: the whole corpus embedded
  afresh, from its source, and laid out anew (`Engine.reembed`); points the
  source no longer gives are dropped. The `--think` **Claude** button is
  gone: a right click opens a session.
- **hyp --think: right click asks Claude.** On empty disk, the box's
  text is the first turn of a new Claude session; on a document, the place
  picker has **ask Claude about it**, a new session with the document's path
  in its box. Before, the typed text was added as a point with no file,
  which could not be opened (`FileNotFoundError` on the text as a path).
- **hyp --think: a Claude session's title is edited in its window.** A
  click on the title edits it; Enter keeps it, into the front matter and the
  transcript's heading, and relabels the session's point, which is dated by
  its last write (`updated`). The window shows the account Claude Code runs
  as (`claude auth status`) and what is left of the plan's 5-hour and 7-day
  windows, with when each resets.
- **`Datablock.update_tree(note)` and `touch_tree(note)`** run `update` or
  `touch` on every block of the tree, bottom up, each block once. They skip
  the subtrees `build_tree` skips (`TREE_SKIP_BUILDING`, unless `skips=`
  says otherwise), and `exclude_self=True` leaves the top block out. Every
  entry carries the top block's `tree` id, so they are found together.
- **`Datablock.walk_tree(skips, exclude_self=, adopt=, skip_callback=)`:**
  the reusable walk behind them. It yields `(path, block)` for every block of
  the tree, bottom up and each once, lazily, so a block is dealt with before
  its parent is reached. `try_specialize_tree` now walks with it.
- **`Datablock.touch()`: a `note` under the event `touch`**, as `update()`
  is under `update`. `touch` is a construction event, in `CONSTRUCTED_EVENTS`
  and `PipeJournal.ENTRYPOINT_EVENTS`, so a touched block counts as
  constructed.
- **hyp says which corpus it cannot open, and why it chose it.** A corpus
  that cannot be reached or made stops hyp with one line naming its path and
  where the path came from (`--data`, `DBX_DATALAKE`, or a deprecated
  `DBX_ROOT`/`DBX_URL`, and whether it is read as a local path), then the
  error itself. Before, the traceback ended in a bare `OSError: [Errno 65] No
  route to host`. A specialization says where its default came from with the
  new hook `__data_origin__`, and `dbx.default_datalake_var()` names the
  variable `default_datalake()` reads.
- **hyp: Shift over a point says what its arrows mean.** Each arc to a
  neighbor is labeled with the phrases the embeddings' difference points
  toward and away from, read against the corpus's own phrases, embedded once
  and kept in the store (`hyp/arrows.py`, `Engine.arrows`). See Arrows in
  HYP.md, which also sketches an LLM's reading for later.
- **hyp --think: Claude sessions.** A **Claude** button opens a
  conversation with Claude in a window a third of the window's area. Each
  turn runs the Claude Code CLI (`claude -p`, streamed, `--resume` after the
  first) under the user's own login, so a subscription covers it. Claude
  runs in `--dir` with read-only tools. Every turn saves the session into
  `--dir`, or `--claude-dir` under it, as one markdown transcript tagged
  `hyp: claude-session` in its front matter, and embeds it at once: whole,
  a piece at a time, averaged (`ChunkedEmbedder`), the layout nudged
  rather than redone (`Engine.refresh`). Its point reopens the session to
  go on with. A markdown's front matter is no longer drawn, nor embedded.
- **hyp: a Claude session's model, and its usage.** A chip in the window
  switches the model -- default, opus, sonnet, haiku -- from the next turn
  on; beneath the title, the session's tokens in and out, their cost at API
  rates, and the plan's 5-hour and 7-day windows. Both are kept in the
  session's front matter.
- **hyp --journal <anchor>: a block's tag beneath its label.** The full
  `tag` has a line of its own under the label -- which is only its last
  component -- and the datetime follows it, or goes to a third line when the
  tag leaves no room. `tags` in the settings turns it off.
- **hyp --journal: `quote` and `cite` buttons.** In a pipeline's or a
  block's window, each opens a bash line to copy -- `dbx.pprint "..."` --
  that makes the entry's block again from its recorded quote, by
  `dbx.eval`, and prints it, or, for `cite`, prints its `.cite()`. A checkbox pins the line to the
  entry's revision, `--revision=`; off, it runs at today's checkout.

### Changed
- **hyp --think: a Claude session is embedded by its title and what was
  said.** Not its file's name, put before every piece, nor the transcript's
  markup: every session's, they lifted every pair of sessions' cosine by
  about 0.09 and drew unrelated sessions together. Sessions re-embed on the
  next sync.
- **A specline `VAR` default hashes as its line: hashes move.** A default
  such as `$dbx.getenv('HOME')` entered the signature as what it resolved to
  on the machine, so the datablock's hash moved with the environment, and
  differed from the same line given in the spec. It is now the line,
  wherever it is configured -- in the hash, `quote()` and `cite()`. **Every
  datablock whose `VAR` has a specline default naming no datablock changes
  hash**; the legacy signature (`legacy_typing=True`) renders as before.
  `dbx.eval(x.cite())` has `x`'s hash, and that is tested.
- **`cite()` keeps a specline's line.** Nested datablocks are still
  expanded, but any other specline -- given in the spec or a VAR default,
  `$dbx.getenv('HOME')` say -- is cited as the line, relocatable, not as what
  it resolves to on this machine. And `quote_spec` takes a value that already
  carries its `$` -- as a cite writes a nested datablock -- as it stands, so
  a cite's nested datablock no longer reads back as a `$$` specline.
- **hyp: an arrow is read by where else its direction runs, not by its
  endpoints.** The lines Claude wrote from an arrow's projected phrases only
  said what its two endpoints differ in. An arrow is now read across the
  corpus: the other neighbor pairs whose difference points the same way,
  and the ends of the axis it defines (`arrows.evidence`). That is what
  Claude names the direction from, and the arc shows, beneath the line,
  how many other pairs make the same move and how nearly. The phrase
  vocabulary, and its `phrases.json` and `phrases.npy`, are gone.
- **hyp: an arrow's label is a line by Claude, not a list of phrases.** The
  phrases an arrow projects on read as a diff of the two texts. They are now
  what Claude Code is given, with their scores, to say in one short line
  what moving along the arrow means: all of a hover's arrows in one
  question, each line kept in the store (`notes.json`, `Engine.arrow_notes`).
- **Journal files are read without Arrow's thread pool, and a compacted journal once per
  process.** A specialization pass hung for good in one worker: reading an anchor's
  compacted journal with a hash filter, through an open file, Arrow waited on a task no
  thread of its pool held. Every journal `read_parquet` now passes `use_threads=False`
  (journal files are KB to MB; threads gain nothing). `BuildJournal.read_hash` reads a
  compacted journal whole, once per process -- by its file: path, size, modification
  time, so one compacted again is read again; the 16 most recent are kept -- and filters
  by hash in memory, rather than reading the file again for every past of every tablet.
  The rows are those the filtered read gave.
- **A core partition's layout is read once per process, shared, and memory-mapped.**
  `DatatableClusterCorePartition._layouts_` -- what `lot` and `lot_tablets` read --
  cached the layout on the instance, and each core tablet evaluates instances of its
  own: forming ten tablets of a taps clip read one 12.9 MB layout 50 times and kept 34
  copies, 439 MB. It is now shared by every instance, by its file (path, size,
  modification time, so a layout written again is read again), read-only, and
  memory-mapped: from the lake when it is local, from a copy pulled into local staging
  when it is not. Ten tablets now read 3 MB and add 62 MB, not 478. `layout(part)` still
  reads the whole array, as before.
- **A quote writes its nested blocks bare: nothing in it is escaped, at any depth.** A
  spec value that is a `$` specline -- a nested block's quote, or `$dbx.getenv('X')` --
  is written `'upstream': fqcn(...)`, not as a string literal, in `quote()` and
  `repr()` (`databits.bare_specline`). As a string, it was escaped once more at every
  level of nesting, every backslash doubled: a feature tablet twelve levels deep had a
  5 MB quote, 98% backslashes, now 113 KB with none. `dbx.eval` reads a bare value
  back as the specline string it was (`databits.quote_spec`), and parses a datablock
  constructor's arguments once per process, by their text. Forming a tablet of such a
  clip went from 8 s to 1 s. No identity changes: a hash is computed from signatures,
  which are unchanged. Quotes recorded the old way evaluate as before; one recorded
  now does not evaluate under an earlier dbx (`inst(revision=...)` of an older one).
  `cite_specline` lays out bare nested blocks as it does quoted ones.
- **`slice_columns(slice)` and `slice_schema(slice)`, renamed from `declared_columns` and
  `declared_schema`.** The columns a slice declares, as the MDS writer takes them (a
  dict column as `'json'`), and as declared (a dict column's structure). The old names
  remain as deprecated aliases.
- **A Featuretable with fewer CPUs than GPUs raises before its workers start.** Its
  device workers -- one per GPU -- need a CPU each to feed their GPUs; sharing fewer
  (a Slurm job given `--gres=gpu:3` and no `--cpus-per-task` has one) they take turns,
  and the GPUs run one after another. `_check_devices_` now raises a `RuntimeError`
  naming the CPUs `os.sched_getaffinity` allows and the fix.
- **`ModelEvaluatorBuilder.evaluator()` caches per process, not per builder.** The key is
  `(type(builder), builder.hash, device)`, so the builders of a feature table's tablets --
  one each, evaluated from the table's spec -- share one evaluator, and a process loads
  its model once per device instead of once per tablet. The class is in the key because
  an identity names none: two builder classes with the same spec have the same hash.
  The cache holds each model for the life of the process;
  `ModelEvaluatorBuilder.evaluator_cache_clear()` empties it (a subclass's, its own
  entries). The `Evaluator` is constructed with `model` moved to *device*, `transform`
  and the new `evaluator_kwargs` property, which `TransformerEvaluatorBuilder` extends
  instead of overriding `evaluator()`. No identity changes.
- **A failed build records why.** Its `build:exception` (or `build:keyboard_interrupt`)
  entry holds `exception` -- `'<Type>: <message>'`, as the exec journal has it -- and
  `traceback`, written in the process the build failed in, a worker's too: the
  cause is in the journal whether or not output was captured.
- **`BuildJournalEntry.block` is `.pretty`, and `Block` is `Pretty`.** The view of an
  entry as the block it records; `Datastack.block(i)` is unchanged. `Pretty.quote()`
  lays the recorded quote out as `cite()` does -- a keyword a line, nested blocks
  indented, nothing escaped (`cite_specline`); `quote(pretty=False)` is the
  evaluable text as recorded, which `to_dict()` exports.
- **No entry records a `dfn`.** It said nothing the quote, the spec and the kwargs do
  not; entries from before keep theirs, and PipeJournal compaction their files.
- **`use_block_specializations=False` looks for no past.** A stack with it off no
  longer enters its "ATTEMPTING SPECIALIZATION" pass -- no journal handed to its
  blocks, no lookup per block -- but classifies its invalid blocks and builds them:
  what a run whose blocks are known to have no earlier build of themselves asks for.
- **`BlocksJournal` is gone: a stack hands its blocks a `BuildJournalFrame`.** The
  build journal a stack reads once for its blocks -- or `BY_HASH` -- travels to the
  workers forming them as the frame itself, its new `read_anchor` and
  `read_datalake` saying whose it is (a block of another anchor, a tablet's
  upstream, reads its own) and `by_hash` standing for `BY_HASH`.
  `Datastack._blocks_buildjournal_(journal=None)` is the one way to get it, read or
  given; `_shared_blocks_journal_` is gone, and so is its `(journal, anchor, url)`
  tuple. `dbx.eval` returns a DataFrame or Series as it is: iterated, it rebuilt one
  from its column names -- which is why the frame had been wrapped. A stack's block
  methods refuse a `dict` or `list` journal, which no single frame can hold.
- **`DataJournal` is `BuildJournal`: the journal of what happens to a block's data.**
  Builds, clears, copies, redirects and adoptions, notes: entries keyed by
  `(anchor, hash)` and filed under the block. A clean break, with no aliases:
  `DataJournal` → `BuildJournal`, `DataJournalFrame` → `BuildJournalFrame`,
  `DataJournalEntry` → `BuildJournalEntry`, `DEFAULT_DATAJOURNAL` →
  `DEFAULT_BUILDJOURNAL` (and the other `*DATAJOURNAL*` names), `datajournal()` →
  `buildjournal()` -- the module function, `Datablock.buildjournal`,
  `ExecJournalEntry`/`ExecJournalFrame.buildjournal`, `Datablock.BuildJournal` --
  `Datastack.block_datajournal` → `block_buildjournal`,
  `child_specialization_datajournal` → `child_specialization_buildjournal`,
  `Datatable.tablet_datajournal` → `tablet_buildjournal`, and every other
  `*datajournal*` helper to match (`JournaledResult.buildjournal_entries`,
  `CARRIES_BUILDJOURNAL`, ...). A subclass defining a builder under an old name is
  refused, as before. On disk only the exec journal's column changes:
  `datajournal_entries` is `buildjournal_entries`, and a row written under the old
  name -- or `written_entries`, before it -- reads under the new one. Entry files,
  `.journal/` directories and session markers are named for no class, and do not
  change. An exec row recorded verbatim calling `.datajournal(...)` reads as it is,
  but no longer runs again.
- **A block the tree never builds is adopted, when a past of it resolves.**
  `build_tree` specializes a `TREE_SKIP_BUILDING` child that is not valid -- whatever
  `deep` -- and every such child below a child it skips as valid (`_adopt_exempt_`): an
  adoption computes nothing, and a still an evaluator reads, moved to a new identity,
  is valid again in every process that reads it, rather than in none.
  `UNSAFE_specialize` installs what `find_specialization` finds and `build()` would
  install -- a past composed with its nested blocks' pasts too -- not only a declared
  specialization.
- **A journal entry is found by what it is -- its `id` -- never by where it is filed.**
  Every `DataJournal.write` keeps its entry: a file of its own, named by its `id`, so
  a build leaves its `build:start` and its `build:end`, and the `journal_prefix`es
  dbx passed to keep one write from overwriting another are gone. A session records
  `DataJournal.entry_ref`s -- `anchor`, `hash`, `id`, and the `version`, `tag`,
  `keyby` and `datalake` that finding a block's entries by hash takes -- in
  `written_entries()`, its index's markers (named by `id`) and an exec-journal row's
  `datajournal_entries`; `DataJournal.read_refs` reads them back from an entry's own
  file or, compacted since, its anchor's compacted journal. An exec row from before
  names paths: one whose file is gone is its block's entries under the row's
  session. `journal={'id': ...}` selects an entry where `{'entry_path': ...}` did.
  `UNSAFE_compact` compacts redirection entries too; `PipeJournal.UNSAFE_compact`
  keeps the side files its kept entries name -- in their columns -- not the ones
  whose file names share their instance's `dt`.
- **`read_hash` reads a compacted journal too.** A block whose anchor was compacted
  was "never recorded" to `_past_recorded_`, and no past nested in it composed.
- **A pullback of whole tablets builds no map.** Every tablet taken whole, no lot is
  read: each tablet is its table's own, from the partition's entries. Its map is not
  built, nor asked for by its validity (`TREE_SKIP_BUILDING`/`TREE_SKIP_VALIDATION`,
  per instance); another table laid out alike is pulled back along it all the same.
- **Subtree banners name whose field they are:** `BUILDING SUBTREE at upstream of
  <anchorkey> [<tag>]`.
- **A pipeline is created once, journaled only when it says so, and cached by its call.**
  `Pipeline.create()` -- and so `entrypoint`, `entry`, `entrypath` and
  `read('entrypoint')` -- arranges the tree once per instance, not afresh on every
  access. `Pipeline.JOURNAL`, False by default, says whether that creation is written
  to the `PipeJournal`; `@pipeline(journal=True)` sets it. An `@pipeline` call is cached
  by ALL its arguments (dicts, lists and blocks by value; an omitted `datalake=` by
  `DBX_DATALAKE` at the call), so the pipelines several others nest are one instance,
  created and journaled once per process; `f.cache_clear()` empties it. Until now every
  `.entry` on every fresh instance wrote a 12-file entry: hundreds per command for one
  nested collator. Pass `journal=True` to the pipelines whose entries you want.
- **`PipeJournal.UNSAFE_compact()`: one entry per pipeline and entrypath, the rest removed.**
  The newest entry of each distinct `entrypath` is kept, with its side files; `collect`
  reads the same pipelines and entrypaths after. `unjournaled=True` also removes the
  journals of pipelines whose class says `JOURNAL = False`, but those in `spare=`;
  `dry_run=True` says what would go. Asks first, as every `UNSAFE_` does (`OVERRIDE=True`).
- **`DataJournal.UNSAFE_compact(anchors)` and `ExecJournal.UNSAFE_compact()`: a journal
  as one parquet file.** Every entry file of an anchor -- `dbx.anchors()` by default --
  is read and written back, row for row, to `<anchor>/.journal/<anchor>/journal/
  <anchor>-journal-compacted.parquet`, where `read` already finds entry files; the
  exec journal to `.journal/exec/exec-compacted.parquet`. Nothing is deduplicated.
  Anchors go to a `parallelization` executor (`'multithreading'` by default) of
  `n_workers`; `dry_run=True` touches nothing. A compacted entry's `entry_path` is the
  compacted file; a session finds it by reference all the same (above). `ExecJournal`
  is new: the exec journal's directory and its compaction.
- **Every tablet is filed by its hash, and tagged by its table: no tag in any path.**
  `Datatablet.KEYBY` is `version_shorthash`, as every block's. A tablet filed under its
  tag until 2026-10-17 -- hundreds of thousands, in tables valid as they stand -- is
  read where it was filed, its own redirection there followed: a tablet not built where
  it is filed now, nor redirected, looks where its tag filed it (`_tags_filed_under_`:
  its tag; a mapped tablet's, its partition's `tag_of`; a map tablet's,
  `map<hash>_<i>`). Nothing is built again. A map tablet and a mapped tablet are tagged
  `<table's tag>:<i>`; a part's map `<partition's tag>:part<k>`; a pullback layer not
  tagged otherwise `<its table's tag> along <its map's tag>`.
- **Two blocks of a stack at one path are refused before either is built.** Filed by
  hash, tablets that differ only in their tags -- nothing in their identity telling
  them apart -- would be built and read as one; a stack's build raises, naming them.
  Give each what tells it apart, its index say, in its spec. An error naming invalid
  blocks names each by its tag.
- **`Specialization(tag=...)`: a past filed under a tag** -- a block keyed by tag is
  looked for under its tag, and this names the tag its past was filed under, as
  `anchor` does a renamed class.
- **Log names show a tag without its entrypoint's module** (`shown_tag`): `f:NAME`
  for `pkg.mod.f:NAME`. The tag itself, the journals and the paths keep it whole.
- **`BUILD ELIDED` is a VERBOSE line.**
- **`TREE`, a log level of its own: the `BUILDING`/`SKIPPING SUBTREE` banners.**
  `DBX_LOG_TREE=1`, `Datalog(tree=True)` or a `with Datalog(tree=...)` scope shows
  them without every VERBOSE line; set nowhere, they follow `VERBOSE`, as before.
- **Log lines: `main:12:------ <time>`.** A worker's name is dashed out to the
  timestamp, not spaced, and its parts are joined by `:` -- a process by its bare
  number (an executor's `p12` is `12`), a thread as `t<i>`: `main:12`, `main:t0`,
  `main:12:t1`.
- **A part's map and a pullback's layers carry tags, and log lines name tags.** A
  map is tagged `<partition's tag>:part<k>`; a pullback layer not tagged otherwise,
  `<its table's tag> along <its map's tag>` -- the top layer takes a tag given to
  `pullback`. A tag is in no identity, and no tablet's tag moves. `PARTITION`, `MAP`
  and `PULLBACK` lines name the blocks they mention with their tags.
- **Devices are checked as features are evaluated, not as `build` starts:** a
  feature table that adopts an earlier build needs no GPU.
- **`DatatableCorePartition` is `DatatableClusterCorePartition`.** A core partition is
  named for how it chooses its rows; another way would take other arguments, and be a
  class of its own. Its specialization reaches what was built at the old class's path,
  and its hash is pinned. `DatatablePartition._DealVAR_` is `_PartitionVAR_`.
- **Fixed: the core partition's hash, moved by a reworded topic description.** The
  ``layout`` topic's description -- part of its identity -- is restored as built.
- **A part is its map; `DatatablePart`, `FeaturetablePart` and `fold` are gone.**
  `partition.part(k)` is part *k*'s `PartitionDatamapTable`, VAR `{partition, part}`;
  `part(k).pullback(table, collator)` is a table read along it, a `MappedDatatable`
  or `MappedFeaturetable`, whose TOPICS are `Datatable`'s own, not its table's.
  `fold(k)`, `map(k)` and `tablets()` are gone, `n_folds()` is `n_parts()`, and
  every `fold` parameter is `part`. What a `DatatablePart` or `FeaturetablePart`
  built is reached through `PART_PAST`: the pullback rendered as the part's VAR
  `{partition, fold}`, its upstream `determined` by its map, table and collator.
- **No more "deal": a partition is partitioned, and assigns.** `dealt()` is
  `partitioned()`; `_dealt_tablets_` is `_assignments_`; `_deal_`,
  `_cluster_and_deal_` and `_deal_rows_` are `_assign_`, `_cluster_and_assign_` and
  `_assign_rows_`; the log says `PARTITION <partition>: partitioned`.
- **A block whose fields a past moves out still composes the pasts nested in
  them.** A dotted move -- `PART_PAST`'s `datamap.partition` -- renders that field's
  own fields as they are now, and its nested blocks may still render as they were:
  its pasts that rename and pin nothing. A `PartitionDatamapTable`'s past that
  changes only how its partition renders is real when the partition's is, though no
  map was built before 2026-10-16. A part built on a partition whose table changed
  identity finds its past again.
- **The most recent past wins.** `find_specialization` and `build` install the
  most recently recorded of the pasts that resolve, ties in declaration order: a
  later adoption of a build, redirecting to it, over the build itself.
- **Each layer of a pullback says what it copies, as it is built.** In build
  order, bottom up: `PULLBACK <table> along fold k of <deal>: n copies of
  [slices]`, next to its `COPY: n tablets of <table>` bar -- the layers pulled back
  independently along one map, a skipped layer saying nothing. The map says the
  deal and itself once, as it builds: `DEAL <deal>: dealt; MAP <map>: fold k, n
  lots`. The single summary with its arrows between layers is gone.
- **`partition.map(k)` and `fold(k)`; a mapped feature table holds its upstream.**
  `map(k)` is fold *k*'s map -- `DatamapTable` and `DatamapTablet` are
  `PartitionDatamapTable` and `PartitionDatamapTablet` -- and `fold(k)` its own
  table pulled back, the identity every fold built hashes through; `part(k)` and
  `datamap(k)` are gone. `map.pullback(table, collator)` builds the stack from the
  bottom: a `MappedFeaturetable`'s VAR ``upstream`` is the pullback of the nearest
  layer below it copies, so `map.pullback(ft).upstream == map.pullback(ft.upstream)`
  and so for every copy, and `build_tree` builds it bottom up, each layer in
  parallel. A copy no longer builds its upstream copy: its table builds the layer
  below first. A part of whole tablets builds no upstream. Every
  `MappedFeaturetable` moves hash, the CPTAC 602020 cores' among them.
- **Every layered block answers `.upstream`, and the mixin is `Layered`.** The
  block a table or tablet reads upstream of is `.upstream`: its VAR's
  ``upstream`` for a `Featuretable(t)` or `MappedFeaturetablet`, and, for a
  `MappedFeaturetable` or a `FeaturetablePart` -- whose map and source already
  fix it, so it is in no identity -- its source's upstream pulled back along the
  same map. `upstream_mapped` is gone; `.upstream` replaces it. The mixin
  `DataslicesUpstream` is `Layered`; it is no block's class, so no anchor or
  hash moves.
- **A partition's stages say what they are.** A deal's build opens with a
  `DEAL` line naming its stages; a mapped table's with a `PULLBACK` summary --
  the deal, dealt and kept or not; the map, built or to build; how many tablets
  are copies, and each layer's slices -- and the progress bars read `MAP:
  resolving n lots ...` and `COPY: n tablets, layer by layer`. A stack names its
  stage by overriding `Datastack._build_tag_`. A table of copies no longer
  searches for earlier builds of them: its block class's specializations are its
  source tablets', and no copy is one. DATAPARTITION.md opens with every class at
  a glance.
- **A map is a real table.** `DatamapTable` builds its `DatamapTablet`s, in
  parallel with its deal's workers, each storing its lot -- resolved once from the
  deal -- as its `lot` slice; `DatamapTablet.lot` reads it, and raises while it is
  not built. A copy builds its map tablet first; a mapped table naming a map
  builds it first. The deal answers `lot_tablets(fold, i)` -- the tablets a lot
  draws on -- without resolving a row, for what a copy needs before anything is
  built. A part of whole tablets builds no map.
- **One map for every deal, and a fold tablet's rows are its lot.** A deal answers
  for its lots -- `DatatablePartition.lot(fold, i)`, `whole`, `tag_of`, `dealt` --
  in the form it wrote them, a core deal's a run of its layout; `DatamapTable`
  only asks, and `DatamapTablet.lot` is the resolved `[(tablet, rows | None)]`
  (`record` until now). A pullback to another table is a `MappedDatatable` whose
  VAR names it, its copies checking it is laid out alike. `DatamapCoreTable`,
  `DatamapCarbonTable`, `DatatableCorePart` and `FeaturetableCorePart` are gone;
  `DatatableCorePartition.part(k)` is `datamap(k).pullback(table, collator)`. A
  mapped table has `source_index()`.
- **A core part is its table pulled back along the fold's map.** A core fold's
  map is a `DatamapCoreTable`, each core tablet a run of the layout; a
  `DatatableCorePart` -- a `FeaturetableCorePart` for a feature table, keeping
  its layers -- copies what the collator names, along it. A carbon copy is
  `core.datamap(k).pullback(table, collator)`, a `DatamapCarbonTable` over a
  table laid out alike. `DatatableCoreTablet`, `DatatableCarbonCorePartition`,
  `core_tablet()` and `carried_declarations()` are gone. Core partitions keep
  their hashes and layouts; core parts are rebuilt. A mapped table's `slices()`
  are what it holds: its collator's, and `source` when every tablet is a copy.
- **A part of a feature table is a `FeaturetablePart`**, a `DataslicesUpstream`
  whose upstream is the feature table's upstream pulled back along the fold's
  map, so the part routes an upstream slice -- an annotation -- as the feature
  table does. Generally, a table that reads upstream pulls back to a
  `MappedFeaturetable`. Its hash is a `DatatablePart`'s, as it was; its path is
  its class's, and a part built as a `DatatablePart` is adopted where it is by
  `FeaturetablePart`'s specialization.
- **A feature table is cut and packed, layer by layer.** A piece or packed
  tablet of a `Featuretable` is a `MappedFeaturetablet`: a copy of its own
  slices' rows, whose `upstream` is the same rows of the upstream table, pulled
  back along a `DatamapCarbonTable` -- a fold's map over a table laid out alike,
  checked record by record. `source` is written once, at the bottom. The
  `NotImplementedError`s for a mixed feature tablet and for `coalesce='pack'` of
  a feature table are gone. A partition column read as a numpy scalar is
  recorded as the Python value it is.
- **A part is its table pulled back along its fold's map.** New in
  `dbx.dataparts`: `DatamapTable`, a fold's layout, a `DatamapTablet` per tablet
  of the fold, each with its `record`, `[(tablet, rows | None)]`; and
  `MappedDatatable`, a table pulled back along a map, whose tablets are the
  mapped table's own where the record takes them whole, and otherwise
  `MappedDatatablet`s copying the rows. `DatatablePart` is a `MappedDatatable`
  whose map is derived from its VAR `{partition, fold}`, so every part, and
  everything built on one, keeps its hash. `DatatabletPiece` and
  `DatatablePartitionTablet` are gone, both now `MappedDatatablet`s:
  pieces and packed tablets are rebuilt. `DatatablePartition.tablet(entry)` is
  gone; `tablets(fold)` reads its part's. See DATAPARTITION.md, "Parts are
  tables pulled back along maps".
- **A partition's parts build with its workers.** `part()` of a
  `DatatablePartition` and of a `DatatableCorePartition` (a carbon one too)
  gives the part the partition's `parallelization` and `n_workers`, so its
  pieces, packed tablets or core tablets are built in parallel, as the partition
  scanned. Each part is built by its own `build()`, one after another. Workers
  are no identity: no hash moves.
- **`DatatableCorePartition`'s `layout` is retired** for
  `DatatableCarbonCorePartition`, and refused when given. It stays in the VAR,
  always None, so that no core partition built moves its hash.
- **hyp switches journals in place, and filters an anchor's.** A **journal**
  menu in the top bar lists the pipelines and every anchor of the datalake.
  A **filter** field, shown for an anchor, takes `key=pattern, ...` and passes
  it to `DataJournal.read`; `--filter` sets it at the start. Each journal
  keeps its own corpus. Points a filter hides keep their embeddings and are
  laid out without them, and a deleted `--think` file leaves the disk the same
  way. **reload** moves to the top left. `HypDbxPipelines` is now
  `HypDbxJournal`, one class for both journals.
- **`hyp --journal [ANCHOR]` replaces `hyp --pipejournal`.** With no anchor,
  or `pipelines`, it is the pipelines, as before. With an anchor, it is that
  anchor's blocks from its block journal, one point each (`HypDbxJournal`).
  A click opens the block's window, and a right click lists its session's
  blocks. Its corpus is kept under `{DBX_DATALAKE}/.hyp/anchors/<anchor>`.
  `--pipejournal` is gone, with no alias.
- **`update` is a construction event**, in `CONSTRUCTED_EVENTS` and
  `PipeJournal.ENTRYPOINT_EVENTS`, and **`UNSAFE_copy_from:END` counts for a
  pipeline's entry blocks**, as it did for `constructed()`: the two lists
  name the same events.

### Fixed
- **hyp: a few points are placed by what they mean.** Fewer than five were
  put on a ring, evenly, whatever their embeddings: two Claude sessions on
  quantum mechanics and one on nothing of the kind came out equidistant. They
  are now placed by their cosine distances (classical MDS).
- **hyp: symbols a font lacks are drawn, not boxed.** `hyp.fonts.Font` draws
  a character its font has no glyph for from a fallback that has it -- STIX
  Two Math first -- on the same baseline: `⊙`, `∧`, `∨`, `→`, `⟨⟩` and the
  like were boxes in Helvetica Neue.
- **hyp: the Claude box edits as text.** A cursor, a selection by the mouse
  or the keys, Up and Down between lines, undo (Cmd+Z, Ctrl+Z) and redo
  (Cmd+Shift+Z, Ctrl+Y), the title's undo too; Cmd+C copies the box's
  selection, or else the transcript's.
- **hyp: text is edited as text.** A Claude session's title has a cursor
  and a selection -- a click places it, a drag, Shift with the arrows or a
  click, a double click or Cmd+A selects; typing replaces the selection,
  Backspace and Delete remove it, Cmd+C and Cmd+X copy and cut it -- and a
  click off it keeps it. A document's window, a Claude transcript among
  them, selects text by a drag on it -- Shift+click, a double click, Cmd+A --
  and Cmd+C copies it as it reads; a drag off the text still pans; a held key repeats, everywhere (Esc, Enter and Tab do
  not, so a held Esc closes one window, not each). A window's x closes on
  the first click: the click that makes hyp active is passed through on
  macOS, and a press whose release never came no longer takes the next
  click for the disk. Text input is on exactly while something is typed
  into (`__wants_text__`): each box and window switched it itself, and a
  Claude session opened in place of another -- as a right click does -- was
  switched off by the old one closing, and took no typing, in its box or its
  title. Two Claude sessions begun in one second are two files,
  `claude-session-<started>-<id>.md`, not one written over.
- **hyp: a dropdown keeps its width as it scrolls.** The list was as wide
  as the widest of the rows shown, so the points menu widened and narrowed
  with every scroll; it is now as wide as its widest item.

### Added
- **`Specialization(determined={field: (determining field, ...)})`**: VAR fields
  the narrower block never had, left out of the past rendering whatever they
  hold, because the fields named fix them -- which the past rendering keeps, or
  pins. A pin leaves a field out only at the value it names; a field holding a
  block that varies with the rest of the VAR -- a mapped feature table's
  `upstream`, its source's upstream pulled back along its map -- has no one value
  to name. The declarer states the dependency: no field both pinned and
  determined, none determined by a field itself left out, every one named this
  class's VAR field (raising otherwise, as a pin does). Recorded and keyed only
  when set: no specialization from before keys differently. Blocks built on one
  find their pasts through it, as through any nested past.
- **`DatatableCarbonCorePartition`: a core partition's layout, over a table
  laid out as its table is, other columns copied.** A feature table and the
  table it was computed from, say. Its VAR is the `datatable`, the `template`
  (any core partition, a carbon one too), a `collator` naming only `carry`, and
  `rows_per_tablet`, the template's by default. Nothing is clustered or dealt;
  the tables are checked to be laid out alike, tablet for tablet and row for row.
  See DATAPARTITION.md, "A carbon copy".
- **`build_tree(deep='try_specialize_children')`: a valid child vouches for
  itself, not for its children.** Its children -- its VAR subtrees and, a
  stack's, its blocks -- are tried for specializations, as
  `try_specialize_tree()` tries them, and nothing is built. A child that moved
  to a new hash under a parent that kept its own adopts its earlier build,
  rather than being found unbuilt by whatever reads it. See DATASTACK.md, "A
  Valid Stack and Its Children". Any other `deep` but `False` or `True` is
  refused.
- **`pipejournal(construct_only=True, extra_construction_events=[...])`, and
  `hyp --journal --extra-construction-events ...` (`--ece`).** Events
  that also make an entry block count as constructed, besides `build:end`,
  `UNSAFE_redirect` and `note`. Each matches an event alone, or followed by `=`
  or `:` and the rest, so `ckpt` takes a still that has checkpointed
  (`ckpt=<tag>`) but not finished building.
- **`hyp --think [--dir DIR]`: a directory's markdowns and pdfs on the disk.**
  Local or any fsspec url; each document labeled by its name and modification
  time. A left click opens it in the center; a right click places it in a
  quarter or a half. Markdown is rendered with its tables, code and mermaid
  diagrams (through `mmdc`, when installed); pdfs page by page, by pdfium.
  Windows scroll both ways and zoom with + and -. The disk, the placed windows
  and the center window are layers, rearranged by the layers menu or Tab, so
  the disk stays navigable with windows open. New `[hyp]` dependencies:
  `markdown-it-py`, `pypdfium2`.
- **A build entry records `python` and `host`: the interpreter its build ran
  in, and where.** Revision pins a block's code; this names its environment,
  so that `trueinst()` from another machine can run it again in the same one.
  `hyp` starts its `SshRay` head in an entry's recorded `python`;
  `HYP_REMOTE_PYTHON` and `--remote-python` now only override it, and
  `python3` stands in for entries written before this.
- **`data(sample_fraction=, sample_seed=)`: a sample of a slice's rows.** The
  same rows of every slice -- `datatables.sample_rows` picks them -- so a
  row's slices stay together, and an upstream block's routed `data()` takes
  them too. A slice is still read whole; what comes back is the sample.
- **`dbx.SshRay`: a block's true instance, from another machine.** It starts
  a Ray head on a host over ssh for the session -- its own ports, its own
  temp dir, in a directory of its own -- and tunnels to its client port, so
  that `entry.trueinst(address=cluster.address, gitrepo=<the host's repo
  paths>)` returns a proxy here to the block, instantiated where its data
  are and pinned to the entry's revision. `SshRay.session(host, python=)`
  keeps one per host for the process. The head stops, and leaves nothing
  behind, on `stop()`, at exit, and when its connection drops. Ray here must
  be the version Ray there is.

### Added
- **`hyp`, an app.** A package of its own in this distribution, with the
  `hyp` console script and the `[hyp]` extra (in `[all]`, so `dbx.yml`
  installs it): texts embedded through Ollama and laid out on the Poincaré
  disk with hyperbolic UMAP, navigated by geodesic slides and hyperbolic zoom.
  `hyp --journal` makes the texts the pipelines of dbx's datalake
  (`DBX_DATALAKE`), from `dbx.pipejournal()`, each openable to its journal
  row, its other runs, and the journals of the entrypoints it constructed;
  their embeddings are kept in the datalake, under `{DBX_DATALAKE}/.hyp`. See
  [HYP.md](HYP.md).

### Fixed
- **`try_specialize_tree()` specializes the blocks of a valid stack too.** It
  asked only blocks that were not valid, so a valid stack's blocks were never
  reached, however many had moved under it.
- **A pinned interpreter makes no work repo, asked for a revision or not.**
  `gitwrkreposetup` returned early for `DBX_PINNED_REVISION` only when given a
  revision, so the import of `dbx.datablocks` in a pinned process went on to
  check its source repos for uncommitted changes -- and refused, though its
  code is the revision's. A pinned job's environment also takes
  `DBX_DIRTY_REPO_OK`, for a cluster whose own dbx predates the fix.
- **`SshRay`'s head imports dbx without making a work repo**, and one that
  cannot start -- no such `ray` -- is reported at once, with what it printed
  and the `ray` it tried, rather than waited out.
- **`trueinst()` gives the worker the datalake its entry recorded.**
  `remote()` passes this process's `DBX_*` variables to its workers, so a
  block whose quote leaves its datalake to the environment took the
  caller's -- from another machine, an `ssh://` url its own host could not
  reach. `rinst()` now sets the worker's `DBX_DATALAKE` to the entry's
  `datalake`; `remote(env=)` sets, overrides or (with `None`) unsets any.
- **An entry read over ssh reads its side files there.** Its quote, spec and
  the rest are recorded as its host's local paths, and were opened on the
  local disk -- so `trueinst()` of such an entry found no quote. A bare
  absolute path is now read on the `ssh://`/`sftp://` filesystem the entry's
  `entry_path` names, as the block view lists its paths; a global path
  (`abfss://`, `gs://`, ...) is never touched.
- **`remote()` from a machine with no `DBX_GIT_REPO`,** given the host's repo
  paths as `gitrepo=`, no longer refuses an off-host cluster.
- **Proxies through Ray's client.** Over `ray://`, an actor's handle is a
  `ClientActorHandle`, which `Remote` did not recognise: `trueinst()` returned
  the bare handle instead of a proxy to the block.
- **`import dbx` works without torch and mosaicml-streaming** again, as the
  package docstring promised: the data modules (`datatables`, `dataparts`,
  `backbones`, `featuretables`, `probes`) are imported only when both are
  installed. Pinned by `test_import_core`.
- **Journal files are listed a directory level at a time, in parallel.**
  `DataJournal.read` globbed `**`, one listing per round trip: over ssh, a
  pipeline journal of 233 entries took 77 s to list, and `dbx.pipejournal()`
  about 90 s; now about 8 s with `n_workers=16`. The siblings of `journal/`
  under `.journal/{fqcn}/` -- `spec/`, `dfn/`, `kwargs/` -- are no longer
  entered.
- **`fs_full_path` keeps an ssh host.** It gave `ssh:///home/...` for an
  sshfs path; now `ssh://[user@]host[:port]/home/...`, so `entry_path` names
  the machine.
- **`pipejournal(construct_only=True)` over a remote datalake.** Entrypaths
  are recorded as the datalake's host names them, and were looked for on the
  local disk -- so every one was dropped. They are looked for on the
  datalake's filesystem.

### Changed
- **A noted block counts as constructed.** `CONSTRUCTED_EVENTS` -- what
  `dbx.constructed()` and `ExecJournalEntry.constructed()` select -- and
  `PipeJournal.ENTRYPOINT_EVENTS` -- what `pipejournal(construct_only=True)`
  keeps an entrypath for -- both take `note`, the event `Datablock.note()`
  writes by default. Matched exactly: `note:checked` and the like still are
  not constructions.
- **`quote()` and `cite()` render a set `tag` before `spec`.** The tag names
  the block where the spec, often dozens of entries, says how it was made, so
  it is read first rather than found under the spec. An unset tag stays after
  the spec. Only the rendering moves: a quote still evaluates to the same
  block, and no hash depends on the order.
- **A block's tag is a label, not a location: `keyby='version_shorthash'` is
  the default.** It keys a block `version=<V>/<hash8>`, or `<hash8>` with no
  VERSION -- for an untagged block exactly the key `tag_version_shorthash`
  made, so no untagged build moves. A tagged block is keyed as if untagged,
  so tagging one already built finds it built. The default is the class's
  `KEYBY`. (`Datatablet.KEYBY` stayed `'tag_version_shorthash'` here, keeping
  every tablet's tag in its path; since 2026-10-17 it is `'version_shorthash'`
  too -- see "Every tablet is filed by its hash" above.) A stack
  hands its keyby to its blocks only when it is not the stack's `KEYBY`, so
  a table at its default builds its tablets where `tablet(i)` reads them; an
  explicit keyby on a table still reaches them. Every quote spells its
  keyby, so a block reconstructed from a journalled quote keeps the path it
  was built at. **Moves:** a non-tablet block built with a tag under the old
  default is no longer found by the same constructor without
  `keyby='tag_version_shorthash'`. `DataJournal.read_hash` lists a tagged,
  untag-keyed block's directory both beside the untagged and under its tag,
  so a specialization still finds a narrower build of either layout by its
  directory. A pipeline's `PipeJournal` entries move the same way;
  `pipejournal()` scans, and finds both.
- **Tabs are tablets, in every name code uses.** `Datatab` is `Datatablet`,
  `Featuretab` (and `BipolarFeaturetab`, `TernaryFeaturetab`) is
  `Featuretablet` (and `BipolarFeaturetablet`, `TernaryFeaturetablet`),
  `DatatabPiece` is `DatatabletPiece`, `DatatableCoreTab` is
  `DatatableCoreTablet`, and `DatatablePackTab` is `DatatablePartitionTablet`.
  A table's `TAB`, `__tab__`, `n_tabs`, `tab()`, `valid_tab()`,
  `tab_indices`, `TAB_SPECIALIZATIONS`, `filter_built_tabs` -- every method,
  attribute and parameter -- say `tablet` now; a table class still defining
  `TAB`, `__tab__`, `n_tabs` or `TAB_SPECIALIZATION(S)` is refused when it is
  defined, rather than ignored. VAR fields: the piece's `tab` and `tab_index`
  are `tablet` and `tablet_index`, and `min_tab_rows`, `max_tab_rows`,
  `rows_per_tab` and `max_rows_per_tab` are `min_tablet_rows`,
  `max_tablet_rows`, `rows_per_tablet` and `max_rows_per_tablet`. The
  partitions' topic `tabs` is `tablets`, and `balance='tabs'` is
  `balance='tablets'`. **Not renamed, being on disk or in identities:** the
  topic's file `tabs.json` and its records' `"tab"` key, the `source` slice's
  `tab` column, a tablet's default tag `tab_000003`, the `tab_paths` topic, and
  the `TAB=` a table's identity renders its tablet class under -- so no
  table's hash moved for the word. The feature tables and their tablets reach
  what was built under the old class names, and a piece what was built with
  its old VAR names, through specializations; the partitions are rebuilt. A
  constructor state saved with `TAB_SPECIALIZATIONS` is still read. One old
  name stays, for reading only: `dbx.datatables.DatatableTab`, which speclines
  recorded before the rename name and must still evaluate; write
  `DatatableTablet`. The test modules `test_featuretab*.py`,
  `test_tab_stream_cache.py` and `test_datatable_tab_specline.py` are
  `test_featuretablet*.py`, `test_tablet_stream_cache.py` and
  `test_datatable_tablet_specline.py`.
- **A partition's roles are renamed: `groupby` is `stratifyby`, and what was
  `stratifyby` is `partitionby`.** `stratifyby` names the column whose values,
  strata, must not cross the parts' boundaries -- a patient's rows go to one
  part. `partitionby` names the column whose values, partitions, are each
  divided between the parts by the fractions -- every part takes its share of
  every cohort. The same for `DatatableCorePartition`, in `tabs.json` records
  (`{"tab": i, "stratifyby": v, "partitionby": v}`), and in `summary`, whose
  per-value counts are under `partitions` (were `strata`) and a core part's
  under `strata` (were `groups`). **A collator still naming `stratifyby` in
  the old sense now keeps its values together, silently**: rename it to
  `partitionby`. A collator naming `groupby` is refused, as any unknown role
  is. `DatatablePartition` and `DatatableCorePartition` are VERSION 2, so a
  partition built before -- whose collator may spell the same and mean the
  opposite -- is rebuilt, never taken for one built now; only `largest_first`
  partitions, with no collator, are reached. Pieces are kept: a piece is the
  rows of a tab holding a value, whichever role read it.
- **`dbx.dataparts` is now the partitions' module; the utilities it held are
  `dbx.databits`.** The standalone helpers -- I/O, callable executors, the term
  evaluator, git-revision pinning -- moved from `dbx.dataparts` to
  `dbx.databits` unchanged: `from dbx.databits import callable_executor`. Then
  `DatatablePartition`, `DatatablePart`, `DatatabPiece`, the new
  `DatatablePackTab`, and `DatatableCorePartition`, `DatatableCorePart` and
  `DatatableCoreTab` moved from `dbx.datatables` to `dbx.dataparts`:
  `from dbx.dataparts import DatatablePartition`. `Datacollator` stays in
  `dbx.datatables`. No hash moved -- an identity names no module -- and a
  piece's specialization anchored at `dbx.datatables` reaches the pieces built
  there; partitions are rebuilt since the roles were renamed (above). `dbx.*`
  re-exports all of them as before.
- **`FeatureAffineLogisticProbe`: `aggregation` is `signal_reduction`, and
  `tab_aggregation` is gone.** The old `VAR.aggregation` averaged within a row
  -- a `(T, D)` token feature over `T` -- and is now `VAR.signal_reduction`
  (`reduce_signal_np`, was `aggregate_features_np`; `signal_matrix(reduction=)`).
  `VAR.aggregation` now averages across rows, by `aggregateby` (below).
  `tab_aggregation='mean'`, one sample per tab, is removed: a tab is no longer
  one slide once a partition rejoins or packs tabs; aggregate by a column
  naming the slide instead. VERSION 4. A specialization cannot restore a
  removed field, so probes built before are not reached, and rebuild.
- **`DatatablePartition` gained `coalesce`, `min_tab_rows` and `max_tab_rows`,
  and so every partition's hash moved.** `DatatableCorePartition` takes no
  `coalesce`.
- **Breaking: the journal classes are spelled `DataJournal`, `ExecJournal…`.**
  `Datajournal` -> `DataJournal`, `DatajournalFrame` -> `DataJournalFrame`,
  `DatajournalEntry` -> `DataJournalEntry`, `ExecjournalFrame` ->
  `ExecJournalFrame`, `ExecjournalEntry` -> `ExecJournalEntry`, and the
  `Datablock.Datajournal()` reader -> `Datablock.DataJournal()`. There are no
  aliases. A subclass that still defines `Datajournal` is refused at
  definition, since nothing calls it any more. The readers `dbx.datajournal()`
  and `dbx.execjournal()` keep their names.
- **One name for the block a feature block was built from: `upstream`.**
  `Featuretab.VAR.datapoint_tab`, `Featuretable.VAR.datapoint_table`,
  `BipolarFeaturetab.VAR.featuretab` and `BipolarFeaturetable.VAR.featuretable`
  are all `VAR.upstream`, a block of the same kind. `UPSTREAM_TABS` and
  `available_slices()` are gone; `slices(recursive=True)` gives a block's own
  slices, then its upstream chain's. Each class declares its rename as a
  specialization, so what was built before is adopted.
- **`Datacollator` names columns by role, and reads upstream only when told.**
  `VAR.signals` and `VAR.labels` are roles of `VAR.columns`, a
  `{role: pairs}` dict, which a `DatatablePartition` reads as `groupby` and
  `stratifyby`. `VAR.recursive` (default False) decides whether a column may
  come from the table's upstream; `slices(table)` refuses one that does unless
  it is set. `Datacollator` is in `dbx.datatables`.
- **`DatatablePartition` takes its table as `datatable` and its columns from a
  collator.** `VAR.datapoint_table`, `VAR.groupby` and `VAR.stratifyby` are
  gone: `VAR.collator` holds `groupby` and `stratifyby`, with `recursive=True`
  for columns upstream of the table (a feature table's annotations). Its
  specializations reach the partitions built before.

### Added
- **`Pipeline.entry`: `entrypoint`, for short.** Like `entrypoint`, it creates
  the tree afresh and records the creation in the `PipeJournal`.

- **`DatatablePartition(coalesce=...)`: what a part's tabs are, once dealt.**
  `None` (the default): whole tabs and pieces, as dealt. `'whole'`: a cut tab
  whose pieces all went to one part, none skipped, is that
  part's whole tab again -- read where it is, not copied. `'pack'`: as
  `'whole'`, then each part's tabs and pieces of fewer than `min_tab_rows`
  rows are pooled, in source order, into `DatatablePackTab`s of `max_tab_rows`
  rows (twice `min_tab_rows` by default), recorded in `tabs` as
  `{"fold": k, "pack": j, "segments": [[entry, offset, length], ...]}` and
  built by the part. A rejoined or packed tab may hold rows of several groups
  and strata. No mode moves a row to another part. `part.source_index()`
  gives every row of a part as the `(tab, row)` of the partitioned table.
- **`FeatureAffineLogisticProbe(aggregation='mean')`: rows aggregated by a
  column.** The collator's new `aggregateby` role names the rows to aggregate
  (a slide's id); the probe averages the rows sharing an `aggregateby` value
  and a label, from whichever tabs they lie in -- each worker sums its tab's
  share, the probe divides. With an `aggregateby` column the fit and eval
  tables must share no value of it; and two parts of different partitions of
  one table must share no row (by `source_index()`).
- **`Pipeline`: a Datablock tree defined flat.** A subclass declares the VAR
  of the whole tree, and its `__create__()` arranges the blocks out of it and
  returns the root, the entrypoint. `create()`, `entrypoint` and
  `read('entrypoint')`, its one SYNTHETIC topic, each record the creation in
  the `PipeJournal`. That is a `DataJournal` laid out as a block's under
  `{datalake}/.pipelines`, with an `entrypath` column.
  `dbx.pipejournal()` (also `dbx.journal('pipelines')`) groups its entries by
  pipeline, with every `entrypaths` each was created to; `construct_only=True`
  keeps those whose entrypoints were built or redirected. See `JOURNALS.md`.
- **`DatatablePartition` splits a tab holding several values of a partition
  column.** Such a tab -- several patients in one bag, tiles annotated one by
  one -- used to raise `NotImplementedError`. It is now split into pieces, one
  per combination of its groupby/stratifyby values, each a `DatatabPiece`: the
  rows of that tab holding those values, every slice written with the same
  rows. A piece is dealt as a tab is, with its group and within its stratum;
  in `tabs` it is a record, `{"tab": i, "groupby": v, "stratifyby": v}`, beside
  the indices of the tabs dealt whole, and its tag is `<tab tag>#<value>...`.
  The part builds its pieces, in parallel: `partition.part(k).build()`. Each
  piece's `source` slice records its source tab and rows, in order. That is
  what a table built from the source row by row (a feature table) can take
  the same piece of itself by. Rows of a mixed tab holding no value are a piece
  that is skipped, and recorded in `summary` with their count. Only mixed tabs
  are split, so a partition of constant tabs -- its hash, `tabs`, folds and
  summary -- is unchanged. Not for a table reading upstream (a `Featuretable`):
  a mixed tab of one still raises `NotImplementedError`.
- **`DatatableCorePartition`: coresets.** Rows are clustered by the columns
  a collator names `coreby` -- flattened per row, k-means in the master
  (`clustering='master'`, `MiniBatchKMeans`) or across the workers
  (`'distributed'`, Lloyd passes over per-tab sums) -- and dealt nearest the
  center first, honouring `groupby` and `stratifyby`. Fractions are of the
  rows: summing to 1 deals every row; less takes the rows nearest each center.
  Each fold is a `DatatableCorePart` of `DatatableCoreTab`s, built in
  parallel, carrying only the columns the collator names (`carry` for the
  rest), upstream ones copied flat. The layout -- `(tab, row, cluster)` per
  row per fold -- is a topic, and `layout=` lets a table laid out alike take
  it without clustering. `stratifyby` targets accumulate over a stratum's
  clusters, so each stratum lands within half a unit of its share.
- **Coverage of a core partition: the `coverage` topic.** How tightly each
  fold fills out the table, in the clustered space: the distance from
  sampled table rows to the nearest fold row (quantiles, against a random
  subset of the same size and the table's own nearest-neighbour spacing),
  the separation between fold rows, and the clusters' mix per fold. Sampled
  (`coverage_sample`) and compared within each row's nearest clusters
  (`coverage_clusters`), tab by tab in the workers -- no O(N^2).
- **A `source` slice in every repartitioned tab.** `DATASLICE(tab='int',
  row='int')`: row i says which tab and row of the partitioned table row i of
  the other slices came from. A piece's replaces its `source_rows` file.
- **`DatatablePartition.part(k)`**: fold *k* as a table, a `DatatablePart`.
  `fold(k)` is the name it had first, and still works.
- **DATAPARTITION.md**: partitions, parts and pieces -- what decides a
  partition, the scan/deal/build flow, and the way to downstream tables.
- **Probes read parts holding pieces.** `check_probe_inputs` asks a part about
  its own blocks, pieces included, and says to build the part when a piece is
  missing; `_check_disjoint_` tells pieces apart by tag. Stratifying a
  partition by the label column turns a tab whose rows carry two labels into
  pieces carrying one each, which `tab_aggregation='mean'` takes as samples.
- **`TernaryFeaturetab` / `TernaryFeaturetable`: a bipolar tab's rows, kept where
  their bag is sure of the sign.** Per dimension, the bag's mean bipolar value
  `m = 2p - 1` is the estimate; its sign is decided where `|m| >= bag_threshold`
  and 0 otherwise. A row keeps its value where the sign is decided and it
  agrees, else 0. Topics: a `ternary` slice, and `bag/<column>` (`mean`,
  `sign`, `n_rows`).
- **`dbx.stills.read_checkpoint`** reads a checkpoint whose pickled extras
  name a class since renamed, standing in for it with a warning; warm starts
  read through it.
- **Specializations compose through nested blocks.** A nested block renders in
  its container's identity, so a rename inside it used to strand every build
  of the container. Each block now also looks for its past with its nested
  blocks rendered as THEIR own specializations say they were, recursively; a
  rename is declared once, by the class whose field it is. Only pasts the
  journal holds a build or adoption of are composed, which keeps the
  combinations few.
- **Dotted specialization fields.** `redirect_vars={'columns.signals':
  'signals'}` moves a dict entry out to the field it used to be (an absent one
  as None), and a dotted pin, `spec={'collator.recursive': False}`, matches
  and drops a nested block's field that did not exist then.

### Removed
- **`FeatureAffineLogisticProber`.** Its `evaluate_features(2)` split rows at
  random, unseeded, and with no regard for patients; nothing called it, and
  `FeatureAffineLogisticProbe` only constructed one it never used. A fit/eval
  split is two folds of a `DatatablePartition` -- now for mixed tabs too.
- **The old module and class names.** `dbx.datapoints`, `dbx.datafeatures`,
  `dbx.datamodels`, `dbx.dataprobes` and `dbx.databackbones` no longer import,
  and the aliases `DatapointTab`, `DatapointTable`, `DatapointPartition`,
  `DatapointFold`, `DatatabBase`, `UpstreamTabSlices`, `DatafeatureTab(le)`,
  `FeatureTab(le)`, `BipolarDatafeatureTab(le)`, `Datafeature*Probe(r)`,
  `Datamodel*`, `Dataformer*`, `Datastill`, `Datalightning` and `Dataweights`
  are gone; `DatapointTableTab` is `DatatableTab`. Classes record their real
  module (`dbx.datatables.DatatablePartition`), which moves the anchor of a
  block of a dbx class used directly; hashes do not move. `DatatablePartition`
  and `DatatablePart` declare specializations to their `dbx.datapoints.*`
  anchors, so what was built there is adopted.

### Added
- **`loc=` takes an id prefix in `datajournal()` too.** `dbx.datajournal(...,
  loc=...)` and `DatajournalFrame.get()` accept any prefix of exactly one id,
  as `execjournal()` and `ExecjournalFrame.get()` already did, and raise
  `KeyError` if no id or several ids match. The prefix is matched against the
  index, so a numbered frame, such as a block's `datajournal()` by default,
  still takes row numbers only.
- **`ExecjournalFrame` displays compactly and keeps every value.** Ids and
  sessions show as 8 characters, timestamps to the second, and path lists as
  counts. The `id` column is hidden when it only repeats the index,
  `exec:start:datetime` when it equals `datetime`, and `traceback` always. The
  repr uses the terminal's width and wraps columns rather than hiding them.
  `ej.show(width=, max_colwidth=, max_rows=, full=)` prints it wider, or
  exactly as held. `ej.get()`, `ej(...)` and `execjournal(loc=...)` accept any
  prefix of exactly one id, including the displayed `976f41ea…`. `.loc` stays
  exact.
- **A frame derived from a journal frame keeps its class.** Column
  selections, filters, sorts and `head()` of an `ExecjournalFrame` or a
  `DatajournalFrame` used to come back as plain DataFrames, which lost
  `.get()`, `.datajournal()` and the datalake. They are wrapped as they are:
  re-running `__init__` would renormalize a block journal selection, adding
  back the `type` and `signature` columns it had left out.
- **Output capture belongs to the command: `dbx.exec(..., capture_output=True)`,
  and `--capture-output` for `dbx`, `dbx.exec`, `dbx.print` and `dbx.pprint`.**
  The process that runs the command tees fd 1 and 2 to a master
  `OutputCapture` from start to finish. Every worker process a dbx executor
  sends work to runs each callable inside a capture of its own, and its path
  comes back with the result, the same way the journal entries it wrote do.
  Worker threads share the master, because descriptors belong to the process.
  The exec journal records the paths in a new `output_captures` column, placed
  after `datajournal_entries`, with the master always at index 0.
  `ExecjournalEntry.output(idx)` prints one to stdout, and
  `.output(basename=...)` finds one by a prefix or regex matched at the start
  of its file name. `dbx.pprint` opens the capture around its own printing,
  and the pinned-revision runner does the same, so the printed result is
  captured too.

- **`dbx.exec` takes a sequence of statements, and a comment.** The CLI
  argument was a single expression, evaluated with `eval` -- so anything that
  needed a name to be bound first needed a script, and a one-liner could not
  build a block and then read it. It is parsed with `ast.parse` now and runs
  every statement the string holds, separated by `;` or by newlines, in one
  namespace, returning the value of the last:

  ```bash
  dbx.pprint "b = my.Block(spec={'x': 1}); b.build(); b.read()  # nightly"
  ```

  One dict serves as both globals and locals, so the statements run the way
  module-level code does: split, a comprehension in a later statement could
  not see a name an earlier one bound -- the rule that keeps a class body from
  seeing its own names -- which would break exactly the idiom sequencing
  exists for. The dotted names are collected from every statement's AST rather
  than from the text before the first `(`, so any statement may name a module
  that nothing has imported yet -- and a name an earlier statement bound, which
  is no module path at all, resolves to nothing rather than failing.

  A trailing `#` comment is ignored when the command runs -- Python's parser
  drops it -- and recorded in the exec journal's new `comment` column. The
  `exec` column still holds the string VERBATIM, comment and all, because a
  journal row is the only record of what was run and has to stay re-runnable;
  the separate column is there because the expression says what a command did
  and only its comment says what it was for, and the journal is read long
  after the person who typed it could be asked. The comment is tokenized, not
  split on `#`, so a `#` inside a string literal stays part of the expression.

- **`Datablock.SPECIALIZATIONS`: reading a narrower block's data instead of
  rebuilding it.** A class grows a `VAR` field and a topic; every block of it
  re-keys, and the topics that did not change are rebuilt for nothing. A
  `Datablock.Specialization(spec=..., topics=..., note=...)` says that when the
  new fields hold the values in its `spec`, the topics it names ARE the topics
  of the block this class used to be — whose identity is this one's with those
  fields dropped and those topics alone.

  That identity is reconstructible from here, because a signature is built from
  the spec and the topics and nothing else: `type(specialization=...)` renders
  it and `get_hash(specialization=...)` hashes it, so the narrower block's
  build is found in the journal by its own hash, with no access to the older
  class and no record that it ever existed. An unbuilt block with a matching
  specialization reads through it; `build()` then produces only the topics the
  specialization does not cover (`ownedtopics()`, the complement of
  `redirected_topics()`).

  A pin is matched against the RENDERED spec, not the `spec` dict a caller
  passed: a field left at its default is absent from that dict, and a field
  left at its default is exactly the case this exists for. Specializations are
  tried in declaration order and the first that both matches *and resolves*
  wins, so one whose build has been cleared does not shadow the next. A miss is
  never silent: `specializations()` reports every declared one with the hash it
  looked for and why it did not apply.

  Installing one is recorded, through `UNSAFE_redirect`: an installed
  specialization is a claim about where a block's data came from, and the
  journal entry is the only record that this block read another's build and
  which specialization said it could. Recording also costs less than not
  recording — it writes the hidden `.redirection` topic, which every later
  construction reads instead of scanning the journal again, so the write
  happens once per block rather than the scan happening once per construction.
  Within a construction, the resolution travels with the block through pickle,
  deepcopy and `set()`. `use_specializations='memory'` installs without
  recording; `UNSAFE_specialize()` is the explicit form.

  It covers a `DatapointTable`, which took two things a plain `Datablock` had
  not needed. A table's `valid()` is the `done` MARKER, and `done` is one of
  the topics a specialization redirects -- so the table reported itself built,
  off another build's marker, before the topic it was grown for existed, and
  `build()` (which asked `valid()` and nothing else) skipped. Silently, and
  however many times you rebuilt. `build()` now also asks **`owedtopics()`** --
  the ownedtopics that are not there, empty for any block that is not
  partially redirected -- and logs `BUILD OWED` when the two disagree. It is
  deliberately not folded into `valid()`: what validity means belongs to the
  class, and a marker is a real answer; whether a block has produced what a
  redirection left to it is a different question, and the only one `build()`
  has business asking.

  And `DatapointTable.__split__` ensured the `tab_paths` directory before
  anything else, which `path(ensure_dirpath=True)` refuses for a redirected
  topic -- correctly, since it would be creating a directory inside another
  block's data. So the tab machinery *raised* for a specialized table rather
  than merely being unnecessary to it. That call and `_write_tab_path` are
  guarded by `ownedtopics()` now; the sentinels already in the other block's
  `tab_paths` name the same tabs, because a redirection that covers
  `tab_paths` is by construction one that did not re-key the TAB.

  **`Specialization(version=...)`** completes the reconstruction. `type()` is
  built from the spec, the version and the topics and nothing else, and a
  specialization used to name only two of the three: the version came from the
  CLASS, so bumping `VERSION` moved the reconstructed hash onto an identity
  nobody had ever built, and the only way to keep a specialization working was
  never to bump. Naming all three describes the narrower block completely, and
  makes two real cases expressible -- a bump that changed some topics and not
  others, and one that turned out to change none. The field defaults to
  `ABSENT` rather than `None`, because `None` is what `version` reads as for a
  class that declares no `VERSION` at all: a real value a specialization has to
  be able to name, and the one a class names the day it starts versioning. It
  is in `Specialization.key` (two specializations alike but for the version are
  two identities, and `get_hash` caches per key) and in the journal record.

  **`buildtopics()` is `ownedtopics()`**, with the old name kept as an alias.
  "build" said what to do with the topics rather than which ones they were, so
  a reader had to guess whether it meant "must produce" or "has yet to produce"
  -- which are now two methods: `ownedtopics()` is what this block is
  responsible for, `owedtopics()` the subset of those that are not there yet.
  Ownership does not change when a build runs; owing does. The two are one
  letter apart, so each docstring names the other.

  **One journal read for a whole stack, not one per child.** A block resolves
  its specializations in `__setstate__` -- at CONSTRUCTION, before anything
  calls `__build__` -- and resolving means reading the journal. A stack
  constructs every child, so a stack whose children are specialized paid one
  read PER CHILD: invisible against a local directory, a glob over
  `**/*.parquet` plus a parquet read per child against the object storage these
  stacks actually live on. Measured on a 24-tab table: 22 reads, 0.92 per tab.

  `Datablock.__init__` takes `specialization_journal=`, a journal already read
  for `_install_specialization` to resolve against instead of reading one --
  the `journal=` argument that `_install_specialization`, `UNSAFE_redirect` and
  `_specialization_paths` have always accepted and that nothing ever passed.
  `Datastack.child_specialization_journal()` reads the children's journal once
  and keeps it; `DatapointTable.__tab__` hands it to every tab, but only when
  the TAB declares SPECIALIZATIONS, so a table whose tabs have none reads
  nothing. The same table now: 2 reads. A Tab class opts in by declaring
  SPECIALIZATIONS and nothing else.

  It could NOT have been a `journal=` kwarg on `__build__`, which is the
  obvious place to reach for: by then every read has already happened.

  Nothing crosses to a worker. `__getstate__` already carries a resolved
  `__redirected_paths__` through a pickle, so a child that resolved in the
  parent arrives with its answer and reads nothing -- better than shipping a
  journal frame per worker. And `specialization_journal` is in the new
  `TRANSIENT_PARAMS`, so it is exempt from `__explicit_params__()` and never
  reaches `parameters`, `dfn`, `quote()`, `cite()` or a pickle: a block
  reconstructed from any of those must come back the same block, and one
  carrying a stale journal would not.

  The shared journal is a SNAPSHOT: a child resolving against it cannot see an
  entry a sibling wrote during the same build. That is right for a
  specialization, which resolves to a build that predates this one.

  **`specializations()` answers with a `SpecializationRow`**, which explains
  itself. A dict, like `Validation`, so every reader written against the keys
  goes on working -- and a type, so the answer renders as a report instead of
  each caller assembling one out of `dict(matches=..., why=..., ...)`. Truthy
  exactly when it RESOLVED, which is the question being asked, so `if not row:`
  reads correctly. Two new keys the caller used to compute: `topics` (what the
  specialization names) and `builds` (this block's topics that it does not --
  what a build would still have to produce). `builds` is deliberately not
  `ownedtopics()`: that answers for the redirection a block HAS, and a row is
  about one it may not have.

  **And `why` says which of four things went wrong**, because they call for
  four different responses: the narrower block was never built here, it was
  built and its data has since been cleared, an entry records only some of the
  topics (a specialization is all of them or none), or a pin does not fit this
  block. The first two used to read identically -- "no entry with hash ...
  records data that is still there" -- and they are the pair most worth telling
  apart. A pin mismatch went from `window='hamming', pinned 'hann'` to naming
  both sides and saying that it therefore describes a different block, which is
  what a pin is FOR and not something to fix.

- **`UNSAFE_redirect(dry_run=True)`**, and `UNSAFE_specialize(dry_run=True)`.
  Resolves the whole redirection and reports what it would record — the record,
  the specialization, the source journal entry, the resulting paths, and the
  topics that would still be built — installing nothing and writing nothing.
  The return type says which happened: a `Redirection` is a proposal, `True` is
  a redirection that is now in place. To inspect without writing but with the
  paths actually in use, construct with `use_specializations='memory'` and read
  `.specialization` / `.redirection`; `UNSAFE_specialize()` then promotes it.

- **Partial redirection.** `UNSAFE_redirect(topics=[...])` redirects only the
  topics it names; every other topic reads as it would unredirected. `build()`
  no longer declines wholesale when a block is redirected — it declines only
  when the redirection is total, and otherwise builds the rest.

### Changed
- **Breaking: what builds a `Datajournal` or `DatajournalFrame` is named for it.**
  `Datablock.journal()` is now `Datablock.datajournal()`, `Datablock.Journal()`
  is `Datablock.Datajournal()`, `Datastack.block_journal()` is
  `block_datajournal()`, `Datatable.tab_journal()` is `tab_datajournal()`, and
  `Datastack.child_specialization_journal()` is
  `child_specialization_datajournal()`. No aliases are kept. A subclass that
  still defines one of the old names raises `TypeError` at class definition,
  because nothing calls the old names and an override would be ignored.
  `dbx.journal()`, which dispatches to either journal, is unchanged.
- **Exec journal columns: `datetime` and `exec` first, `comment` and `success`
  last.** `exception` and `traceback` follow `exec:end:datetime`; columns the
  list doesn't name go before `comment`.
- **A block no longer captures output itself.** Its journal entry's `log` is
  the path of the capture open around its build, taken from
  `OutputCapture.current()`, and None when there is none.
  `Datablock(capture_output=...)` is still accepted, because every recorded
  dfn spells it, but it is ignored: it logs a warning when True, and it is no
  longer part of `dfn`, `quote()` or a pickle.
- **A redirection is no longer part of a block's identity.** `type()` used to
  append `_redirected_paths_=...` once a redirection was installed, so `hash`
  depended on *when* it was first called — before the redirection or after —
  and `anchorkeypath`, the journal directory and the redirection lookup moved
  with it. Masked, until `keyby` stopped naming the hash, by `__setstate__`
  building the logger name out of `self.key` and caching `_hash` on the way
  past. A block does not become a different block by being read from somewhere
  else.

- **`set()`/`replace()` refuse `spec=`.** `set()` amends a block's non-identity
  parameters; a new spec is a new block, and handing one back through a method
  that reads as an amendment of this one also carried this block's resolved
  state over to an identity it was never resolved for. Construct it instead:
  `type(b)(**{**b.dfn, 'spec': {...}})`.

- **Writing to a redirected topic is refused.** `path(topic, ensure_dirpath=True)`
  on a redirected topic raises rather than quietly not creating the directory:
  it is how this codebase asks for somewhere to write, and not creating the
  directory does not stop the write when the other block's directory is already
  there.
- **`dbx.stills`: `Still`, `LightningBuilder`, `Weights`.** One training run
  as a config-addressed Datablock — topics `ckpts`/`logs`, the `_COMPLETE` marker,
  the checkpoint save/upload/free/resume dance, the TensorBoard log symlink, the
  atexit sync, the `UNSAFE_*` helpers, the `Trainer` assembly and a generic
  `dataloaders()`. Every training pipeline in soundworld had grown its own copy of
  all of it; `IJEPAsaurUSStill` shed ~930 lines becoming a subclass, with its hash,
  key, signature, `quote()` and `cite()` byte-identical (its `VAR` is inherited
  whole, so the field *order* a `LEGACY_NORM` block hashes can only be the base's).

  Two ways to say what to train. **Explicit mode** puts a `LightningBuilder` in
  `VAR.lightning`, which is what you want when the module's construction has
  upstream artifacts of its own. **cfg mode** names two ordinary classes — `Model`
  and `Lightning`, importing nothing from dbx — and mirrors their `cfg_`-prefixed
  keyword arguments into the still's own `VAR`; a name declared on both is one VAR
  field passed to both, which is the right reading for a knob like `crop_size` that
  two objects must agree about. `Still.export()` then writes a standalone module
  carrying that configuration as literals, with no dbx in it.

  The mirrored `VAR` is checked-in source, generated once by `scaffold_still()`,
  **not** reflected at import time: `_typed_specdict` walks every `VAR` field into
  the hash, so a `cfg_` knob added in a file that does not mention dbx would
  silently re-key every run of that model. As source, that movement is a diff.
  `__check_cfg__` raises on construction if the two have drifted apart, and refuses
  a `cfg_` name that collides with one of `Still`'s own fields (`cfg_ckpt` is
  initial weights; `VAR.ckpt` is the run to resume from — one field cannot be both).

  `VAR.ckpt` holding another *block* is a **warm start**: its latest checkpoint is
  loaded weights-only, at step 0, with a fresh optimizer, and only until this run
  has a checkpoint of its own. Carrying a different run's optimizer moments and
  epoch counter over is not a resume, it is a way to lose a training run quietly —
  a source that already reached its own `max_epochs` leaves the new one with
  nothing to do, so `fit()` returns at once and the `_COMPLETE` marker lands over
  an untrained model. (The stills in soundworld took the old reading, which is why
  `IJEPAsaurUSPoseStill`'s phase-1 chains passed `var_reset_optimizer_state=True`
  or ran short.) A bare *path* in `VAR.ckpt` still resumes in full — that is how
  you point a run at its own checkpoint that has moved, and the escape hatch from
  the new default. A warm start that matches none of the model's parameter names
  now raises rather than training from random init behind a banner that says
  otherwise.

  Not imported by `dbx/__init__.py`: it needs lightning at module scope, so import
  it by name, exactly as for `dbx.datastreams`. New `[lightning]` extra.
- **`dbx.datastreams`: `block_split_indices`, `block_split_ranges`,
  `val_loader_workers`.** The split counterpart of `ChunkShuffleSampler`, and here
  for the same reason: a per-sample-random train/val split scatters both halves
  across the whole table and defeats the local shard cache as thoroughly as no
  split at all. `val_loader_workers` caps a validation loader that reads
  `val_max_batches` batches so it stops prefetching (and discarding) an order of
  magnitude more shards than it reads, evicting the training working set every time
  it validates. In `datastreams` rather than `stills` so that torch-only code
  can use them without pulling in lightning.

### Breaking Changes
- **The `Data` prefix comes off three modules and their classes.**
  `dbx/databackbones.py` → **`dbx/backbones.py`**, `dbx/dataprobes.py` →
  **`dbx/probes.py`**, `dbx/datastills.py` → **`dbx/stills.py`**; and with them
  `DatamodelEvaluator` → **`ModelEvaluator`**, `DatamodelEvaluatorFactory` →
  **`ModelEvaluatorBuilder`**, `DataformerEvaluator` → **`TransformerEvaluator`**,
  `DataformerEvaluatorFactory` → **`TransformerEvaluatorBuilder`**,
  `DatafeatureAffineLogisticProbe(r)` → **`FeatureAffineLogisticProbe(r)`**,
  `DatafeatureStatsProbe` → **`FeatureStatsProbe`**, `Datastill` → **`Still`**,
  `Datalightning` → **`LightningBuilder`**, `Dataweights` → **`Weights`**. Every old
  name still resolves — the class names as plain aliases, and `dbx.databackbones`,
  `dbx.datamodels` and `dbx.dataprobes` as the SAME module object under the old
  path, the way `dbx.datapoints` and `dbx.datafeatures` already are.

  Unlike the `datapoints`/`datafeatures` rename, the class names moved too, so
  `fqcn` moved with them and no amount of pinning `__module__` could have held
  it. That is allowed here only because nothing was ever *built as* one of these:
  every backbone builder, probe and still downstream is a subclass, which reports
  its own module and its own name, and there is no `dbx.*` anchor directory in any
  root. Renaming a base costs nothing; renaming the subclass is what would cost.
  Checked, not assumed — `IJEPAsaurUSStill`'s hash, key and `type()` are
  byte-identical across the rename.

  `dbx.datastills` gets no module alias at all: it is a week old, was never
  released, and an alias exists to keep a *recorded* string resolving. There is no
  such string. `Datalightning` becomes `LightningBuilder` rather than plain
  `Lightning`: the bare word is already `Still.Lightning`, the `LightningModule`
  subclass cfg mode dispatches to, and that is the one a still author writes.
  The suffix also matches `ModelEvaluatorBuilder` beside it.
- **Renamed `Datablock.CONFIG` → `Datablock.VAR` and `.cfg` / `.config` → `.var`.**
  Both old names are kept as aliases, so existing subclasses keep working unchanged:
  `Datablock.CONFIG` still resolves (it is an alias of `Datablock.VAR`), and a subclass
  that declares `class CONFIG(Datablock.CONFIG)` has it bound to `self.VAR` in
  `__setstate__`, so it survives construction, `deepcopy` and unpickling. `.cfg` and
  `.config` are now read-only aliases of `.var`. `VERBOSE_CONFIG` is likewise renamed to
  `VERBOSE_VAR`, with the old spelling still honored. Identity is unaffected — spec,
  norm, hash and key are byte-identical either way.
- **Renamed `validate_cfg=` → `validate_vars=` and `valid_cfg()` → `valid_var()`.**
  `valid_cfg()` is gone, with no alias. `validate_cfg=` survives only as a deprecated
  `__init__` parameter and state key, so a block reconstructed from a `dfn` recorded
  before the rename still works. It is kept *explicit* rather than left to `**kwargs`
  because a stray dynamic kwarg would be silently ignored — validation would stay on
  for a block whose `dfn` says `validate_cfg=False` — and would then persist as a dead
  parameter in `dfn`/`quote()`/`cite()`. It is never re-serialized: `__getstate__` emits
  only `validate_vars`. Neither flag is part of a block's identity — `norm()` is built
  from `url`/`anchor`/`hash` and `spec` alone.
- **Retired `VALIDATE_CFG_EXEMPTIONS`** in favour of `TREE_SKIP_VALIDATION`, which
  already did the same job. A subclass still declaring the old name now raises
  `AttributeError` at construction naming the replacement, rather than being ignored —
  silently dropping it would re-enable the validation it existed to suppress, surfacing
  as a confusing "Not all upstream Datablocks in var are valid" at build time.
- **Renamed `hashstr` → `signature` and `superhashstr` → `supersignature`**, in the
  `Datablock` properties, the `Bid` fields, the journal columns, and the recorded
  files (`signature.txt` / `supersignature.txt`). No aliases on `Datablock` or `Bid`.
  The string itself is unchanged, so `hash`, `superhash` and `key` are byte-identical —
  this renames the name, not the identity. Journals written before the change recorded
  the columns as `hashstr` / `superhashstr`: `DatajournalEntry.signature` and
  `.supersignature` fall back to them, treating a NaN as absent so that a journal
  spanning the rename (both columns present, NaN-filled per row) reads correctly on
  either side.
- **Removed the whole `*DatablocksBuilder` family, `select_builder()` and `_DATABLOCKS_BUILDERS`**
  — `Inline`, `Multithreading`, `Multiprocessing`, `Ray`, `TorchMultithreading` and
  `TorchMultiprocessing`, plus the private `_build_block`, `_build_block_with_to` and
  `_TorchBlockCallable_` helpers. Nothing constructed them: `Datastack` resolves
  `executor_cls` to the `*CallableExecutor` family directly, and `select_builder` was
  reachable only from its own tests. Use the executors (`select_executor`,
  `callable_executor`, `parallelization='...'` on a `Datastack`) instead. The one
  behaviour with no executor equivalent was `RayDatablocksBuilder` copying a remote
  block's `__getstate__()` back onto the local object after a build; that is a no-op
  unless a subclass registers a build-time value as a serializable parameter.
- **Renamed `FDCapture` → `OutputTee`, and removed `Tee`.** `Tee` wrote to several
  Python file objects at once, for installing as `sys.stdout` — but that only sees writes
  going through the Python stream object, so it missed C extensions writing to fd 1/2,
  subprocesses (which inherit descriptors, not `sys.stdout`), and any code holding the
  real stream from before the swap. `OutputTee` redirects the descriptors themselves
  with `dup2`, so all three are caught. It was already unused; nothing referenced it.
  `capture_output=True` still **mirrors rather than silences** — output continues to
  reach the terminal, which is what `Tee` was meant to provide.
- **Removed the `@tagged` decorator** (and its `_make_tag` / `_TAGGED_SKIP_DEFAULTS`
  helpers), which auto-generated a call-string tag for pipeline functions. Unused.
  Pass `tag=` explicitly.
- **Renamed `JournalFrame` → `Datajournal` and `JournalEntry` → `DatajournalEntry`.**
  No aliases are kept; update any `from dbx.datablocks import JournalEntry`. The
  `journal()` function, `Datablock.journal()` / `Datablock.Journal()`, and every journal
  column name are unchanged. (Entries in earlier releases below still use the old names,
  which is what those releases shipped.)
- **`norm()` now quotes strings and reprs spec values once**, which **changes the
  hash of every Datablock** that does not opt out. The old rendering was ambiguous:
  top-level string kwargs were bare (`url=abfss://…`), and non-string spec values were
  repr'd twice (int `5` → `'5'`) while strings were repr'd once, so `n=5` and `n='5'`
  produced the *same* hash. Set **`LEGACY_NORM = True`** on any class whose artifacts
  are already built and keyed, to keep the exact bytes its hashes were computed from.
  New classes should leave it alone (default `False`).

### Added
- **`DatastreamTab` / `DatastreamTable`** in `dbx.datastreams` — an abstract `Datablock` /
  `Datastack` pair over parallel MDS *slices*, documented in
  [DATATABLES.md](DATATABLES.md). A tab declares `SLICES = ('frames', 'annotations')`
  and writes them in lockstep inside `__build__`; the `data` group of its `TOPICS`
  is synthesized from them, so the slices are covered by the block's hash. A table
  inherits `SLICES` from its `TAB` and needs only `n_tabs`, with `__tab__(idx)`
  — `Datastack.__block__` for tables, whose `super()` fills in placement — implemented
  only when a tab needs a spec of its own. Block placement, `__split__`, and a `__stack__` that merges
  every tab's per-slice `index.json` into one index per slice are preimplemented.
  A tab's shards land in the table's per-slice root (`<table>/data/<slice>/<tabdir>/`)
  rather than under the tab's own key, because `StreamingDataset` resolves a shard
  relative to the directory holding the index that names it. Both classes read back
  as `data(slice)` (lumped samples), `datastream(slice)` (one live
  `StreamingDataset`), `dataset(*slices)` (the zip of those) and `stats(slice)`
  (a `__stats__` hook). Local scratch — shard cache, write staging, decompression —
  goes under `cacheroot`, which defaults to `<localroot>/streaming` rather than `/tmp`
  and is overridden with the `cache=` kwarg.
- **`BlockShuffleSampler` / `ResumableDataLoader` / `shuffled_block_order()`** in
  `dbx.datastreams` — shuffle contiguous blocks of the index space, and within each
  block, instead of permuting the whole range. Consecutive sample indices share an
  MDS shard, so `DataLoader(shuffle=True)` scatters every access and defeats the
  shard cache; block shuffling keeps the working set down to a few shards while still
  randomising both orders each epoch. `fixed_epoch=True` pins a validation sampler's
  order so capped val runs stay comparable; `state_dict()`/`load_state_dict()` (plus
  `ResumableDataLoader`, which surfaces them where trainers look) allow approximate
  mid-epoch resume. `DatastreamTable.sampler()` builds one whose `block_size` defaults
  to the table's **own** shard capacity — read off the merged index by the new
  `shard_sizes()` / `samples_per_shard()` / `n_samples()`, without downloading a shard
  — rather than leaving every caller to guess a constant.
- **`ZipIterableStreamingDatasets` and `dataset(mode='iter')`** in `dbx.datastreams` —
  zip the slices by *iteration order* instead of by physical index. Map-style indexing
  reads through `StreamingDataset.get_item()`, which downloads a missing shard inline
  on the calling thread; the download-ahead thread, the rank/worker partitioning,
  `num_canonical_nodes`, the shard-locality shuffle and mid-epoch resumption all live
  in `__iter__` and so never run. Iterating each slice puts every slice back in
  possession of them, which on remote storage is normally the largest single factor in
  throughput. The merge is unchanged — both classes now share it through `ZipBase` —
  and so are the defaults: `mode='map'` remains what `dataset()` does.
  Iterator-mode zipping is only correct while every slice yields the same sequence,
  which `shuffle=False` gives for free (the partition reads sample *counts*, never
  shard structure) but `shuffle=True` does not: the permutation is derived from the
  per-shard sample counts, so differently-sharded slices shuffle differently and pair
  unrelated samples. `__init__` checks that and refuses; `shared=` +
  `validate_shared=True` remains the running check, and is effectively required here.
  `mode='iter'` also demands `batch_size=`, which `StreamingDataset` would otherwise
  only complain about on the first batch from inside a `DataLoader` worker.
- **`slice_writers(..., flush_every=N)`** in `DatastreamTab` — break every slice onto a
  new shard every *N* samples, so all slices carry identical shard boundaries.
  `MDSWriter` otherwise starts a shard on a byte budget, so slices of different
  per-sample size split at unrelated places; that is invisible to index-addressed
  zipping but is exactly what stops `mode='iter'` from shuffling. Whichever of
  `flush_every` and `size_limit` comes first still ends the shard, so a `size_limit`
  that fires first is detected and raised rather than left to surface as a misaligned
  shuffle. Writes are counted per slice, which also turns the lockstep contract into a
  checked one: a tab that has not written every slice the same number of times raises
  instead of producing a table that cannot be zipped.
- **`open_datastream()`** in `dbx.datastreams` — opens a `StreamingDataset` over an
  MDS index directory, local or remote, translating `abfs(s)://` to `azure-dl://` and
  retrying once past a stale `Reused local directory` shared-memory registration.
- **`ZipStreamingDataset` gained a merge policy** — `columns` (per-source column
  projection), `shared` + `validate_shared` (keys expected in several sources, and
  an equality check that makes a mis-zipped set of streams loud rather than silently
  misaligned), `on_conflict` (`'last'`/`'first'`/`'error'`) and `skip_none`. Defaults
  reproduce the previous plain last-wins merge exactly, so existing callers are
  unaffected. This is what a multi-slice `DatastreamTable` needs to be readable
  column-by-column, and it generalises `soundworld.databits.ZipDataset`.
- **`ZippedStreamingDatasets`** — alias of `ZipStreamingDataset`. The singular stays
  the canonical name; nothing is renamed.
- **Hierarchical `TOPICS`** — a dict value may itself be a dict, nesting topics:
  ```python
  TOPICS = {'data': {'frames': DIRTOPIC, 'annotations': SYNTOPIC,
                     'index': 'index.csv'},
            'model': 'model.pt'}
  ```
  Every topic-addressing method takes one name per level: `path('data', 'frames')`,
  `read('data', 'annotations')`, `ls`, `list`, `size`, `dirpath`, `validtopic`,
  `UNSAFE_clear`. The nesting is mirrored on disk under the block's key. A *group*
  is addressable in its own right — `dirpath('data')` is the parent directory,
  `path('data')` is the dict of its members' paths, and `validtopic('data')` is the
  conjunction over the leaves beneath it (`validpath` already recursed into dicts).
  New `leaftopics()` enumerates leaves as name tuples, and `is_topicgroup()` tests a
  path. Journal entries record the declared shape, and `DatajournalEntry.ls`/`list`/
  `size`/`_is_dir_topic`/`_is_syntopic` take the same per-level arguments.
  **Fully backward compatible**: flat dict-TOPICS, list-TOPICS and no-TOPICS blocks
  produce byte-identical signatures — hence the same hash, key and storage paths —
  verified against the previous commit. A nested leaf is rendered `topic:data/frames=...`,
  so a topic name may no longer contain `/`, which would make that ambiguous.
- **`DIRTOPIC`** — the filename of a directory topic in a dict-valued `TOPICS`:
  `TOPICS = {'images': 'images.csv', 'masks': DIRTOPIC}`. It *is* `None`, the value the
  topic machinery has always tested for, so `{'masks': None}` stays valid and produces
  an identical `signature`, `hash` and `key`; the constant only says out loud what a
  bare `None` left the reader to infer.
- **`SYNTOPIC`** — a *synthetic* topic, one the block presents but never stores, so it
  has no location: `TOPICS = {'data': 'data.parquet', 'cache': SYNTOPIC}`. `path()` and
  `dirpath()` are both `None`, nothing is created, listed, copied or cleared for it, and
  it is vacuously valid — a topic that was never going to be written cannot be missing,
  so it must not hold the block back. Distinct from `DIRTOPIC`, which *is* a location —
  a real directory that merely has no filename inside it. `SYNTOPIC` is `()` rather than
  another `None`-alike exactly so the two cannot collide; it is still declared, so it
  appears in the `signature` (as `topic:cache=()`) and is part of the block's identity.
- **`Datablock.cite()` recorded alongside `quote()`**: new `Bid.cite` field, a `cite.txt`
  written by `write_journal_entry()`, and a `JournalEntry.cite` property (returns `None`
  on journals written before the column existed, rather than raising).
- **`entry_code` on every journal entry** — a fresh uuid per `write_journal_entry()` call,
  recorded as a column and returned by the call, plus `DatajournalEntry.entry_code` and a
  matching `.uuid` accessor. It is the only field that identifies a *row*: `hash` and
  `key` are shared by every entry of a block, `uuid` by every entry of one live instance,
  and `datetime` only to its resolution — two entries written in the same microsecond, or
  by two processes at once, collide. So `journal(entry_code=code, loc=0)` addresses
  exactly the row a caller wrote. Follows `uuid16`, so the two identifiers in one entry
  are the same shape. Journals written before the column read as `None` rather than
  raising. A code resolves only until its *instance* writes again: a journal file is keyed
  by `self.dt`, so a second call from one instance overwrites the first — which is why
  `build()` leaves a `build:end` and no `build:start`. Pass a distinct `journal_prefix` to
  keep both.
- **`UNSAFE_redirect()` — read this block's topics from somewhere else.** Takes exactly
  one of `filter=` ({column: value} pairs selecting a journal entry, as `journal()`
  filters, the first — newest — match winning, so `{'hash': other.hash, 'event':
  'build:end'}` follows that block as it is rebuilt where `{'entry_code': code}` is pinned
  to the one build that code was returned for) and `paths=` ({topic: path}, naming the
  locations outright, consulting no journal at all). `topic_map=` re-keys a filtered
  entry's topics, reading mine → theirs: `{'out': 'output'}` says this block's `out` is
  that entry's `output`. Topics line up by name to begin with and the map only adds to
  that; a mapping whose target the other side lacks leaves its topic *unredirected* and
  says so, since asking for theirs and silently getting mine is the one answer that is
  certainly wrong. The non-None parts are packaged into a `redirection` dict and written
  to a fresh journal entry. Nothing is copied, moved or validated — a redirection is a
  note in the journal. It travels in the entry rather than in a file of its own, unlike
  `message` and `quote`/`norm`/`spec`, because a stand-in for missing data must not itself
  depend on a second file still being there; and it is written under a `redirect-` prefix
  so an instance that has already journalled does not overwrite that entry. A filter
  selects from this block's journal, which is per anchor, so it reaches another build of
  this class but not another class's unless the two share an `anchor=`.
- **`path()` and `dirpath()` are where a redirection takes effect**, so everything that
  resolves through them — `read()`, `valid()`, `ls()`, `list()`, `size()` — describes the
  data actually being read, and no reader needs to know: an override reads
  `self.path(topic)` exactly as it always did. A topic the redirection does not name keeps
  its own path, so a partial redirection redirects only what it names. `local=True` is
  never redirected (the local cache is this block's own) and a redirected path is never
  `ensure`d (creating directories inside another block's data is not this block's
  business). UNSAFE because every path the block reports then names data it did not
  produce and whose hash does not describe it, which nothing downstream can detect — so
  the redirection is announced at INFO when it resolves. `build()` refuses a redirected
  block: nothing would read what it wrote, and a `build_tree()` sweeping past would
  otherwise quietly rebuild the very block someone redirected away from.
  `Datablock.redirection` is the resolved `Redirection(paths, entry, filter, topic_map)`,
  cached — including the `None`, so a redirection recorded after a block has looked is
  seen by the next instance rather than that one — and detached from the frame its entry
  came out of. Whether a block HAS one is answered from its own journal directory rather
  than by globbing the anchor's, because `path()` asks on first use and a table of a
  thousand tabs asks a thousand times. `redirect=False` at construction opts out of all
  of it.
- **`valid()` goes through a `__valid__(path=None)` hook.** The default validates this
  block's topics, which for a redirected block are the redirected-to paths already, so it
  needs no knowledge of redirection either; *path* is the redirected-to block directory,
  for an override that wants to validate the location by more than the presence of its
  topics, and is `None` when the block is not redirected or was given paths outright.
- **`valid_topics()`, `valid_paths()`, `valid_path()`** are the canonical spellings,
  joining `valid_topic()`; `validtopics()`, `validpaths()` and `validpath()` remain as
  deprecated aliases.
- **A table's slices are synthesized from its `TAB`**, and a subclass declaring `TOPICS`
  keeps its bases' *slice* topics while dropping their ordinary ones — slices are what
  makes such a block the kind of block it is, whereas an ordinary topic belongs to the
  class that declared it. A table keeps `tabs`/`done` whatever it declares, and `slices`
  now reads off the class (`LetterTable.slices`) as readily as off an instance, as a
  tuple: what a block is sliced by is settled once its class is, and it feeds the hash.
- **`block_shuffle_sampler()`** on a datapoint block, the deprecated alias of
  `chunk_shuffle_sampler()` that `BlockShuffleSampler` and `block_size` already had.
- **`datablocks[azure]`** — `adlfs`, the fsspec driver for `abfs://` and `abfss://`, as a
  named extra rather than an assumption. Nothing imports it (fsspec resolves it from the
  url), so its absence surfaced only as `ValueError: Protocol not known: abfss` from a
  block that happened to be given one.
- **`diff()`, `difftopics()`, `diffversion()` — the rest of what a hash is made of.**
  A `signature` is a norm, a version and the topics, joined, so those three diffs between
  them account for every way two blocks can hash differently; `diff()` returns them as a
  `Diff` triple (also reachable as `.norm`, `.topics`, `.version`), and `any(a.diff(b))`
  is "is this a different block". `difftopics()` compares `signature_topics()` — the very
  segments the signature is built from, now rendered in one place instead of twice — so
  the diff and the hash cannot drift: it is non-empty exactly when the topics contribute
  to a difference in signature. It reports a sparse `{topic path: (self, other)}` dict,
  with `ABSENT` for a path one side does not declare, and a difference belonging to no
  single path — a reordering, or `TOPICS = {}` against no TOPICS at all, both of which
  move the hash — under the `SIGNATURE_TOPICS` sentinel key. `diffversion()` returns
  `(self, other)` or `None`, comparing as the signature renders (`1` and `'1'` are the
  same version because they are the same hash) while reporting both values as they are.
  Each takes its other side as a block, a journal entry, a declaration, or a `journal=`
  selector, as `diffnorm()` does.
- **`diffnorm()` descends recursively** into nested blocks and spec dicts, returning a
  *sparse* nested dict so a changed leaf appears at the end of a short path instead of
  as two multi-kilobyte strings. New options: `recursive=False` (previous flat
  behaviour), `deslash=True` (strip escapes from the reported values), `report=True`
  (flat `path` + self/other text), `maxlen` (truncation, report only).
- **`diffnorm()` reports TYPED leaves.** A norm is flat text, but the text records the
  type, so a non-`LEGACY_NORM` block's `ori_extent=15.0` comes back as the float `15.0`
  while a legacy block's comes back as the string `'15.0'` — making a pair like
  `(15.0, '15.0')` legible as "different `LEGACY_NORM` settings", not "the value changed".
  Detection still compares the raw text, so `n=1` vs `n=1.0` is reported even though
  `1 == 1.0` in Python; and where evaluation would erase the difference (bare vs quoted
  `url=`) the bytes are shown instead. `raw=True` returns the source text.
- **`norm(legacy=...)` / `supernorm(legacy=...)` / `diffnorm(legacy=...)`** — temporarily
  override `LEGACY_NORM` for one call, propagating to nested blocks so the whole subtree
  renders the same way. `None` (default) means every block uses its own flag and is
  byte-identical to before; `signature` never passes an override, so `hash` is unaffected.
  `a.diffnorm(b.norm(legacy=False), legacy=False)` gives typed leaves even for classes
  that still carry the marker.
- **`ABSENT`** — a key present on only one side of a `diffnorm` now carries this marker
  (`<absent>`) instead of `None`, which is no longer distinguishable from a value that
  genuinely *is* `None` now that leaves are typed.
- **`Datablock.format_diffnorm(diff)`** — renders a `diffnorm` dict as text.

### Fixed
- **`dbx.datajournal(frame, loc=..., iloc=...)` ignored `loc` and `iloc`**
  when handed a DataFrame to wrap, and returned the whole frame. It now returns
  the one entry, as it does for an anchor.
- **`OutputTee.close()` no longer hangs on a process that outlives it.** A
  process started while the tee was open, such as multiprocessing's resource
  tracker or a Ray raylet, inherited the pipe, and `close()` waited for an
  end-of-file that never came. `close()` now logs what is already in the pipe
  and stops logging. Anything such a process writes afterwards still reaches
  the terminal.
- **`entry.inst()` raised `AttributeError` on any entry journaled without a git
  repo.** An entry is a Series built with `dropna()`, so a column recorded null
  loses its LABEL, and attribute access — which a Series answers out of its index —
  raises where every reader expects `None`. `revision` and `gitrepo` are null
  whenever neither `DBX_GIT_REPO` nor `DBX_USE_WORK_REPO` is set (a pip-installed
  dbx, a container without the checkout), and `inst()` defaults to
  `revision='journal_entry'` — so it failed on exactly the entries that recorded no
  revision, taking `UNSAFE_redirect()` with it. `instantiate()` and `rinst()` now
  read both through `DatajournalEntry.column()`, and `None` means what
  `instantiate()`'s own default already means: the current environment. Latent
  since the `dropna()` arrived in `loc=`/`iloc=`; invisible wherever a repo is
  configured, since then the revision is a real sha.
- **A remote tab was cached where mosaic guessed, not where the table said.**
  `DatapointTable.datastream()` (and `DatapointFold`'s) computed a cache directory,
  created it, and then never passed it on, so every `Stream` over a remote tab was left
  without a `local=`. Mosaic then derives one itself — `{tmpdir}/{blake2s(remote)}`, the
  same path for every process on the box — and REFUSES to reuse it, so the second open of
  that tab (a second process, a second run, a retry after a crash) died with `Could not
  create a temporary local directory ... already exists`. It cannot simply be handed to
  `StreamingDataset`, which takes `streams=` or `remote`/`local` and never both: it
  belongs on each stream, one subdirectory per tab, named by the tab's hash so it is
  unique per tab and the same across runs. `_tab_stream()` now raises rather than letting
  a remote stream go without one. Local tabs are unaffected — a local slice is its own
  cache, and nothing is copied for it.
- **A journal on any non-local filesystem read back empty.** `Journal()` globbed its
  parquet files through the block's filesystem — which names them protocol-stripped — and
  then handed those paths to pandas, which looked for them on the LOCAL disk. Every entry
  was logged as "unreadable" and skipped, so a `memory://` or remote journal came back
  empty rather than failing. Entry files are now opened through that filesystem.
- **A table's tabs escaped to `DBX_ROOT`.** `DatapointTable.__tab__()` constructed its
  `TAB` without a url, so a table built anywhere other than the ambient root wrote its
  tabs to an unrelated one, where they were then looked for in vain under the table. A
  tab now inherits the table's url — raw, so a relocatable table stays relocatable tab by
  tab — and a `DatapointFold` likewise takes the partition's.
- **`Datacollator` could not consume what `data()` returns.** Every caller — a feature
  build, both probes — passes `data(*collator.slices, concat=True)`, a `{slice: data}`
  mapping in which the batch is already stacked; iterating that yields its KEYS, so the
  collation was over strings. Such a mapping is now collated as the batch it is: one pair
  passes its array through untouched, several are stacked along a new axis 1. New
  `signal_pairs`/`label_pairs` accessors give the normalized `(slice, column)` pairs.
- **`DatafeatureTab.__post_init__` and `FeatureStatsProbe.__build__` raised
  `NameError`** on names left behind by the move to `Datacollator` (`factory`,
  `feat_slice`/`sig_slice`): neither block could be constructed or built. The probe's
  per-tab breakdowns now follow the collator's first signal/label pair, and say so when
  it names more than one.
- **`SLICES` is rejected rather than ignored.** It is retired — a slice is a `TOPICS`
  entry valued `SLICETOPIC` — and a class still carrying one came out with no slices at
  all: valid, buildable, and empty. It now raises at construction, naming the
  replacement, like every other retired attribute.
- **`leave_breadcrumbs()` raised `IsADirectoryError` on any directory topic.** It passed
  `path(topic)` to `leave_breadcrumbs_at_path()`, which opened it for writing — but for a
  directory topic (list-TOPICS, or dict-TOPICS with `DIRTOPIC`) `path()` *is* the directory, so
  the call blew up and the method was unusable on such a block.
  `leave_breadcrumbs_at_path(path, crumbs=None)` now always takes a **directory** path:
  with `crumbs` the breadcrumb is `{path}/{crumbs}`, without it `{path}.crumbs` alongside.
  A file topic passes its own filename, so its breadcrumb is still its own empty file and
  the block still reads as valid; a directory topic gets the sibling marker rather than a
  stray entry inside a listing of itself. Breadcrumbs are now touched only when nothing is
  there, so they never clobber a real artifact. `SYNTOPIC` topics are skipped.
- **A filtered `Datajournal` kept the row labels of the unfiltered journal**, so
  `loc=`/`Datajournal.get()` — which index by label — raised `KeyError` for positions
  whose rows the filter had removed. `lastbuilt()` is `journal(event='build:end').get(0)`,
  so it failed for any block whose newest journal entry was some other event — the normal
  state for a block whose artifact was copied in (`UNSAFE_copy_from:END`). Filtered
  journals are now renumbered 0..N-1; frames you slice yourself keep pandas' label
  semantics.
- **`diffnorm(journal=...)` silently dropped extra selector keys**: `dict(event='build:end',
  iloc=0)` ignored `event` and returned the newest entry of *any* event. Extra keys are now
  forwarded to `journal()` as column filters; combining them with `entry_path` raises.

## [0.0.3] — 2026-05-12

### Breaking Changes
- **`journal()` API**: The `entry` parameter is renamed to `loc`; a new positional `iloc` parameter selects rows by integer position. Passing both raises `ValueError`.
- **`.dbx` metadata paths**: `fqcn` is now always included in the `.dbx/` directory hierarchy (`.dbx/{fqcn}/journal/`, `.dbx/{fqcn}/log/`, etc.), even when `anchor == fqcn`. Previously the `fqcn` segment was omitted in that case.
- **`parse_storage_options`**: Moved from a private helper in `datablocks.py` to the public `dataparts` module. Import as `from dbx.dataparts import parse_storage_options`.

### Added
- **`Datablock.lastbuilt()`** — returns the most recent `build:end` journal entry, or `None`.
- **`Datablock.running()`** — returns the latest `build:start` entry with no matching `build:end` (i.e. an in-progress build), or `None`.
- **`JournalEntry.bid`** property — reconstructs a `Datablock.Bid` namedtuple from a journal row.
- **`JournalFrame` hash prefix-match filter**: `journal(hash="ab3c")` now matches any hash starting with `"ab3c"`, so short hashes work.
- **`BUILD_TREE_EXEMPTIONS`**: Class-level set of spec keys to skip during `build_tree()`, allowing dependency graphs to be built without re-training checkpoint-based subtrees.
- **`dataparts.default_storage_options()`** — convenience wrapper that reads `DBX_STORAGE_OPTIONS` from the environment.
- **`storage_options` threading**: `JournalFrame` and `JournalEntry` now carry `storage_options` through the full read chain, fixing remote journal access.
- Serialization roundtrip tests for `Datablock` and `Datastack` (`deepcopy`, `pickle`, `__getstate__`/`__setstate__`).

### Fixed
- **`Datastack.executor_cls`**: Refactored from an `__init__`-set attribute to a property, so objects reconstructed via `deepcopy` or `pickle` (which bypass `__init__`) still resolve the correct executor.
- **`capture_output`**: Build logs are now written to a local temp file first, then uploaded to the (possibly remote) `logpath` on completion. Fixes failures when `fs.open()` on remote backends did not support streaming writes.
- **`fs_full_path` Azure fix**: Manually reconstructs the full `abfss://container@account.dfs.core.windows.net/path` form, because `adlfs`'s `unstrip_protocol()` drops the account portion.
- **`keyby='tag'` guard**: Raises `ValueError` immediately when `keyby='tag'` is specified without providing a `tag=` argument, preventing the infinite recursion that previously occurred.
- **TOPICS-only `path()`/`dirpath()`**: When a `Datablock` defines `TOPICS` without `TOPICFILES`, the topic is now correctly treated as a directory name under `anchorkeypath`, not derived from `path()`.
- **Dirty-repo check timing**: The uncommitted-changes check now runs in `gitwrkreposetup()` against the original repositories *before* cloning, so uncommitted work is never silently discarded.

## [0.0.2] — 2026-05-08

### Fixed
- **Remote storage path resolution**: `anchorkeypath`, `anchorpath()`, `dirpath()`, and `path()` now return correct protocol-prefixed URLs for remote storage backends (`abfs://`, `gcs://`, `memory://`, etc.). Previously, these methods returned protocol-free paths that silently resolved to the local filesystem.
- **`JournalEntry.anchorkeypath` / `anchorhashpath`**: Now derive root from the stored `url` field instead of referencing a non-existent `root` field. Legacy journal entries with an explicit `root` field are still supported.
- **`validpath()`**: Replaced inconsistent `os.path.exists()` / hardcoded `gcs` branches with a single `self.fs.exists()` call that works for any fsspec backend.
- Eliminated 14 redundant `_url_to_fs()` calls in favour of the already-initialised `self.fs`.

### Added
- `dataparts.fs_full_path(fs, path)` — utility that re-attaches the protocol prefix for remote filesystems while keeping local paths bare (compatible with Python's built-in `open()`).
- 29 new tests using the `memory://` filesystem to verify path correctness, build/valid lifecycle, journal round-trips, and `JournalEntry` path derivation on non-local storage.

## [0.0.1] — 2026-05-07

### Added
- Initial release on PyPI.
- `Datablock` base class with config-addressed storage, journaling, and fsspec-based IO.
- `Datastack` for parallel block builds (inline, multithreading, multiprocessing, Ray, Torch).
- `JournalEntry` / `JournalFrame` for structured build-event history.
- Environment-variable configuration (`DBX_ROOT`, `DBX_STORAGE_OPTIONS`, `DBX_DIRTY_REPO_OK`).
