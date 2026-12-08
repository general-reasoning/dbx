# Stills

A **still** is one training run, addressed by its configuration. It is a
Datablock: everything that determines what the run computes (the model, the
data, the optimizer's settings, the number of steps) is in its VAR, so the
run's checkpoints and logs live under a key derived from the hash of all of it.
Two runs with the same configuration are the same run, and a run that dies
part way is continued by building the same still again.

What a still must do is the same whatever trains it: keep its checkpoints,
find the latest one to resume from, say when it is finished, push what it
staged locally to the lake, and record each checkpoint in the journal. The
training loop itself differs: Lightning in the datablock's own process, a
function of another repo in its own venv on a GPU node, or later Ray Train.
So the bookkeeping is one base class, and each way of training is an engine on
top of it.

| class | trains with | status |
|---|---|---|
| `StillBase` | nothing: the bookkeeping only | built |
| `Still` | Lightning, in the datablock's process | built |
| `StillBackend` | a backend, wherever the subclass sends it | built |
| a Ray Train still | Ray Train's `TorchTrainer` | not built (section 4) |
| an RLlib or PufferLib still | an RL trainer, in closed loop | not built (section 5) |

All are in `dbx.stills`, which `import dbx` does not import: import it by
name, `from dbx.stills import StillBackend`. Importing it needs neither torch
nor lightning, so a datablock process without them can hold a `StillBase` or
a `StillBackend`; `Still` imports them when it trains.

## 1. The base: `StillBase`

### Topics

`StillBase` has three topics:

- `ckpts`, a directory: the checkpoints, one file per checkpoint.
- `logs`, a directory: the run's logs. Each launch of the run writes into a
  new `run_<datetime>` directory under it, so a resumed run's logs sit beside
  the earlier launches' instead of over them.
- `done`, one file, written when the training has returned. `valid()` reads
  only this: a run with checkpoints and no `done` is unfinished, and
  `build_tree()` builds it again, which resumes it.

A subclass adds its own topics beside these, for what the run produces at the
end: `TOPICS = {**StillBackend.TOPICS, 'adapter': ...}`. Clearing `ckpts` also
clears `done`, since `done` asserts that the checkpoints beside it are a
finished run.

### Checkpoints

A checkpoint's filename carries its training step, `step=<step>`, and ends
with the class's `CKPT_SUFFIX` (`.ckpt` for Lightning's `Still`, `.pt` for a
`StillBackend`). The latest checkpoint is the one with the highest step, found
by listing the topic (`find_latest_ckpt`). Whether a file can be resumed from
is the `__intact_ckpt__` hook: by default, whether it is a readable zip
archive, which is what `torch.save` and Lightning write. A run killed while
saving leaves a file that exists but is not intact; it is skipped, and the one
before it is used.

Any checkpoint, not only the latest: `ckpt_steps` lists the steps in the
topic, oldest first, and `find_ckpt(step)` is the checkpoint at that step,
read through the topic's redirection -- its path there, or with `pull=True` a
local copy, checked with `__intact_ckpt__` (one that is not intact raises: there
is no other to fall back on). `find_ckpt()` with no step is the latest. So an
evaluation can read the adapter of a training's best step rather than its
last:

```python
still.ckpt_steps                       # [250, 500, ..., 2250, ..., 5000]
still.find_ckpt(2250, pull=True)       # its local path, intact
```

### Where a run starts

When a still is built, it starts from one of three places:

1. **Its own latest checkpoint**, if it has one: a resume, with the weights,
   the optimizer's state and the step all continued.
2. Otherwise, when its VAR has a `ckpt_builder` that is another still (any
   `CheckpointBuilder`), **that run's latest checkpoint**: a warm start, the
   weights only, at step 0 with a fresh optimizer. Another run's optimizer
   state and step say nothing about this one.
3. Otherwise, **nothing**: a fresh run at step 0.

A VAR `from_scratch` that is true skips the first, and a bare path in
`ckpt_builder` is a full resume from that file (a run's own checkpoint that has
moved). A VAR `ckpt_builder_step` that is not None warm-starts from that run's
checkpoint at that step (`find_ckpt`) rather than its latest -- its best, say.
The base declares no VAR fields, because inheriting a field would move every
subclass's hash; it reads `from_scratch`, `ckpt_builder` and
`ckpt_builder_step` when a subclass declares them.

### Local staging and the lake

A still writes its checkpoints and logs to local staging
(`dirpath('ckpts', local=True)`) and pushes them to the lake. On an NFS lake,
which is what we use on Crusoe and Lambda, local staging and the topic are the
same directory, and the push does nothing. On a remote lake, such as an
Azure-backed one, each new checkpoint is pushed as soon as it is written and
its local copy freed, both topics are pushed again when the run ends or fails
(`finally`, and `atexit` for a killed process), and a resume downloads the
latest checkpoint first.

### Journal

Each checkpoint is recorded in the build journal as an entry with the event
`ckpt=<filename>`, besides the build's own `build:end`.

## 2. Lightning in the datablock's process: `Still`

`dbx.stills.Still` is the engine everything trained so far uses. Its VAR names
four builder datablocks (the model, the LightningModule, the training and the
validation data) and the Lightning settings, and its `__build__` assembles a
`Trainer`, whose callbacks save a checkpoint every `ckpt_every_n_steps` or
`ckpt_every_n_epochs`. The docstring of `dbx/stills.py` covers it; it is
unchanged by the split, and no `Still`'s hash moved
(`test_the_base_still_moved_no_hash`).

## 3. A backend out of process: `StillBackend`

A `StillBackend`'s training runs in a **backend**: a dbx-free function, often
in another repo and another venv, run wherever the subclass sends it --
`dbx.gpu.run` on the GPUs of a Kueue job, a separate Job, or this process. The
backend sees only plain paths. A subclass implements two hooks:

```python
class SCVQATrain(StillBackend):
    TOPICS = {**StillBackend.TOPICS, 'adapter': ..., 'config': ...}

    def __train__(self, *, ckpts_dirpath, logs_dirpath, resume_ckpt, warm_start):
        return dbx.gpu.run(BACKEND.train, [dict(..., ckpts_dirpath=ckpts_dirpath, ...)], ...)[0]

    def __finish__(self, result):
        ...  # write the adapter and config topics from what the training returned
```

`__build__` then:

1. finds what the run starts from (section 1) and, on a remote lake, downloads
   it;
2. calls `__train__`, while a watcher thread looks into `ckpts_dirpath` every
   `ckpt_poll_s` seconds (30 by default): each new, intact checkpoint is
   journaled, pushed and freed on a remote lake, and only the latest
   `max_ckpts` are kept, if that is set;
3. calls `__finish__` with what `__train__` returned, to write the subclass's
   own topics;
4. writes `done`, and pushes `ckpts` and `logs` in `finally`.

`max_ckpts` and `ckpt_poll_s` are operational keyword arguments: they change
how a run is kept, not what it computes, so they are outside the hash.

### The backend's side of the contract

- **Checkpoints.** It writes each checkpoint into `ckpts_dirpath` under a name
  with its step, `step=<step, 7 digits><CKPT_SUFFIX>` (`step=0000500.pt`), and
  atomically: it writes another name first (`step=0000500.pt.tmp`) and renames
  it, so the watcher and a later resume never see half a file. What a
  checkpoint holds is the backend's business: whatever it needs to continue
  exactly, such as the weights it trains, the optimizer's state, the step and
  its position in the data.
- **Resume.** Given `resume_ckpt`, it continues from it. With `warm_start`
  true, it takes the weights only and starts at step 0.
- **Logs.** It writes its logs into `logs_dirpath`.
- **Where it runs.** `ckpts_dirpath` is local staging on the machine that
  builds the datablock. With an NFS lake that is the topic itself, visible
  from every node. With a remote lake, the backend has to run where it can
  write there: in the same pod, as `dbx.gpu.run` inside a Kueue job does.

`tests/test_still_backend.py` has a toy backend that is interrupted part way
and resumed from its latest checkpoint.

## 4. Ray Train (not built)

Ray Train would be one more engine, for data-parallel or sharded training
across nodes, which our single-node backends do by hand today. A Ray Train
still would subclass `StillBackend`, with `__train__` running a
`ray.train.torch.TorchTrainer`:

- **The loop.** The training loop is the backend's function, run by every
  worker (`train_loop_per_worker`), with `ScalingConfig(num_workers=...,
  use_gpu=True)` giving the workers. It stays dbx-free.
- **Checkpoints.** The loop reports a checkpoint with
  `ray.train.report(metrics, checkpoint=Checkpoint.from_directory(...))`, and
  Ray copies it to `RunConfig(storage_path=..., name=...)`, as directories
  `checkpoint_000003`. There are two ways to map that onto `ckpts`. Pointing
  `storage_path` at the `ckpts` topic keeps Ray's layout, and the still then
  overrides `CKPT_STEP_RE`, `CKPT_SUFFIX` and `__intact_ckpt__` for directory
  checkpoints. Or rank 0 writes our `step=<step>` files itself, and Ray keeps
  none. The second keeps every still's checkpoints alike and is the one to
  start with.
- **Resume.** Ray Train has its own: `FailureConfig(max_failures=...)` restarts
  failed workers from the last reported checkpoint within one run, and
  `TorchTrainer.restore` resumes a run from its storage. Ours is across builds:
  building the still again passes `resume_ckpt`, which the loop reads through
  `TorchTrainer(resume_from_checkpoint=...)`. Use Ray's within a build, for a
  lost worker, and ours across builds, so that the journal and the hash say
  which run is being continued.
- **Storage.** Ray needs a `storage_path` every worker can write: an NFS lake
  path, or a cloud URI for a remote lake.

## 5. RLlib and PufferLib (not built)

Fine-tuning a planner by reinforcement learning in closed loop -- `scalable_sim`
is a PufferLib environment -- would want RLlib or PufferLib's own trainer.
Both are engines of the same shape. RLlib's `Algorithm.save` and `restore`
write and read directory checkpoints, mapped onto `ckpts` as for Ray Train.
PufferLib's trainer writes its own model files, and would run as a backend
under `StillBackend`, its checkpoints renamed to the contract above.

## 6. Validation

There are two places to validate a run:

- **Inside the training**, every so many steps, by the engine itself:
  Lightning's `val_every_n_steps` in `Still`, or the backend's own loop for a
  `StillBackend`. This is right for a validation loss or answers on a held-out
  set, which need the model already in memory.
- **Per checkpoint, as a separate job** (not built). Some validations are too
  long or need other resources, such as closed-loop episodes on CPUs for a
  planner. The shape for that is an evaluation datablock whose VAR names the
  still and a checkpoint's step, built as a job of its own when the
  checkpoint's `ckpt=` journal entry appears, so that each validation has its
  own hash and journal entry.

## 7. Logging

A run logs to one experiment tracker, not two. Ours is MLflow, on the team's
in-cluster server, reached from Crusoe and from Lambda's pods by the same
name. Its artifacts (images, tables, files) can go through the server itself
(`mlflow-artifacts:/`), which needs no storage credentials in the pod: checked
on 2026-12-04 by uploading a probe file to
`/api/2.0/mlflow-artifacts/artifacts/` over HTTP, reading it back and deleting
it. An experiment whose artifact location is a `wasbs://` URI instead makes
the client upload to Azure directly, which needs Azure credentials that
Lambda's pods do not have; so an experiment should be created with its
artifacts under `mlflow-artifacts:/`. `Still` logs to TensorBoard through
Lightning's logger, under `logs`; a `StillBackend`'s backend logs to whichever
tracker it uses, and writes its own log files into `logs_dirpath`.
