"""dbx.still_base -- a training run's bookkeeping, whatever trains it.

A *still* is one training run, addressed by its configuration (see STILL.md).
What every still needs whatever runs its training loop is here, without torch
or lightning: the `ckpts`, `logs` and `done` topics; which checkpoint a run
resumes or warm-starts from; the `ckpt=` journal entries; the push of locally
staged checkpoints and logs to the datablock's storage; the TensorBoard-style
log link; and the `UNSAFE_*` helpers.

- `BaseStill`: that bookkeeping, and no training loop of its own.
- `BackendStill`: a still whose training runs in a backend -- a dbx-free
  function, in its own venv or on another machine (`dbx.gpu.run`, a Kueue
  job) -- through the `__train__` hook, given plain paths.
- `dbx.stills.Still`: the Lightning trainer, in the datablock's own process,
  on top of `BaseStill`.

Not imported by `dbx/__init__.py`, like `dbx.stills`: import it by name,
`from dbx.still_base import BackendStill`.
"""

import atexit
import os
import re
import shutil
import threading
import zipfile
from datetime import datetime

from dbx.datablocks import DATADIR, DATAFILE, Datablock, exclusive_writer
from dbx.databits import UNSAFE_allowed

__all__ = [
    'BackendStill',
    'BaseStill',
    'CheckpointBuilder',
    'is_intact_archive',
]


def is_intact_archive(path) -> bool:
    """True if *path* is an existing, readable zip archive, as torch writes one.

    Existence alone is not enough: an interrupted download or a run killed
    mid-save leaves a file that passes `exists()` and then fails inside
    `torch.load`, which for a resume means hours later.
    """
    if path is None or not os.path.isfile(path):
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            return zf.testzip() is None
    except (zipfile.BadZipFile, EOFError, OSError):
        return False


class CheckpointBuilder(Datablock):
    """A datablock whose latest checkpoint another run can warm-start from.

    `BaseStill` is the implementation, and `VAR.ckpt_builder` holding one of
    these rather than a plain path is what marks a warm start.
    """

    def find_latest_ckpt(self, *, pull: bool = False) -> str | None:
        raise NotImplementedError(
            f"{type(self).__name__}.find_latest_ckpt(): a CheckpointBuilder names "
            f"the checkpoint another run may start from, or None when it has none"
        )


class BaseStill(CheckpointBuilder):
    """One training run's bookkeeping: its checkpoints, logs and completion.

    Three topics: `ckpts` (the checkpoints) and `logs` (the run's log
    directories), both staged locally and synced to the datablock's storage as
    the run proceeds -- so a run whose machine dies leaves its checkpoints
    behind, and a resumed run finds them -- and `done`, written once the
    training returns, which is the whole of what `valid` reads.  A subclass
    may add topics: `TOPICS = {**BaseStill.TOPICS, 'adapter': ...}`.

    A checkpoint is a file in `ckpts` named after its step,
    `...step=<step>...<CKPT_SUFFIX>`, so the latest is found by listing.
    Whether one is intact is the `__intact_ckpt__` hook: by default a readable
    zip archive, which is what `torch.save` writes.

    Which checkpoint a run starts from: its own latest, unless the subclass's
    VAR says `from_scratch`; else, when its VAR has a `ckpt_builder`, that
    other run's latest (a warm start: weights only) or a path (a full resume).
    The base declares no VAR of its own, so that inheriting it moves no
    subclass's hash; it reads these fields when a subclass declares them.

    Operational keyword arguments it reads, when a subclass's constructor
    takes them: `tensorlogs_root` (where `linklogs` links the logs) and
    `save_remote_logs` (default True).
    """

    # The dict form, because the three are not alike: `ckpts` and `logs`
    # are directories (`DATADIR`) and `done` is one file.
    TOPICS = {'ckpts': DATADIR, 'logs': DATADIR, 'done': DATAFILE('done')}

    # A checkpoint's filename ends with this.
    CKPT_SUFFIX = '.ckpt'
    # Its step: matches both `step=1234` and the doubled `step=step=1234` that
    # Lightning's own ModelCheckpoint used to emit.
    CKPT_STEP_RE = re.compile(r'step=(?:step=)?(\d+)')

    # 1. Protocol and hooks ------------------------------------------------

    def valid(self):
        """True only when training has run to completion.

        The `done` topic, not "are there checkpoints": a run that stopped at
        epoch 3 of 30 has checkpoints and is not done, and treating it as valid
        would make `build_tree()` hand a half-trained model to everything
        downstream.

        Local staging first, then the topic proper, so a run that finished on
        this machine answers without a network round trip.  Both are the
        topic's own paths -- `path('done', local=True)` and
        `valid_topic('done')` -- rather than a filename this method knows and
        nothing else does.
        """
        local_done = self.path('done', local=True)
        if local_done is not None and os.path.exists(local_done):
            return True
        try:
            return self.valid_topic('done')
        except Exception:
            return False

    def __intact_ckpt__(self, path) -> bool:
        """Whether the checkpoint file at local *path* can be resumed from: by default a readable zip archive, as
        `torch.save` and Lightning write.  Override for another format."""
        return is_intact_archive(path)

    # 2. Declared API ------------------------------------------------------

    def linklogs(self):
        """Symlink this run's local log dir under `tensorlogs_root`.

        So that one `tensorboard --logdir` sees every run, named by anchor and key,
        without the logs themselves moving out of the datablock's staging area.
        """
        return self.linklocal('logs', self._logslink_)

    @exclusive_writer
    def UNSAFE_done(self, *, OVERRIDE: bool = False):
        """Write the `done` topic locally and remotely, forcing `valid`.

        A build calls this once the training returns.  It is also directly
        callable to hand-declare a run complete -- which is how a version=2
        `Still` is migrated: redirect its `ckpts` and `logs` to where they
        already are, then call this to write the topic that replaced its
        `_COMPLETE` marker.  Also after assembling checkpoints with
        `UNSAFE_copy_from` from a source that carried no `done` of its own.

        Each location is written directly rather than by pushing the topic,
        because this has to be safe to call when local staging holds no
        checkpoints at all (right after a copy that went straight to remote),
        where a local-to-remote directory push would overwrite real remote
        checkpoints with an empty local directory.  `valid` checks local
        then remote, so either alone would do; writing both keeps staging and
        storage consistent with each other, matching what a real run leaves
        behind.
        """
        if not UNSAFE_allowed("UNSAFE_done", OVERRIDE=OVERRIDE):
            return self
        timestamp = datetime.now().isoformat() + "\n"
        local_done = self.path('done', local=True, ensure_dirpath=True)
        with open(local_done, "w") as f:
            f.write(timestamp)
        if not self.is_local_fs:
            with self.fs.open(self.path('done', ensure_dirpath=True), "w") as f:
                f.write(timestamp)
        self.log.info(
            f'UNSAFE_done: wrote the done topic ({"local" if self.is_local_fs else "local + remote"})',
        )
        return self

    @exclusive_writer
    def UNSAFE_clear(self, *topics, OVERRIDE: bool = False, clear_dirpath: bool = False):
        """As the base, plus `done`, the local staging dirs and the log symlink.

        **Clearing `ckpts` clears `done`.**  They are separate topics but
        not independent ones: `done` asserts that the checkpoints it was
        written beside are a finished run, so throwing those away and leaving
        it behind would leave `valid` reporting a trained model with no
        weights to show for it -- and `build_tree` skipping the datablock that
        would rebuild them.  This is the one coupling the topic split costs,
        and it buys the five special cases the `_COMPLETE` file needed.

        Not the reverse: clearing `done` alone is how you say "these
        checkpoints are real but the run is not finished", which is what
        reopening a run that was marked complete too early requires.

        Without the rest of this, clearing a topic removes its remote copy and
        leaves local staging behind -- so the next `valid` answers from a
        stale local file and the datablock reports itself built.
        """
        if topics and 'ckpts' in topics and 'done' not in topics:
            topics = (*topics, 'done')
        result = super().UNSAFE_clear(*topics, OVERRIDE=OVERRIDE, clear_dirpath=clear_dirpath)
        if len(topics) == 0 or 'logs' in topics:
            local_logs = self._local_logs_dir_
            if os.path.isdir(local_logs):
                shutil.rmtree(local_logs, ignore_errors=True)
            logslink = self._logslink_
            if logslink and os.path.lexists(logslink):
                try:
                    os.remove(logslink)
                except OSError:
                    pass
        if len(topics) == 0 or 'ckpts' in topics:
            local_ckpts = self._local_ckpts_dir_
            if os.path.isdir(local_ckpts):
                shutil.rmtree(local_ckpts, ignore_errors=True)
        if len(topics) == 0 or 'done' in topics:
            # The one that matters most, and the one that was missing.
            # `valid()` reads the LOCAL `done` BEFORE the remote one, so a
            # clear that took the remote copy and left this behind returned a
            # datablock that reported itself built with nothing behind it -- and
            # `build()` skips a valid datablock, so the rebuild you cleared for
            # never ran. `UNSAFE_clear().valid()` came back True.
            #
            # After the ckpts coupling above, so a clear of 'ckpts' alone
            # reaches here through the 'done' it was given.
            local_done = self.path('done', local=True)
            if local_done is not None and os.path.exists(local_done):
                os.remove(local_done)
        return result

    def UNSAFE_clear_cache(self, *, OVERRIDE: bool = False):
        """Remove the local staging caches without touching remote storage.

        Deletes `_local_workdir_` (the `ckpts/` and `logs/` subdirs
        under dbx's `local=` staging root) and the log symlink.  The
        remote topics are left intact, so the run's record survives -- call
        this on a machine that has finished training and needs its disk back.
        """
        if not UNSAFE_allowed("UNSAFE_clear_cache", OVERRIDE=OVERRIDE):
            return self
        workdir = self._local_workdir_
        if os.path.isdir(workdir):
            self.log.info(f"UNSAFE_clear_cache: removing local workdir {workdir}")
            shutil.rmtree(workdir, ignore_errors=True)
        logslink = self._logslink_
        if logslink and os.path.lexists(logslink):
            self.log.info(f"UNSAFE_clear_cache: removing logslink {logslink}")
            try:
                os.remove(logslink)
            except OSError as e:
                self.log.warning(f"UNSAFE_clear_cache: could not remove logslink: {e}")
        return self

    def UNSAFE_copy_from(self, anchorkeypath, *, ckpts: int = 0, **kwargs):
        """As `Datablock.UNSAFE_copy_from`, but `ckpts` may be a subset.

        *ckpts* 0 copies every file under the source `ckpts` topic, as the base
        does.  A positive N copies only the earliest N by training step; a
        negative N only the most recent N.

        `done` is a topic of its own and so is copied by the base along with
        everything else, which is what keeps post-copy `valid` (and the default
        `validate=True`) passing.  A source that has none -- an unfinished run
        -- copies without one, and `UNSAFE_done()` is how you declare the
        result complete.

        *kwargs* go to the base (`OVERRIDE`, `overwrite`, `topicpaths`,
        `validate`, `always_copy_whole_dirpath`, `show_progress`).
        """
        return super().UNSAFE_copy_from(anchorkeypath, ckpts=ckpts, **kwargs)

    def find_latest_ckpt(self, *, pull: bool = False):
        """The most recent checkpoint, or `None`.

        With *pull* False, list the remote `ckpts` topic and return the latest
        entry's *remote* path by filename-derived step -- no download, no
        integrity check.  Cheap enough for an ad hoc "what is the latest
        checkpoint here?" from a one-liner, without pulling a multi-GB file
        just to look.

        With *pull* True, additionally sync that checkpoint to local storage
        (downloading if not already cached) and validate it
        (`__intact_ckpt__`), falling back to the next-latest if it is corrupt.
        This is what an actual resume needs -- Lightning's `ckpt_path=` and
        `torch.load` both want a local file.
        """
        if not pull:
            return self._find_latest_ckpt_remote_()

        os.makedirs(self.dirpath('ckpts', local=True), exist_ok=True)

        def _valid_ckpt(path):
            return self._is_intact_ckpt_(path)

        try:
            result = self.synclocal(
                'ckpts', suffix=self.CKPT_SUFFIX, key=self._ckpt_step_, validate=_valid_ckpt,
                latest=True, show_progress=True,
            )
        except Exception as e:
            self.log.verbose(
                f"find_latest_ckpt: remote check failed, falling back to local scan: {e}")
            result = None
            ckpts_dir = self.dirpath('ckpts', local=True)
            candidates = sorted(
                (f for f in os.listdir(ckpts_dir) if f.endswith(self.CKPT_SUFFIX)),
                key=self._ckpt_step_,
            )
            for name in reversed(candidates):
                path = os.path.join(ckpts_dir, name)
                if _valid_ckpt(path):
                    result = path
                    break

        if result:
            self.log.info(
                f"find_latest_ckpt: using {os.path.basename(result)} (step={self._ckpt_step_(os.path.basename(result))})",
            )
        return result

    # 3. Accessors ---------------------------------------------------------

    @property
    def ckpt_names(self) -> list[str]:
        """The names of the checkpoints in the `ckpts` topic, by step, oldest first."""
        try:
            entries = [os.path.basename(e.rstrip('/')) for e in self.ls('ckpts')]
        except Exception:
            return []
        return sorted((n for n in entries if self._is_ckpt_name_(n)), key=self._ckpt_step_)

    # 4. Helpers -----------------------------------------------------------

    # ── Checkpoints ────────────────────────────────────────────────
    def _upload_and_free_(self, local_path, filename):
        """Push one checkpoint to remote and drop the local copy."""
        if self.is_local_fs:
            return
        try:
            remote_path = os.path.join(self.dirpath("ckpts", ensure=True), filename)
            self.push(local_path, remote_path, free_src=True)
            self.log.info(f"Uploaded {filename} and freed local copy")
        except Exception as e:
            self.log.warning(f"Ckpt upload failed: {e}")

    def _journal_ckpt_(self, ckpt_tag):
        """Record that a checkpoint exists, never raising into the loop."""
        try:
            self.write_journal_entry(event=f"ckpt={ckpt_tag}")
        except Exception as e:
            self.log.warning(f"Ckpt journal entry failed: {e}")

    @classmethod
    def _ckpt_step_(cls, name):
        """The training step a checkpoint filename encodes, or -1."""
        m = cls.CKPT_STEP_RE.search(name)
        return int(m.group(1)) if m else -1

    @classmethod
    def _is_ckpt_name_(cls, name) -> bool:
        """Whether *name* is a checkpoint's: the suffix, and a step in it."""
        return name.endswith(cls.CKPT_SUFFIX) and cls._ckpt_step_(name) >= 0

    def _is_intact_ckpt_(self, path):
        """`__intact_ckpt__`, saying which checkpoint it rejected."""
        ok = self.__intact_ckpt__(path)
        if not ok:
            self.log.verbose(f"Skipping corrupt checkpoint {os.path.basename(str(path))}")
        return ok

    def _find_latest_ckpt_remote_(self):
        """The remote path of the latest checkpoint, without pulling or validating."""
        try:
            entries = [(os.path.basename(e.rstrip('/')), e) for e in self.ls('ckpts')]
        except Exception as e:
            self.log.verbose(f"find_latest_ckpt(pull=False): remote listing failed: {e}")
            return None
        candidates = sorted(
            ((name, path) for name, path in entries if name.endswith(self.CKPT_SUFFIX)),
            key=lambda item: self._ckpt_step_(item[0]),
        )
        if not candidates:
            return None
        latest_name, latest_path = candidates[-1]
        self.log.info(
            f"find_latest_ckpt(pull=False): latest is {latest_name} (step={self._ckpt_step_(latest_name)}) at {latest_path} -- not downloaded",
        )
        return latest_path

    def _free_local_ckpt_(self, local_path):
        """Delete a local checkpoint that is known to be duplicated on remote.

        Used for the checkpoint a run resumes *from*: `find_latest_ckpt`
        downloads it and nothing else ever cleans it up (unlike newly-saved
        checkpoints, which are freed right after their own upload), so it would
        otherwise hold disk for the whole run.  A no-op when storage is local
        (there would be no remote copy to fall back on) or the path is gone.
        """
        if self.is_local_fs:
            return
        try:
            if os.path.exists(local_path):
                os.remove(local_path)
                self.log.info(f"Freed local resume checkpoint: {local_path}")
        except OSError as e:
            self.log.warning(f"Could not free local resume checkpoint: {e}")

    # ── Local working directories ──────────────────────────────────
    #
    # Backed by dbx's local= staging (Datablock.localanchorkeypath /
    # .dirpath(topic, local=True)) rather than hand-parsing anchorkeypath.
    # When the primary url is itself local storage, dbx aliases localfs/localroot
    # to fs/root, so these transparently collapse to the non-local
    # .path()/.dirpath() equivalents -- no branching needed here for that case.
    @property
    def _local_workdir_(self):
        return self.localanchorkeypath

    @property
    def _local_logs_dir_(self):
        return self.dirpath('logs', local=True)

    @property
    def _local_ckpts_dir_(self):
        return self.dirpath('ckpts', local=True)

    @property
    def _logslink_(self):
        """`<tensorlogs_root>/<anchor>/<key>`: one log tree, its runs named by class and identity.

        The anchor, not the key alone: under the key alone every still class's
        runs land side by side as `version=N/<hash>`, and nothing in
        TensorBoard says which model a curve belongs to.
        """
        tensorlogs_root = getattr(self, 'tensorlogs_root', None)
        if tensorlogs_root is None:
            return None
        return os.path.join(tensorlogs_root, self.anchor, self.key)

    def _run_logs_dirpath_(self) -> str:
        """A new directory under the local `logs` for this launch of the run, `run_<datetime>`, created: a resumed
        run's logs beside, not over, the earlier launches'."""
        path = os.path.join(self._local_logs_dir_, f"run_{datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}")
        os.makedirs(path, exist_ok=True)
        return path

    # ── UNSAFE_ helpers ────────────────────────────────────────────
    def _UNSAFE_copy_topic_(self, topic, anchorkeypath, *, ckpts: int = 0, **kwargs):
        if topic != 'ckpts' or not ckpts or kwargs.get('always_copy_whole_dirpath'):
            return super()._UNSAFE_copy_topic_(topic, anchorkeypath, **kwargs)
        self._UNSAFE_copy_ckpts_subset_(anchorkeypath, count=ckpts,
                                        topicpaths=kwargs.get('topicpaths'))

    def _UNSAFE_copy_ckpts_subset_(self, anchorkeypath, *, count, topicpaths=None):
        """Copy the earliest (`count > 0`) or latest (`count < 0`) checkpoints."""
        _src_path = topicpaths['ckpts'] if topicpaths is not None else 'ckpts'
        src_path = os.path.join(anchorkeypath, _src_path)
        src_fs, _ = self._url_to_fs_(src_path)
        if not src_fs.exists(src_path):
            return
        entries = [os.path.basename(p.rstrip('/')) for p in src_fs.ls(src_path, detail=False)]
        # Only checkpoints: `done` is a sibling topic now, copied by the base.
        ckpt_names = sorted((n for n in entries if n.endswith(self.CKPT_SUFFIX)), key=self._ckpt_step_)
        selected = ckpt_names[:count] if count > 0 else ckpt_names[count:]
        self.log.verbose(
            f"UNSAFE_copy_from: ckpts={count} -> copying {len(selected)}/{len(ckpt_names)} "
            f"checkpoint(s): {selected}"
        )
        dst_dir = self.dirpath('ckpts', ensure=True)
        for name in selected:
            # _UNSAFE_copy_file_ prefers a direct server-side blob copy when src
            # and dst are on the same remote filesystem (the common case here:
            # two stills' ckpts/ under one storage account) -- which matters
            # because checkpoints are large, and the generic get-then-put
            # fallback round-trips every byte through local disk.
            self._UNSAFE_copy_file_(
                os.path.join(src_path, name),
                os.path.join(dst_dir, name),
            )

    # ── Sync helpers ───────────────────────────────────────────────
    #
    # pushtopic(topic) pushes the whole local-staged topic dir to its canonical
    # remote path, no-oping on its own when they are the same path (local
    # storage) -- dbx's push() checks src == dest directly. The is_local_fs
    # guards below only skip the (otherwise misleading) "syncing to remote" log
    # line when there is no separate remote to sync to.
    def _sync_ckpts_to_remote_(self, reason='?'):
        if self.is_local_fs:
            return
        self.log.info(f"{reason}: syncing ckpts to remote")
        self.pushtopic('ckpts')

    def _sync_logs_to_remote_(self, reason='?'):
        if self.is_local_fs:
            return
        self.log.info(f"{reason}: syncing logs to remote")
        self.pushtopic('logs')

    def _sync_to_remote_(self, *, reason):
        """Push both topics, never raising -- called from `atexit` and `finally`.

        One guard, and it is not an optimisation: a check writes no
        checkpoints, so syncing can only push whatever a PREVIOUS run left in
        the staging dir -- which is how a one-batch check came to upload 10GB
        it had not produced.

        No rank guard, and none is possible to need: this runs after the
        training returns, in the one process that called it.
        """
        check_run = getattr(self, 'check_run', False)
        if check_run:
            self.log.info(
                f"{reason}: check_run={check_run!r}, nothing to sync -- a check writes no "
                "checkpoints and runs with logger=False",
            )
            return
        try:
            self._sync_ckpts_to_remote_(reason)
        except Exception as e:
            self.log.warning(f"{reason}: ckpt sync failed: {e}")
        if getattr(self, 'save_remote_logs', True):
            try:
                self._sync_logs_to_remote_(reason)
            except Exception as e:
                self.log.warning(f"{reason}: log sync failed: {e}")

    # ── Resume ─────────────────────────────────────────────────────
    def _resume_plan_(self):
        """The checkpoint this run *intends* to resume, named without downloading.

        The banner reports this, and the banner is printed before the fetch --
        because the banner is what lets you sanity-check the configuration, and
        the fetch is a multi-GB download.  Announcing the run only after
        committing to the transfer is backwards.

        So it can only be an intention: naming the checkpoint is a cheap remote
        listing, whereas resolving it downloads and validates, falling back to
        the next-latest if the newest is corrupt.  Any divergence is logged
        explicitly afterwards, so the banner cannot quietly lie.
        """
        plan = None
        if self._resuming_own_ckpts_():
            plan = self._find_latest_ckpt_remote_()
        ckpt_builder = getattr(self.var, 'ckpt_builder', None)
        if plan is None and ckpt_builder is not None:
            plan = ckpt_builder.key if hasattr(ckpt_builder, 'key') else str(ckpt_builder)
            # Says which of the two things the banner's RESUME row means. They
            # are not the same run: continuing this one keeps its optimizer and
            # step count, starting from another one keeps only its weights.
            if self._warm_start_block_() is not None:
                plan = f"warm start, weights only - {plan}"
        return plan

    def _warm_start_block_(self):
        """`VAR.ckpt_builder` when it is another *datablock* to start from, else None.

        A datablock is asked for its own latest checkpoint; a bare path is taken as
        given.  The distinction decides how the checkpoint is loaded -- see
        `_resolve_resume_ckpt_`.
        """
        initial = getattr(self.var, 'ckpt_builder', None)
        return initial if isinstance(initial, CheckpointBuilder) else None

    def _resuming_own_ckpts_(self):
        """Whether this run CONTINUES from this datablock's own latest checkpoint.

        False for `from_scratch`, and false for a check run.

        A check must not continue anything. `check_run` spends its budget in
        ABSOLUTE steps -- Lightning's `fast_dev_run=N` sets `max_steps = N`,
        not `resumed_step + N` -- so a datablock whose latest checkpoint is
        already at or past N has a fit loop that is done before it starts. It
        runs no training step, fires no `on_train_start` (so nothing hooked
        to it happens either), prints `max_steps=N reached` exactly as a real
        check does, and reports success having verified nothing. That is the
        one outcome a check may not have.

        A warm start is NOT this. It loads another datablock's weights at step 0,
        which is initialisation rather than continuation, carries no step
        counter, and is decided separately in `_resolve_resume_ckpt_` --
        so a check still exercises the weight load, which is most of what it is
        for.
        """
        return not getattr(self.var, 'from_scratch', False) and not getattr(self, 'check_run', False)

    def _resolve_resume_ckpt_(self):
        """`(local_ckpt_or_None, own_it, warm_start)` -- what to start from.

        `own_it` is True only for our *own* latest checkpoint: that is always
        a local path under the staging `ckpts` dir which is also safely
        duplicated on remote (that is how it got there -- downloaded from
        remote, or already uploaded by the save callback), so it is safe to
        free once loaded.  Never True for a `var.ckpt_builder`-derived path: that may
        point at another datablock's cache or an arbitrary user-supplied file,
        neither of which we own or know to be remote-backed.

        `warm_start` is True when the checkpoint came from *another datablock*
        (`_warm_start_block_`), which decides how it is loaded: weights
        only, at step 0, with a fresh optimizer.  Another run's optimizer
        moments and step counter say nothing about this one, and carrying them
        over is worse than useless -- a source that already reached its own
        `max_epochs` leaves this run with nothing left to do, so it "trains"
        instantly and marks `done` over an untrained model.

        A bare *path* in `var.ckpt_builder` keeps the full-resume behaviour: it is
        how you point a run at its own checkpoint that has moved, where the
        optimizer state is exactly what you want back.  So the escape hatch
        from the weights-only default is to pass the path rather than the
        datablock.
        """
        ckpt, own_it, warm_start = None, False, False
        check_run = getattr(self, 'check_run', False)
        if self._resuming_own_ckpts_():
            ckpt = self.find_latest_ckpt(pull=True)
            own_it = ckpt is not None
        elif check_run and not getattr(self.var, 'from_scratch', False):
            self.log.warning(
                f"check_run={check_run!r}: NOT resuming this datablock's own checkpoints -- a check "
                "that resumes past its own step budget runs zero batches and reports "
                "success. Any warm start still applies.",
            )
        # Our own run always wins: once this still has checkpoints of its own,
        # a resume continues it and the warm-start source is history.
        ckpt_builder = getattr(self.var, 'ckpt_builder', None)
        if ckpt is None and ckpt_builder is not None:
            initial = self._warm_start_block_()
            if initial is not None:
                ckpt = initial.find_latest_ckpt(pull=True)
                warm_start = True
                if ckpt is None:
                    raise FileNotFoundError(
                        f"the warm-start datablock in VAR.ckpt_builder has no checkpoints: {initial}"
                    )
            else:
                ckpt = str(ckpt_builder)
        return ckpt, own_it, warm_start

    def _report_resume_divergence_(self, ckpt, resume_plan, *, warm_start=False):
        """Say so, loudly, when the fetch did not land where the banner said.

        Skipped for a warm start, where the plan names the *datablock* rather than
        a checkpoint file: comparing a key against a filename would report a
        divergence on every warm start there has ever been.
        """
        if (not warm_start and ckpt is not None and resume_plan is not None
                and os.path.basename(str(ckpt)) != os.path.basename(str(resume_plan))):
            self.log.warning(
                f"resume checkpoint is NOT the one in the banner: {os.path.basename(str(resume_plan))} -> {os.path.basename(str(ckpt))} "
                "(the newer one failed validation and was skipped)",
            )
        elif ckpt is None and resume_plan is not None:
            self.log.warning(
                f"banner announced a resume from {resume_plan} but none could be fetched; "
                "starting at step 0 instead",
            )


class BackendStill(BaseStill):
    """A still whose training runs in a backend: a dbx-free function, called by `__train__`.

    The backend runs wherever the subclass sends it -- in this process, in
    another venv through `dbx.gpu.run`, in a Kueue job -- and sees only plain
    paths.  `__build__` does the rest:

    1. resolves what the run starts from (`find_latest_ckpt`: its own latest
       checkpoint, or a warm start) and pulls it to local staging;
    2. calls `__train__(ckpts_dirpath=, logs_dirpath=, resume_ckpt=,
       warm_start=)`, with a watcher that journals each new checkpoint
       (`ckpt=<name>`), pushes it to the datablock's storage when that is
       remote, frees the local copy, and keeps at most `max_ckpts` of them;
    3. calls `__finish__(result)` with what `__train__` returned, to write the
       subclass's own topics (an adapter, a history, a config);
    4. writes `done`, and syncs `ckpts` and `logs` in `finally`.

    The backend's side of the contract:
    - it writes each checkpoint into *ckpts_dirpath* under a name with its
      step, `step=<step, 7 digits><CKPT_SUFFIX>` (`step=0000500.pt`), and
      atomically: to another name first (`step=0000500.pt.tmp`), then renamed;
    - given *resume_ckpt*, it continues from it -- its weights, optimizer
      state, step and position in the data -- or, with *warm_start*, takes
      its weights only and starts at step 0;
    - it writes its logs into *logs_dirpath*, a new `run_<datetime>`
      directory under `logs` for each launch;
    - *ckpts_dirpath* is local staging, on this machine: with a remote lake
      the backend has to run where it can write there (the same pod, as
      `dbx.gpu.run` in a Kueue job does). With an NFS lake it is the topic
      itself.

    Operational keyword arguments, outside its identity: `max_ckpts` (keep
    the latest that many in `ckpts`; None, the default, keeps all),
    `ckpt_poll_s` (how often the watcher looks, 30), and those of `BaseStill`.
    """

    CKPT_SUFFIX = '.pt'
    # How often the watcher looks for new checkpoints, seconds.
    CKPT_POLL_S = 30

    # 1. Protocol and hooks ------------------------------------------------

    def __build__(self):
        """Run the training through `__train__`, resuming its latest checkpoint; then `__finish__` and `done`."""
        ckpts_dirpath = self._local_ckpts_dir_
        os.makedirs(ckpts_dirpath, exist_ok=True)
        logs_dirpath = self._run_logs_dirpath_()

        # Registered before anything can fail: a run killed by SIGINT, an OOM,
        # or a preempted node has checkpoints on local disk that are worth more
        # than the exception, and nothing else would ever move them.
        def _atexit_sync():
            self.log.info("atexit: syncing checkpoints to remote...")
            self._sync_to_remote_(reason='atexit')

        atexit.register(_atexit_sync)
        self.linklogs()
        watcher = None
        try:
            resume_plan = self._resume_plan_()
            resume_ckpt, own_it, warm_start = self._resolve_resume_ckpt_()
            self._report_resume_divergence_(resume_ckpt, resume_plan, warm_start=warm_start)
            start = (f"warm start from {resume_ckpt}" if warm_start else f"resuming {resume_ckpt}") if resume_ckpt \
                else "a fresh run at step 0"
            self.log.info(f"[still] ckpts: {ckpts_dirpath}; logs: {logs_dirpath}; {start}")
            watcher = _CkptWatcher_(self,
                                    ckpts_dirpath,
                                    poll_s=getattr(self, 'ckpt_poll_s', self.CKPT_POLL_S),
                                    max_ckpts=getattr(self, 'max_ckpts', None))
            watcher.start()
            result = self.__train__(ckpts_dirpath=ckpts_dirpath,
                                    logs_dirpath=logs_dirpath,
                                    resume_ckpt=resume_ckpt,
                                    warm_start=warm_start)
            watcher.stop()
            if own_it:
                self._free_local_ckpt_(resume_ckpt)
            self.__finish__(result)
            self.UNSAFE_done(OVERRIDE=True)
        finally:
            if watcher is not None:
                watcher.stop()
            atexit.unregister(_atexit_sync)
            self._sync_to_remote_(reason='finally')
        return self

    def __train__(self,
                  *,
                  ckpts_dirpath: str,
                  logs_dirpath: str,
                  resume_ckpt: str | None,
                  warm_start: bool):
        """Run the training, by its backend; what it returns goes to `__finish__`.  See the class's docstring for
        what the backend must do with these paths."""
        raise NotImplementedError(f"{type(self).__name__}.__train__(): a BackendStill runs its training through its "
                                  f"backend, given ckpts_dirpath, logs_dirpath, resume_ckpt and warm_start")

    def __finish__(self, result):
        """Write the subclass's own topics from *result*, what `__train__` returned, before `done`.  Nothing by
        default."""


class _CkptWatcher_:
    """A thread that, while a `BackendStill`'s backend trains, journals each new checkpoint in its local staging,
    pushes it to the datablock's storage and frees the local copy when that is remote, and keeps at most *max_ckpts*.

    A checkpoint is new when its name is a checkpoint's (`_is_ckpt_name_`) and was not there when the watcher
    started (the one resumed from, the earlier launches'); it is taken only once `__intact_ckpt__` says so. `stop`
    looks a last time, so a checkpoint written just before the training returned is not missed.
    """

    def __init__(self,
                 still,
                 dirpath: str,
                 *,
                 poll_s: float,
                 max_ckpts: int | None):
        self.still, self.dirpath, self.poll_s, self.max_ckpts = still, dirpath, poll_s, max_ckpts
        self._seen_ = set(self._names_())
        self._stop_ = threading.Event()
        self._thread_ = threading.Thread(target=self._run_, name=f"ckpt-watcher {still.key}", daemon=True)
        self._lock_ = threading.Lock()

    def start(self):
        self._thread_.start()

    def stop(self):
        """Stop watching, after one last look."""
        if self._stop_.is_set():
            return
        self._stop_.set()
        if self._thread_.is_alive():
            self._thread_.join()
        self._sweep_()

    def _run_(self):
        while not self._stop_.wait(self.poll_s):
            self._sweep_()

    def _names_(self) -> list[str]:
        try:
            return sorted((n for n in os.listdir(self.dirpath) if self.still._is_ckpt_name_(n)),
                          key=self.still._ckpt_step_)
        except OSError:
            return []

    def _sweep_(self):
        with self._lock_:
            try:
                for name in self._names_():
                    if name in self._seen_ or not self.still._is_intact_ckpt_(os.path.join(self.dirpath, name)):
                        continue
                    self._seen_.add(name)
                    self.still.log.info(f"[still] checkpoint {name}")
                    self.still._upload_and_free_(os.path.join(self.dirpath, name), name)
                    self.still._journal_ckpt_(name)
                self._prune_()
            except Exception as e:
                self.still.log.warning(f"[still] checkpoint watcher: {e}")

    def _prune_(self):
        """Keep the latest *max_ckpts* checkpoints in the `ckpts` topic, and in local staging."""
        if not self.max_ckpts:
            return
        names = self.still.ckpt_names
        for name in names[:-self.max_ckpts]:
            path = os.path.join(self.still.dirpath('ckpts'), name)
            try:
                self.still.fs.rm(path)
                self.still.log.info(f"[still] removed checkpoint {name}: max_ckpts={self.max_ckpts}")
            except Exception as e:
                self.still.log.warning(f"[still] could not remove checkpoint {name}: {e}")
            local = os.path.join(self.dirpath, name)
            if not self.still.is_local_fs and os.path.exists(local):
                os.remove(local)
