"""test_backend_still.py -- `BackendStill`: a still whose training runs in a backend.

The backend here is a plain function, as a real one is (dbx-free, run in
another venv by `dbx.gpu.run`): it counts steps, writes a checkpoint every few
as a zip archive -- what `torch.save` writes -- under a temporary name first,
and can be made to fail part way, so that a second build has to resume it.
"""
import json
import os
import zipfile
from dataclasses import dataclass

import pytest

from dbx.datablocks import DATAFILE, Datablock
from dbx.still_base import BackendStill, BaseStill


def toy_train(*,
              n_steps: int,
              ckpt_every: int,
              ckpts_dirpath: str,
              logs_dirpath: str,
              resume_ckpt: str | None,
              warm_start: bool,
              fail_at: int | None = None) -> dict:
    """Count to *n_steps*, from *resume_ckpt*'s step unless a warm start; a checkpoint every *ckpt_every*."""
    start, total = 0, 0
    if resume_ckpt is not None:
        with zipfile.ZipFile(resume_ckpt) as zf:
            state = json.loads(zf.read('state.json'))
        total = state['total']
        start = 0 if warm_start else state['step']
    with open(os.path.join(logs_dirpath, 'train.log'), 'a') as log:
        log.write(f"start {start}\n")
    for step in range(start + 1, n_steps + 1):
        if fail_at is not None and step == fail_at:
            raise RuntimeError(f"interrupted at step {step}")
        total += step
        if step % ckpt_every == 0:
            path = os.path.join(ckpts_dirpath, f"step={step:07d}.pt")
            with zipfile.ZipFile(path + '.tmp', 'w') as zf:
                zf.writestr('state.json', json.dumps(dict(step=step, total=total)))
            os.replace(path + '.tmp', path)
    return dict(started_at=start, total=total, warm_start=warm_start)


class ToyBackendStill(BackendStill):
    VERSION = 1
    TOPICS = {**BackendStill.TOPICS, 'result': DATAFILE('result.json')}

    @dataclass
    class VAR(Datablock.VAR):
        n_steps: int = 10
        ckpt_every: int = 2
        from_scratch: bool = False
        ckpt_builder: BaseStill | str | None = None

    TREE_SKIP_BUILDING = ('ckpt_builder',)
    TREE_SKIP_VALIDATION = ('ckpt_builder',)

    def __train__(self, *, ckpts_dirpath, logs_dirpath, resume_ckpt, warm_start):
        return toy_train(n_steps=self.var.n_steps,
                         ckpt_every=self.var.ckpt_every,
                         ckpts_dirpath=ckpts_dirpath,
                         logs_dirpath=logs_dirpath,
                         resume_ckpt=resume_ckpt,
                         warm_start=warm_start,
                         fail_at=getattr(self, 'fail_at', None))

    def __finish__(self, result):
        with open(self.path('result', ensure_dirpath=True), 'w') as f:
            json.dump(result, f)


def make(root, **kw):
    ops = {k: kw.pop(k) for k in ('fail_at', 'max_ckpts', 'ckpt_poll_s') if k in kw}
    return ToyBackendStill(datalake=str(root), spec=kw, ckpt_poll_s=ops.pop('ckpt_poll_s', 0.05), **ops)


def result(dblk) -> dict:
    with open(dblk.path('result')) as f:
        return json.load(f)


class TestARun:
    def test_it_trains_checkpoints_and_is_done(self, tmp_path):
        dblk = make(tmp_path)
        assert not dblk.valid()
        dblk.build()
        assert dblk.valid()
        assert dblk.ckpt_names == [f"step={s:07d}.pt" for s in (2, 4, 6, 8, 10)]
        assert result(dblk) == dict(started_at=0, total=55, warm_start=False)

    def test_each_launch_logs_in_a_run_dir_of_its_own(self, tmp_path):
        dblk = make(tmp_path)
        dblk.build()
        runs = [d for d in os.listdir(dblk.dirpath('logs')) if d.startswith('run_')]
        assert len(runs) == 1
        assert os.path.exists(os.path.join(dblk.dirpath('logs'), runs[0], 'train.log'))

    def test_a_temporary_name_is_not_a_checkpoint(self, tmp_path):
        assert not ToyBackendStill._is_ckpt_name_('step=0000002.pt.tmp')
        assert ToyBackendStill._is_ckpt_name_('step=0000002.pt')
        assert ToyBackendStill._ckpt_step_('step=0000012.pt') == 12

    def test_each_checkpoint_is_journaled(self, tmp_path, monkeypatch):
        dblk = make(tmp_path)
        events = []
        monkeypatch.setattr(dblk, '_journal_ckpt_', lambda name: events.append(name))
        dblk.build()
        assert events == [f"step={s:07d}.pt" for s in (2, 4, 6, 8, 10)]

    def test_the_operational_arguments_move_no_hash(self, tmp_path):
        assert make(tmp_path).hash == make(tmp_path, max_ckpts=1, fail_at=3, ckpt_poll_s=5).hash


@pytest.mark.pinned
class TestAnInterruptedRunResumes:
    """A run that dies part way is continued from its latest checkpoint, not restarted, and is not done until it
    finishes. This is what a backend still is for: a multi-day training on a cluster that preempts."""

    def test_it_resumes_from_its_latest_checkpoint(self, tmp_path):
        with pytest.raises(RuntimeError, match='interrupted at step 7'):
            make(tmp_path, fail_at=7).build()
        dblk = make(tmp_path)
        assert not dblk.valid()
        assert dblk.ckpt_names == ['step=0000002.pt', 'step=0000004.pt', 'step=0000006.pt']
        dblk.build()
        assert dblk.valid()
        assert result(dblk) == dict(started_at=6, total=55, warm_start=False)

    def test_from_scratch_ignores_its_own_checkpoints(self, tmp_path):
        with pytest.raises(RuntimeError):
            make(tmp_path, fail_at=7, from_scratch=True).build()
        dblk = make(tmp_path, from_scratch=True)
        dblk.build()
        assert result(dblk)['started_at'] == 0

    def test_a_corrupt_latest_falls_back_to_the_one_before(self, tmp_path):
        with pytest.raises(RuntimeError):
            make(tmp_path, fail_at=7).build()
        dblk = make(tmp_path)
        with open(os.path.join(dblk.dirpath('ckpts'), 'step=0000008.pt'), 'w') as f:
            f.write('not a zip')
        dblk.build()
        assert result(dblk)['started_at'] == 6


class TestWarmStart:
    def test_another_runs_checkpoint_gives_weights_only(self, tmp_path):
        source = make(tmp_path, n_steps=4)
        source.build()
        dblk = make(tmp_path, n_steps=3, ckpt_every=1, ckpt_builder=source)
        dblk.build()
        assert result(dblk) == dict(started_at=0, total=10 + 6, warm_start=True)

    def test_its_own_checkpoints_win_over_the_warm_start(self, tmp_path):
        source = make(tmp_path, n_steps=4)
        source.build()
        with pytest.raises(RuntimeError):
            make(tmp_path, n_steps=6, ckpt_every=1, ckpt_builder=source, fail_at=3).build()
        dblk = make(tmp_path, n_steps=6, ckpt_every=1, ckpt_builder=source)
        dblk.build()
        assert result(dblk)['started_at'] == 2
        assert result(dblk)['warm_start'] is False


class TestCheckpointsKept:
    def test_max_ckpts_keeps_the_latest(self, tmp_path):
        dblk = make(tmp_path, max_ckpts=2)
        dblk.build()
        assert dblk.ckpt_names == ['step=0000008.pt', 'step=0000010.pt']

    def test_a_remote_lake_gets_each_checkpoint_pushed_and_freed(self, tmp_path, monkeypatch):
        dblk = make(tmp_path)
        pushed = []
        monkeypatch.setattr(type(dblk), 'is_local_fs', property(lambda s: False))
        monkeypatch.setattr(dblk, 'push', lambda src, dest, **kw: pushed.append((os.path.basename(src), kw)))
        monkeypatch.setattr(dblk, 'pushtopic', lambda *a, **k: None)
        dblk.build()
        assert [name for name, _ in pushed] == [f"step={s:07d}.pt" for s in (2, 4, 6, 8, 10)]
        assert all(kw.get('free_src') for _, kw in pushed)
