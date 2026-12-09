"""test_stills.py — Still, the builder blocks it trains from, Weights.

The training-loop tests really do train: a 72-parameter linear model over a
synthetic dataset for two epochs, which is fast and is the only way to pin what
`__build__` actually leaves behind (checkpoints at both cadences, the
`done` topic, a resumable latest).
"""
import inspect
import os
import pickle
from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn

# NOT importorskip: lightning is a declared dependency of this package
# (the `lightning` extra, which `all` pulls in), so its absence is a broken
# environment rather than an optional feature. Skipping here is how this
# whole module went unrun against a stale env.
import lightning as L

from dbx.datablocks import Datablock, _old_identities_
from dbx.stills import (
    _FreeResumeCkpt_,
    ChunkShuffleSampler,
    ResumableDataLoader,
    CheckpointBuilder,
    CheckpointPath,
    DatasetBuilder,
    LightningBuilder,
    ModelBuilder,
    Still,
    Weights,
)


# ═══════════════════════════════════════════════════════════════════════
#  Fixtures: a minimal model, module, and one builder block per collaborator
# ═══════════════════════════════════════════════════════════════════════

class ToyModel(nn.Module):
    def __init__(self, *, width: int = 8, depth: int = 1, init_ckpt: str = None):
        super().__init__()
        self.net = nn.Sequential(*[nn.Linear(width, width) for _ in range(depth)])
        self.init_ckpt = init_ckpt

    def forward(self, x):
        return self.net(x)


class ToyLightning(L.LightningModule):
    def __init__(self, model, *, learning_rate: float = 1e-2, width: int = 8):
        super().__init__()
        self.model, self.lr, self.width = model, learning_rate, width

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.lr)

    def training_step(self, batch, i):
        x, _raw = batch
        loss = self.model(x).square().mean()
        self.log('train/loss', loss)
        return loss

    def validation_step(self, batch, i):
        x, _raw = batch
        self.log('val/loss', self.model(x).square().mean())

    # the data adapter Still.dataloaders() asks for
    def val_dataset_kwargs(self):
        return {'return_raw': True}


class ToyDataset(torch.utils.data.Dataset):
    def __init__(self, n, width, return_raw):
        self.n, self.width, self.return_raw = n, width, return_raw

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        x = torch.randn(self.width, generator=torch.Generator().manual_seed(i))
        return (x, i) if self.return_raw else x


class ToyModelBuilder(ModelBuilder):
    VERSION = 1

    @dataclass
    class VAR(Datablock.VAR):
        width: int = 8
        depth: int = 1
        init_ckpt: str = None

    def model(self):
        return ToyModel(width=self.var.width, depth=self.var.depth,
                        init_ckpt=self.var.init_ckpt)


class ToyLightningBuilder(LightningBuilder):
    VERSION = 1

    @dataclass
    class VAR(LightningBuilder.VAR):
        model_builder: ModelBuilder | str | None = None
        learning_rate: float = 1e-2
        width: int = 8

    def __lightning_module__(self):
        return ToyLightning(self.var.model_builder.model(),
                            learning_rate=self.var.learning_rate,
                            width=self.var.width)


class ToyBuilder(DatasetBuilder):
    VERSION = 1
    TOPICS = []

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 256
        width: int = 8

    def dataset(self, *, transform=None, return_raw=False):
        return ToyDataset(self.var.n, self.var.width, return_raw)


class ToyStill(Still):
    VERSION = 1


class StepStill(ToyStill):
    """A still that warm-starts from the checkpoint at a chosen step of its `ckpt_builder`."""

    @dataclass
    class VAR(ToyStill.VAR):
        ckpt_builder_step: int | None = None


# What ToyModelBuilder / ToyLightningBuilder take, as opposed to what the
# still itself takes. make_still() routes each kwarg to whichever owns it.
MODEL_KNOBS = ('width', 'depth', 'init_ckpt')
LIGHTNING_KNOBS = ('learning_rate',)


def toy_builders(root, **knobs):
    """The four required builder blocks, with *knobs* routed to their owners."""
    model = ToyModelBuilder(
        datalake=str(root), tag='toymodel',
        spec={k: v for k, v in knobs.items() if k in MODEL_KNOBS})
    lightning = ToyLightningBuilder(
        datalake=str(root), tag='toylightning',
        spec=dict(model_builder=model, width=knobs.get('width', 8),
                  **{k: v for k, v in knobs.items() if k in LIGHTNING_KNOBS}))
    data = ToyBuilder(datalake=str(root), tag='toydata',
                      spec=dict(n=256, width=knobs.get('width', 8)))
    return dict(model_builder=model, lightning_builder=lightning,
                training_dataset_builder=data, validation_dataset_builder=data)


def make_still(root, cls=None, **spec):
    knobs = {k: spec.pop(k) for k in (*MODEL_KNOBS, *LIGHTNING_KNOBS) if k in spec}
    base = dict(
        **toy_builders(root, **knobs),
        max_epochs=2, batch_size=16, chunk_shuffle_size=32,
        accumulate_grad_batches=1, precision=None, matmul_precision=None,
        val_every_n_steps=8, val_max_batches=2,
        ckpt_every_n_steps=8, ckpt_every_n_epochs=1,
        train_log_every_n_steps=4, gradient_clip_val=0.0,
    )
    base.update(spec)
    return (cls or ToyStill)(datalake=str(root), tag='toy', spec=base, num_workers=0)


# ═══════════════════════════════════════════════════════════════════════
#  Identity
# ═══════════════════════════════════════════════════════════════════════

class TestIdentity:
    def test_a_builders_configuration_moves_the_hash(self, tmp_path):
        a = make_still(tmp_path, learning_rate=0.1)
        b = make_still(tmp_path, learning_rate=0.2)
        assert a.hash != b.hash

    def test_a_different_builder_moves_the_hash(self, tmp_path):
        assert make_still(tmp_path, width=4).hash != make_still(tmp_path, width=8).hash

    def test_an_operational_argument_does_not(self, tmp_path):
        spec = toy_builders(tmp_path)
        a = ToyStill(datalake=str(tmp_path), tag='t', spec=spec, num_workers=0, n_devices=1)
        b = ToyStill(datalake=str(tmp_path), tag='t', spec=spec, num_workers=8, n_devices=4,
                     prefetch_factor=16, debug_share_train_val=True)
        assert a.hash == b.hash

    @pytest.mark.pinned
    def test_datastill_takes_the_corrected_norm(self):
        """A new class must NOT inherit the legacy rendering."""
        assert Still.LEGACY_NORM is False
        assert LightningBuilder.LEGACY_NORM is False
        assert Weights.LEGACY_NORM is False

    @pytest.mark.pinned
    def test_the_base_still_moved_no_hash(self, tmp_path):
        """Splitting the run's bookkeeping out into `StillBase` (2026-12-04) moved no `Still`'s hash.

        Every trained still is addressed by these hashes; a change that moves
        them strands every checkpoint written under the old ones. The values
        were computed before the split, from the same specs. Since dbx
        2026-12-08 a nested datablock's identity is in its container's identity: each
        is the still as hashed before (`legacy=['children']`), which it tries
        of itself.
        """
        def before(still):
            with _old_identities_(True):        # tried only when asked: `old_identities=True`
                assert still._before_children_() in still._specialization_variants_()
            return still.get_hash(still._before_children_())
        assert before(make_still(tmp_path)) == '01d776b16bed25a97b422e909006371fade02c4a2cfd4da92d6b6299791e5dd4'
        assert before(make_still(tmp_path, learning_rate=0.3, width=4)) == \
            '7d11be4fd81129a4d4d13a5dc1ba647b5ef7fff881c0e718ce7f651a4371c198'
        assert before(make_still(tmp_path, from_scratch=True)) == \
            '1bfb63ba69389dd5aa68225a1818264bf8ae9ab01fbc06b053a5a12a44ed48f9'
        warm = CheckpointPath(datalake=str(tmp_path), spec=dict(ckpt_path='/x/step=0000010.ckpt'))
        assert before(make_still(tmp_path, ckpt_builder=warm)) == \
            '84720d122451da8889fa5ca18c3ec22f4039447544d1e6b93a98a50c4aa4cb26'
        assert Weights(datalake=str(tmp_path), spec=dict(ckpt='/x/w.pt')).hash == \
            '506248ce50f5bc8b9c2174fbdc49ebd85da281830a3a28f94f0cfa358b33dae3'
        assert CheckpointPath(datalake=str(tmp_path), spec=dict(ckpt_path='/x/a.ckpt')).hash == \
            'e125f5839909930e7b66431b24f1b0e1519bda49e6191be33c194cfe12882f7e'

    @pytest.mark.pinned
    def test_datalightning_declares_no_topics(self):
        """`TOPICS = []` and no TOPICS render differently into the identity.

        _topics_signature_() answers ("topics:None",) for a class with no TOPICS
        and () for one declaring an empty list, so declaring the empty list on
        the base would move the hash of every subclass that already has
        artifacts -- which is exactly what IJEPAsaurUSLightning is.
        """
        assert 'TOPICS' not in vars(LightningBuilder)

    @pytest.mark.pinned
    def test_datastill_var_field_order(self):
        """Load-bearing for a LEGACY_NORM subclass: __expand_spec__ renders a
        legacy block's spec in __dataclass_fields__ order. Reordering, or
        inserting in the middle, re-keys every such block.

        RE-PINNED 2026-09-16, deliberately and once: builder blocks replaced
        the cfg_ surface, `lightning` became `lightning_builder`, `ckpt` became
        `ckpt_builder`, `model_builder` arrived, and all five moved to the
        front. That re-keyed every existing still, which is why Still.VERSION
        went to 2 in the same change. Reordering from HERE re-keys again, and
        this pin is the thing that says so.
        """
        assert list(Still.VAR.__dataclass_fields__) == [
            'model_builder', 'lightning_builder', 'training_dataset_builder',
            'validation_dataset_builder', 'ckpt_builder',
            'train_val_split', 'dataset_seed', 'chunk_shuffle_size',
            'from_scratch', 'reset_optimizer_state', 'max_epochs',
            'max_training_steps', 'train_log_every_n_steps', 'val_every_n_steps',
            'val_max_batches', 'val_shuffle', 'val_seed', 'gradient_clip_val',
            'gradient_clip_algorithm', 'ckpt_every_n_steps', 'ckpt_every_n_epochs',
            'precision', 'matmul_precision', 'accumulate_grad_batches',
            'batch_size', 'still_seed',
        ]

    @pytest.mark.pinned
    def test_the_version_is_a_ledger_of_key_moving_changes(self):
        """Every change that moves every still's key bumps VERSION, so the path
        records it instead of artifacts drifting silently.

            2 -- the builder VAR replaced the cfg_ surface
            3 -- `done` became a topic of its own, changing TOPICS and so the
                 signature, where completion had been a `_COMPLETE` file
                 inside `ckpts`
            4 -- VAR.block_shuffle_size became chunk_shuffle_size, after the
                 ChunkShuffleSampler it configures -- a VAR field name is in
                 the signature

        Do not edit this to agree with a bump you made. Add the line saying
        what moved -- that is the point of the pin.
        """
        assert Still.VERSION == 4


# ═══════════════════════════════════════════════════════════════════════
#  Dataloaders
# ═══════════════════════════════════════════════════════════════════════

class TestDataloaders:
    def test_the_split_is_disjoint_and_exhaustive(self, tmp_path):
        train, val = make_still(tmp_path, train_val_split=0.75).dataloaders()
        assert len(train.dataset) + len(val.dataset) == 256
        assert not set(train.dataset.indices) & set(val.dataset.indices)

    def test_the_split_is_block_granular(self, tmp_path):
        """Every group is a union of contiguous runs, or shard locality is lost."""
        train, _ = make_still(tmp_path, chunk_shuffle_size=32).dataloaders()
        idx = sorted(train.dataset.indices)
        runs, start = [], idx[0]
        for a, b in zip(idx, idx[1:]):
            if b != a + 1:
                runs.append((start, a)); start = b
        runs.append((start, idx[-1]))
        for lo, hi in runs:
            assert (hi - lo + 1) % 32 == 0, f"run {(lo, hi)} is not whole blocks"

    def test_the_split_is_seeded(self, tmp_path):
        a, _ = make_still(tmp_path, dataset_seed=1).dataloaders()
        b, _ = make_still(tmp_path, dataset_seed=1).dataloaders()
        c, _ = make_still(tmp_path, dataset_seed=2).dataloaders()
        assert a.dataset.indices == b.dataset.indices
        assert a.dataset.indices != c.dataset.indices

    def test_debug_share_train_val_defeats_the_split(self, tmp_path):
        train, val = make_still(tmp_path).dataloaders(debug_share_train_val=True)
        assert train.dataset is val.dataset

    def test_a_separate_validation_builder_is_used_as_is(self, tmp_path):
        val_builder = ToyBuilder(datalake=str(tmp_path), tag='valdata',
                                 spec=dict(n=64, width=8))
        train, val = make_still(
            tmp_path, validation_dataset_builder=val_builder).dataloaders()
        # No Subset: two independently-built datasets, at their full lengths.
        assert len(train.dataset) == 256
        assert len(val.dataset) == 64

    def test_val_shuffle_off_means_no_val_sampler(self, tmp_path):
        _, val = make_still(tmp_path, val_shuffle=False).dataloaders()
        assert not isinstance(val.sampler, Still.Sampler)

    def test_val_shuffle_on_gives_a_fixed_order_sampler(self, tmp_path):
        _, val = make_still(tmp_path, val_shuffle=True).dataloaders()
        assert isinstance(val.sampler, Still.Sampler)
        before = list(iter(val.sampler))
        val.sampler.set_epoch(7)
        assert list(iter(val.sampler)) == before

    def test_the_train_sampler_reshuffles_per_epoch(self, tmp_path):
        train, _ = make_still(tmp_path).dataloaders()
        before = list(iter(train.sampler))
        train.sampler.set_epoch(1)
        assert list(iter(train.sampler)) != before

    def test_the_val_loader_is_sized_from_val_max_batches(self, tmp_path):
        still = ToyStill(
            datalake=str(tmp_path), tag='toy', num_workers=12, prefetch_factor=4,
            spec=dict(**toy_builders(tmp_path), val_max_batches=1),
        )
        train, val = still.dataloaders()
        assert train.num_workers == 12
        assert val.num_workers == 1
        assert val.num_workers * val.prefetch_factor <= 2

    def test_a_missing_builder_raises_on_construction_not_hours_later(self, tmp_path):
        with pytest.raises(TypeError, match="model_builder"):
            ToyStill(datalake=str(tmp_path), tag='toy', spec=dict())

    def test_the_error_names_every_builder_that_is_missing(self, tmp_path):
        spec = toy_builders(tmp_path)
        del spec['training_dataset_builder'], spec['validation_dataset_builder']
        with pytest.raises(TypeError) as e:
            ToyStill(datalake=str(tmp_path), tag='toy', spec=spec)
        assert 'training_dataset_builder' in str(e.value)
        assert 'validation_dataset_builder' in str(e.value)

    def test_ckpt_builder_is_not_required(self, tmp_path):
        assert ToyStill(datalake=str(tmp_path), tag='toy',
                        spec=toy_builders(tmp_path)).var.ckpt_builder is None


class TestLoaderHardening:
    """Every loader a still builds must carry its `dataloader_worker_init_fn`.

    A loader that omits it has no symptom until a forked worker deadlocks on a
    lock copied while held -- possibly hours in. Previously asserted by
    counting `DataLoader(` against `worker_init_fn=` in the source of each
    Still's `dataloaders`; now structural, since every loader is constructed
    in one place.
    """

    def test_every_loader_is_built_through_the_one_constructor(self):
        src = inspect.getsource(Still.dataloaders)
        assert 'DataLoader(' not in src, (
            "dataloaders() constructs a loader directly; route it through "
            "_dataloader_() so dataloader_worker_init_fn cannot be forgotten on one of them"
        )
        assert src.count('self._dataloader_(') == 2

    def test_the_one_constructor_always_passes_the_worker_init_fn(self):
        src = inspect.getsource(Still._dataloader_)
        assert 'worker_init_fn=self.dataloader_worker_init_fn()' in src

    def test_a_subclass_hook_reaches_both_loaders(self, tmp_path):
        sentinel = _noop_dataloader_worker_init_

        class HardenedStill(ToyStill):
            VERSION = 1

            def dataloader_worker_init_fn(self):
                return sentinel

        still = HardenedStill(datalake=str(tmp_path), tag='h', num_workers=2,
                              spec=toy_builders(tmp_path))
        train, val = still.dataloaders()
        assert train.worker_init_fn is sentinel
        assert val.worker_init_fn is sentinel


def _noop_dataloader_worker_init_(worker_id):
    """A module-level function, so it is picklable as a spawn-context loader needs."""


# ═══════════════════════════════════════════════════════════════════════
#  Build
# ═══════════════════════════════════════════════════════════════════════

class TestBuild:
    @pytest.fixture(scope='class')
    def trained(self, tmp_path_factory):
        root = tmp_path_factory.mktemp('trained')
        still = make_still(root)
        assert still.valid() is False
        still.build()
        return still

    def test_valid_only_after_the_complete_marker(self, trained):
        assert trained.valid() is True
        assert os.path.exists(trained.path('done', local=True))

    def test_checkpoints_at_both_cadences(self, trained):
        names = [n for n in os.listdir(trained.dirpath('ckpts')) if n.endswith('.ckpt')]
        assert names
        assert {trained._ckpt_step_(n) for n in names} >= {8, 16}

    def test_find_latest_ckpt_is_the_highest_step(self, trained):
        latest = os.path.basename(str(trained.find_latest_ckpt()))
        steps = [trained._ckpt_step_(n)
                 for n in os.listdir(trained.dirpath('ckpts')) if n.endswith('.ckpt')]
        assert trained._ckpt_step_(latest) == max(steps)

    def test_the_latest_is_loadable(self, trained):
        path = trained.find_latest_ckpt(pull=True)
        assert path is not None
        state = torch.load(path, weights_only=False)
        assert 'state_dict' in state

    def test_tensorboard_logs_were_written(self, trained):
        runs = os.listdir(trained.dirpath('logs'))
        assert any(r.startswith('run_') for r in runs), runs

    def test_from_scratch_ignores_its_own_latest(self, trained):
        fresh = type(trained)(**{**trained.dfn, 'tag': 'toy',
                                 'spec': {**trained.spec, 'from_scratch': True}})
        assert fresh.var.from_scratch is True
        # _resume_plan_ consults var.ckpt_builder only; with neither, nothing to resume.
        assert fresh._resume_plan_() is None

    def test_unsafe_clear_removes_the_local_marker_too(self, tmp_path):
        still = make_still(tmp_path)
        still.build()
        assert still.valid() is True
        still.UNSAFE_clear(OVERRIDE=True)
        assert still.valid() is False


class TestWarmStart:
    """`VAR.ckpt` holding another *block*: its weights, not its run.

    The failure this prevents is quiet. A full Lightning resume restores the
    epoch counter too, so a source that already reached its own `max_epochs`
    leaves the new run with nothing to do: `fit()` returns at once, the
    `done` topic is written, and an untrained model sits at a key that
    claims to be trained.
    """

    @pytest.fixture(scope='class')
    def source(self, tmp_path_factory):
        """A finished run to start from -- 2 epochs, i.e. its max_epochs."""
        still = make_still(tmp_path_factory.mktemp('source'))
        still.build()
        return still

    def test_a_block_is_a_warm_start(self, source, tmp_path):
        still = make_still(tmp_path, ckpt_builder=source)
        ckpt, own_it, warm_start = still._resolve_resume_ckpt_()
        assert warm_start is True
        assert own_it is False
        assert ckpt == source.find_latest_ckpt(pull=True)

    def test_a_path_is_a_full_resume(self, source, tmp_path):
        """The escape hatch: pointing at the file, not the block, is how you
        ask for the optimizer state back."""
        path = source.find_latest_ckpt(pull=True)
        still = make_still(tmp_path, ckpt_builder=path)
        ckpt, own_it, warm_start = still._resolve_resume_ckpt_()
        assert warm_start is False
        assert ckpt == path

    def test_this_runs_own_checkpoint_wins(self, source, tmp_path):
        """Once it has trained, a restart continues *this* run -- the warm-start
        source is history, not something to fall back to on every launch."""
        still = make_still(tmp_path, ckpt_builder=source)
        still.build()
        ckpt, own_it, warm_start = still._resolve_resume_ckpt_()
        assert warm_start is False
        assert own_it is True

    def test_a_source_with_no_checkpoints_raises(self, tmp_path):
        untrained = make_still(tmp_path / 'untrained')
        still = make_still(tmp_path / 'still', ckpt_builder=untrained)
        with pytest.raises(FileNotFoundError, match='no checkpoints'):
            still._resolve_resume_ckpt_()

    def test_ckpt_steps_lists_them_and_find_ckpt_finds_each(self, source):
        steps = source.ckpt_steps
        assert len(steps) > 1 and steps == sorted(steps)
        for step in steps:
            assert source._ckpt_step_(os.path.basename(source.find_ckpt(step))) == step
            local = source.find_ckpt(step, pull=True)
            assert os.path.isfile(local) and source._ckpt_step_(os.path.basename(local)) == step
        assert source.find_ckpt(pull=True) == source.find_latest_ckpt(pull=True), "None: the latest"
        assert source.find_ckpt(max(steps) + 1) is None

    def test_a_checkpoint_asked_for_by_step_that_is_not_intact_raises(self, source, monkeypatch):
        """It has no next-latest to fall back on."""
        monkeypatch.setattr(type(source), '__intact_ckpt__', lambda self, path: False)
        with pytest.raises(RuntimeError, match='not intact'):
            source.find_ckpt(source.ckpt_steps[0], pull=True)

    def test_ckpt_builder_step_warm_starts_from_that_checkpoint(self, source, tmp_path):
        first = source.ckpt_steps[0]
        still = make_still(tmp_path, cls=StepStill, ckpt_builder=source, ckpt_builder_step=first)
        ckpt, own_it, warm_start = still._resolve_resume_ckpt_()
        assert warm_start is True and own_it is False
        assert ckpt == source.find_ckpt(first, pull=True) != source.find_latest_ckpt(pull=True)
        assert still._resume_plan_().endswith(f"at step {first}")

    def test_ckpt_builder_step_none_is_the_latest(self, source, tmp_path):
        still = make_still(tmp_path, cls=StepStill, ckpt_builder=source)
        assert still._resolve_resume_ckpt_()[0] == source.find_latest_ckpt(pull=True)

    def test_a_ckpt_builder_step_the_source_lacks_raises(self, source, tmp_path):
        still = make_still(tmp_path, cls=StepStill, ckpt_builder=source, ckpt_builder_step=max(source.ckpt_steps) + 1)
        with pytest.raises(FileNotFoundError, match='no checkpoint at step'):
            still._resolve_resume_ckpt_()

    def test_ckpt_builder_step_is_read_only_where_declared(self, tmp_path):
        """No field on the base: declaring it is the subclass's, and moves no other still's hash."""
        assert 'ckpt_builder_step' not in ToyStill.VAR.__dataclass_fields__

    def test_the_banner_says_weights_only(self, source, tmp_path):
        plan = make_still(tmp_path, ckpt_builder=source)._resume_plan_()
        assert 'warm start, weights only' in plan
        assert source.key in plan

    def test_a_full_resume_plan_is_the_checkpoint_itself(self, source, tmp_path):
        path = source.find_latest_ckpt(pull=True)
        assert make_still(tmp_path, ckpt_builder=path)._resume_plan_() == path

    def test_the_divergence_report_is_skipped_for_a_warm_start(self, source, tmp_path, caplog):
        """The plan names the block, the checkpoint is a file -- comparing the
        two would cry wolf on every warm start."""
        still = make_still(tmp_path, ckpt_builder=source)
        still._report_resume_divergence_(
            source.find_latest_ckpt(pull=True), still._resume_plan_(), warm_start=True,
        )
        assert 'NOT the one in the banner' not in caplog.text

    def test_it_trains_its_own_schedule_from_step_zero(self, source, tmp_path):
        """The behaviour the rest of this class is about, end to end: the
        warm-started run does its own 2 epochs rather than inheriting the
        source's exhausted epoch counter and stopping instantly."""
        still = make_still(tmp_path, ckpt_builder=source)
        still.build()
        assert still.valid() is True
        steps = {still._ckpt_step_(n)
                 for n in os.listdir(still.dirpath('ckpts')) if n.endswith('.ckpt')}
        source_steps = {source._ckpt_step_(n)
                        for n in os.listdir(source.dirpath('ckpts')) if n.endswith('.ckpt')}
        assert steps == source_steps, "should have run its own schedule, from 0"

    def test_the_weights_are_the_sources(self, source, tmp_path):
        """...and they are the source's weights, not a fresh init."""
        still = make_still(tmp_path, ckpt_builder=source)
        model = still.lightning_module
        key = next(k for k in model.state_dict() if k.endswith('.weight'))
        before = model.state_dict()[key].clone()
        still._load_weights_only_(model, source.find_latest_ckpt(pull=True), why='test')
        after = model.state_dict()[key]
        # map_location='cpu' in the comparison too: the source ran through a
        # real Trainer, so on a machine with a GPU its checkpoint holds CUDA
        # tensors, while `model` has never been fitted and is still on the
        # host. Without this the assert is a device mismatch rather than a
        # comparison -- and it passes on CPU-only CI, which is where it hid.
        expected = torch.load(
            source.find_latest_ckpt(pull=True),
            map_location='cpu', weights_only=False,
        )['state_dict'][key]
        assert torch.equal(after, expected)
        assert not torch.equal(after, before)


class TestLoadWeightsOnly:
    """The load itself -- what `strict=False` will and will not catch.

    Every still here asks for the lenient load explicitly: `strict_loading`
    defaults to True now, and under it a mismatch raises long before reaching
    the checks these tests are about.
    """

    @pytest.fixture
    def still(self, tmp_path):
        return ToyStill(datalake=str(tmp_path), tag='toy', spec=toy_builders(tmp_path),
                        num_workers=0, strict_loading=False)

    def _ckpt_(self, tmp_path, payload):
        path = tmp_path / 'hand.ckpt'
        torch.save(payload, path)
        return str(path)

    def test_a_checkpoint_without_a_state_dict_says_so(self, still, tmp_path):
        path = self._ckpt_(tmp_path, {'epoch': 3})
        with pytest.raises(KeyError, match='state_dict'):
            still._load_weights_only_(still.lightning_module, path, why='test')

    def test_a_checkpoint_of_another_architecture_is_refused(self, still, tmp_path):
        """strict=False silently ignores names it doesn't know, so a warm start
        pointed at the wrong model loads *nothing* and trains from random init
        while the banner claims otherwise."""
        path = self._ckpt_(tmp_path, {'state_dict': {'nothing.like.it': torch.zeros(3)}})
        with pytest.raises(ValueError, match='nothing loaded'):
            still._load_weights_only_(still.lightning_module, path, why='test')

    def test_the_checkpoint_does_not_choose_the_device(self,
                                                       still,
                                                       tmp_path,
                                                       monkeypatch):
        """Staged on the host, whatever device saved it.

        A Trainer that fitted on `cuda:0` saves CUDA tensors. Honouring that
        makes the checkpoint unloadable anywhere else -- `torch.load` raises
        on a CPU-only box, and raises an invalid-device error on a machine with
        fewer GPUs -- and where it does work it holds a second, GPU-resident
        copy of the whole state dict while the model that is about to train
        competes for the same memory.

        Asserted on the call rather than the outcome because the outcome is
        invisible on any single machine: on this one a CUDA checkpoint loads
        either way, and on CPU-only CI there is no CUDA checkpoint to make one.
        """
        model = still.lightning_module
        path = self._ckpt_(tmp_path, {'state_dict': dict(model.state_dict())})
        seen = {}
        real_load = torch.load

        def spy(f, *args, **kwargs):
            seen.update(kwargs)
            return real_load(f, *args, **kwargs)

        monkeypatch.setattr(torch, 'load', spy)
        still._load_weights_only_(model, path, why='test')
        assert seen.get('map_location') == 'cpu', seen

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_a_checkpoint_of_cuda_tensors_loads_onto_the_host(self, still, tmp_path):
        """The behaviour the call above buys, where the hardware can show it."""
        model = still.lightning_module
        state = {k: v.cuda() for k, v in model.state_dict().items()}
        path = self._ckpt_(tmp_path, {'state_dict': state})
        still._load_weights_only_(model, path, why='test')
        assert all(p.device.type == 'cpu' for p in model.parameters())

    def test_a_partial_match_is_allowed(self, still, tmp_path):
        """A changed head is the reason strict_loading=False exists at all."""
        model = still.lightning_module
        state = dict(model.state_dict())
        state['some.extra.head'] = torch.zeros(3)
        path = self._ckpt_(tmp_path, {'state_dict': state})
        still._load_weights_only_(model, path, why='test')   # does not raise


class TestCkptStep:
    @pytest.mark.parametrize('name,step', [
        ('epoch=003-step=0001234.ckpt', 1234),
        ('epoch=000-step=step=0000008.ckpt', 8),   # Lightning's doubled form
        ('no-step-here.ckpt', -1),
    ])
    def test_parses_the_step_out_of_the_filename(self, name, step):
        assert Still._ckpt_step_(name) == step

    def test_sorts_numerically_not_lexically(self):
        names = ['step=9.ckpt', 'step=10.ckpt', 'step=100.ckpt']
        assert sorted(names, key=Still._ckpt_step_) == names


# ═══════════════════════════════════════════════════════════════════════
#  LightningBuilder
# ═══════════════════════════════════════════════════════════════════════

class TestLightning:
    def test_valid_reflects_nested_var_blocks(self, tmp_path):
        class Upstream(Datablock):
            VERSION = 1
            TOPICS = {'thing': 'thing.txt'}

            def __build__(self):
                with self.fs.open(self.path('thing', ensure_dirpath=True), 'w') as f:
                    f.write('x')
                return self

        class Wrapper(LightningBuilder):
            VERSION = 1

            @dataclass
            class VAR(LightningBuilder.VAR):
                upstream: object = None

            def __lightning_module__(self):
                return ToyLightning(ToyModel())

        up = Upstream(datalake=str(tmp_path), tag='u')
        wrapper = Wrapper(datalake=str(tmp_path), tag='w', spec=dict(upstream=up))
        # The whole point: a topicless block must NOT report itself valid while
        # an upstream it needs is unbuilt, or build_tree() skips the subtree.
        assert wrapper.valid() is False
        up.build()
        assert wrapper.valid() is True

    def test_build_skips_rather_than_reaching_build(self, tmp_path):
        """validate_vars=False does NOT get you to __build__.

        valid_var() answers True unconditionally when validation is off, so
        valid() is True and build() skips the block as already done. Worth
        pinning because the raise below is documented as the guard for exactly
        this route, and it is not: the skip is.
        """
        class Upstream(Datablock):
            VERSION = 1
            TOPICS = {'thing': 'thing.txt'}

        class Wrapper(LightningBuilder):
            VERSION = 1

            @dataclass
            class VAR(LightningBuilder.VAR):
                upstream: object = None

            def __lightning_module__(self):
                return ToyLightning(ToyModel())

        up = Upstream(datalake=str(tmp_path), tag='u')
        assert up.valid() is False
        w = Wrapper(datalake=str(tmp_path), tag='w', validate_vars=False,
                    spec=dict(upstream=up))
        assert w.valid() is True
        w.build()      # skipped, not raised

    def test_calling_build_directly_raises(self, tmp_path):
        """The guard that does fire: nothing may quietly no-op here."""
        class Wrapper(LightningBuilder):
            VERSION = 1

            def __lightning_module__(self):
                return ToyLightning(ToyModel())

        with pytest.raises(NotImplementedError, match="unreachable"):
            Wrapper(datalake=str(tmp_path), tag='w').__build__()

    def test_the_module_is_cached(self, tmp_path):
        class Wrapper(LightningBuilder):
            VERSION = 1

            def __lightning_module__(self):
                return ToyLightning(ToyModel())

        w = Wrapper(datalake=str(tmp_path), tag='w')
        assert w.lightning_module is w.lightning_module

    def test_an_unimplemented_module_says_so(self, tmp_path):
        class Wrapper(LightningBuilder):
            VERSION = 1

        with pytest.raises(NotImplementedError, match="__lightning_module__"):
            Wrapper(datalake=str(tmp_path), tag='w').lightning_module

    def test_the_lightning_builder_in_var_supplies_the_still_its_module(self, tmp_path):
        still = make_still(tmp_path, learning_rate=0.123)
        assert still.lightning_module.lr == 0.123

    def test_the_model_builder_in_var_supplies_the_still_its_model(self, tmp_path):
        model = make_still(tmp_path, width=4).model()
        assert model.net[0].in_features == 4


# ═══════════════════════════════════════════════════════════════════════
#  Weights
# ═══════════════════════════════════════════════════════════════════════

class TestWeights:
    def test_no_ckpt_is_trivially_valid_and_has_no_local_path(self, tmp_path):
        w = Weights(datalake=str(tmp_path), tag='none', spec=dict(ckpt=None))
        assert w.valid() is True
        w.build()
        assert w.path_local() is None

    def test_fetches_persists_and_hands_back_a_local_path(self, tmp_path):
        src = tmp_path / 'src.pt'
        torch.save({'k': torch.zeros(3)}, src)
        w = Weights(datalake=str(tmp_path / 'store'), tag='w',
                        spec=dict(ckpt=str(src)))
        assert w.valid() is False
        w.build()
        assert w.valid() is True
        local = w.path_local()
        assert os.path.isfile(local)
        assert 'k' in torch.load(local, weights_only=False)

    def test_a_truncated_blob_is_not_valid(self, tmp_path):
        src = tmp_path / 'src.pt'
        torch.save({'k': torch.zeros(3)}, src)
        w = Weights(datalake=str(tmp_path / 'store'), tag='w', spec=dict(ckpt=str(src)))
        w.build()
        with open(w.path('weights'), 'r+b') as f:
            f.truncate(16)
        assert w.valid() is False

    def test_source_url_is_the_extension_point(self, tmp_path):
        src = tmp_path / 'real.pt'
        torch.save({'k': 1}, src)

        class Registry(Weights):
            VERSION = 1
            WEIGHTS = {'published-v1': str(src)}

            def source_url(self):
                try:
                    return self.WEIGHTS[self.var.ckpt]
                except KeyError:
                    raise ValueError(f"unknown checkpoint {self.var.ckpt!r}") from None

        ok = Registry(datalake=str(tmp_path / 's1'), tag='a', spec=dict(ckpt='published-v1'))
        ok.build()
        assert ok.valid() is True

        bad = Registry(datalake=str(tmp_path / 's2'), tag='b', spec=dict(ckpt='nope'))
        with pytest.raises(ValueError, match="unknown checkpoint"):
            bad.build()


# ═══════════════════════════════════════════════════════════════════════
#  CheckpointPath — a warm-start source named by path
# ═══════════════════════════════════════════════════════════════════════

class TestCheckpointPath:
    """A checkpoint addressed as a file, for when its Still can no longer be built.

    `ckpt_builder=<Still>` needs that Still reconstructed, which stops being
    possible after a `VERSION` bump or a module move -- while the checkpoint
    itself is still sitting there and still holds the weights. This names it.
    """

    @pytest.fixture(scope='class')
    def source(self, tmp_path_factory):
        still = make_still(tmp_path_factory.mktemp('cp_source'))
        still.build()
        return still

    @pytest.fixture
    def ckpt(self, source):
        return source.find_latest_ckpt(pull=True)

    def make(self, root, path):
        return CheckpointPath(datalake=str(root), tag='cp', spec=dict(ckpt_path=path))

    # Identity ──────────────────────────────────────────────────────

    @pytest.mark.pinned
    def test_the_path_is_in_the_identity(self, tmp_path):
        """The reason this class exists rather than a bare string.

        A run warm-started from step 319000 has to be a different artifact
        from the same run warm-started from step 318000 -- they hold
        different weights. If these two ever hash alike, the second run
        silently lands on the first one's key and reads back its checkpoints.
        """
        a = self.make(tmp_path, '/ckpts/epoch=029-step=0319000.ckpt')
        b = self.make(tmp_path, '/ckpts/epoch=029-step=0318000.ckpt')
        assert a.hash != b.hash

    def test_the_same_path_is_the_same_block(self, tmp_path):
        p = '/ckpts/epoch=029-step=0319000.ckpt'
        assert self.make(tmp_path, p).hash == self.make(tmp_path, p).hash

    # find_latest_ckpt ──────────────────────────────────────────────

    def test_it_answers_with_the_path_it_was_given(self, tmp_path, ckpt):
        assert self.make(tmp_path, ckpt).find_latest_ckpt() == ckpt

    def test_no_path_is_no_checkpoint(self, tmp_path):
        assert self.make(tmp_path, None).find_latest_ckpt() is None
        assert self.make(tmp_path, None).valid() is False

    def test_pull_of_a_local_file_hands_it_back_as_it_stands(self, tmp_path, ckpt):
        """No copy: we neither own the file nor would clean the duplicate up."""
        assert self.make(tmp_path, ckpt).find_latest_ckpt(pull=True) == ckpt

    def test_pull_of_a_missing_file_raises(self, tmp_path):
        block = self.make(tmp_path, str(tmp_path / 'nope.ckpt'))
        with pytest.raises(FileNotFoundError, match='no checkpoint at'):
            block.find_latest_ckpt(pull=True)

    def test_pull_of_something_that_is_not_a_checkpoint_raises(self, tmp_path):
        """A truncated download must not reach torch.load as if it were fine."""
        junk = tmp_path / 'junk.ckpt'
        junk.write_text('not a zip archive')
        with pytest.raises(RuntimeError, match='not a readable checkpoint'):
            self.make(tmp_path, str(junk)).find_latest_ckpt(pull=True)

    # valid ─────────────────────────────────────────────────────────

    def test_valid_is_whether_the_file_is_there(self, tmp_path, ckpt):
        assert self.make(tmp_path, ckpt).valid() is True
        assert self.make(tmp_path, str(tmp_path / 'gone.ckpt')).valid() is False

    def test_the_step_is_read_off_the_filename(self, tmp_path):
        assert self.make(tmp_path, '/c/epoch=029-step=0319000.ckpt').ckpt_step == 319000
        assert self.make(tmp_path, '/c/handwritten.ckpt').ckpt_step == -1

    # What a Still does with one ────────────────────────────────────

    @pytest.mark.pinned
    def test_a_still_treats_it_as_a_warm_start(self, tmp_path, ckpt):
        """It is a CheckpointBuilder, so weights only, at step 0.

        The same path passed as a bare string is a full resume instead --
        which restores the source's epoch counter, and so can leave a run
        that has trained nothing sitting at a key claiming it finished.
        """
        still = make_still(tmp_path, ckpt_builder=self.make(tmp_path, ckpt))
        got, own_it, warm_start = still._resolve_resume_ckpt_()
        assert warm_start is True
        assert own_it is False
        assert got == ckpt

    def test_the_string_form_is_still_a_full_resume(self, tmp_path, ckpt):
        """The distinction the block exists to make -- it has to keep holding."""
        still = make_still(tmp_path, ckpt_builder=ckpt)
        _, _, warm_start = still._resolve_resume_ckpt_()
        assert warm_start is False

    def test_the_banner_says_weights_only(self, tmp_path, ckpt):
        block = self.make(tmp_path, ckpt)
        plan = make_still(tmp_path, ckpt_builder=block)._resume_plan_()
        assert 'warm start, weights only' in plan
        assert block.key in plan

    def test_the_still_hash_moves_with_the_checkpoint(self, tmp_path, ckpt):
        a = make_still(tmp_path, ckpt_builder=self.make(tmp_path, ckpt))
        b = make_still(tmp_path, ckpt_builder=self.make(tmp_path, ckpt + '.other'))
        assert a.hash != b.hash


# ═══════════════════════════════════════════════════════════════════════
#  Devices, strategy, check_run, strict loading
# ═══════════════════════════════════════════════════════════════════════

def _toy(root, **kw):
    return ToyStill(datalake=str(root), tag='toy', spec=toy_builders(root), num_workers=0, **kw)


def _trainer_kwargs(root, **kw):
    return _toy(root, **kw).trainer_kwargs(ckpts_dir='/tmp/x', callbacks=[], tb_logger=None)


class TestDevices:
    """`devices` names the devices; `n_devices` only ever counted them."""

    @pytest.mark.parametrize('spec, accelerator, devices', [
        (['cuda'],            'cuda', 1),
        (['cuda', 'cuda'],    'cuda', 2),
        (['cuda:1', 'cuda:2'], 'cuda', [1, 2]),
        (['cuda:2', 'cuda:1'], 'cuda', [2, 1]),
        (['cpu'],             'cpu',  1),
        (['cpu', 'cpu'],      'cpu',  2),
        (['gpu'],             'gpu',  1),
        ('cpu',               'cpu',  1),
    ])
    def test_it_resolves(self, tmp_path, spec, accelerator, devices):
        k = _trainer_kwargs(tmp_path, devices=spec)
        assert (k['accelerator'], k['devices']) == (accelerator, devices)

    @pytest.mark.parametrize('spec', [1, 4, -1, 'auto'])
    def test_lightnings_own_vocabulary_passes_through(self, tmp_path, spec):
        """Anything Trainer(devices=) already took keeps working, accelerator
        left to Lightning's 'auto' as before."""
        k = _trainer_kwargs(tmp_path, devices=spec)
        assert k['devices'] == spec
        assert 'accelerator' not in k

    def test_n_devices_still_works(self, tmp_path):
        """The old surface is in recorded dfns; it cannot stop working."""
        k = _trainer_kwargs(tmp_path, n_devices=4)
        assert k['devices'] == 4 and 'accelerator' not in k

    def test_the_default_is_one_device_and_no_accelerator(self, tmp_path):
        k = _trainer_kwargs(tmp_path)
        assert k['devices'] == 1
        assert 'accelerator' not in k and 'strategy' not in k

    @pytest.mark.parametrize('spec, why', [
        (['cpu', 'cuda'],    'one Trainer runs on one accelerator'),
        (['cuda:0', 'cuda'], 'all indexed or all bare'),
        (['cpu:0', 'cpu:1'], 'cpu has no index'),
        (['cuda:0', 'cuda:0'], 'named twice'),
        (['cuda:x'],         'index is not an integer'),
        ([],                 'empty'),
        ([0, 1],             'not strings'),
    ])
    def test_it_refuses(self, tmp_path, spec, why):
        with pytest.raises(ValueError):
            _trainer_kwargs(tmp_path, devices=spec)

    def test_the_two_surfaces_cannot_both_be_given(self, tmp_path):
        with pytest.raises(ValueError, match='not both'):
            _toy(tmp_path, devices=['cpu'], n_devices=2)

    def test_a_strategy_is_passed_when_asked_for(self, tmp_path):
        k = _trainer_kwargs(tmp_path, devices=['cpu', 'cpu'], strategy='ddp_spawn')
        assert k['strategy'] == 'ddp_spawn'

    @pytest.mark.pinned
    def test_none_of_it_reaches_the_identity(self, tmp_path):
        """Where a run executes is operational. If any of this moved the hash,
        the same run on one GPU and on four would be two artifacts."""
        base = _toy(tmp_path).hash
        for kw in (dict(n_devices=8), dict(devices=['cpu', 'cpu']),
                   dict(devices=['cuda:3']), dict(strategy='ddp_spawn'),
                   dict(check_run=True)):
            assert _toy(tmp_path, **kw).hash == base, kw


class TestCheckRun:
    """One batch through, to find the bug before the 30 epochs."""

    def test_it_reaches_the_trainer(self, tmp_path):
        """Ours is check_run; Lightning's own name for it is fast_dev_run."""
        assert _trainer_kwargs(tmp_path, check_run=True)['fast_dev_run'] is True
        assert _trainer_kwargs(tmp_path, check_run=3)['fast_dev_run'] == 3

    def test_it_is_absent_by_default(self, tmp_path):
        assert 'fast_dev_run' not in _trainer_kwargs(tmp_path)

    @pytest.mark.pinned
    def test_it_does_not_mark_the_block_complete(self, tmp_path):
        """The whole hazard of a smoke test that goes through __build__.

        fit() returning is what __build__ takes as "trained", so without this
        one batch would write `done`, valid() would agree, and the real
        build afterwards would skip the block entirely -- leaving an untrained
        model at a key that claims otherwise.
        """
        still = _toy(tmp_path, check_run=True)
        still.build()
        assert still.valid() is False
        assert not os.path.exists(still.path('done', local=True))

    def test_without_it_the_block_is_built(self, tmp_path):
        """The other half: the guard must not be suppressing ordinary runs."""
        still = _toy(tmp_path)
        still.build()
        assert still.valid() is True


class TestStrictLoading:
    """`strict_loading` on a weights-only load: does this checkpoint fit?"""

    @pytest.fixture(scope='class')
    def ckpt(self, tmp_path_factory):
        source = make_still(tmp_path_factory.mktemp('strict_src'))
        source.build()
        return source.find_latest_ckpt(pull=True)

    def _load(self, root, ckpt, *, strict, mutate=None):
        still = _toy(root, strict_loading=strict)
        model = still.var.lightning_builder.lightning_module
        if mutate:
            mutate(model)
        return still._load_weights_only_(model, ckpt, why='test')

    @pytest.mark.parametrize('strict', [False, True])
    def test_matching_weights_load_either_way(self, tmp_path, ckpt, strict):
        """strict=True must not reject a checkpoint that does fit -- otherwise
        it is useless as the check it exists to be."""
        self._load(tmp_path, ckpt, strict=strict)

    def test_strict_catches_an_architecture_that_does_not_fit(self, tmp_path, ckpt):
        with pytest.raises(RuntimeError, match='state_dict'):
            self._load(tmp_path, ckpt, strict=True, mutate=_add_a_head_)

    def test_lenient_partial_loads_and_is_no_longer_the_default(self, tmp_path, ckpt):
        """A warm start into a changed head has missing keys by construction,
        which is what strict_loading=False is for -- now that it has to be
        asked for, since the assertion a warm start makes should have to hold
        unless you say otherwise."""
        assert _toy(tmp_path).strict_loading is True
        self._load(tmp_path, ckpt, strict=False, mutate=_add_a_head_)

    def test_a_wholly_unrelated_checkpoint_is_refused_even_when_lenient(self, tmp_path, ckpt):
        """strict=False still will not accept a checkpoint that shares no
        parameter name at all -- that is random init wearing a banner."""
        still = _toy(tmp_path, strict_loading=False)
        model = still.var.lightning_builder.lightning_module
        with pytest.raises(ValueError, match='nothing loaded'):
            still._load_weights_only_(model, _unrelated_ckpt_(tmp_path), why='test')


def _add_a_head_(model):
    """A parameter this model has and the checkpoint does not."""
    model.extra_head = torch.nn.Linear(4, 4)


def _unrelated_ckpt_(tmp_path):
    path = os.path.join(str(tmp_path), 'unrelated.ckpt')
    torch.save({'state_dict': {'nothing.to.do.with.it': torch.zeros(2)}}, path)
    return path


class TestDoneTopic:
    """Completion is a topic, not a file dbx knows nothing about."""

    def test_it_is_a_topic(self, tmp_path):
        assert Still.TOPICS['done'].filename == 'done'      # DATAFILE('done')
        assert 'done' in _toy(tmp_path).topics()

    def test_valid_reads_it(self, tmp_path):
        still = _toy(tmp_path)
        assert still.valid() is False
        still.UNSAFE_done(OVERRIDE=True)
        assert still.valid() is True

    def test_a_finished_run_writes_it(self, tmp_path):
        still = _toy(tmp_path)
        still.build()
        assert os.path.exists(still.path('done', local=True))
        assert still.valid() is True

    @pytest.mark.pinned
    def test_clearing_ckpts_clears_done(self, tmp_path):
        """The one coupling the topic split costs.

        `done` asserts that the checkpoints beside it are a finished run. Drop
        those and leave it, and `valid` reports a trained model with no weights
        behind it -- and `build_tree` skips the block that would rebuild them.
        """
        still = _toy(tmp_path)
        still.build()
        assert still.valid() is True
        still.UNSAFE_clear('ckpts', OVERRIDE=True)
        assert still.valid() is False

    def test_clearing_done_alone_leaves_the_checkpoints(self, tmp_path):
        """Not the reverse coupling: this is how a run marked complete too
        early is reopened without throwing its weights away."""
        still = _toy(tmp_path)
        still.build()
        ckpt = still.find_latest_ckpt(pull=True)
        still.UNSAFE_clear('done', OVERRIDE=True)
        assert still.valid() is False
        assert still.find_latest_ckpt(pull=True) == ckpt

    def test_clearing_everything_clears_done(self, tmp_path):
        still = _toy(tmp_path)
        still.build()
        still.UNSAFE_clear(OVERRIDE=True)
        assert still.valid() is False


class TestResumableDataLoaderUnderDDP:
    """The loader must find its sampler's state through Lightning's wrapper.

    Under DDP, Lightning replaces the sampler with a DistributedSamplerWrapper
    so each rank draws a disjoint subset. That wrapper has no `state_dict`, so
    a loader that asked `self.sampler` directly raised at the first checkpoint
    -- after training had started, which is the expensive place to find out.
    """

    def _loader(self, sampler=None):
        ds = torch.utils.data.TensorDataset(torch.arange(64))
        kw = {'sampler': sampler} if sampler is not None else {}
        return ResumableDataLoader(ds, batch_size=4, **kw)

    def test_a_plain_sampler_is_unchanged(self):
        sampler = ChunkShuffleSampler(64, 8, seed=1)
        assert self._loader(sampler).state_dict() == sampler.state_dict()

    @pytest.mark.pinned
    def test_a_ddp_wrapped_sampler_is_reached_through_the_wrapper(self):
        """The bug this exists for: the state is the inner sampler's."""
        from lightning.fabric.utilities.distributed import DistributedSamplerWrapper

        inner = ChunkShuffleSampler(64, 8, seed=1)
        inner.set_epoch(3)
        wrapped = DistributedSamplerWrapper(inner, num_replicas=2, rank=0)
        assert self._loader(wrapped).state_dict() == {'epoch': 3, 'consumed': 0}

    def test_a_loader_with_no_stateful_sampler_says_so(self):
        """Empty, not an exception -- a loader may legitimately have none."""
        assert self._loader().state_dict() == {}
        self._loader().load_state_dict({})          # does not raise

    def test_a_round_trip_through_the_wrapper(self):
        from lightning.fabric.utilities.distributed import DistributedSamplerWrapper

        inner = ChunkShuffleSampler(64, 8, seed=1)
        loader = self._loader(DistributedSamplerWrapper(inner, num_replicas=2, rank=0))
        loader.load_state_dict({'epoch': 7, 'consumed': 0})
        assert inner.epoch == 7
        assert loader.state_dict() == {'epoch': 7, 'consumed': 0}


class TestCheckRunWritesNothing:
    """A check run leaves no artifact behind -- not `done`, not a checkpoint."""

    def _callbacks(self, root, **kw):
        still = _toy(root, **kw)
        return [type(c).__name__ for c in still.callbacks(ckpts_dir=str(root))]

    def test_an_ordinary_run_installs_the_checkpointers(self, tmp_path):
        names = self._callbacks(tmp_path)
        assert '_StepCheckpoint_' in names or '_EpochCheckpoint_' in names

    @pytest.mark.pinned
    def test_a_check_run_installs_none_of_them(self, tmp_path):
        """fast_dev_run stops after one batch -- which is also an epoch END, so
        ckpt_every_n_epochs=1 fires and a check run saved and uploaded a
        multi-GB checkpoint to prove a batch flows.
        """
        names = self._callbacks(tmp_path, check_run=True)
        assert not any('Checkpoint' in n for n in names)

    def test_the_cite_callback_survives(self, tmp_path):
        """Suppressing checkpoints must not suppress the identity record."""
        assert '_LogCiteOnStart_' in self._callbacks(tmp_path, check_run=True)

    def test_a_check_run_writes_no_checkpoint_end_to_end(self, tmp_path):
        still = _toy(tmp_path, check_run=True)
        still.build()
        ckpts = still.dirpath('ckpts', local=True)
        assert not [f for f in os.listdir(ckpts) if f.endswith('.ckpt')]
        assert still.valid() is False


class TestCheckpointIsWrittenOnceUnderDDP:
    """Only rank 0 uploads, frees and journals a checkpoint.

    trainer.save_checkpoint is collective and every rank must call it, but it
    writes the file on rank 0 alone. Without the guard after it, every rank
    pushed the same multi-GB blob to the same remote path while `free_src=True`
    deleted the local copy from under the others -- an upload that stalled at
    0% and never returned.
    """

    class _FakeTrainer:
        def __init__(self, rank):
            self.global_rank = rank
            self.saved = []

        def save_checkpoint(self, path):
            self.saved.append(path)

    def _save_fn(self, still, tmp_path, monkeypatch):
        """The `_save` closure out of callbacks(), with its effects recorded."""
        effects = {'uploaded': [], 'journalled': []}
        monkeypatch.setattr(still, 'push',
                            lambda *a, **k: effects['uploaded'].append(a[0]))
        monkeypatch.setattr(still, 'write_journal_entry',
                            lambda **k: effects['journalled'].append(k.get('event')))
        monkeypatch.setattr(type(still), 'is_local_fs', property(lambda s: False))
        cbs = still.callbacks(ckpts_dir=str(tmp_path))
        epoch_cb = next(c for c in cbs if 'Epoch' in type(c).__name__)
        return epoch_cb, effects

    @pytest.mark.pinned
    def test_only_rank_zero_uploads_and_journals(self, tmp_path, monkeypatch):
        # ckpt_every_n_epochs is a VAR field, so it goes in the spec -- as a
        # constructor kwarg it lands in `parameters` and the default (5) still
        # applies, and on_train_epoch_end returns before saving anything.
        still = ToyStill(datalake=str(tmp_path), tag='toy', num_workers=0,
                         spec=dict(toy_builders(tmp_path), ckpt_every_n_epochs=1))
        cb, effects = self._save_fn(still, tmp_path, monkeypatch)

        for rank in (0, 1, 2, 3):
            trainer = self._FakeTrainer(rank)
            trainer.current_epoch, trainer.global_step = 0, 1
            cb.on_train_epoch_end(trainer, None)
            # Every rank participates in the collective save.
            assert trainer.saved, f"rank {rank} skipped the collective save"

        assert len(effects['uploaded']) == 1, effects['uploaded']
        assert len(effects['journalled']) == 1, effects['journalled']


# ═══════════════════════════════════════════════════════════════════════
#  What a check run must not do
# ═══════════════════════════════════════════════════════════════════════

class TestACheckRunDoesNotContinueAnything:
    """`check_run` spends its budget in ABSOLUTE steps.

    Lightning's `fast_dev_run=N` sets `max_steps = N`, not `resumed_step + N`.
    Resume from this block's own checkpoint at step >= N and the fit loop is
    done before it starts: no training step, no `on_train_start` -- so nothing
    hooked to it runs either -- and `max_steps=N reached` printed exactly as a
    real check prints it. A check that verifies nothing and says it passed is
    worse than no check.
    """

    def test_an_ordinary_run_resumes_its_own_checkpoints(self, tmp_path):
        assert _toy(tmp_path)._resuming_own_ckpts_()

    @pytest.mark.pinned
    def test_a_check_run_does_not(self, tmp_path):
        assert not _toy(tmp_path, check_run=True)._resuming_own_ckpts_()

    def test_neither_does_from_scratch(self, tmp_path):
        still = ToyStill(datalake=str(tmp_path), tag='toy', num_workers=0,
                         spec=dict(toy_builders(tmp_path), from_scratch=True))
        assert not still._resuming_own_ckpts_()

    @pytest.mark.pinned
    def test_it_resolves_no_resume_checkpoint_even_when_one_is_there(
            self, tmp_path, monkeypatch):
        """The end the predicate exists for: `find_latest_ckpt` is not asked.

        Not asking is the point. Asking downloads the checkpoint -- multiple
        GB -- before discovering there is nothing to do with it.
        """
        still = _toy(tmp_path, check_run=True)
        asked = []
        monkeypatch.setattr(type(still), 'find_latest_ckpt',
                            lambda self, **kw: asked.append(kw) or '/nope.ckpt')
        ckpt, own, warm = still._resolve_resume_ckpt_()
        assert asked == []
        assert (ckpt, own, warm) == (None, False, False)

    def test_the_banner_does_not_announce_a_resume_either(self, tmp_path, monkeypatch):
        """Or it would promise a continuation that _resolve_ then declines,
        and `_report_resume_divergence_` would warn about the discrepancy."""
        still = _toy(tmp_path, check_run=True)
        monkeypatch.setattr(type(still), '_find_latest_ckpt_remote_',
                            lambda self: ('/some.ckpt', 7))
        assert still._resume_plan_() is None

    def test_a_warm_start_still_applies(self, tmp_path, monkeypatch):
        """It loads weights at step 0 -- initialisation, not continuation --
        so a check still exercises the weight load, which is most of its job."""
        still = _toy(tmp_path, check_run=True)
        monkeypatch.setattr(type(still), '_warm_start_datablock_', lambda self: None)
        monkeypatch.setattr(type(still).VAR, 'ckpt_builder', '/warm.ckpt', raising=False)
        object.__setattr__(still.var, 'ckpt_builder', '/warm.ckpt')
        ckpt, own, warm = still._resolve_resume_ckpt_()
        assert ckpt == '/warm.ckpt'
        assert own is False


class TestTheBuildIsRecordedOnce:
    """One build, one journal entry -- and a check is not a build.

    The launcher re-executes the whole command per device, so every rank runs
    `build()` and the base journalled once per rank, each under its own
    tree id. Two entries milliseconds apart that nothing marks as one run.
    """

    def _journalled(self, still, monkeypatch, rank=None):
        events = []
        for k in ('RANK', 'LOCAL_RANK', 'SLURM_PROCID'):
            monkeypatch.delenv(k, raising=False)
        if rank is not None:
            monkeypatch.setenv('LOCAL_RANK', str(rank))
        monkeypatch.setattr(still, 'write_journal_entry',
                            lambda **kw: events.append(kw.get('event')))
        still.__post_build__()
        return events

    def test_rank_zero_records_the_build(self, tmp_path, monkeypatch):
        assert self._journalled(_toy(tmp_path), monkeypatch, rank=0) == ['build:end']

    @pytest.mark.pinned
    def test_a_check_run_does_not_record_a_build_end(self, tmp_path, monkeypatch):
        """`build:end` is what a specialization resolves against, and a check
        withholds `done` and declares the block unbuilt in the same breath."""
        events = self._journalled(_toy(tmp_path, check_run=True), monkeypatch, rank=0)
        assert events == ['build:check']
        assert 'build:check' not in Still.SPECIALIZATION_EVENTS

    def test_but_it_does_record_something(self, tmp_path, monkeypatch):
        """That a check ran here is worth knowing; only the claim is wrong."""
        assert self._journalled(_toy(tmp_path, check_run=True), monkeypatch, rank=0)

    def test_an_explicit_event_is_not_rewritten(self, tmp_path, monkeypatch):
        still = _toy(tmp_path, check_run=True)
        events = []
        monkeypatch.setenv('LOCAL_RANK', '0')
        monkeypatch.setattr(still, 'write_journal_entry',
                            lambda **kw: events.append(kw.get('event')))
        still.__post_build__(event='something:else')
        assert events == ['something:else']


class TestOneStrategy:
    """`ddp_spawn`, because it distributes the training and not the block.

    Every re-executing strategy runs the whole command once per device, so
    the STILL is constructed N times: N journal reads, N banners, N builds,
    N `build:end` entries under N tree ids. `ddp_spawn` starts its workers
    inside `fit()` and hands them `fit` alone.
    """

    def _strategy(self, root, **kw):
        return _trainer_kwargs(root, **kw).get('strategy')

    def test_one_device_names_no_strategy(self, tmp_path):
        """`single_device` needs no naming and a spawn would buy nothing."""
        assert self._strategy(tmp_path, devices=['cpu']) is None

    @pytest.mark.pinned
    def test_two_devices_spawn(self, tmp_path):
        assert self._strategy(tmp_path, devices=['cpu', 'cpu']) == 'ddp_spawn'

    def test_named_devices_spawn(self, tmp_path):
        assert self._strategy(tmp_path, devices=['cuda:1', 'cuda:2']) == 'ddp_spawn'

    @pytest.mark.pinned
    @pytest.mark.parametrize('devices', ['auto', -1])
    def test_a_count_this_cannot_resolve_is_still_named(self, tmp_path, devices):
        """The trap. `auto` on a multi-GPU box is how a run silently gets
        `ddp` -- and N copies of the block -- by saying nothing."""
        assert self._strategy(tmp_path, devices=devices) == 'ddp_spawn'

    def test_the_value_itself_is_accepted(self, tmp_path):
        assert self._strategy(tmp_path, devices=['cpu', 'cpu'],
                              strategy='ddp_spawn') == 'ddp_spawn'

    @pytest.mark.pinned
    def test_a_re_executing_strategy_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match='ddp_spawn'):
            self._strategy(tmp_path, devices=['cpu', 'cpu'], strategy='ddp')

    def test_the_refusal_says_what_is_wrong_with_it(self, tmp_path):
        with pytest.raises(ValueError, match='once per device'):
            self._strategy(tmp_path, devices=['cpu', 'cpu'], strategy='deepspeed_stage_2')

    @pytest.mark.pinned
    def test_there_is_no_attribute_to_override(self, tmp_path):
        """A constant, not a knob. Everything outside `fit` in this class is
        written on the guarantee that it runs once, so a subclass that could
        swap in a re-executing strategy would silently invalidate all of it."""
        assert not hasattr(Still, 'MULTIPROCESS_STRATEGY')


class TestTheStillDoesNotAskWhatRankItIs:
    """Outside `fit` there is one process, so there is nothing to guard.

    `ddp_spawn` starts its workers inside `fit()` and hands them `fit` alone.
    Everything above and after it -- the banner, the paths, `done`, the
    journal entry, the sync -- runs in the one process that called `build()`.

    These assert the ABSENCE of a guard, which is worth pinning precisely
    because the guards were there and worked: a rank check that can never
    fire is not harmless, it tells a reader that `UNSAFE_done` runs on several
    ranks, and the next person maintains it as though that were true.
    """

    def _as_rank(self, monkeypatch, rank):
        for k in ('RANK', 'LOCAL_RANK', 'SLURM_PROCID'):
            monkeypatch.delenv(k, raising=False)
        if rank is not None:
            monkeypatch.setenv('LOCAL_RANK', str(rank))

    @pytest.mark.pinned
    def test_done_is_written_whatever_local_rank_says(self, tmp_path, monkeypatch):
        still = _toy(tmp_path)
        self._as_rank(monkeypatch, 1)
        still.UNSAFE_done(OVERRIDE=True)
        assert os.path.exists(still.path('done', local=True))

    @pytest.mark.pinned
    def test_the_build_is_journalled_whatever_local_rank_says(self, tmp_path, monkeypatch):
        still = _toy(tmp_path)
        self._as_rank(monkeypatch, 3)
        events = []
        monkeypatch.setattr(still, 'write_journal_entry',
                            lambda **kw: events.append(kw.get('event')))
        still.__post_build__()
        assert events == ['build:end']

    @pytest.mark.pinned
    def test_the_sync_runs_whatever_local_rank_says(self, tmp_path, monkeypatch):
        still = _toy(tmp_path)
        self._as_rank(monkeypatch, 2)
        pushed = []
        monkeypatch.setattr(type(still), 'is_local_fs', property(lambda s: False))
        monkeypatch.setattr(still, 'pushtopic', lambda t, *a, **k: pushed.append(t))
        still._sync_to_remote_(reason='finally')
        assert 'ckpts' in pushed

    def test_a_check_run_still_syncs_nothing(self, tmp_path, monkeypatch):
        """The one guard that remains, and it is not about ranks."""
        still = _toy(tmp_path, check_run=True)
        self._as_rank(monkeypatch, 0)
        pushed = []
        monkeypatch.setattr(type(still), 'is_local_fs', property(lambda s: False))
        monkeypatch.setattr(still, 'pushtopic', lambda t, *a, **k: pushed.append(t))
        still._sync_to_remote_(reason='finally')
        assert pushed == []

    def test_the_banner_prints_whatever_local_rank_says(self, tmp_path, monkeypatch, capsys):
        still = _toy(tmp_path)
        self._as_rank(monkeypatch, 1)
        still._print_training_banner_(still.lightning_module, None, str(tmp_path))
        assert 'TRAINING START' in capsys.readouterr().out

    @pytest.mark.pinned
    def test_the_only_rank_check_left_is_in_the_save_path(self):
        """`_save_checkpoint_` runs INSIDE fit, on every worker, and needs the
        split mid-function: save collectively, then upload once."""
        source = inspect.getsource(Still)
        asking = [l.strip() for l in source.splitlines()
                  if 'global_rank' in l and l.strip().startswith('if ')]
        assert asking == ['if trainer.global_rank != 0:']


class TestTheUnreducedScalarWarning:
    """`sync_dist=` cannot reach a direct `logger.experiment.add_*`.

    Those never enter the logging machinery, and on every rank but 0
    `logger.experiment` is Lightning's `_DummyExperiment`, whose methods do
    nothing. So the curve is rank 0's SAMPLE of a quantity computed on N
    devices -- and nothing in the code says so at the call site.
    """

    class _Raw:
        def training_step(self, batch, i):
            self.logger.experiment.add_scalar('train/loss', 1.0, i)
            self.logger.experiment.add_histogram('w', None, i)

    class _Clean:
        def training_step(self, batch, i):
            self.log('train/loss', 1.0, sync_dist=True)

    def _warned(self, still, model, monkeypatch):
        said = []
        monkeypatch.setattr(still.log, 'warning', lambda m, *a: said.append(m % a))
        still._warn_unreduced_scalars_(model)
        return ' '.join(said)

    @pytest.mark.pinned
    def test_it_counts_them_and_says_rank_zero_only(self, tmp_path, monkeypatch):
        still = _toy(tmp_path, devices=['cpu', 'cpu'])
        said = self._warned(still, self._Raw(), monkeypatch)
        assert 'UNREDUCED SCALARS' in said
        assert '2 direct' in said
        assert "RANK 0's VALUE ONLY" in said

    def test_a_module_with_none_says_nothing(self, tmp_path, monkeypatch):
        """Or it is a nag rather than a finding, and gets read past."""
        still = _toy(tmp_path, devices=['cpu', 'cpu'])
        assert self._warned(still, self._Clean(), monkeypatch) == ''

    def test_one_device_says_nothing(self, tmp_path, monkeypatch):
        """Rank 0 is the world there; the distinction does not exist."""
        still = _toy(tmp_path, devices=['cpu'])
        assert self._warned(still, self._Raw(), monkeypatch) == ''

    def test_an_unreadable_module_still_warns(self, tmp_path, monkeypatch):
        """A class `inspect` cannot source is the case where the count is
        unknown -- which is a reason to say so, not to fall silent."""
        still = _toy(tmp_path, devices=['cpu', 'cpu'])
        monkeypatch.setattr(inspect, 'getsource',
                            lambda o: (_ for _ in ()).throw(OSError('no source')))
        said = self._warned(still, self._Raw(), monkeypatch)
        assert 'UNREDUCED SCALARS' in said and 'some direct' in said

    def test_it_never_raises(self, tmp_path):
        """A diagnostic may not be the thing that stops a training run."""
        still = _toy(tmp_path, devices=['cpu', 'cpu'])
        still._warn_unreduced_scalars_(None)


class TestACheckRunHasNoLogger:
    """`fast_dev_run` substitutes a DummyLogger, and it does not survive spawn.

    `DummyLogger._experiment` is a `_DummyExperiment` whose `__getattr__`
    answers everything with a no-op -- including `__getstate__`, which pickle
    therefore calls and gets None from. So it unpickles with an empty dict,
    the `experiment` property raises AttributeError, `DummyLogger.__getattr__`
    catches that and hands back a FUNCTION, and the worker dies on

        AttributeError: 'function' object has no attribute 'add_scalar'

    several minutes in, inside training_step, on a module whose
    `if self.logger is not None` guard did exactly what it was supposed to.

    `logger=False` gives `trainer.logger is None` instead, which is the thing
    every such guard is written against. A check logs nothing either way.
    """

    def test_a_check_run_asks_for_no_logger(self, tmp_path):
        assert _trainer_kwargs(tmp_path, check_run=True)['logger'] is False

    def test_an_ordinary_run_keeps_its_logger(self, tmp_path):
        still = _toy(tmp_path)
        sentinel = object()
        kwargs = still.trainer_kwargs(ckpts_dir='/tmp/x', callbacks=[], tb_logger=sentinel)
        assert kwargs['logger'] is sentinel

    @pytest.mark.pinned
    def test_the_dummy_logger_really_does_break(self):
        """Pinned as a fact about Lightning, not about us: if a release ever
        fixes it, this fails and the workaround above can go."""
        from lightning.pytorch.loggers.logger import DummyLogger
        assert hasattr(DummyLogger().experiment, 'add_scalar')
        revived = pickle.loads(pickle.dumps(DummyLogger()))
        assert not hasattr(revived.experiment, 'add_scalar')

    def test_a_real_tensorboard_logger_survives_spawn(self, tmp_path):
        """The other half: an ordinary run's logger is fine across the
        boundary, so this is a check_run workaround and nothing wider."""
        import lightning as L
        tb = L.pytorch.loggers.TensorBoardLogger(save_dir=str(tmp_path), name='', version='v0')
        _ = tb.experiment
        assert hasattr(pickle.loads(pickle.dumps(tb)).experiment, 'add_text')

    def test_the_cite_callback_declines_a_broken_logger(self, tmp_path):
        """Belt and braces for any other path that hands one over."""
        from lightning.pytorch.loggers.logger import DummyLogger
        still = _toy(tmp_path)
        cb = next(c for c in still.callbacks(ckpts_dir=str(tmp_path))
                  if 'Cite' in type(c).__name__)

        class _T:
            global_rank = 0
            logger = pickle.loads(pickle.dumps(DummyLogger()))
            global_step = 0
        cb.on_train_start(_T(), None)     # must not raise


class TestTheBuildSyncsOnce:
    """One build, one sync of each topic.

    There were two calls: one straight after `UNSAFE_done` on the success
    path, and one in `finally` which runs on every path -- so a run that
    WORKED pushed both topics twice. Nothing is written between the two
    points, so the first only ever repeated what the second does.

    The cost was mostly legibility. Right after moving the whole class to one
    process, the log still showed `Syncing ckpts to remote` twice with no
    reason attached, which reads exactly like the two-rank duplication we had
    just finished removing.
    """

    def _synced(self, still, monkeypatch):
        calls = []
        monkeypatch.setattr(type(still), 'is_local_fs', property(lambda s: False))
        monkeypatch.setattr(still, 'pushtopic', lambda t, *a, **k: calls.append(t))
        still.__build__()
        return calls

    @pytest.mark.pinned
    def test_a_successful_build_pushes_each_topic_once(self, tmp_path, monkeypatch):
        still = ToyStill(datalake=str(tmp_path), tag='toy', num_workers=0,
                         spec=dict(toy_builders(tmp_path), max_epochs=1))
        calls = self._synced(still, monkeypatch)
        assert calls.count('ckpts') == 1, calls
        assert calls.count('logs') == 1, calls

    def test_a_failed_build_still_syncs(self, tmp_path, monkeypatch):
        """`finally` and not after the fit, because this is also the path for
        an exception or a preempted node -- where the checkpoints on local
        disk are worth more than the traceback."""
        still = ToyStill(datalake=str(tmp_path), tag='toy', num_workers=0,
                         spec=dict(toy_builders(tmp_path), max_epochs=1))
        calls = []
        monkeypatch.setattr(type(still), 'is_local_fs', property(lambda s: False))
        monkeypatch.setattr(still, 'pushtopic', lambda t, *a, **k: calls.append(t))
        monkeypatch.setattr(type(still), 'lightning_module',
                            property(lambda s: (_ for _ in ()).throw(RuntimeError('boom'))))
        with pytest.raises(RuntimeError, match='boom'):
            still.__build__()
        assert calls.count('ckpts') == 1, calls

    def test_the_sync_lines_say_which_pass_they_are(self, tmp_path, monkeypatch):
        """`Syncing ckpts to remote` with no reason is unattributable, which
        is how two of them looked like two processes rather than two calls."""
        still = _toy(tmp_path)
        said = []
        monkeypatch.setattr(type(still), 'is_local_fs', property(lambda s: False))
        monkeypatch.setattr(still, 'pushtopic', lambda t, *a, **k: None)
        monkeypatch.setattr(still.log, 'info', lambda m, *a: said.append(m % a))
        still._sync_to_remote_(reason='finally')
        assert any(l.startswith('finally: syncing ckpts') for l in said), said


class TestOneCheckpointPerStep:
    """Two callbacks can land on one (epoch, step). Only one file gets written.

    `ckpt_every_n_steps=2` with an epoch that ends at step 2 fires
    `_StepCheckpoint_` and then `_EpochCheckpoint_`, both naming
    `epoch=000-step=0000002.ckpt`. Observed on a real run: two dumps and two
    ~10GB uploads of a checkpoint that had trained nothing in between, about
    5 of a 20-minute run spent re-sending it.

    Distinct from `_StepCheckpoint_._last_ckpt_step`, which is about several
    MICRO-batches sharing one global_step under accumulation.
    """

    class _Trainer:
        def __init__(self, rank=0):
            self.global_rank = rank
            self.current_epoch, self.global_step = 0, 2
            self.saved = []

        def save_checkpoint(self, path):
            self.saved.append(os.path.basename(path))

    def _still(self, tmp_path, monkeypatch):
        still = ToyStill(datalake=str(tmp_path), tag='toy', num_workers=0,
                         spec=dict(toy_builders(tmp_path), ckpt_every_n_epochs=1,
                                   ckpt_every_n_steps=2))
        monkeypatch.setattr(type(still), 'is_local_fs', property(lambda s: False))
        monkeypatch.setattr(still, 'push', lambda *a, **k: None)
        monkeypatch.setattr(still, 'write_journal_entry', lambda **k: None)
        return still

    @pytest.mark.pinned
    def test_the_second_callback_does_not_rewrite_it(self, tmp_path, monkeypatch):
        still = self._still(tmp_path, monkeypatch)
        cbs = still.callbacks(ckpts_dir=str(tmp_path))
        step_cb = next(c for c in cbs if 'Step' in type(c).__name__)
        epoch_cb = next(c for c in cbs if 'Epoch' in type(c).__name__)
        trainer = self._Trainer()
        step_cb.on_train_batch_end(trainer, None, None, None, 0)
        epoch_cb.on_train_epoch_end(trainer, None)
        assert trainer.saved == ['epoch=000-step=0000002.ckpt']

    def test_a_later_step_is_written(self, tmp_path, monkeypatch):
        """The dedup is per (epoch, step), not a one-checkpoint-ever latch."""
        still = self._still(tmp_path, monkeypatch)
        trainer = self._Trainer()
        still._save_checkpoint_(trainer, 0, 2, ckpts_dir=str(tmp_path))
        still._save_checkpoint_(trainer, 0, 4, ckpts_dir=str(tmp_path))
        assert trainer.saved == ['epoch=000-step=0000002.ckpt',
                                 'epoch=000-step=0000004.ckpt']

    @pytest.mark.pinned
    def test_the_skip_is_rank_uniform(self, tmp_path, monkeypatch):
        """`save_checkpoint` is collective and ends in a barrier, so a dedup
        that fired on some ranks and not others would hang the others. The
        filename is computed from (epoch, step) alone -- no rank in it."""
        still = self._still(tmp_path, monkeypatch)
        rank1 = self._Trainer(rank=1)
        still._save_checkpoint_(rank1, 0, 2, ckpts_dir=str(tmp_path))
        still._save_checkpoint_(rank1, 0, 2, ckpts_dir=str(tmp_path))
        assert rank1.saved == ['epoch=000-step=0000002.ckpt']


class TestClearingLeavesNothingBehind:
    """`UNSAFE_clear().valid()` must be False.

    `valid()` reads the LOCAL `done` before the remote one, so a clear that
    took the remote copy and left local staging behind returned a block that
    reported itself built with nothing behind it. And `build()` skips a valid
    block -- so the rebuild you cleared for never ran, silently.

    The class docstring for UNSAFE_clear already stated the principle:
    "clearing a topic removes its remote copy and leaves local staging behind
    -- so the next `valid` answers from a stale local file and the block
    reports itself built." It was applied to `ckpts` and `logs`, and not to
    the one topic `valid()` actually reads.
    """

    def _built(self, tmp_path):
        """A still whose staging is a DIFFERENT directory from its storage.

        `Datablock.__init__` sets `self.local = self.datalake` whenever storage is
        already local, so staging IS storage there and the base clear takes
        both -- which is why a toy built the obvious way reported everything
        fine, and why this one needs a non-local protocol to be a test of
        anything.
        """
        still = ToyStill(datalake='memory://lake', tag='toy', num_workers=0,
                         local=str(tmp_path / 'staging'),
                         spec=dict(toy_builders(tmp_path), max_epochs=1))
        still.UNSAFE_done(OVERRIDE=True)
        assert still.path('done', local=True) != still.path('done')
        assert still.valid()
        return still

    @pytest.mark.pinned
    def test_clearing_everything_makes_it_invalid(self, tmp_path):
        still = self._built(tmp_path)
        still.UNSAFE_clear(OVERRIDE=True)
        assert not still.valid()

    @pytest.mark.pinned
    def test_clearing_ckpts_makes_it_invalid_through_the_coupling(self, tmp_path):
        """`ckpts` drags `done` with it, and that has to reach local too."""
        still = self._built(tmp_path)
        still.UNSAFE_clear('ckpts', OVERRIDE=True)
        assert not still.valid()

    def test_clearing_done_alone_makes_it_invalid(self, tmp_path):
        still = self._built(tmp_path)
        still.UNSAFE_clear('done', OVERRIDE=True)
        assert not still.valid()

    def test_the_local_file_is_actually_gone(self, tmp_path):
        """Not merely invisible to valid() -- gone, so nothing later finds it."""
        still = self._built(tmp_path)
        local_done = still.path('done', local=True)
        assert os.path.exists(local_done)
        still.UNSAFE_clear(OVERRIDE=True)
        assert not os.path.exists(local_done)

    def test_clearing_logs_alone_leaves_done_alone(self, tmp_path):
        """The coupling is one-directional: only `ckpts` drags `done`."""
        still = self._built(tmp_path)
        still.UNSAFE_clear('logs', OVERRIDE=True)
        assert still.valid()


def test_a_runs_logs_are_linked_by_anchor_and_key(tmp_path):
    """TensorBoard sees `<root>/<anchor>/<key>`: the class's name, not `version=N/<hash>` alone."""
    base = make_still(tmp_path)
    still = ToyStill(datalake=str(tmp_path), tag='toy', spec=base.spec, num_workers=0,
                     tensorlogs_root=str(tmp_path / 'tb'))
    still.linklogs()
    link = tmp_path / 'tb' / still.anchor / still.key
    assert link.is_symlink() and still.anchor.endswith('ToyStill')
