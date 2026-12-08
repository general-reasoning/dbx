"""Tests for the `dbx.datatables.Datatablet` / `dbx.datatables.Datatable`
scaffolding.

Covers TOPICS synthesis from SLICETOPIC entries, where a tablet's shards land relative to
its table, the all-or-nothing validity rule, the merged per-slice index and its
ordering, and the two ways a built table reads back (`data` and `dataset`).
"""
import json
import os

os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

# torch and mosaicml-streaming are optional extras, and dbx.datastreams needs
# both at import time. importorskip skips this module when either is absent,
# rather than failing collection -- which takes the entire suite down before
# any test runs. Install them and these run as normal.
pytest.importorskip("torch", reason="torch is an optional dependency")
pytest.importorskip("streaming", reason="mosaicml-streaming is an optional dependency")

from dbx.datatables import DATADIR, DATASLICE, DIRTOPIC, SLICETOPIC, Datatablet, Datatable
from dbx.dataparts import DatatablePartition
from dbx.datastreams import (
    ZipIterableStreamingDatasets,
    ZipStreamingDataset,
)


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


# ---------------------------------------------------------------------------
# A minimal tablet/table pair
# ---------------------------------------------------------------------------

class LetterTablet(Datatablet):
    """Writes `n` items into two lockstep slices, plus a non-slice topic."""

    VERSION = 1
    TOPICS = {'numbers': SLICETOPIC, 'letters': SLICETOPIC, 'note': 'note.txt'}

    @dataclass
    class VAR(Datatablet.VAR):
        n: int = 3
        base: int = 0
        fail: bool = False

    COLUMNS = {
        'numbers': {'idx': 'int', 'square': 'int'},
        'letters': {'idx': 'int', 'label': 'str'},
    }

    def __build__(self, stage=None):
        with self.slice_writers(self.COLUMNS, stage=stage) as writers:
            for i in range(self.var.n):
                k = self.var.base + i
                writers['numbers'].write({'idx': k, 'square': k * k})
                writers['letters'].write({'idx': k, 'label': f"lbl{k}"})
                if self.var.fail and i == self.var.n - 1:
                    raise RuntimeError("boom")
        with self.fs.open(self.path('note', ensure_dirpath=True), 'w') as f:
            f.write(f"tablet note")

    def __stats__(self, slice_name):
        cols = self.data(slice_name)[slice_name]
        return {'n_samples': len(next(iter(cols.values())))}


class LetterTable(Datatable):
    VERSION = 1
    TABLET = LetterTablet

    @dataclass
    class VAR(Datatable.VAR):
        n_tablets_: int = 3
        per_tablet: int = 3
        fail: bool = False

    @property
    def n_tablets(self):
        return self.var.n_tablets_

    def __tablet__(self, idx):
        return super().__tablet__(idx, n=self.var.per_tablet,
                               base=idx * self.var.per_tablet, fail=self.var.fail)

    def __stats__(self, slice_name):
        per_tablet = [self.tablet(i).stats(slice_name) for i in range(self.n_tablets)]
        return {'n_samples': sum(s['n_samples'] for s in per_tablet)}


@pytest.fixture
def table(tmp_path):
    return LetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=3, per_tablet=3))


@pytest.fixture
def built_table(table):
    table.build()
    return table


# ---------------------------------------------------------------------------
# TOPICS synthesis
# ---------------------------------------------------------------------------

class TestTopicsFromSlices:

    def test_tablet_data_group_is_synthesized(self):
        assert LetterTablet.TOPICS['numbers'] == SLICETOPIC
        assert LetterTablet.TOPICS['letters'] == SLICETOPIC

    def test_declared_topics_are_kept(self):
        assert LetterTablet.TOPICS['note'] == 'note.txt'

    def test_table_slices_equal_tablet_slices(self, tmp_path):
        """Table slices come from TABLET, not from table's own TOPICS."""
        table = LetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=3, per_tablet=3))
        assert table.slices() == LetterTablet(datalake=str(tmp_path)).slices()
        assert 'numbers' not in LetterTable.TOPICS

    def test_table_keeps_its_inherited_topics(self):
        # Datatable's own is `done` alone: its tablets' validity is its roll's, not a topic's.
        assert 'tab_paths' not in LetterTable.TOPICS
        assert LetterTable.TOPICS['done'].filename == 'done'
        assert 'tabs' not in LetterTable.TOPICS

    def test_docstring_example_subclass_extends_topics_and_slices(self, tmp_path):
        """The Datatablet docstring's DebuggableFrameTablet example."""
        class Debuggable(LetterTablet):
            TOPICS = {'debug': {'plots': DIRTOPIC}, 'depth': SLICETOPIC}

        assert Debuggable.TOPICS['debug'] == {'plots': DIRTOPIC}
        assert 'depth' in Debuggable(datalake=str(tmp_path)).slices()

    def test_topics_do_not_accumulate_down_the_hierarchy(self):
        """A subclass declaring TOPICS does not accumulate parent TOPICS unless explicitly specified."""
        class BaseTablet(Datatablet):
            TOPICS = {'samples': SLICETOPIC, 'meta': 'meta.json'}

        class SubTablet(BaseTablet):
            TOPICS = {'report': 'report.json'}

        class ExplicitSubTablet(BaseTablet):
            TOPICS = {'report': 'report.json', **BaseTablet.TOPICS}

        assert SubTablet.TOPICS == {'report': 'report.json'}
        assert ExplicitSubTablet.TOPICS == {'report': 'report.json', 'samples': SLICETOPIC, 'meta': 'meta.json'}

    def test_slice_topics_are_not_in_table_topics(self):
        """Slice topics belong to the tablet; they must not appear in the table's TOPICS."""
        assert 'numbers' not in LetterTable.TOPICS
        assert 'letters' not in LetterTable.TOPICS

    def test_slices_are_in_the_signature_of_a_table_spelled_the_older_way(self, tmp_path):
        """The sentinel era added the TABLET's slices to a table's own identity."""
        class SentinelLetterTable(LetterTable):
            TOPICS = {'tab_paths': DIRTOPIC, 'done': 'done'}

        table = SentinelLetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=3, per_tablet=3))
        assert 'topic:numbers=SLICETOPIC' in table.typestr()
        assert 'topic:letters=SLICETOPIC' in table.typestr()

    def test_a_marker_spelled_table_carries_only_its_own_topics(self, table):
        assert 'topic:numbers' not in table.typestr()

    def test_renaming_a_slice_rekeys_a_table_spelled_the_older_way(self, tmp_path):
        class GlyphTablet(LetterTablet):
            TOPICS = {'numbers': SLICETOPIC, 'glyphs': SLICETOPIC}

        class SentinelLetterTable(LetterTable):
            TOPICS = {'tab_paths': DIRTOPIC, 'done': 'done'}

        class GlyphTable(SentinelLetterTable):
            TABLET = GlyphTablet

        assert 'glyphs' not in GlyphTable.TOPICS
        a = SentinelLetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=3, per_tablet=3))
        b = GlyphTable(datalake=str(tmp_path), spec=dict(n_tablets_=3, per_tablet=3))
        assert 'glyphs' in b.slices()
        assert a.hash != b.hash

    def test_unknown_slice_is_rejected(self, table):
        with pytest.raises(KeyError, match='unknown slice'):
            table.dataset('nope')
            table.dataset('nope')


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------

class TestPlacement:

    def test_tablet_slices_live_under_tablet_anchorkeypath(self, table):
        tablet = table.tablet(0)
        assert tablet.path('numbers').startswith(tablet.anchorkeypath)

    def test_non_slice_topics_stay_under_the_tablets_own_key(self, table):
        tablet = table.tablet(0)
        assert tablet.path('note').startswith(tablet.anchorkeypath)

    def test_a_tablet_without_a_table_can_address_its_slices_and_topics(self, tmp_path):
        lone = LetterTablet(datalake=str(tmp_path), spec=dict(n=2))
        assert lone.path('note') == os.path.join(
            lone.anchorkeypath, 'note', 'note.txt',
        )
        assert lone.path('numbers').startswith(lone.anchorkeypath)


# ---------------------------------------------------------------------------
# Building and validity
# ---------------------------------------------------------------------------

class TestBuild:

    def test_table_is_invalid_before_build(self, table):
        assert table.valid() is False

    def test_table_is_valid_after_build(self, built_table):
        assert built_table.valid() is True

    def test_every_tablet_is_valid(self, built_table):
        assert all(built_table.tablet(i).valid() for i in range(built_table.n_tablets))

    def test_rebuild_is_a_no_op(self, built_table):
        before = json.loads(open(built_table.tablet(0).slice_index_path('numbers')).read())
        built_table.build()
        after = json.loads(open(built_table.tablet(0).slice_index_path('numbers')).read())
        assert before == after

    def test_staged_build_lands_the_same_data(self, tmp_path):
        """`stage=True` is the remote-storage path; on local storage it must
        produce the same results as writing in place."""
        direct = LetterTable(datalake=str(tmp_path / 'direct'), spec=dict(n_tablets_=1))
        staged = LetterTable(datalake=str(tmp_path / 'staged'), spec=dict(n_tablets_=1))
        direct.tablet(0).build(stage=False)
        staged.tablet(0).build(stage=True)
        assert staged.tablet(0).valid()
        assert staged.tablet(0).data('letters') == direct.tablet(0).data('letters')

    def test_staged_upload_sends_the_index_last(self, tmp_path, monkeypatch):
        """valid_slice() reads a non-empty index.json as "built", so an upload
        interrupted partway must not have landed the index before the shards
        it names."""
        tablet = LetterTablet(datalake=str(tmp_path), spec=dict(n=3, base=0))

        uploaded = []
        original = type(tablet.fs).put_file

        def recording_put_file(self, src, dest, **kwargs):
            uploaded.append(os.path.basename(dest))
            return original(self, src, dest, **kwargs)

        monkeypatch.setattr(type(tablet.fs), 'put_file', recording_put_file)
        tablet.build(stage=True)

        assert uploaded.count('index.json') == len(tablet.slices())
        runs, current = [], []
        for name in uploaded:
            current.append(name)
            if name == 'index.json':
                runs.append(current)
                current = []
        assert not current, f"files uploaded after the last index: {current}"
        for run in runs:                       # one run per slice
            assert run[-1] == 'index.json'
            assert len(run) > 1, "a slice uploaded its index and no shards"

    def test_a_failed_build_leaves_the_tablet_invalid(self, tmp_path):
        broken = LetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=1, fail=True))
        tablet = broken.tablet(0)
        with pytest.raises(RuntimeError, match='boom'):
            tablet.build()
        assert tablet.valid() is False
        assert tablet.validtopic('numbers') is False

    def test_an_empty_slice_is_valid(self, tmp_path):
        """`MDSWriter.finish()` writes an index.json even when nothing was
        written through it; presence of index.json counts as built and valid."""
        empty = LetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=1, per_tablet=0))
        tablet = empty.tablet(0)
        tablet.build()
        assert os.path.exists(tablet.slice_index_path('numbers'))


# ---------------------------------------------------------------------------
# The merged per-slice index
# ---------------------------------------------------------------------------

class TestTabletIndexes:

    def test_one_index_per_tablet_and_slice(self, built_table):
        for idx in range(built_table.n_tablets):
            tablet = built_table.tablet(idx)
            for name in built_table.slices():
                assert os.path.exists(tablet.slice_index_path(name))


# ---------------------------------------------------------------------------
# Reading: data / dataset / stats
# ---------------------------------------------------------------------------

class TestRead:

    def test_tablet_data_returns_its_own_samples(self, built_table):
        assert built_table.tablet(1).data('letters')['letters']['label'] == \
            ['lbl3', 'lbl4', 'lbl5']

    def test_table_data_concatenates_the_tablets(self, built_table):
        assert built_table.data('numbers')['numbers']['idx'] == list(range(9))

    def test_a_sample_is_the_same_rows_of_every_slice(self, built_table):
        got = built_table.data('numbers', 'letters', sample_fraction=0.5, sample_seed=3)
        idx = got['numbers']['idx']
        assert len(idx) == 4 and idx == sorted(idx) and set(idx) <= set(range(9))
        assert got['numbers']['square'] == [k * k for k in idx]
        assert got['letters']['label'] == [f"lbl{k}" for k in idx], "a row's slices stay together"
        assert built_table.data('numbers', sample_fraction=0.5, sample_seed=3)['numbers']['idx'] == idx, "the same seed, the same rows"

    def test_a_whole_sample_is_every_row(self, built_table):
        assert built_table.data('numbers', sample_fraction=1.0)['numbers']['idx'] == list(range(9))

    def test_sample_rows(self):
        from dbx.datatables import sample_rows
        assert list(sample_rows(9, 0.5, seed=3)) == list(sample_rows(9, 0.5, seed=3))
        assert len(sample_rows(1000, 0.01)) == 10 and len(sample_rows(5, 0.01)) == 1 and len(sample_rows(0, 0.5)) == 0
        with pytest.raises(ValueError):
            sample_rows(9, 0)

    def test_data_is_keyed_by_slice_even_for_one_slice(self, built_table):
        """No special case: one slice is a mapping like any other count, so a
        consumer never has to ask which shape it was handed."""
        one = built_table.data('numbers')
        assert set(one) == {'numbers'}
        assert set(one['numbers']) == {'idx', 'square'}

    def test_data_mirrors_a_dataset_row(self, built_table):
        """data() keys exactly as dataset() keys one row, with every row's
        value stacked at the leaf."""
        data = built_table.data()
        row = built_table.dataset()[3]
        assert set(data) == set(row)
        for slice_name in row:
            assert set(data[slice_name]) == set(row[slice_name])
            for col, value in row[slice_name].items():
                assert data[slice_name][col][3] == value

    def test_data_can_key_by_pair(self, built_table):
        flat = built_table.data(nested=False)
        assert flat[('numbers', 'idx')] == list(range(9))

    def test_data_with_no_slice_returns_every_slice(self, built_table):
        data = built_table.data()
        assert set(data) == set(built_table.slices())
        assert len(data['numbers']['idx']) == 9

    def test_read_addresses_a_slice(self, built_table):
        assert built_table.read('letters') == built_table.data('letters')

    def test_dataset_zips_every_slice(self, built_table):
        ds = built_table.dataset()
        assert len(ds) == 9
        assert ds[0] == {'numbers': {'idx': 0, 'square': 0},
                         'letters': {'idx': 0, 'label': 'lbl0'}}

    def test_a_column_two_slices_share_survives_in_both(self, built_table):
        """'idx' is written to both slices.  The flat merge could keep only
        one of them; keying by slice keeps both, and makes them comparable."""
        row = built_table.dataset()[4]
        assert row['numbers']['idx'] == 4
        assert row['letters']['idx'] == 4

    def test_dataset_is_index_aligned(self, built_table):
        ds = built_table.dataset()
        for i in range(len(ds)):
            sample = ds[i]
            idx = sample['numbers']['idx']
            assert sample['numbers']['square'] == idx ** 2
            assert sample['letters']['label'] == f"lbl{idx}"

    def test_dataset_opens_only_the_named_slices(self, built_table):
        ds = built_table.dataset('letters')
        assert set(ds[0]) == {'letters'}
        assert set(ds[0]['letters']) == {'idx', 'label'}

    def test_tablet_dataset_covers_only_that_tablet(self, built_table):
        ds = built_table.tablet(2).dataset()
        assert len(ds) == 3
        assert [ds[i]['numbers']['idx'] for i in range(3)] == [6, 7, 8]

    def test_stats_per_slice(self, built_table):
        assert built_table.stats('numbers') == {'n_samples': 9}
        assert built_table.tablet(0).stats('letters') == {'n_samples': 3}

    def test_stats_with_no_slice_returns_every_slice(self, built_table):
        assert built_table.stats() == {'numbers': {'n_samples': 9},
                                      'letters': {'n_samples': 9}}


# ---------------------------------------------------------------------------
# dataset(mode=...)
# ---------------------------------------------------------------------------

class TestDatasetMode:

    def test_map_mode_is_the_default(self, built_table):
        assert isinstance(built_table.dataset(), ZipStreamingDataset)

    def test_iter_mode_gives_the_iterable_zip(self, built_table):
        ds = built_table.dataset(mode='iter', batch_size=3)
        assert isinstance(ds, ZipIterableStreamingDatasets)

    def test_iter_mode_yields_what_map_mode_indexes(self, built_table):
        mapped = built_table.dataset()
        expected = [mapped[i] for i in range(len(mapped))]
        assert list(built_table.dataset(mode='iter', batch_size=3)) == expected

    def test_iter_mode_respects_projection(self, built_table):
        ds = built_table.dataset(('numbers', 'idx'), 'letters', mode='iter', batch_size=3)
        row = next(iter(ds))
        assert set(row) == {'numbers', 'letters'}
        assert set(row['numbers']) == {'idx'}

    def test_iter_mode_demands_a_batch_size(self, built_table):
        """StreamingDataset only complains on the first batch, from inside a
        worker; dataset() asks where the mode was chosen."""
        with pytest.raises(ValueError, match='batch_size'):
            built_table.dataset(mode='iter')

    def test_map_mode_needs_no_batch_size(self, built_table):
        assert len(built_table.dataset()) == 9

    def test_unknown_mode_is_rejected(self, built_table):
        with pytest.raises(ValueError, match="'map' or 'iter'"):
            built_table.dataset(mode='streaming')


# ---------------------------------------------------------------------------
# flush_every: shard boundaries that coincide across slices
# ---------------------------------------------------------------------------

class SizedTablet(Datatablet):
    """Two slices whose samples differ wildly in size, so that a byte-driven
    shard boundary in one lands nowhere near the other's."""

    VERSION = 1
    TOPICS = {'small': SLICETOPIC, 'big': SLICETOPIC}

    @dataclass
    class VAR(Datatablet.VAR):
        n: int = 24
        width: int = 400
        flush_every: int = None
        size_limit: int = None
        skew: bool = False

    COLUMNS = {'small': {'idx': 'int'},
               'big': {'idx': 'int', 'payload': 'str'}}

    def __build__(self):
        with self.slice_writers(self.COLUMNS,
                                flush_every=self.var.flush_every,
                                size_limit=self.var.size_limit) as writers:
            for i in range(self.var.n):
                writers['small'].write({'idx': i})
                writers['big'].write({'idx': i, 'payload': 'x' * self.var.width})
            if self.var.skew:
                writers['big'].write({'idx': -1, 'payload': 'extra'})


class SizedTable(Datatable):
    VERSION = 1
    TABLET = SizedTablet

    @dataclass
    class VAR(Datatable.VAR):
        n: int = 24
        width: int = 400
        flush_every: int = None
        size_limit: int = None
        skew: bool = False

    @property
    def n_tablets(self):
        return 1

    def __tablet__(self, idx):
        return super().__tablet__(
            idx, n=self.var.n, width=self.var.width,
            flush_every=self.var.flush_every, size_limit=self.var.size_limit,
            skew=self.var.skew,
        )


def sized(tmp_path, **spec):
    table = SizedTable(datalake=str(tmp_path), spec=spec)
    table.build()
    return table


class TestFlushEvery:

    def test_byte_budget_alone_shards_the_slices_differently(self, tmp_path):
        """The problem flush_every exists to solve: sized by bytes, a slice
        of 4-byte ints and a slice of 400-byte strings break apart at
        completely different sample counts."""
        table = sized(tmp_path, size_limit=4096)
        assert table.shard_sizes('small') != table.shard_sizes('big')

    def test_flush_every_makes_the_boundaries_coincide(self, tmp_path):
        table = sized(tmp_path, flush_every=8)
        assert table.shard_sizes('small') == table.shard_sizes('big') == [8, 8, 8]

    def test_trailing_partial_shard_is_kept(self, tmp_path):
        """A count that is not a multiple of flush_every leaves a short last
        shard -- in both slices, at the same place."""
        table = sized(tmp_path, n=20, flush_every=8)
        assert table.shard_sizes('small') == table.shard_sizes('big') == [8, 8, 4]

    def test_exact_multiple_leaves_no_empty_shard(self, tmp_path):
        """finish() flushes only what is pending, so a sample count that is
        an exact multiple must not append a zero-sample shard."""
        table = sized(tmp_path, n=16, flush_every=8)
        assert table.shard_sizes('big') == [8, 8]

    def test_the_data_still_reads_back_whole(self, tmp_path):
        table = sized(tmp_path, flush_every=8)
        assert table.data('small')['small']['idx'] == list(range(24))
        assert len(table.dataset()) == 24

    def test_size_limit_firing_first_is_an_error(self, tmp_path):
        """flush_every does not override size_limit -- whichever comes first
        ends the shard -- so a size_limit that fires first would silently
        undo the alignment."""
        with pytest.raises(ValueError, match='size_limit'):
            sized(tmp_path, flush_every=64, size_limit=4096)

    def test_slices_written_out_of_lockstep_are_rejected(self, tmp_path):
        with pytest.raises(ValueError, match='lockstep'):
            sized(tmp_path, flush_every=8, skew=True)

    def test_non_positive_flush_every_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match='flush_every must be positive'):
            sized(tmp_path, flush_every=0)

    def test_aligned_slices_may_be_zipped_with_shuffle(self, tmp_path):
        """The point of the whole exercise: identically-sharded slices pass
        the iterator-mode alignment check with shuffling on."""
        table = sized(tmp_path, flush_every=8)
        ds = table.dataset(mode='iter', batch_size=4, shuffle=True,
                           shuffle_seed=17)
        assert isinstance(ds, ZipIterableStreamingDatasets)

    def test_a_shuffled_zip_stays_aligned(self, tmp_path):
        """Shuffled and still paired: 'big' carries idx too, so a mispairing
        shows up as the two slices' idx disagreeing."""
        table = sized(tmp_path, flush_every=8)
        ds = table.dataset(('small', 'idx'), ('big', 'idx'), mode='iter', batch_size=4, shuffle=True,
                           shuffle_seed=17, shared={'idx'}, validate_shared=True)
        seen = [s['small']['idx'] for s in ds]
        assert sorted(seen) == list(range(24))
        assert seen != list(range(24)), "shuffle=True did not shuffle"

    def test_differently_sharded_slices_are_refused_a_shuffled_zip(self, tmp_path):
        table = sized(tmp_path, size_limit=4096)
        with pytest.raises(ValueError, match='shard boundaries'):
            table.dataset(mode='iter', batch_size=4, shuffle=True,
                          shuffle_seed=17)


# ---------------------------------------------------------------------------
# Unimplemented hooks name themselves
# ---------------------------------------------------------------------------

class TestScaffoldingErrors:

    LONE = dict()

    def test_build_names_the_slices_to_write(self, tmp_path):
        class Bare(Datatablet):
            TOPICS = {'a': SLICETOPIC, 'b': SLICETOPIC}

        # __build__ directly, not build(): build() journals first, and
        # journaling resolves every topic path.
        # The hook's own message is what is under test.
        with pytest.raises(NotImplementedError, match="'a', 'b'"):
            Bare(datalake=str(tmp_path), spec=dict(self.LONE)).__build__()

    def test_missing_tablet_class(self, tmp_path):
        class NoTablet(Datatable):
            TOPICS = {'a': DATASLICE, **Datatable.TOPICS}

            @property
            def n_tablets(self):
                return 1

        with pytest.raises(NotImplementedError, match='TAB'):
            NoTablet(datalake=str(tmp_path)).build()

    def test_missing_n_tablets(self, tmp_path):
        class NoCount(Datatable):
            TABLET = LetterTablet

        with pytest.raises(NotImplementedError, match='n_tablets'):
            NoCount(datalake=str(tmp_path)).build()

    def test_slice_writers_requires_every_slice(self, tmp_path):
        class Partial(Datatablet):
            TOPICS = {'a': SLICETOPIC, 'b': SLICETOPIC}

            def __build__(self):
                with self.slice_writers({'a': {'x': 'int'}}):
                    pass

        with pytest.raises(ValueError, match=r"slice\(s\) \['b'\]"):
            Partial(datalake=str(tmp_path), spec=dict(self.LONE)).__build__()


# ---------------------------------------------------------------------------
# Cache root
# ---------------------------------------------------------------------------

class TestCache:

    def test_cacheroot_defaults_under_local(self, table, monkeypatch):
        monkeypatch.delenv('DBX_CACHE', raising=False)
        assert table.cacheroot == os.path.join(table.localroot, 'cache')

    def test_cacheroot_is_dbx_cache_when_set(self, table, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_CACHE', str(tmp_path / 'dbxcache'))
        assert table.cacheroot == str(tmp_path / 'dbxcache')
        assert table.tablet(0).cacheroot == str(tmp_path / 'dbxcache')

    def test_an_explicit_cache_beats_dbx_cache(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_CACHE', str(tmp_path / 'dbxcache'))
        explicit = LetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=1),
                               cache=str(tmp_path / 'scratch'))
        assert explicit.cacheroot == str(tmp_path / 'scratch')

    def test_cacheroot_honours_an_explicit_cache(self, tmp_path):
        explicit = LetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=1),
                               cache=str(tmp_path / 'scratch'))
        assert explicit.cacheroot == str(tmp_path / 'scratch')

    def test_tablets_inherit_the_tables_cache(self, tmp_path):
        explicit = LetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=1),
                               cache=str(tmp_path / 'scratch'))
        assert explicit.tablet(0).cacheroot == str(tmp_path / 'scratch')

    def test_an_unset_cache_stays_unset_in_the_handle(self, table):
        """cacheroot resolves lazily, so no machine's absolute path is baked
        into the datablock's handle or journal."""
        assert getattr(table, 'cache', None) is None
        assert table.cacheroot not in table.quote()


# ---------------------------------------------------------------------------
# Placement is the tablet's own key
# ---------------------------------------------------------------------------

class TestTabletKey:

    def test_slice_dir_and_own_topics_share_the_key(self, table):
        tablet = table.tablet(0)
        assert tablet.path('numbers').startswith(tablet.anchorkeypath)
        assert tablet.anchorkeypath.endswith(tablet.key)


# ---------------------------------------------------------------------------
# datastream(): one slice, unzipped
# ---------------------------------------------------------------------------

class TestDatastream:

    def test_datastream_returns_one_unzipped_slice(self, built_table):
        ds = built_table.datastream('letters')
        assert len(ds) == 9
        assert set(ds[0]) >= {'idx', 'label'}
        assert 'square' not in ds[0]

    def test_dataset_is_the_zip_of_datastreams(self, built_table):
        zipped = built_table.dataset()
        assert len(zipped.datasets) == len(built_table.slices())
        assert len(zipped) == len(built_table.datastream('numbers'))

    def test_datastream_rejects_an_unknown_slice(self, built_table):
        with pytest.raises(KeyError, match='unknown slice'):
            built_table.datastream('nope')


# ---------------------------------------------------------------------------
# Zip policy: projection, shared keys, conflicts
# ---------------------------------------------------------------------------

class TestZipPolicy:

    def test_columns_project_a_slice(self, built_table):
        ds = built_table.dataset(('numbers', 'square'), 'letters')
        assert ds[0] == {'numbers': {'square': 0},
                         'letters': {'idx': 0, 'label': 'lbl0'}}

    def test_combined_slice_columns(self, built_table):
        ds1 = built_table.dataset(("numbers", ["square", "idx"]))
        ds2 = built_table.dataset(("numbers", "square"), ("numbers", "idx"))
        assert set(ds1[0]['numbers']) == set(ds2[0]['numbers']) == {'square', 'idx'}

        ds3 = built_table.dataset(("numbers", "square"), "letters")
        assert 'square' in ds3[0]['numbers'] and 'label' in ds3[0]['letters']

    def test_columns_reject_an_unopened_slice(self, built_table):
        with pytest.raises(KeyError, match='unknown slice'):
            built_table.dataset(('invalid_slice', 'square'))

    def test_shared_keys_are_validated(self, built_table):
        """'idx' is written to both slices in lockstep, so it must agree.

        Still meaningful with no merge left to police: it checks alignment,
        and keying by slice gives it strictly more to check, because both
        copies of 'idx' are now kept rather than one overwriting the other.
        """
        ds = built_table.dataset(shared={'idx'}, validate_shared=True)
        assert [ds[i]['numbers']['idx'] for i in range(len(ds))] == list(range(9))

    def test_a_misaligned_shared_key_is_caught(self, built_table):
        """The check fires on disagreement, not on mere co-occurrence."""
        from dbx.datastreams import ZipStreamingDataset

        class D(list):
            def __getitem__(self, i):
                return list.__getitem__(self, i)

        a, b = D([{'idx': 0}]), D([{'idx': 9}])
        zipped = ZipStreamingDataset(a, b, names=['a', 'b'],
                                     shared={'idx'}, validate_shared=True)
        with pytest.raises(ValueError, match='not aligned'):
            zipped[0]

    def test_two_slices_may_both_carry_a_column(self, built_table):
        """What replaced on_conflict: nothing is dropped, so nothing has to
        decide which copy wins."""
        ds = built_table.dataset()
        assert ds[0]['numbers'] == {'idx': 0, 'square': 0}
        assert ds[0]['letters'] == {'idx': 0, 'label': 'lbl0'}


# ---------------------------------------------------------------------------
# Topics besides the slices
# ---------------------------------------------------------------------------

class NestedTablet(LetterTablet):
    """A tablet with a file topic and a nested topic group besides its slices."""

    TOPICS = {'note': 'note.txt', 'debug': {'plots': DIRTOPIC, 'log': 'run.log'}, **LetterTablet.TOPICS}


class NestedTable(LetterTable):
    TABLET = NestedTablet


class TestExtraTopics:
    """Anything in TOPICS that is not a slice is an ordinary Datablock topic."""

    def _table(self, tmp_path):
        return NestedTable(datalake=str(tmp_path), spec=dict(n_tablets_=1))

    def test_extra_topics_merge_with_the_synthesized_data_group(self):
        assert NestedTablet.TOPICS == {
            'numbers': SLICETOPIC,
            'letters': SLICETOPIC,
            'note': 'note.txt',
            'debug': {'plots': DIRTOPIC, 'log': 'run.log'},
        }

    def test_nested_extra_groups_are_addressable(self, tmp_path):
        tablet = self._table(tmp_path).tablet(0)
        assert tablet.path('debug', 'log') == os.path.join(
            tablet.anchorkeypath, 'debug', 'log', 'run.log',
        )
        assert set(tablet.path('debug')) == {'plots', 'log'}

    def test_extra_topics_stay_under_the_tablets_own_key(self, tmp_path):
        table = self._table(tmp_path)
        tablet = table.tablet(0)
        assert tablet.path('debug', 'log').startswith(tablet.anchorkeypath)
        assert tablet.path('numbers').startswith(tablet.anchorkeypath)

    def test_extra_topics_are_in_the_signature(self, tmp_path):
        tablet = self._table(tmp_path).tablet(0)
        assert 'topic:debug/log=run.log' in tablet.typestr()
        assert ('debug', 'log') in tablet.leaftopics()

    def test_extra_topics_count_towards_validity(self, tmp_path):
        """A tablet whose slices landed but whose extra topic did not is unbuilt."""
        table = self._table(tmp_path)
        tablet = table.tablet(0)
        tablet.build()                              # LetterTablet.__build__ writes 'note'
        assert tablet.validtopic('numbers') is True
        assert tablet.validtopic('debug') is False  # nothing writes it
        assert tablet.valid() is False

    def test_read_defers_extra_topics_to_the_subclass(self, tmp_path):
        tablet = self._table(tmp_path).tablet(0)
        with pytest.raises(NotImplementedError, match='note'):
            tablet.read('note')


# ---------------------------------------------------------------------------
# Datablock-shuffled sampling
# ---------------------------------------------------------------------------

class TestChunkShuffleSampler:

    def test_covers_every_index_exactly_once(self):
        from dbx.datastreams import ChunkShuffleSampler
        s = ChunkShuffleSampler(n=100, chunk_size=8, seed=1)
        assert sorted(s) == list(range(100))
        assert len(s) == 100

    def test_working_set_stays_within_a_chunk(self):
        """The whole point: consecutive draws stay near each other, so a
        shard cache can help.  A global shuffle would not."""
        from dbx.datastreams import ChunkShuffleSampler
        chunk_size = 16
        order = list(ChunkShuffleSampler(n=320, chunk_size=chunk_size, seed=7))
        for start in range(0, len(order), chunk_size):
            chunk = order[start:start + chunk_size]
            assert max(chunk) - min(chunk) < chunk_size, chunk

    def test_order_is_not_the_identity(self):
        from dbx.datastreams import ChunkShuffleSampler
        order = list(ChunkShuffleSampler(n=256, chunk_size=8, seed=3))
        assert order != list(range(256))

    def test_reproducible_for_a_seed(self):
        from dbx.datastreams import ChunkShuffleSampler
        a = list(ChunkShuffleSampler(n=64, chunk_size=8, seed=5))
        b = list(ChunkShuffleSampler(n=64, chunk_size=8, seed=5))
        c = list(ChunkShuffleSampler(n=64, chunk_size=8, seed=6))
        assert a == b and a != c

    def test_set_epoch_reshuffles(self):
        from dbx.datastreams import ChunkShuffleSampler
        s = ChunkShuffleSampler(n=64, chunk_size=8, seed=5)
        first = list(s)
        s.set_epoch(1)
        assert list(s) != first

    def test_fixed_epoch_ignores_set_epoch(self):
        """A validation sampler must score the same subset every epoch."""
        from dbx.datastreams import ChunkShuffleSampler
        s = ChunkShuffleSampler(n=64, chunk_size=8, seed=5, fixed_epoch=True)
        first = list(s)
        s.set_epoch(3)
        assert list(s) == first

    def test_ragged_tail_chunk(self):
        from dbx.datastreams import ChunkShuffleSampler
        assert sorted(ChunkShuffleSampler(n=10, chunk_size=4, seed=0)) == list(range(10))

    def test_resume_state_skips_what_was_consumed(self):
        from dbx.datastreams import ChunkShuffleSampler
        s = ChunkShuffleSampler(n=64, chunk_size=8, seed=2)
        it = iter(s)
        consumed = [next(it) for _ in range(20)]
        state = s.state_dict()
        assert state['consumed'] == 20

        resumed = ChunkShuffleSampler(n=64, chunk_size=8, seed=2)
        resumed.load_state_dict(state)
        rest = list(resumed)
        assert len(rest) == 44
        assert consumed + rest == list(ChunkShuffleSampler(n=64, chunk_size=8, seed=2))

    def test_rejects_bad_chunk_size(self):
        from dbx.datastreams import ChunkShuffleSampler
        with pytest.raises(ValueError, match='chunk_size'):
            ChunkShuffleSampler(n=10, chunk_size=0)


class TestTableSampler:

    def test_shard_sizes_come_from_the_merged_index(self, built_table):
        sizes = built_table.shard_sizes('numbers')
        assert sizes and sum(sizes) == len(built_table.datastream('numbers'))

    def test_n_rows_matches_the_datastream(self, built_table):
        assert built_table.n_rows('numbers') == len(built_table.datastream('numbers'))

    def test_every_slice_agrees_on_length(self, built_table):
        """The lockstep contract, read off the indexes without opening them."""
        assert len({built_table.n_rows(s) for s in built_table.slices()}) == 1
        assert len(built_table.verify_slice_row_counts_match()) == len(built_table.slices())

    def test_sampler_defaults_chunk_size_to_the_shard_capacity(self, built_table):
        sampler = built_table.chunk_shuffle_sampler('numbers')
        assert sampler.chunk_size == built_table.max_rows_per_shard('numbers')
        assert sampler.chunk_size == max(built_table.shard_sizes('numbers'))
        assert len(sampler) == built_table.n_rows('numbers')

    def test_sampler_covers_the_whole_table(self, built_table):
        assert sorted(built_table.chunk_shuffle_sampler('numbers')) == list(range(built_table.n_rows('numbers')))

    def test_sampler_honours_an_explicit_chunk_size(self, built_table):
        assert built_table.chunk_shuffle_sampler('numbers', chunk_size=2).chunk_size == 2

    def test_sampler_drives_a_dataloader_over_the_zip(self, built_table):
        from torch.utils.data import DataLoader
        ds = built_table.dataset()
        loader = DataLoader(ds, sampler=built_table.chunk_shuffle_sampler('numbers', seed=1), batch_size=2)
        seen = [int(i) for batch in loader for i in batch['numbers']['idx']]
        assert sorted(seen) == list(range(len(ds)))


# ---------------------------------------------------------------------------
# Valid Tablet Fast Path and Sentinel Files
# ---------------------------------------------------------------------------

class TestValidTabletAndSentinels:

    def test_roll_written_on_build(self, tmp_path):
        tbl = LetterTable(datalake=str(tmp_path / "sentinel_test"), spec=dict(n_tablets_=3))
        for i in range(3):
            assert not tbl.valid_tablet(i)
        assert tbl._read_roll_() is None

        tbl.build()

        again = LetterTable(datalake=str(tmp_path / "sentinel_test"), spec=dict(n_tablets_=3))
        assert again._read_roll_() == [again.tablet(i).anchorkeypath for i in range(3)]
        assert again._datablocks_cross_checked_()
        assert all(again.valid_tablet(i) for i in range(3))

    def test_a_roll_recorded_before_2026_12_08_is_read_and_recorded_again_where_it_is_now(self, tmp_path):
        tbl = LetterTable(datalake=str(tmp_path), spec=dict(n_tablets_=3))
        tbl.build()
        new, old = tbl._roll_path_(), tbl._roll_path_(old=True)
        assert old.endswith('/.blocks/manifest') and new.endswith('/.datablocks/roll')
        paths = tbl._read_roll_()
        os.makedirs(os.path.dirname(old))
        with open(old, 'w') as f:
            f.write(f"n_blocks={len(paths)}\n" + "".join(f"{p}\n" for p in paths))
        os.remove(new)
        assert tbl._read_roll_() == paths, "as it was recorded until 2026-12-08"
        tbl._record_roll_(paths)
        assert os.path.exists(new) and not os.path.exists(old)
        tbl._forget_roll_()
        assert tbl._read_roll_() is None

    def test_fallback_when_tab_paths_topic_missing(self, tmp_path):
        class NoTabPathsTable(LetterTable):
            TOPICS = {'tabs': DIRTOPIC, 'done': 'done'}

        tbl = NoTabPathsTable(datalake=str(tmp_path / "nobuilt_test"), spec=dict(n_tablets_=2))
        assert 'tab_paths' not in tbl.topics()
        assert not tbl.valid_tablet(0)
        
        tbl.build()
        assert tbl.valid_tablet(0)
        assert tbl.valid_tablet(1)

    def test_find_tablets(self, tmp_path):
        tbl = LetterTable(
            datalake=str(tmp_path / "find_table"),
            spec=dict(n_tablets_=4),
            parallelization="multithreading",
            n_workers=2,
        )
        assert tbl.find_tablets("base=0") == [0]
        assert tbl.find_datablocks("base=3") == [1]
        assert tbl.find_tablets(("LetterTablet", "base=9")) == [3]
        assert tbl.find_tablets(["LetterTablet", "base=9"]) == [0, 1, 2, 3]

        # Test overrides
        assert tbl.find_tablets("base=0", parallelization="inline") == [0]
        assert tbl.find_datablocks("base=3", n_workers=1, work_stealing=True) == [1]

        # Match multiple
        assert tbl.find_tablets("LetterTablet") == [0, 1, 2, 3]
        assert tbl.find_datablocks("LetterTablet") == [0, 1, 2, 3]

        # Test tag matching
        tbl.tablet(1)._tag_ = "sample_tag_1"
        tbl.tablet(2)._tag_ = "sample_tag_2"
        assert tbl.find_tablets(tag="sample_tag_1") == [1]
        assert tbl.find_tablets(tag=["sample_tag_1"]) == [1]
        assert tbl.find_tablets(tag="sample_tag") == [1, 2]
        assert tbl.find_tablets(signature="base=3", tag="sample_tag_1") == [1]
        assert tbl.find_tablets(signature="base=0", tag="sample_tag_1") == []

        # Test path matching -- a tablet is filed by its hash, its tag in no path
        assert tbl.find_tablets(path="note.txt") == [0, 1, 2, 3]
        assert tbl.find_tablets(path=tbl.tablet(1).hash[:8]) == [1]
        assert tbl.find_tablets(path=(tbl.tablet(2).hash[:8], "letters")) == [2]
        assert tbl.find_tablets(path=[tbl.tablet(0).hash[:8], tbl.tablet(3).hash[:8]]) == [0, 3]
        assert tbl.find_tablets(signature="base=3", path=tbl.tablet(1).hash[:8]) == [1]
        assert tbl.find_tablets(signature="base=0", path=tbl.tablet(1).hash[:8]) == []

        # No match
        assert tbl.find_tablets("nonexistent") == []
        assert tbl.find_tablets(tag="nonexistent_tag") == []
        assert tbl.find_tablets(path="nonexistent_path") == []

    def test_parallel_filtering_skips_already_valid_tablets(self, tmp_path):
        tbl = LetterTable(
            datalake=str(tmp_path / "filter_test"),
            spec=dict(n_tablets_=4),
            parallelization="multithreading",
            n_workers=2,
        )
        # Manually build tablet 0 and tablet 2
        tbl.tablet(0).build()
        tbl.tablet(2).build()

        assert tbl.valid_tablet(0)
        assert not tbl.valid_tablet(1)
        assert tbl.valid_tablet(2)
        assert not tbl.valid_tablet(3)

        # Build whole table — should filter out 0 and 2, only building 1 and 3
        tbl.build()
        for i in range(4):
            assert tbl.valid_tablet(i)

    def test_filter_built_tablets_option(self, tmp_path):
        tbl_default = LetterTable(datalake=str(tmp_path / "filter_default"), spec=dict(n_tablets_=2))
        assert tbl_default.filter_built_tablets is False

        tbl_explicit = LetterTable(datalake=str(tmp_path / "filter_explicit"), spec=dict(n_tablets_=2), filter_built_tablets=True)
        assert tbl_explicit.filter_built_tablets is True

    def test_valid_tablets_and_valid_datablocks(self, tmp_path):
        tbl = LetterTable(
            datalake=str(tmp_path / "valid_tabs_test"),
            spec=dict(n_tablets_=4),
            parallelization="multithreading",
            n_workers=2,
        )
        assert isinstance(tbl.valid_tablets(), pd.Series)
        assert isinstance(tbl.valid_datablocks(), pd.Series)
        assert tbl.valid_tablets().tolist() == [False, False, False, False]
        assert tbl.valid_datablocks().tolist() == [False, False, False, False]

        # Test parallelization override
        assert tbl.valid_tablets(parallelization="inline").tolist() == [False, False, False, False]
        assert tbl.valid_tablets(n_workers=1).tolist() == [False, False, False, False]

        tbl.tablet(0).build()
        tbl.tablet(2).build()

        assert tbl.valid_tablets().tolist() == [True, False, True, False]
        assert tbl.valid_datablocks().tolist() == [True, False, True, False]
        assert tbl.valid_tablets(parallelization="inline").tolist() == [True, False, True, False]

        # Test false_only and true_only
        assert tbl.valid_tablets(false_only=True).index.tolist() == [1, 3]
        assert tbl.valid_tablets(true_only=True).index.tolist() == [0, 2]
        with pytest.raises(ValueError, match="mutually exclusive"):
            tbl.valid_tablets(false_only=True, true_only=True)

        assert tbl.valid_tablet(0) is True
        assert tbl.valid_tablet(1) is False
        assert tbl.valid_datablock(0) is True
        assert tbl.valid_datablock(1) is False

        tbl.build()
        assert tbl.valid_tablets().tolist() == [True, True, True, True]
        assert tbl.valid_datablocks().tolist() == [True, True, True, True]
        assert tbl.valid_tablets(false_only=True).empty
        assert tbl.valid_tablets(true_only=True).index.tolist() == [0, 1, 2, 3]

    def test_datablock_redirections_by_every_name(self, tmp_path):
        """The stack-wide redirection API, and its tablet names on a table."""
        src_tbl = LetterTable(datalake=str(tmp_path / "rsrc"), spec=dict(n_tablets_=3)).build()
        dst_tbl = LetterTable(datalake=str(tmp_path / "rdst"), spec=dict(n_tablets_=3),
                              parallelization="multithreading", n_workers=2)
        dst_tbl.tablet(1).UNSAFE_redirect(paths=src_tbl.tablet(1).paths(), OVERRIDE=True)

        for series in (dst_tbl.datablocks_redirected(), dst_tbl.tablets_redirected(),
                       dst_tbl.redirected_datablocks(), dst_tbl.redirected_tablets()):
            assert series.tolist() == [False, True, False]
        assert dst_tbl.tablets_redirected(true_only=True).index.tolist() == [1]

        for got in (dst_tbl.get_datablock_redirections(), dst_tbl.get_tablet_redirections(),
                    dst_tbl.get_tablet_redirections(parallelization="inline")):
            assert got.index.tolist() == [0, 1, 2]
            assert got[0] is None and got[2] is None
            assert got[1].paths == src_tbl.tablet(1).paths()
        only = dst_tbl.get_tablet_redirections(redirected_only=True)
        assert only.index.tolist() == [1]
        # No journal read at all: LetterTablet declares no SPECIALIZATIONS, so a tablet
        # not redirected answers from its own hash directory and one redirected
        # from its record -- the anchor's journal is never needed.
        from dbx.datablocks import BuildJournal
        reads = []
        original = BuildJournal.read
        def counting(self, anchor, *a, **kw):
            reads.append(anchor)
            return original(self, anchor, *a, **kw)
        import unittest.mock
        with unittest.mock.patch.object(BuildJournal, 'read', counting):
            dst_tbl.get_tablet_redirections(parallelization="inline")
        assert reads == []

        assert dst_tbl.tablet_redirections.index.tolist() == [0, 1, 2]
        assert dst_tbl.datablock_redirections is dst_tbl.datablock_redirections   # resolved once
        assert dst_tbl.tablet_redirections is dst_tbl.datablock_redirections

    def test_get_redirection_is_the_whole_api(self, tmp_path):
        """No private twin behind it any more; the property goes through it."""
        tbl = LetterTable(datalake=str(tmp_path / "one"), spec=dict(n_tablets_=1))
        assert not hasattr(tbl.tablet(0), '_get_redirection')
        assert tbl.tablet(0).redirection is None and tbl.tablet(0).get_redirection() is None

    def test_redirected_tablets_and_redirected_datablocks(self, tmp_path):
        src_tbl = LetterTable(
            datalake=str(tmp_path / "red_src"),
            spec=dict(n_tablets_=3),
        ).build()
        dst_tbl = LetterTable(
            datalake=str(tmp_path / "red_dst"),
            spec=dict(n_tablets_=3),
            parallelization="multithreading",
            n_workers=2,
        )
        assert isinstance(dst_tbl.redirected_tablets(), pd.Series)
        assert isinstance(dst_tbl.redirected_datablocks(), pd.Series)
        assert dst_tbl.redirected_tablets().tolist() == [False, False, False]
        assert dst_tbl.redirected_datablocks().tolist() == [False, False, False]

        # Test parallelization override
        assert dst_tbl.redirected_tablets(parallelization="inline").tolist() == [False, False, False]

        dst_tbl.tablet(1).UNSAFE_redirect(paths=src_tbl.tablet(1).paths(), OVERRIDE=True)

        assert dst_tbl.tablet(1).redirected() is True
        assert dst_tbl.tablet(0).redirected() is False
        assert dst_tbl.redirected_tablet(1) is True
        assert dst_tbl.redirected_tablet(0) is False
        assert dst_tbl.redirected_datablock(1) is True
        assert dst_tbl.redirected_datablock(0) is False
        assert dst_tbl.redirected_tablets().tolist() == [False, True, False]
        assert dst_tbl.redirected_datablocks().tolist() == [False, True, False]
        assert dst_tbl.redirected_tablets(parallelization="inline").tolist() == [False, True, False]

        # Test false_only and true_only
        assert dst_tbl.redirected_tablets(false_only=True).index.tolist() == [0, 2]
        assert dst_tbl.redirected_tablets(true_only=True).index.tolist() == [1]
        with pytest.raises(ValueError, match="mutually exclusive"):
            dst_tbl.redirected_tablets(false_only=True, true_only=True)

    def test_fold_valid_and_redirected_tablets(self, tmp_path):
        src_tbl = LetterTable(
            datalake=str(tmp_path / "fold_src"),
            spec=dict(n_tablets_=4),
        ).build()
        dst_tbl = LetterTable(
            datalake=str(tmp_path / "fold_dst"),
            spec=dict(n_tablets_=4),
        )
        dst_tbl.tablet(0).build()
        dst_tbl.tablet(2).UNSAFE_redirect(paths=src_tbl.tablet(2).paths(), OVERRIDE=True)

        partition = DatatablePartition(
            datalake=str(tmp_path / "partition"),
            validate_vars=False,
            spec=dict(
                datatable=dst_tbl,
                fractions=[0.5, 0.5],
                partition_slice='letters',
            ),
        ).build()

        fold0 = partition.part(0).pullback()
        # fold0 covers a subset of tablets
        valid_res = fold0.valid_tablets()
        red_res = fold0.redirected_tablets()
        assert isinstance(valid_res, pd.Series)
        assert isinstance(red_res, pd.Series)
        assert len(valid_res) == fold0.n_tablets
        assert len(red_res) == fold0.n_tablets
        assert all(isinstance(v, (bool, np.bool_)) for v in valid_res)
        assert all(isinstance(r, (bool, np.bool_)) for r in red_res)

