"""UNSAFE_compact: an anchor's build journal, and the exec journal, rewritten as one parquet file each -- no entry dropped."""
import os
from dataclasses import dataclass

import fsspec
import pytest

import dbx
from dbx.datablocks import DATAFILE, SAME, Datablock
from dbx.journals import BuildJournal, ExecJournal, PipeJournal, read_exec_journal, write_exec_journal
from dbx.pipelines import Pipeline


class Leaf(Datablock):
    TOPICS = {'x': DATAFILE('x.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 1

    def __build__(self):
        with open(self.path('x', ensure_dirpath=True), 'w') as f:
            f.write(str(self.var.n))


class Other(Leaf):
    pass


class Entry(Pipeline):
    JOURNAL = True

    @dataclass
    class VAR(Pipeline.VAR):
        n: int = 1

    def __create__(self):
        return Leaf(spec={'n': self.var.n})


@pytest.fixture
def lake(tmp_path, monkeypatch):
    monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))
    return str(tmp_path)


def _entry_files(lake, anchor):
    return BuildJournal._journal_files_(__import__('fsspec').filesystem('file'), os.path.join(lake, anchor),
                                       n_workers=2, log=dbx.journals.Datalog())


def _rows(frame):
    return sorted(map(tuple, frame.drop(columns=['journal_entry_path']).astype(str).values.tolist()))


def test_compact_rewrites_an_anchors_entries_as_one_file(lake):
    for n in range(4):
        Leaf(spec={'n': n}).build()
        Leaf(spec={'n': n}).note(f'noted {n}')
    Other().build()
    before = BuildJournal.read(Leaf().anchor, datalake=lake)
    assert len(_entry_files(lake, Leaf().anchor)) == 12, "each build's start and end, and each note"

    dry = BuildJournal.UNSAFE_compact([Leaf().anchor], dry_run=True)
    assert len(_entry_files(lake, Leaf().anchor)) == 12 and dry['removed'].tolist() == [12]

    frame = BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    (row,) = frame.to_dict('records')
    assert (row['entries'], row['removed'], row['unreadable']) == (12, 12, 0)
    files = _entry_files(lake, Leaf().anchor)
    assert files == [os.path.join(lake, Leaf().anchor, BuildJournal.COMPACTED.format(anchor=Leaf().anchor))]
    after = BuildJournal.read(Leaf().anchor, datalake=lake)
    assert _rows(after) == _rows(before), "every entry, as it was"
    assert len(_entry_files(lake, Other().anchor)) == 2, "another anchor is not touched: its build's start and end"
    assert Leaf(spec={'n': 2}).lastbuilt() is not None


def _dirs(root):
    return sorted(os.path.relpath(d, root) for d, _, _ in os.walk(root))


def test_compact_removes_the_directories_it_empties(lake):
    """Each datablock's journal directories go with its entries; its data, and the directories holding it, stay."""
    for n in range(3):
        Leaf(spec={'n': n}).build()
    anchordir = os.path.join(lake, Leaf().anchor)
    entry_dirs = {os.path.dirname(f) for f in _entry_files(lake, Leaf().anchor)}
    frame = BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    compacted = os.path.join(anchordir, BuildJournal.COMPACTED.format(anchor=Leaf().anchor))
    assert frame['dirs'].tolist()[0] > 0
    assert all(not os.path.isdir(d) for d in entry_dirs if d != os.path.dirname(compacted))
    assert not [d for d, sub, fs in os.walk(anchordir) if not sub and not fs], "no directory left empty"
    for n in range(3):
        assert open(Leaf(spec={'n': n}).path('x')).read() == str(n), "the datablocks' data is not touched"
    assert os.path.isfile(compacted)


def test_a_dry_run_removes_no_directory(lake):
    Leaf().build()
    before = _dirs(lake)
    BuildJournal.UNSAFE_compact([Leaf().anchor], dry_run=True)
    assert set(before) <= set(_dirs(lake)), "none removed -- the compacted file's may be made, to write it aside"


def test_entries_written_after_are_compacted_with_the_compacted_ones(lake):
    Leaf(spec={'n': 1}).build()
    BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    Leaf(spec={'n': 2}).build()
    assert len(BuildJournal.read(Leaf().anchor, datalake=lake)) == 4
    assert len(_entry_files(lake, Leaf().anchor)) == 3, "the compacted file, and the second build's two"
    frame = BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    assert frame['entries'].tolist() == [4] and len(_entry_files(lake, Leaf().anchor)) == 1
    assert len(BuildJournal.read(Leaf().anchor, datalake=lake)) == 4


def test_each_reader_carries_its_journals_compaction():
    assert dbx.execjournal.UNSAFE_compact == ExecJournal.UNSAFE_compact
    assert dbx.pipejournal.UNSAFE_compact == PipeJournal.UNSAFE_compact
    assert dbx.buildjournal.UNSAFE_compact == BuildJournal.UNSAFE_compact


@pytest.mark.parametrize('named', [
    lambda: Leaf().anchor,
    lambda: Leaf,
    lambda: Leaf(spec={'n': 2}),
    lambda: [Leaf],
])
def test_the_anchors_are_named_as_buildjournal_takes_them(lake, named):
    """An anchor, a Datablock class or a datablock, alone or in a list: the anchor it names is compacted."""
    Leaf().build()
    Other().build()
    frame = dbx.buildjournal.UNSAFE_compact(named(), OVERRIDE=True, allow_unlocked=True)
    assert frame['anchor'].tolist() == [Leaf().anchor]
    assert len(_entry_files(lake, Leaf().anchor)) == 1 and len(_entry_files(lake, Other().anchor)) == 2


def test_the_anchors_default_to_every_anchor(lake):
    Leaf().build()
    Other().build()
    frame = BuildJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True)
    assert sorted(frame['anchor']) == sorted(dbx.anchors(lake))


def test_a_redirection_is_compacted_and_still_found(lake):
    """An entry recording a redirection is compacted like any other: a datablock finds its own by hash."""
    src, dst = Leaf(spec={'n': 1}), Leaf(spec={'n': 2})
    src.build()
    dst.UNSAFE_redirect(paths=src.paths(), OVERRIDE=True)
    assert dst.redirected()
    frame = BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    assert frame['unreadable'].tolist() == [0]
    again = Leaf(spec={'n': 2})
    assert again.redirected() and again.path('x') == src.path('x')
    assert again.get_redirection() is not None


def test_read_hash_reads_a_compacted_journal(lake):
    """Its entries moved into the compacted file, a datablock is still found by its hash -- and only its rows are read."""
    for n in range(3):
        Leaf(spec={'n': n}).build()
    leaf = Leaf(spec={'n': 1})
    before = BuildJournal.read_hash(leaf.anchor, leaf.hash, version=leaf.version, keyby=leaf.keyby, datalake=lake)
    BuildJournal.UNSAFE_compact([leaf.anchor], OVERRIDE=True, allow_unlocked=True)
    after = BuildJournal.read_hash(leaf.anchor, leaf.hash, version=leaf.version, keyby=leaf.keyby, datalake=lake)
    assert after is not None and set(after['hash']) == {leaf.hash}
    assert _rows(after) == _rows(before)
    Leaf(spec={'n': 9}).build()
    nine = Leaf(spec={'n': 9})
    assert set(BuildJournal.read_hash(nine.anchor, nine.hash, version=nine.version, keyby=nine.keyby,
                                     datalake=lake)['hash']) == {nine.hash}, "a later entry file, and nothing compacted"
    absent = Leaf(spec={'n': 7})
    assert BuildJournal.read_hash(absent.anchor, absent.hash, keyby=absent.keyby, datalake=lake) is None


@pytest.fixture
def parquet_reads(monkeypatch):
    """Every `pd.read_parquet` call: what it read, and the options it read with."""
    import pandas as pd
    calls, read = [], pd.read_parquet

    def recording(source, *args, **kwargs):
        calls.append((getattr(source, 'path', source), kwargs))
        return read(source, *args, **kwargs)

    monkeypatch.setattr(pd, 'read_parquet', recording)
    return calls


def _compacted(lake):
    leaves = [Leaf(spec={'n': n}) for n in range(3)]
    for leaf in leaves:
        leaf.build()
    BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    return leaves


def _read_hash(leaf, lake):
    return BuildJournal.read_hash(leaf.anchor, leaf.hash, version=leaf.version, keyby=leaf.keyby, datalake=lake)


def test_a_compacted_journal_is_read_once_for_every_hash_and_without_threads(lake, parquet_reads):
    leaves = _compacted(lake)
    BuildJournal._COMPACTED_FRAMES_.clear()
    parquet_reads.clear()
    for leaf in leaves + leaves:
        assert set(_read_hash(leaf, lake)['hash']) == {leaf.hash}
    compacted = [kwargs for path, kwargs in parquet_reads if str(path).endswith('-journal-compacted.parquet')]
    assert len(compacted) == 1, parquet_reads
    assert compacted[0].get('use_threads') is False and 'filters' not in compacted[0]


def test_a_journal_compacted_again_is_read_again(lake, parquet_reads):
    leaves = _compacted(lake)
    _read_hash(leaves[0], lake)
    Leaf(spec={'n': 7}).build()
    BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    seven = Leaf(spec={'n': 7})
    assert set(_read_hash(seven, lake)['hash']) == {seven.hash}


def test_what_a_caller_does_to_its_rows_leaves_the_journal_as_it_was(lake):
    leaves = _compacted(lake)
    rows = _read_hash(leaves[0], lake)
    rows['hash'] = 'changed'
    assert set(_read_hash(leaves[0], lake)['hash']) == {leaves[0].hash}


def test_every_journal_read_is_without_threads(lake, parquet_reads):
    _compacted(lake)
    Leaf(spec={'n': 5}).build()
    BuildJournal.read(Leaf().anchor, datalake=lake)
    assert parquet_reads and all(kwargs.get('use_threads') is False for _, kwargs in parquet_reads), parquet_reads


class Grown(Leaf):
    """`Leaf` with a field it never had, at the value at which the two agree: a `Leaf` built is its past."""

    SPECIALIZATIONS = [Datablock.Specialization(spec={'m': 0}, topics=SAME, anchor=f'{__name__}.Leaf',
                                                note="a Leaf, before m")]

    @dataclass
    class VAR(Leaf.VAR):
        m: int = 0


class Holder(Datablock):
    TOPICS = {'y': DATAFILE('y.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        leaf: Datablock = None

    def __build__(self):
        with open(self.path('y', ensure_dirpath=True), 'w') as f:
            f.write('y')


def test_a_nested_past_composes_through_a_compacted_journal(lake):
    """A datablock finds its build through a nested datablock's past whose own journal was compacted."""
    built = Holder(spec={'leaf': Leaf(spec={'n': 3}).build()}).build()
    now = Holder(spec={'leaf': Grown(spec={'n': 3})})
    assert now.hash != built.hash
    BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    assert now.var.leaf._past_recorded_(Grown.SPECIALIZATIONS[0]), "the Leaf it was, though its journal is compacted"
    row = now.find_specialization()
    assert row is not None and row['hash'] == built.hash


def test_unsafe_specialize_installs_a_nested_past(lake):
    """The explicit adoption installs what find_specialization finds -- a composed past too -- and records it."""
    built = Holder(spec={'leaf': Leaf(spec={'n': 4}).build()}).build()
    now = Holder(spec={'leaf': Grown(spec={'n': 4})})
    assert not now.valid() and now.find_specialization()['hash'] == built.hash
    assert now.UNSAFE_specialize(dry_run=True, OVERRIDE=True) is not None
    assert not now.redirected(), "a dry run writes nothing"
    assert now.UNSAFE_specialize(OVERRIDE=True) is not None
    again = Holder(spec={'leaf': Grown(spec={'n': 4})})
    assert again.valid() and again.redirected() and again.path('y') == built.path('y')


def test_compact_asks_first(lake, monkeypatch):
    Leaf().build()
    monkeypatch.setattr('builtins.input', lambda prompt: 'n')
    assert BuildJournal.UNSAFE_compact([Leaf().anchor], allow_unlocked=True) is None
    assert len(_entry_files(lake, Leaf().anchor)) == 2, "the build's start and end, as they were"


def test_a_compacted_entrypoint_still_counts_as_constructed(lake):
    built, unbuilt = Entry(spec={'n': 1}), Entry(spec={'n': 2})
    built.create()
    unbuilt.create()
    built.entrypoint.build()
    BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    assert list(PipeJournal.collect(constructed_entrypoints_only=True)['hash']) == [built.hash]


@pytest.mark.parametrize('parallelization', ['inline', 'multithreading'])
def test_the_exec_journal_compacts_to_one_file(lake, parallelization):
    for i in range(5):
        write_exec_journal(f"print({i})  # step {i}", datalake=lake)
    before = read_exec_journal(lake)
    result = ExecJournal.UNSAFE_compact(datalake=lake, parallelization=parallelization, OVERRIDE=True, allow_unlocked=True)
    assert (result['entries'], result['removed']) == (5, 5)
    assert os.listdir(ExecJournal.dirpath(lake)) == [ExecJournal.COMPACTED]
    after = read_exec_journal(lake)
    assert sorted(after['id']) == sorted(before['id']) and sorted(after['comment']) == sorted(before['comment'])
    write_exec_journal("print(5)  # step 5", datalake=lake)
    assert len(read_exec_journal(lake)) == 6
    assert ExecJournal.UNSAFE_compact(datalake=lake, OVERRIDE=True, allow_unlocked=True)['entries'] == 6
    assert len(read_exec_journal(lake)) == 6


def test_a_dry_run_writes_and_checks_the_compacted_file_then_leaves_nothing(lake):
    for n in range(3):
        Leaf(spec={'n': n}).build()
    anchordir = os.path.join(lake, Leaf().anchor)
    listing = sorted(os.path.join(d, f) for d, _, fs in os.walk(anchordir) for f in fs)
    frame = BuildJournal.UNSAFE_compact([Leaf().anchor], dry_run=True)
    assert frame['verified'].tolist() == [True]
    assert sorted(os.path.join(d, f) for d, _, fs in os.walk(anchordir) for f in fs) == listing


def test_a_compacted_file_that_does_not_read_back_as_written_leaves_the_journal_as_it_was(lake, monkeypatch):
    for n in range(3):
        Leaf(spec={'n': n}).build()
    anchordir = os.path.join(lake, Leaf().anchor)
    listing = sorted(os.path.join(d, f) for d, _, fs in os.walk(anchordir) for f in fs)

    def differs(*args, **kwargs):
        raise AssertionError("read back otherwise")

    monkeypatch.setattr('pandas.testing.assert_frame_equal', differs)
    with pytest.raises(AssertionError, match='read back otherwise'):
        BuildJournal.UNSAFE_compact([Leaf().anchor], parallelization='inline', OVERRIDE=True, allow_unlocked=True)
    assert sorted(os.path.join(d, f) for d, _, fs in os.walk(anchordir) for f in fs) == listing


def test_an_exec_dry_run_checks_and_leaves_nothing(lake):
    for i in range(3):
        write_exec_journal(f"print({i})", datalake=lake)
    names = sorted(os.listdir(ExecJournal.dirpath(lake)))
    assert ExecJournal.UNSAFE_compact(datalake=lake, dry_run=True)['verified'] is True
    assert sorted(os.listdir(ExecJournal.dirpath(lake))) == names


def test_an_unreadable_exec_file_is_left_as_it_is(lake):
    for i in range(3):
        write_exec_journal(f"print({i})", datalake=lake)
    empty = os.path.join(ExecJournal.dirpath(lake), 'exec_empty.parquet')
    open(empty, 'wb').close()
    result = ExecJournal.UNSAFE_compact(datalake=lake, OVERRIDE=True, allow_unlocked=True)
    assert (result['entries'], result['removed'], result['unreadable']) == (3, 3, 1)
    assert sorted(os.listdir(ExecJournal.dirpath(lake))) == sorted([ExecJournal.COMPACTED, 'exec_empty.parquet'])
    assert len(read_exec_journal(lake)) == 3


def test_an_anchor_of_many_files_compacts_alone_and_is_checked_in_slices(lake, monkeypatch):
    """Above `_LARGE_FILES_` an anchor holds the lock while in memory; the check reads back `_CHECKED_ROWS_` at a time."""
    held = []

    class Recording:
        def __enter__(self):
            held.append(True)

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(BuildJournal, '_LARGE_FILES_', 1)
    monkeypatch.setattr(BuildJournal, '_LARGE_LOCK_', Recording())
    monkeypatch.setattr(BuildJournal, '_CHECKED_ROWS_', 2)
    for n in range(5):
        Leaf(spec={'n': n}).build()
    frame = BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    assert held and frame['verified'].tolist() == [True] and frame['entries'].tolist() == [10]


def test_emptied_dirs_go_a_level_at_a_time_and_a_dir_a_writer_fills_stays(tmp_path):
    root = tmp_path / 'anchor'
    files = [root / f'k{i}' / '.journal' / 'f' / 'journal' / 'e.parquet' for i in range(20)]
    for f in files:
        f.parent.mkdir(parents=True)
    (root / 'k3' / '.journal' / 'f' / 'journal' / 'landed.parquet').write_text('a writer was here')
    fs = fsspec.filesystem('file')
    assert BuildJournal._remove_emptied_dirs_(fs, [str(f) for f in files], str(root), n_workers=4) == 19 * 4
    assert sorted(os.listdir(root)) == ['k3']



def test_compacting_without_dbx_db_is_refused_unless_allowed(lake, monkeypatch):
    """Without DBX_DB the exclusive lock is a no-op: a compaction refuses, but a dry run or one told so."""
    from dbx.journals import ExecJournal, PipeJournal

    monkeypatch.delenv('DBX_DB', raising=False)
    Leaf().build()
    for compact in (lambda **k: BuildJournal.UNSAFE_compact([Leaf().anchor], **k), PipeJournal.UNSAFE_compact,
                    lambda **k: ExecJournal.UNSAFE_compact(datalake=lake, **k)):
        with pytest.raises(RuntimeError, match='DBX_DB is not set'):
            compact(OVERRIDE=True)
        compact(dry_run=True)
    BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)


def test_a_compaction_stopped_before_removing_leaves_duplicates_the_next_one_drops(lake):
    """Its file in place and the entry files it read not yet removed: the next compaction keeps each entry once."""
    import shutil

    Leaf().build()
    anchor = Leaf().anchor
    files = _entry_files(lake, anchor)
    saved = {f: open(f, 'rb').read() for f in files}
    BuildJournal.UNSAFE_compact([anchor], OVERRIDE=True, allow_unlocked=True)
    for f, data in saved.items():  # as if it had stopped before removing them
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, 'wb').write(data)
    BuildJournal.UNSAFE_compact([anchor], OVERRIDE=True, allow_unlocked=True)
    assert len(BuildJournal.read(anchor, datalake=lake)) == 2
