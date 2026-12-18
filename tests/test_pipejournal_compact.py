"""PipeJournal.UNSAFE_compact: each pipeline class's journal as one parquet file, its duplicate creations dropped."""
import os
import sys
from dataclasses import dataclass

import pytest

from dbx.datablocks import DATAFILE, Datablock
from dbx.journals import BuildJournal, BuildJournalEntry, PipeJournal
from dbx.pipelines import Pipeline


class Leaf(Datablock):
    TOPICS = {'x': DATAFILE('x.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 1

    def __build__(self):
        with open(self.path('x', ensure_dirpath=True), 'w') as f:
            f.write(str(self.var.n))


class Root(Datablock):
    TOPICS = {'y': DATAFILE('y.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        leaf: Leaf = None
        m: int = 1

    def __build__(self):
        with open(self.path('y', ensure_dirpath=True), 'w') as f:
            f.write(str(self.var.m))


class Flat(Pipeline):
    JOURNAL = True

    @dataclass
    class VAR(Pipeline.VAR):
        n: int = 1
        m: int = 1

    def __create__(self):
        return Root(spec={'leaf': Leaf(spec={'n': self.var.n}), 'm': self.var.m})


class Quiet(Pipeline):
    def __create__(self):
        return Leaf()


class Spared(Pipeline):
    def __create__(self):
        return Leaf(spec={'n': 7})


@pytest.fixture
def lake(tmp_path, monkeypatch):
    monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))
    return str(tmp_path)


def _journal_files(lake):
    return sorted(os.path.relpath(os.path.join(d, f), lake)
                  for d, _, fs in os.walk(os.path.join(lake, PipeJournal.ANCHOR)) for f in fs)


def test_compact_keeps_the_newest_entry_of_each_entrypath(lake, monkeypatch):
    for _ in range(3):
        Flat(spec={'n': 1}).create()     # three instances: three entries, one entrypath
    Flat(spec={'n': 2}).create()
    first = Flat(spec={'n': 1}).entrypath     # a fourth instance, a fourth entry
    monkeypatch.setattr(Flat, '__create__', lambda self: Leaf(spec={'n': 99}))
    Flat(spec={'n': 1}).create()         # the same pipeline, another entrypath
    monkeypatch.undo()
    monkeypatch.setenv('DBX_DATALAKE', lake)
    before = {r['hash']: r['entrypaths'] for _, r in PipeJournal.collect().iterrows()}
    n_files = len(_journal_files(lake))

    dry = PipeJournal.UNSAFE_compact(dry_run=True).sort_values('pipeline')
    assert len(_journal_files(lake)) == n_files and dry['removed'].sum() > 0
    frame = PipeJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True).sort_values('pipeline')
    assert list(frame['removed']) == list(dry['removed'])
    after = {r['hash']: r['entrypaths'] for _, r in PipeJournal.collect().iterrows()}
    assert after == before and first in after[Flat(spec={'n': 1}).hash]
    entries = PipeJournal.read(PipeJournal.ANCHOR, datalake=lake)
    assert len(entries) == 3, "one per pipeline and entrypath"
    assert list(frame['dropped']) == [3] and list(frame['entries']) == [6]
    # Its entries in one file, where the entry files were.
    assert _journal_files(lake) == [os.path.join(PipeJournal.ANCHOR, Flat().fqcn,
                                                 PipeJournal.COMPACTED.format(anchor=Flat().fqcn))]
    assert len(_journal_files(lake)) == n_files - frame['removed'].sum() + 1
    again = PipeJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True)
    assert list(again['action']) == ['unchanged'] and again['removed'].sum() == 0, "compacting again does nothing"


def test_compact_removes_the_directories_it_empties_but_the_pipelines_own(lake):
    for n in range(2):
        Flat(spec={'n': n}).create()
    frame = PipeJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True)
    pipeline_dir = os.path.join(lake, PipeJournal.ANCHOR, Flat().fqcn)
    assert frame['dirs'].sum() > 0
    assert not [d for d, sub, fs in os.walk(pipeline_dir) if not sub and not fs], "no directory left empty"
    assert sorted(PipeJournal.collect()['hash']) == sorted([Flat(spec={'n': n}).hash for n in range(2)])


def test_compacting_again_merges_and_drops_what_was_written_since(lake):
    for _ in range(2):
        Flat(spec={'n': 1}).create()
    PipeJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True)
    for _ in range(2):
        Flat(spec={'n': 1}).create()     # duplicates of the compacted entry
    Flat(spec={'n': 2}).create()         # and a new pipeline
    frame = PipeJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True)
    assert list(frame['entries']) == [4] and list(frame['dropped']) == [2]
    assert len(_journal_files(lake)) == 1
    assert sorted(PipeJournal.collect()['hash']) == sorted([Flat(spec={'n': 1}).hash, Flat(spec={'n': 2}).hash])


def test_compact_keeps_the_side_files_of_the_entries_it_keeps(lake):
    p = Flat(spec={'n': 1})
    entrypath = p.create().anchorkeypath
    for note in ('older', 'newer'):
        PipeJournal.write(p, 'create', entrypath=entrypath, note=note)     # a note in a side file of its own
    PipeJournal.write(p, 'job:submit', entrypath=entrypath, note='a run')
    sides = [f for f in _journal_files(lake) if f.endswith('.txt')]
    assert len(sides) == 3
    PipeJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True)
    kept = PipeJournal.read(f"{PipeJournal.ANCHOR}/{p.anchor}", datalake=lake, index=None)
    assert sorted(kept['event']) == ['create', 'job:submit']
    assert sorted(BuildJournalEntry(row).read('note') for _, row in kept.iterrows()) == ['a run', 'newer']
    assert len([f for f in _journal_files(lake) if f.endswith('.txt')]) == 2, "the dropped entry's note is gone"


def test_a_compacted_pipeline_entry_is_found_by_its_hash(lake):
    """`read_hash` looks where `PipeJournal.UNSAFE_compact` writes: not the whole journal read for one hash."""
    for _ in range(2):
        Flat(spec={'n': 1}).create()
    PipeJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True)
    found = BuildJournal.read_hash(f"{PipeJournal.ANCHOR}/{Flat().anchor}", Flat(spec={'n': 1}).hash, datalake=lake)
    assert found is not None and list(found['event']) == ['create']


def test_compact_unjournaled_removes_the_pipelines_not_journaled_but_spared(lake):
    Flat().create()
    for cls in (Quiet, Spared):
        p = cls()
        PipeJournal.write(p, 'create', entrypath=p.create().anchorkeypath)    # as written before JOURNAL
    frame = PipeJournal.UNSAFE_compact(unjournaled=True, spare=['Spared'], OVERRIDE=True, allow_unlocked=True).set_index('pipeline')
    assert frame.loc[Quiet().fqcn, 'action'] == 'removed: not journaled'
    assert frame.loc[Spared().fqcn, 'action'] == 'unchanged'
    assert set(PipeJournal.collect()['hash']) == {Flat().hash, Spared().hash}
    # Its entries gone, and its directory kept: compaction removes files, never a directory.
    assert os.path.isdir(os.path.join(lake, PipeJournal.ANCHOR, Quiet().anchor))
    assert not [f for f in _journal_files(lake) if f.startswith(os.path.join(PipeJournal.ANCHOR, Quiet().anchor))]


def test_compact_a_class_not_importable_here_as_any_other(lake, monkeypatch):
    """Renamed, removed, or importable only at a pinned revision: compacted as any other, its JOURNAL unchecked."""
    for _ in range(2):
        Flat(spec={'n': 1}).create()
    monkeypatch.delattr(sys.modules[Flat.__module__], 'Flat')
    frame = PipeJournal.UNSAFE_compact(dry_run=True)
    assert list(frame['action']) == ['compacted'] and list(frame['note']) == ['']
    frame = PipeJournal.UNSAFE_compact(unjournaled=True, OVERRIDE=True, allow_unlocked=True)
    assert list(frame['action']) == ['compacted'] and list(frame['dropped']) == [1]
    assert list(frame['note']) == ['not importable here; JOURNAL unchecked']


def test_an_unreadable_pipeline_journal_file_is_left_as_it_is(lake):
    for _ in range(2):
        Flat(spec={'n': 1}).create()
    entry = next(f for f in _journal_files(lake) if f.endswith('.parquet') and '/journal/' in f)
    empty = os.path.join(lake, os.path.dirname(entry), 'empty.parquet')     # beside an entry file
    open(empty, 'wb').close()
    frame = PipeJournal.UNSAFE_compact(OVERRIDE=True, allow_unlocked=True)
    assert list(frame['unreadable']) == [1] and list(frame['dropped']) == [1]
    assert os.path.exists(empty)
    assert len(PipeJournal.read(PipeJournal.ANCHOR, datalake=lake)) == 1


def test_compact_asks_first(lake, monkeypatch):
    for _ in range(2):
        Flat(spec={'n': 1}).create()
    monkeypatch.setattr('builtins.input', lambda prompt: 'n')
    assert PipeJournal.UNSAFE_compact(allow_unlocked=True) is None
    assert len(PipeJournal.read(PipeJournal.ANCHOR, datalake=lake)) == 2


def test_compact_some_anchors(lake):
    for _ in range(2):
        Flat(spec={'n': 1}).create()
        p = Spared()
        PipeJournal.write(p, 'create', entrypath=p.create().anchorkeypath)
    frame = PipeJournal.UNSAFE_compact([Flat().fqcn], OVERRIDE=True, allow_unlocked=True)
    assert list(frame['pipeline']) == [Flat().fqcn]
    entries = PipeJournal.read(PipeJournal.ANCHOR, datalake=lake)
    assert sorted(entries['hash']) == sorted([Flat(spec={'n': 1}).hash] + [Spared().hash] * 2)
