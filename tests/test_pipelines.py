"""
Pipeline: a Datablock tree defined flat; PipeJournal: where every creation of one is recorded.
"""
import os
import sys
from dataclasses import dataclass

import pytest

import dbx
from dbx.datablocks import DATAFILE, Datablock
from dbx.journals import BuildJournal, BuildJournalEntry, BuildJournalFrame
from dbx.journals import PipeJournal, PipeJournalEntry, PipeJournalFrame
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


class Broken(Pipeline):
    def __create__(self):
        return 'not a block'


@pytest.fixture
def lake(tmp_path, monkeypatch):
    monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))
    return str(tmp_path)


def test_entrypoint_is_what_create_returns(lake):
    p = Flat(spec={'n': 2, 'm': 3})
    root = p.create()
    assert isinstance(root, Root) and root.var.m == 3 and root.var.leaf.var.n == 2
    assert p.entrypoint.hash == root.hash
    assert p.entry.hash == root.hash
    assert p.read('entrypoint').hash == root.hash
    assert p.entrypath == root.anchorkeypath


def test_create_runs_once_per_instance(lake, monkeypatch):
    calls = []
    original = Flat.__create__
    monkeypatch.setattr(Flat, '__create__', lambda self: calls.append(1) or original(self))
    p = Flat()
    assert p.create() is p.entrypoint is p.entry is p.read('entrypoint')
    p.entrypath
    assert len(calls) == 1
    assert len(PipeJournal.read(PipeJournal.ANCHOR, datalake=lake)) == 1


class Handing(Pipeline):
    @dataclass
    class VAR(Pipeline.VAR):
        n: int = 1

    def __create__(self):
        return Leaf(spec={'n': self.var.n}, **self.operational)


def test_operational_is_what_create_hands_on_and_no_identity(lake):
    p = Handing(spec={'n': 2}, n_workers=4, devices=['cuda:0'])
    assert p.operational == {'n_workers': 4, 'devices': ['cuda:0']}
    assert Handing(spec={'n': 2}).operational == {}
    assert p.hash == Handing(spec={'n': 2}).hash, "operational arguments are no identity"
    leaf = p.entry
    assert leaf.n_workers == 4 and leaf.hash == Handing(spec={'n': 2}).entry.hash


def test_a_pipeline_journals_only_when_its_journal_is_on(lake):
    assert Pipeline.JOURNAL is False
    Quiet().create()
    assert not os.path.exists(os.path.join(lake, PipeJournal.ANCHOR))


def test_entrypoint_is_synthetic(lake):
    p = Flat()
    assert p.path('entrypoint') is None
    assert p.valid()


def test_create_must_return_a_block(lake):
    with pytest.raises(TypeError, match='not the Datablock'):
        Broken().create()


def test_abstract(lake):
    with pytest.raises(NotImplementedError, match='__create__'):
        Pipeline().create()


def test_construction_writes_nothing(lake):
    Flat()
    assert not os.path.exists(os.path.join(lake, PipeJournal.ANCHOR))


def test_create_is_journaled_under_pipelines(lake):
    p = Flat()
    p.create()
    frame = PipeJournal.read(PipeJournal.ANCHOR, datalake=lake)
    assert len(frame) == 1
    entry = frame.iloc[0]
    assert entry['event'] == 'create'
    assert entry['entrypath'] == p.entrypath
    assert entry['hash'] == p.hash
    assert entry['entry_path'].startswith(os.path.join(lake, PipeJournal.ANCHOR, p.anchorkey, '.journal'))
    # ... and not in the pipeline's own journal.
    assert not os.path.exists(os.path.join(p.anchorkeypath, '.journal'))


def test_the_create_entry_has_the_pipelines_id(lake):
    p = Flat()
    p.create()
    entry = PipeJournal.read(PipeJournal.ANCHOR, datalake=lake).iloc[0]
    assert entry['id'] == p.id
    assert entry['pipeline'] == p.id


def test_an_id_is_per_instance_not_per_pipeline(lake):
    p, q = Flat(), Flat()
    assert p.hash == q.hash
    assert p.id == p.id
    assert p.id != q.id


def test_every_block_of_the_tree_built_names_the_pipeline(lake):
    p = Flat(spec={'n': 2, 'm': 3})
    p.entry.build_tree()
    for dblk in (Root(spec={'leaf': Leaf(spec={'n': 2}), 'm': 3}), Leaf(spec={'n': 2})):
        j = dblk.buildjournal(event='build:end')
        assert len(j) == 1
        assert j.iloc[0]['pipeline'] == p.id
        assert j.iloc[0]['tree'] != p.id


def test_the_pipeline_is_not_in_the_entrys_identity_or_quote(lake):
    p = Flat(spec={'n': 2, 'm': 3})
    alone = Root(spec={'leaf': Leaf(spec={'n': 2}), 'm': 3})
    assert p.entry.pipeline == p.id and alone.pipeline is None
    assert p.entry.hash == alone.hash
    assert p.id not in p.entry.quote()


def test_a_block_built_outside_any_pipeline_names_none(lake):
    Leaf(spec={'n': 5}).build()
    j = Leaf(spec={'n': 5}).buildjournal(event='build:end')
    assert BuildJournalEntry(j.iloc[0]).get('pipeline') is None


def test_pipelines_go_to_the_pipelines_own_datalake(lake, tmp_path_factory):
    elsewhere = str(tmp_path_factory.mktemp('elsewhere'))
    p = Flat(datalake=elsewhere)
    p.create()
    assert os.path.isdir(os.path.join(elsewhere, PipeJournal.ANCHOR, p.anchorkey, '.journal'))
    assert not os.path.exists(os.path.join(lake, PipeJournal.ANCHOR))
    assert list(PipeJournal.collect(datalake=elsewhere)['hash']) == [p.hash]


def test_a_block_journal_is_where_it_was(lake):
    leaf = Leaf()
    leaf.build()
    assert BuildJournal.dirpath(leaf).startswith(os.path.join(leaf.anchorkeypath, '.journal'))
    assert len(leaf.buildjournal(event='build:end')) == 1
    assert 'entrypath' not in leaf.buildjournal().columns


def test_extra_columns_may_not_replace_the_entrys_own(lake):
    with pytest.raises(ValueError, match='hash'):
        BuildJournal.write(Leaf(), 'note', columns={'hash': 'x'})


def test_collect_groups_entrypaths_per_pipeline(lake):
    a, b = Flat(spec={'n': 1}), Flat(spec={'n': 2})
    a.create()
    Flat(spec={'n': 1}).create()        # another instance: another entry, same entrypath
    b.create()
    frame = PipeJournal.collect()
    assert isinstance(frame, BuildJournalFrame)
    assert len(frame) == 2
    assert 'entrypath' not in frame.columns
    by_hash = {row['hash']: row['entrypaths'] for _, row in frame.iterrows()}
    assert by_hash == {a.hash: [a.entrypath], b.hash: [b.entrypath]}
    assert list(frame['hash']) == [b.hash, a.hash]       # newest first


def test_collect_keeps_every_distinct_entrypath(lake, monkeypatch):
    p = Flat()
    p.create()
    first = p.entrypath
    # A changed __create__: the same pipeline, a new entrypoint.
    monkeypatch.setattr(Flat, '__create__', lambda self: Leaf(spec={'n': 99}))
    Flat().create()
    (row,) = [r for _, r in PipeJournal.collect().iterrows()]
    assert row['entrypaths'] == [Leaf(spec={'n': 99}).anchorkeypath, first]


def test_collect_filters(lake):
    a, b = Flat(spec={'n': 1}), Flat(spec={'n': 2})
    a.create()
    b.create()
    assert list(PipeJournal.collect(hash=a.hash)['hash']) == [a.hash]
    assert list(PipeJournal.collect(entrypath=b.entrypath)['hash']) == [b.hash]
    assert len(PipeJournal.collect(nosuchcolumn='x')) == 0


def test_collect_construct_only(lake):
    built, redirected, unbuilt = Flat(spec={'n': 1}), Flat(spec={'n': 2}), Flat(spec={'n': 3})
    for p in (built, redirected, unbuilt):
        p.create()
    built.entrypoint.build_tree()
    redirected.entrypoint.write_journal_entry(event='UNSAFE_redirect')
    assert len(PipeJournal.collect()) == 3
    frame = PipeJournal.collect(construct_only=True)
    assert set(frame['hash']) == {built.hash, redirected.hash}
    assert all(len(ps) == 1 for ps in frame['entrypaths'])


def test_collect_of_an_empty_lake(lake):
    frame = PipeJournal.collect()
    assert isinstance(frame, BuildJournalFrame) and len(frame) == 0
    assert len(PipeJournal.collect(construct_only=True)) == 0


def test_pipelines_are_not_anchors(lake):
    Flat().create()
    assert PipeJournal.ANCHOR not in dbx.anchors(lake)


def test_exported():
    assert dbx.Pipeline is Pipeline and dbx.PipeJournal is PipeJournal
    assert dbx.pipejournal is dbx.journals.pipejournal


def test_pipejournal_is_collect(lake):
    a, b = Flat(spec={'n': 1}), Flat(spec={'n': 2})
    a_entrypath = a.create().anchorkeypath
    b.create()
    frame = dbx.pipejournal()
    assert list(frame['hash']) == list(PipeJournal.collect()['hash']) == [b.hash, a.hash]
    assert list(dbx.pipejournal(hash=a.hash)['hash']) == [a.hash]
    entry = dbx.pipejournal(iloc=1)
    assert isinstance(entry, BuildJournalEntry) and entry['entrypaths'] == [a_entrypath]
    assert dbx.pipejournal(loc=0)['hash'] == b.hash


def test_a_pipeline_goes_on_to_its_entrypoints_builds(lake):
    a, b = Flat(spec={'n': 1}), Flat(spec={'n': 2})
    for p in (a, b):
        p.create()
    a.entrypoint.build_tree()
    entry = dbx.pipejournal(hash=a.hash, iloc=0)
    assert isinstance(entry, PipeJournalEntry)
    j = entry.buildjournal()
    assert set(j['hash']) == {a.entrypoint.hash} and set(j['anchor']) == {Root().anchor}
    assert 'build:end' in set(j['event']) and list(j['datetime']) == sorted(j['datetime'], reverse=True)
    assert entry.buildjournal(loc=j.index[0])['id'] == j.index[0]
    assert entry.buildjournal(iloc=0)['id'] == j.iloc[0]['id']
    assert len(entry.buildjournal(Leaf)) == 0 and entry.anchors() == [Root().anchor]
    assert [e['event'] for e in entry.dataentries(event='build:end')] == ['build:end']
    assert set(entry.constructed(Root().anchor)['event']) == {'build:end'}
    assert len(dbx.pipejournal(hash=b.hash, iloc=0).buildjournal()) == 0


def test_a_frame_of_pipelines_goes_on_to_all_their_entrypoints_builds(lake):
    a, b = Flat(spec={'n': 1}), Flat(spec={'n': 2})
    for p in (a, b):
        p.create()
        p.entrypoint.build_tree()
    Flat(spec={'n': 1}).create()  # Again: its entrypoint is read once.
    frame = dbx.pipejournal()
    assert isinstance(frame, PipeJournalFrame) and isinstance(frame.get(0), PipeJournalEntry)
    assert isinstance(frame[frame['hash'] == a.hash], PipeJournalFrame)
    j = frame.buildjournal(event='build:end')
    assert sorted(j['hash']) == sorted([a.entrypoint.hash, b.entrypoint.hash]) and j.index.is_unique
    assert set(frame[frame['hash'] == b.hash].buildjournal()['hash']) == {b.entrypoint.hash}
    assert len(frame.dataentries(event='build:end')) == 2


def test_an_entrypoints_builds_are_found_in_its_compacted_journal(lake):
    p = Flat()
    p.create()
    p.entrypoint.build_tree()
    before = sorted(dbx.pipejournal(iloc=0).buildjournal()['id'])
    BuildJournal.UNSAFE_compact([Root().anchor], OVERRIDE=True)
    assert sorted(dbx.pipejournal(iloc=0).buildjournal()['id']) == before


def test_journal_dispatches_pipelines(lake):
    Flat().create()
    for name in ('pipelines', PipeJournal.ANCHOR):
        assert list(dbx.journal(name)['hash']) == [Flat().hash]
    assert len(dbx.journal('pipelines', construct_only=True)) == 0


def test_constructed_entrypaths_are_on_the_datalakes_filesystem():
    """A bare entrypath -- as the datalake's host recorded it -- is looked for on the datalake, not here.

    Read over ssh, a datalake's entrypaths are paths on the remote host; a
    memory:// datalake stands in for one, its bare paths absent from the
    local disk.
    """
    import fsspec
    import pandas as pd
    from dbx.journals import Datalog, PipeJournal

    fs = fsspec.filesystem('memory')
    built, unbuilt = '/remote-lake/Model/v1', '/remote-lake/Model/v2'
    for path, event in ((built, 'build:end'), (unbuilt, 'build:start')):
        with fs.open(f'{path}/.journal/pkg.Model/journal/h/e.parquet', 'wb') as f:
            pd.DataFrame([{'event': event}]).to_parquet(f)
    found = PipeJournal._constructed_entrypaths_({built, unbuilt}, datalake='memory:///remote-lake',
                                                 storage_options={}, n_workers=2, log=Datalog())
    assert found == {built}


def test_collect_construct_only_counts_a_noted_entrypoint(lake):
    noted = Flat(spec={'n': 4})
    noted.create()
    noted.entrypoint.note('checked by hand')
    assert list(PipeJournal.collect(construct_only=True)['hash']) == [noted.hash]


def test_extra_construction_events_count_too(lake):
    """A still that only checkpointed -- `ckpt=<tag>`, never build:end -- counts with `ckpt` among the extra events."""
    ckpted, other = Flat(spec={'n': 5}), Flat(spec={'n': 6})
    for p in (ckpted, other):
        p.create()
    ckpted.entrypoint.write_journal_entry(event='ckpt=epoch=3-step=900.ckpt')
    other.entrypoint.write_journal_entry(event='ckptless')
    assert len(PipeJournal.collect(construct_only=True)) == 0
    assert list(PipeJournal.collect(construct_only=True, extra_construction_events=['ckpt'])['hash']) == [ckpted.hash]
    assert list(dbx.pipejournal(construct_only=True, extra_construction_events='ckpt')['hash']) == [ckpted.hash]


@pytest.mark.parametrize('event, counts', [('ckpt', True), ('ckpt=last', True), ('ckpt:save', True),
                                           ('ckptless', False), ('preckpt=1', False), ('build:start', False)])
def test_an_extra_event_matches_itself_and_what_follows_it_after_an_equals_or_a_colon(event, counts):
    import re

    assert bool(re.fullmatch(PipeJournal._is_event_(['ckpt']), event)) is counts


def test_entrypoint_events_are_the_constructed_events():
    """One notion of constructed: a pipeline's entry blocks count by the events a build journal's constructed() does."""
    from dbx.journals import CONSTRUCTED_EVENTS

    assert {f'^{e}$' for e in PipeJournal.ENTRYPOINT_EVENTS} == set(CONSTRUCTED_EVENTS)


@pytest.mark.parametrize('event', ['UNSAFE_copy_from:END', 'update', 'touch'])
def test_collect_construct_only_counts_a_copied_or_updated_entrypoint(lake, event):
    p = Flat(spec={'n': 7})
    p.create()
    p.entrypoint.write_journal_entry(event=event)
    assert list(PipeJournal.collect(construct_only=True)['hash']) == [p.hash]


def test_collect_valid_only_keeps_entrypoints_with_their_data(lake):
    """Built, redirected or copied in: not merely noted, touched or updated, nor an extra event, nor a failed build."""
    ps = {e: Flat(spec={'n': 10 + i}) for i, e in enumerate(
        ['build', 'UNSAFE_redirect', 'UNSAFE_copy_from:END', 'note', 'touch', 'update', 'ckpt=last', 'failed', 'none'])}
    for p in ps.values():
        p.create()
    ps['build'].entrypoint.build_tree()
    for e in ('UNSAFE_redirect', 'UNSAFE_copy_from:END', 'touch', 'update', 'ckpt=last'):
        ps[e].entrypoint.write_journal_entry(event=e)
    ps['note'].entrypoint.note('checked by hand')
    ps['failed'].entrypoint.write_journal_entry(event='build:end', columns={'exception': 'RuntimeError: no'})
    built = {ps[e].hash for e in ('build', 'UNSAFE_redirect', 'UNSAFE_copy_from:END')}
    assert set(PipeJournal.collect(valid_only=True)['hash']) == built
    assert set(PipeJournal.collect(valid_only=True, extra_construction_events=['ckpt'])['hash']) == built
    assert set(dbx.pipejournal(valid_only=True)['hash']) == built
    constructed = built | {ps[e].hash for e in ('note', 'touch', 'update', 'failed')}
    assert set(PipeJournal.collect(construct_only=True)['hash']) == constructed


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
    frame = PipeJournal.UNSAFE_compact(OVERRIDE=True).sort_values('pipeline')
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
    again = PipeJournal.UNSAFE_compact(OVERRIDE=True)
    assert list(again['action']) == ['unchanged'] and again['removed'].sum() == 0, "compacting again does nothing"


def test_compact_removes_the_directories_it_empties_but_the_pipelines_own(lake):
    for n in range(2):
        Flat(spec={'n': n}).create()
    frame = PipeJournal.UNSAFE_compact(OVERRIDE=True)
    pipeline_dir = os.path.join(lake, PipeJournal.ANCHOR, Flat().fqcn)
    assert frame['dirs'].sum() > 0
    assert not [d for d, sub, fs in os.walk(pipeline_dir) if not sub and not fs], "no directory left empty"
    assert sorted(PipeJournal.collect()['hash']) == sorted([Flat(spec={'n': n}).hash for n in range(2)])


def test_compacting_again_merges_and_drops_what_was_written_since(lake):
    for _ in range(2):
        Flat(spec={'n': 1}).create()
    PipeJournal.UNSAFE_compact(OVERRIDE=True)
    for _ in range(2):
        Flat(spec={'n': 1}).create()     # duplicates of the compacted entry
    Flat(spec={'n': 2}).create()         # and a new pipeline
    frame = PipeJournal.UNSAFE_compact(OVERRIDE=True)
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
    PipeJournal.UNSAFE_compact(OVERRIDE=True)
    kept = PipeJournal.read(f"{PipeJournal.ANCHOR}/{p.anchor}", datalake=lake, index=None)
    assert sorted(kept['event']) == ['create', 'job:submit']
    assert sorted(BuildJournalEntry(row).read('note') for _, row in kept.iterrows()) == ['a run', 'newer']
    assert len([f for f in _journal_files(lake) if f.endswith('.txt')]) == 2, "the dropped entry's note is gone"


def test_a_compacted_pipeline_entry_is_found_by_its_hash(lake):
    """`read_hash` looks where `PipeJournal.UNSAFE_compact` writes: not the whole journal read for one hash."""
    for _ in range(2):
        Flat(spec={'n': 1}).create()
    PipeJournal.UNSAFE_compact(OVERRIDE=True)
    found = BuildJournal.read_hash(f"{PipeJournal.ANCHOR}/{Flat().anchor}", Flat(spec={'n': 1}).hash, datalake=lake)
    assert found is not None and list(found['event']) == ['create']


def test_compact_unjournaled_removes_the_pipelines_not_journaled_but_spared(lake):
    Flat().create()
    for cls in (Quiet, Spared):
        p = cls()
        PipeJournal.write(p, 'create', entrypath=p.create().anchorkeypath)    # as written before JOURNAL
    frame = PipeJournal.UNSAFE_compact(unjournaled=True, spare=['Spared'], OVERRIDE=True).set_index('pipeline')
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
    frame = PipeJournal.UNSAFE_compact(unjournaled=True, OVERRIDE=True)
    assert list(frame['action']) == ['compacted'] and list(frame['dropped']) == [1]
    assert list(frame['note']) == ['not importable here; JOURNAL unchecked']


def test_compact_asks_first(lake, monkeypatch):
    for _ in range(2):
        Flat(spec={'n': 1}).create()
    monkeypatch.setattr('builtins.input', lambda prompt: 'n')
    assert PipeJournal.UNSAFE_compact() is None
    assert len(PipeJournal.read(PipeJournal.ANCHOR, datalake=lake)) == 2


def test_compact_some_anchors(lake):
    for _ in range(2):
        Flat(spec={'n': 1}).create()
        p = Spared()
        PipeJournal.write(p, 'create', entrypath=p.create().anchorkeypath)
    frame = PipeJournal.UNSAFE_compact([Flat().fqcn], OVERRIDE=True)
    assert list(frame['pipeline']) == [Flat().fqcn]
    entries = PipeJournal.read(PipeJournal.ANCHOR, datalake=lake)
    assert sorted(entries['hash']) == sorted([Flat(spec={'n': 1}).hash] + [Spared().hash] * 2)


def test_a_command_finds_the_pipeline_entries_it_wrote(lake, monkeypatch):
    """`read_refs` looks for a pipeline's entry where `PipeJournal` files it: under `.pipelines`, not its anchor."""
    import json
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
    dbx.exec("Flat(spec={'n': 4}).create()", Flat=Flat)
    row = dbx.execjournal(iloc=0)
    frame = row.buildjournal()
    assert 'create' in set(frame['event'])
    [ref] = [r for r in BuildJournal.session_entries(row['session'], datalake=lake)
             if json.loads(r)['anchor'] == Flat(spec={'n': 4}).anchor]
    assert json.loads(ref)['journal'] == PipeJournal.ANCHOR
    # A reference from before it said which journal: found under .pipelines all the same.
    old = json.dumps({k: v for k, v in json.loads(ref).items() if k != 'journal'}, sort_keys=True)
    assert list(BuildJournal.read_refs([old])['event']) == ['create']
