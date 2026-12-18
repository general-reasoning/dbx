"""
`BuildJournal`: the handle a datablock writes its journal through and reads it with.

Constructing one touches no storage; `read()` reads, `write()` writes. A
handle has a `session` fixed for its lifetime and written to every entry,
and remembers a reference to every entry it wrote (`written_entries()`).
"""
import copy
import functools
import json
import os
import pickle
import time
from dataclasses import dataclass
from typing import Annotated

import typing_extensions

import pandas as pd
import pytest

import dbx
from dbx.datablocks import (DEFAULT_BUILDJOURNAL, Datablock, BuildJournal,
                            BuildJournalEntry, BuildJournalFrame, Datastack)
from dbx.journals import side_file


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Built(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('data')


def block(tmp_path, x=1, **kwargs):
    return Built(datalake=str(tmp_path), spec={'x': x}, **kwargs)


def ids(refs):
    """The entry ids *refs* -- `BuildJournal.entry_ref`s -- name, in order."""
    return [json.loads(r)['id'] for r in refs]


def written_order(b, **filters):
    """The ids of *b*'s anchor's entries, oldest first: the order they were written."""
    return list(b.buildjournal(**filters).sort_values('datetime')['id'])


class Stack(Datastack):
    DATABLOCK = Built
    TOPICS = {'meta': 'meta.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 2

    @property
    def n_datablocks(self):
        return self.var.n

    def __datablock__(self, idx):
        return Built(datalake=self.datalake, spec={'x': idx})


class TestReadingIsAQuery:
    """Reading a journal is a query over storage: it takes no handle, and a handle reads nothing."""

    def test_construction_reads_nothing(self, tmp_path):
        """A root that does not exist is only an error once something reads it."""
        BuildJournal()
        with pytest.raises(FileNotFoundError):
            BuildJournal.read('some.Anchor', datalake=str(tmp_path / 'nowhere'))

    def test_read_returns_the_frame(self, tmp_path):
        b = block(tmp_path)
        b.build()
        frame = BuildJournal.read(b.anchor, datalake=str(tmp_path))
        assert isinstance(frame, BuildJournalFrame) and sorted(frame['event']) == ['build:end', 'build:start']
        assert isinstance(BuildJournal.read(b.anchor, loc=0, datalake=str(tmp_path)), BuildJournalEntry)

    def test_a_datablock_reads_under_its_own_datalake(self, tmp_path, monkeypatch):
        """Whatever the default datalake is."""
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path / 'elsewhere'))
        b = block(tmp_path / 'lake')
        b.build()
        assert len(b.buildjournal(event='build:end')) == 1


class TestADatablockHasNoJournalOfItsOwn:
    """Which session an entry goes under is the open `with`'s to say, never a datablock's."""

    def test_buildjournal_is_not_an_argument(self, tmp_path):
        with pytest.raises(TypeError, match=r"with dbx\.BuildJournal\(\)"):
            block(tmp_path, buildjournal=BuildJournal())

    def test_with_no_scope_open_the_process_default(self, tmp_path):
        assert BuildJournal.current() is DEFAULT_BUILDJOURNAL
        b = block(tmp_path)
        b.build()
        assert b.buildjournal(loc=0).pretty.session == DEFAULT_BUILDJOURNAL.session

    def test_a_handle_is_shared_not_copied(self):
        dj = BuildJournal()
        assert copy.copy(dj) is dj and copy.deepcopy(dj) is dj


def _identity(b):
    return dict(hash=b.hash, code=b.code, key=b.key, anchorkeypath=b.anchorkeypath,
                signature=b.signaturestr(), type=b.typestr(), quote=b.quote(), cite=b.cite())


@pytest.mark.pinned
class TestAJournalIsNotIdentity:
    """Which journal a block writes through says nothing about what the block IS.

    A journal is where the record of a build goes. If it reached the
    signature, the same configuration run under two `dbx.exec` commands --
    two sessions -- would be two blocks, keyed apart, built twice, and each
    unable to find the other's data.
    """

    @pytest.mark.parametrize('cls, spec', [(Built, {'x': 3}), (Stack, {'n': 2})])
    def test_every_way_of_getting_one_leaves_identity_alone(self, tmp_path, cls, spec):
        url = str(tmp_path)
        ref = _identity(cls(datalake=url, spec=spec))
        # Two sessions -- two commands -- and a block carried across each way it travels.
        for dj in (BuildJournal(), BuildJournal()):
            with dj:
                scoped = cls(datalake=url, spec=spec)
                assert BuildJournal.current() is dj
                for b in (scoped, scoped.set(tag=None), pickle.loads(pickle.dumps(scoped))):
                    assert _identity(b) == ref

    def test_nor_that_of_the_blocks_it_is_handed_to(self, tmp_path):
        plain = Stack(datalake=str(tmp_path))
        with BuildJournal():
            scoped = Stack(datalake=str(tmp_path))
            for i in range(plain.n_blocks):
                assert _identity(scoped.block(i)) == _identity(plain.block(i))

    def test_the_guard_distinct_blocks_stay_distinct(self, tmp_path):
        """So the parity above cannot pass by everything collapsing to one value."""
        assert block(tmp_path, x=1).hash != block(tmp_path, x=2).hash


class TestSession:

    def test_fixed_for_the_lifetime_and_distinct_between_handles(self):
        dj = BuildJournal()
        assert dj.session == dj.session
        assert BuildJournal().session != dj.session

    def test_written_to_every_entry(self, tmp_path):
        with BuildJournal() as dj:
            b = block(tmp_path)
            b.write_journal_entry(event='note')
            b.write_journal_entry(event='note')
        j = b.buildjournal()
        assert list(j['session']) == [dj.session] * 2
        assert b.buildjournal(loc=0).pretty.session == dj.session

    def test_distinct_from_the_tree(self, tmp_path):
        with BuildJournal() as dj:
            block(tmp_path, tree='TREE').write_journal_entry(event='note')
        entry = block(tmp_path).buildjournal(loc=0).pretty
        assert (entry.tree, entry.session) == ('TREE', dj.session)

    def test_survives_pickling(self):
        """The session crosses; the written entries are the copy's own to collect."""
        with BuildJournal() as dj:
            dj._record_(json.dumps({'anchor': 'a.B', 'hash': 'h', 'id': 'i'}))
        again = pickle.loads(pickle.dumps(dj))
        assert again.session == dj.session and again.written_entries() == []

    def test_a_filter(self, tmp_path):
        with BuildJournal() as mine:
            block(tmp_path, x=1).build()
        with BuildJournal():
            block(tmp_path, x=2).build()
        assert len(block(tmp_path).buildjournal(session=mine.session, event='build:end')) == 1


class TestWrittenEntries:

    def test_every_entry_once_in_write_order(self, tmp_path):
        with BuildJournal() as dj:
            b = block(tmp_path)
            written = [b.write_journal_entry(event=e) for e in ('one', 'two', 'three')]
        refs = dj.written_entries()
        assert ids(refs) == written
        assert all(json.loads(r)['hash'] == b.hash and json.loads(r)['anchor'] == b.anchor for r in refs)

    def test_read_back_by_reference_wherever_filed(self, tmp_path):
        """The references find the entries in their own files, and compacted too."""
        with BuildJournal() as dj:
            b = block(tmp_path)
            b.build()
        assert list(BuildJournal.read_refs(dj.written_entries())['event']) == ['build:start', 'build:end']
        BuildJournal.UNSAFE_compact([b.anchor], datalake=str(tmp_path), OVERRIDE=True, allow_unlocked=True)
        assert list(BuildJournal.read_refs(dj.written_entries())['event']) == ['build:start', 'build:end']

    def test_only_this_handles(self, tmp_path):
        dj = BuildJournal()
        block(tmp_path, x=1).build()
        assert dj.written_entries() == []


class TestLegacySessionColumn:
    """`session` named the TREE until it was renamed; now it is its own column.

    A journal spanning both has rows of each kind, and each is read by its own
    meaning: decided per row, by whether the row has a `tree`.
    """

    def test_old_and_new_rows_in_one_journal(self, tmp_path):
        with BuildJournal() as dj:
            b = block(tmp_path, tree='NEW-TREE')
            b.write_journal_entry(event='note')
        new_path = b.buildjournal(iloc=0)['journal_entry_path']
        old = pd.read_parquet(new_path).drop(columns=['tree', 'session', 'id'])
        old['session'] = 'OLD-TREE'
        old['datetime'] = '2020-01-01T00-00-00.000000'
        old.to_parquet(new_path.replace('-journal-', '-journal-old-'))

        j = b.buildjournal()
        new_row, old_row = j.iloc[0], j.iloc[1]
        assert (new_row['tree'], new_row['session']) == ('NEW-TREE', dj.session)
        assert old_row['tree'] == 'OLD-TREE' and pd.isna(old_row['session'])


class TestWithScope:
    """`with BuildJournal()` is the session of every entry written while it is open."""

    def test_entries_inside_go_under_it(self, tmp_path):
        with BuildJournal() as dj:
            assert BuildJournal.current() is dj
            b = block(tmp_path)
            b.build()
        assert BuildJournal.current() is DEFAULT_BUILDJOURNAL
        assert ids(dj.written_entries()) == written_order(b)

    def test_decided_when_it_writes_not_when_it_was_made(self, tmp_path):
        """Built after the inner `with` closed: the next one out, and nothing to the closed one."""
        with BuildJournal() as outer:
            with BuildJournal() as inner:
                b = block(tmp_path)
            b.build()
        assert inner.written_entries() == []
        assert ids(outer.written_entries()) == written_order(b)

    def test_with_none_left_the_default(self, tmp_path):
        with BuildJournal() as dj:
            b = block(tmp_path)
        b.build()
        assert dj.written_entries() == []
        assert b.buildjournal(loc=0).pretty.session == DEFAULT_BUILDJOURNAL.session

    def test_the_innermost_wins_and_nesting_unwinds(self):
        with BuildJournal() as outer:
            with BuildJournal() as inner:
                assert BuildJournal.current() is inner
            assert BuildJournal.current() is outer
        assert BuildJournal.current() is DEFAULT_BUILDJOURNAL

    def test_threads_see_the_main_threads(self, tmp_path):
        """Why it is process-wide and not a ContextVar: a thread pool's callables build datablocks too."""
        from concurrent.futures import ThreadPoolExecutor
        with BuildJournal() as dj:
            with ThreadPoolExecutor(2) as ex:
                seen = list(ex.map(lambda i: BuildJournal.current(), range(2)))
        assert all(j is dj for j in seen)

    def test_a_threads_own_is_its_own(self):
        """A `with` opened in a thread is that thread's: its siblings, and the main thread, do not see it."""
        import threading
        opened, release, seen = threading.Event(), threading.Event(), {}

        def worker():
            with BuildJournal() as mine:
                seen['worker'], seen['mine'] = BuildJournal.current(), mine
                opened.set()
                release.wait(10)
            seen['after'] = BuildJournal.current()

        with BuildJournal() as dj:
            t = threading.Thread(target=worker)
            t.start()
            opened.wait(10)
            seen['main'] = BuildJournal.current()
            release.set()
            t.join(10)
        assert seen['worker'] is seen['mine'] and seen['main'] is dj
        assert seen['after'] is dj

    def test_no_dfn_is_recorded(self, tmp_path):
        """A datablock's definition is read off its quote, its spec and its kwargs: no entry records a dfn of its own."""
        b = block(tmp_path)
        b.build()
        entry = b.buildjournal(iloc=0)
        assert 'dfn' not in entry.index and not hasattr(entry.pretty, 'dfn')
        assert not os.path.exists(os.path.join(b.anchorkeypath, '.journal', b.fqcn, 'dfn'))


class TestExec:
    """One `dbx.exec` is one session, and its exec-journal row lists what it wrote."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def _row(self, tmp_path):
        from dbx.databits import read_exec_journal
        return read_exec_journal(datalake=str(tmp_path), iloc=0)

    def test_datablocks_share_one_session_and_the_row_lists_their_entries(self, tmp_path):
        a, b = dbx.exec("a = Built(datalake=root, spec={'x': 1}); b = Built(datalake=root, spec={'x': 2}); "
                        "a.build(); b.build(); (a, b)", Built=Built, root=str(tmp_path))
        row = self._row(tmp_path)
        session = row['session']
        assert session != DEFAULT_BUILDJOURNAL.session
        # The command is over, so its scope is closed and they write elsewhere now.
        assert BuildJournal.current() is DEFAULT_BUILDJOURNAL
        written = [blk.buildjournal(hash=blk.hash) for blk in (a, b)]
        assert sorted(ids(row['buildjournal_entries'])) == sorted(i for j in written for i in j['id'])
        assert {s for j in written for s in j['session']} == {session}

    def test_a_datablock_constructed_deep_inside_is_covered(self, tmp_path):
        def pipeline():
            blk = Built(datalake=str(tmp_path), spec={'x': 5})
            blk.build()
            return None
        dbx.exec("pipeline()", pipeline=pipeline)
        assert len(self._row(tmp_path)['buildjournal_entries']) == 2, "its build's start and end"

    def test_a_failing_command_still_records_what_it_wrote(self, tmp_path):
        with pytest.raises(ZeroDivisionError):
            dbx.exec("Built(datalake=root, spec={'x': 1}).build(); 1/0", Built=Built, root=str(tmp_path))
        assert len(self._row(tmp_path)['buildjournal_entries']) == 2, "its build's start and end"

    def test_one_row_written_when_the_command_is_over(self, tmp_path):
        from dbx.databits import read_exec_journal
        seen = []
        dbx.exec("seen.append(len(read(datalake=root)))", seen=seen, read=read_exec_journal, root=str(tmp_path))
        assert seen == [0]
        assert len(read_exec_journal(datalake=str(tmp_path))) == 1

    def test_a_failing_command_is_one_row_too(self, tmp_path):
        from dbx.databits import read_exec_journal
        with pytest.raises(ZeroDivisionError):
            dbx.exec("1/0")
        assert len(read_exec_journal(datalake=str(tmp_path))) == 1

    def test_the_scope_closes_with_the_command(self, tmp_path):
        dbx.exec("1 + 1")
        assert BuildJournal.current() is DEFAULT_BUILDJOURNAL

    def test_a_nested_exec_joins_the_session(self, tmp_path):
        outer = dbx.exec("dbx.exec('Built(datalake=root, spec={\"x\": 3})', Built=Built, root=root)",
                         Built=Built, root=str(tmp_path), dbx=dbx)
        from dbx.databits import read_exec_journal
        rows = read_exec_journal(datalake=str(tmp_path))
        assert rows['session'].nunique() == 1 and len(rows) == 2


class TestExecJournal:
    """The exec journal's frame and entry, and the way back to what a command wrote."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def _run(self, tmp_path):
        return dbx.exec("a = Built(datalake=root, spec={'x': 1}); b = Built(datalake=root, spec={'x': 2}); "
                        "a.build(); b.build(); (a, b)  # two", Built=Built, root=str(tmp_path))

    def test_the_types(self, tmp_path):
        from dbx.databits import ExecJournalEntry, ExecJournalFrame
        self._run(tmp_path)
        assert isinstance(dbx.journal(), ExecJournalFrame)
        assert isinstance(dbx.journal(iloc=0), ExecJournalEntry)
        row_id = dbx.journal(iloc=0)['id']
        assert isinstance(dbx.journal().get(row_id), ExecJournalEntry)

    def test_an_entry_gives_back_what_it_wrote_in_order(self, tmp_path):
        a, b = self._run(tmp_path)
        entries = dbx.journal(iloc=0).dataentries()
        assert all(isinstance(e, BuildJournalEntry) for e in entries)
        assert [(e.pretty.hash, e['event']) for e in entries] == [
            (a.hash, 'build:start'), (a.hash, 'build:end'), (b.hash, 'build:start'), (b.hash, 'build:end')]
        assert [e.pretty.typestr() for e in entries] == [a.typestr()] * 2 + [b.typestr()] * 2

    def test_a_filter_then_entries(self, tmp_path):
        self._run(tmp_path)
        dbx.exec("Built(datalake=root, spec={'x': 9}).build()  # other", Built=Built, root=str(tmp_path))
        row_id = dbx.journal(comment='two', iloc=0)['id']
        assert len(dbx.journal(id=row_id).dataentries()) == 4
        assert len(dbx.journal().dataentries()) == 6

    def test_a_command_that_wrote_nothing(self, tmp_path):
        dbx.exec("1 + 1")
        assert dbx.journal(iloc=0).dataentries() == []

    def test_rerun_executes_it_again_as_a_new_command(self, tmp_path):
        """A rebuild of a valid datablock writes nothing, so the command writes a note -- which always writes."""
        s = "b = Built(datalake=root, spec={'x': 4}); b.write_journal_entry(event='note'); b.hash"
        h = dbx.exec(s, Built=Built, root=str(tmp_path))
        first = dbx.journal(iloc=0)
        assert first.rerun(Built=Built, root=str(tmp_path)) == h
        rows = dbx.journal()
        assert len(rows) == 2 and rows['exec'].nunique() == 1
        assert rows.iloc[0]['session'] != first['session']
        assert len(dbx.journal(iloc=0).dataentries()) == 1


class TestRepr:
    """`repr()`: every kwarg, where `quote()` keeps only what reconstructs a datablock."""

    def test_it_carries_what_quote_leaves_out(self, tmp_path):
        b = block(tmp_path, tree='T-1')
        r, q = b.repr(), b.quote()
        for text in ("tree='T-1'", 'use_specializations=None'):
            assert text in r and text not in q

    def test_every_dfn_key_is_rendered(self, tmp_path):
        b = block(tmp_path)
        r = b.repr()
        # url and anchor as quote() renders them: only when given, so that a
        # datablock rooted by DBX_DATALAKE stays relocatable.
        assert all(f"{k}=" in r for k in b.dfn if not k.startswith('__') and k not in ('url', 'anchor'))

    def test_the_tree_is_the_one_the_datablock_has(self, tmp_path):
        """Generated on first access -- and repr() renders it, not the None before it."""
        b = block(tmp_path)
        assert f"tree={b.tree!r}" in b.repr()

    def test_evaluable_back_to_the_same_datablock(self, tmp_path):
        b = block(tmp_path, tag='t')
        again = dbx.eval(b.repr())
        assert (again.hash, again.tree, again.repr()) == (b.hash, b.tree, b.repr())

    def test_a_nested_datablock_renders_as_its_own_repr(self, tmp_path):
        inner = block(tmp_path, tree='INNER')

        class Outer(Datablock):
            TOPICS = {'o': 'o.txt'}

            @dataclass
            class VAR(Datablock.VAR):
                child: Datablock = None

        outer = Outer(datalake=str(tmp_path), spec={'child': inner})
        # Written bare, not as a string: escaped, it doubled its backslashes at every level.
        assert f"'child': {inner.repr()[1:]}" in outer.repr()
        assert f"'child': {inner.quote()[1:]}" in outer.quote()

    def test_recorded_in_the_journal_and_read_back(self, tmp_path):
        b = block(tmp_path)
        b.build()
        entry = b.buildjournal(loc=0)
        assert entry.pretty.repr() == b.repr()
        assert entry.read('repr') == b.repr()
        d = entry.pretty.to_dict()
        assert (d['repr'], d['quote'], d['cite']) == (b.repr(), b.quote(), b.cite())


class TestExecTimes:

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def test_start_and_end_with_datetime_the_start(self, tmp_path):
        import time
        from dbx.databits import read_exec_journal
        dbx.exec("sleep(0.05)", sleep=time.sleep)
        row = read_exec_journal(datalake=str(tmp_path), iloc=0)
        assert row['datetime'] == row['exec:start:datetime']
        assert row['exec:end:datetime'] > row['exec:start:datetime']

    def test_a_failing_command_has_both(self, tmp_path):
        from dbx.databits import read_exec_journal
        with pytest.raises(ZeroDivisionError):
            dbx.exec("1/0")
        row = read_exec_journal(datalake=str(tmp_path), iloc=0)
        assert row['exec:start:datetime'] and row['exec:end:datetime']


class TestExecOutcome:
    """`success`, `exception` and `traceback`: whether a command raised, what, and where."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def test_a_command_that_returned(self, tmp_path):
        dbx.exec("1 + 1")
        row = dbx.execjournal(index=None).iloc[0]
        assert row['success'] == True
        assert row['exception'] is None and row['traceback'] is None

    def test_a_command_that_raised_is_recorded_and_still_raises(self, tmp_path):
        with pytest.raises(ZeroDivisionError):
            dbx.exec("1/0")
        row = dbx.execjournal(index=None).iloc[0]
        assert row['success'] == False
        assert row['exception'] == 'ZeroDivisionError: division by zero'
        assert 'ZeroDivisionError' in row['traceback'] and '<dbx.exec>' in row['traceback']

    def test_the_columns_follow_the_end_time_and_success_is_last(self, tmp_path):
        dbx.exec("1 + 1")
        cols = list(dbx.execjournal().columns)
        i = cols.index('exec:end:datetime')
        assert cols[i + 1:i + 3] == ['exception', 'traceback']
        assert cols[-2:] == ['comment', 'success']

    def test_filtered_by(self, tmp_path):
        dbx.exec("1 + 1")
        with pytest.raises(ZeroDivisionError):
            dbx.exec("1/0")
        assert list(dbx.execjournal(success=False)['exec']) == ['1/0']
        assert list(dbx.execjournal(success=True)['exec']) == ['1 + 1']
        assert list(dbx.execjournal(exception='ZeroDivision')['exec']) == ['1/0']

    def test_a_row_from_before_the_columns_still_reads_first(self, tmp_path):
        dbx.exec("1 + 1")
        exec_dir = os.path.join(str(tmp_path), '.exec', '.journal')
        [f] = os.listdir(exec_dir)
        path = os.path.join(exec_dir, f)
        pd.read_parquet(path).drop(columns=['success', 'exception', 'traceback']).to_parquet(path)
        dbx.exec("2 + 2")
        cols = list(dbx.execjournal().columns)
        i = cols.index('exec:end:datetime')
        assert cols[i + 1:i + 3] == ['exception', 'traceback']
        assert cols[-2:] == ['comment', 'success']


class TestJournalIndex:
    """`dbx.journal()` indexes by `id` by default; `index=None` numbers it."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def test_the_exec_journal_by_default(self, tmp_path):
        dbx.exec("1 + 1")
        frame = dbx.journal()
        row_id = frame.iloc[0]['id']
        assert list(frame.index) == [row_id]
        assert dbx.journal(loc=row_id)['exec'] == '1 + 1'
        assert dbx.journal(loc=row_id)['id'] == row_id, "the column stays a column"

    def test_a_datablock_journal_by_default(self, tmp_path):
        b = block(tmp_path)
        b.build()
        entry_id = b.buildjournal(iloc=0)['id']
        assert dbx.journal(Built, datalake=str(tmp_path), loc=entry_id).pretty.id == entry_id

    def test_none_numbers_it(self, tmp_path):
        dbx.exec("1 + 1")
        assert list(dbx.journal(index=None).index) == [0]
        assert dbx.journal(index=None, loc=0)['exec'] == '1 + 1'

    def test_a_journal_with_no_id_column_is_left_numbered(self):
        frame = dbx.journal(pd.DataFrame({'hash': ['h'], 'anchor': ['a.B']}))
        assert list(frame.index) == [0]

    def test_an_explicit_column_must_exist(self):
        with pytest.raises(KeyError):
            dbx.journal(pd.DataFrame({'hash': ['h']}), index='id')


class TestExecJournalShape:

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def test_when_then_exec_first_comment_and_success_last(self, tmp_path):
        dbx.exec("1 + 1  # why")
        cols = list(dbx.journal().columns)
        assert cols[:2] == ['datetime', 'exec'] and cols[-2:] == ['comment', 'success']
        assert 'buildjournal_entries' in cols and 'written_entries' not in cols

    def test_a_row_under_the_old_column_name_still_reads(self, tmp_path):
        import os
        dbx.exec("Built(datalake=root, spec={'x': 1}).build()", Built=Built, root=str(tmp_path))
        exec_dir = os.path.join(str(tmp_path), '.exec', '.journal')
        [f] = os.listdir(exec_dir)
        old = pd.read_parquet(os.path.join(exec_dir, f)).rename(
            columns={'buildjournal_entries': 'written_entries'})
        old.to_parquet(os.path.join(exec_dir, f))
        dbx.exec("2 + 2")
        rows = dbx.journal(index=None)
        assert 'written_entries' not in rows.columns
        assert [len(v) for v in rows['buildjournal_entries']] == [0, 2]

    @pytest.mark.parametrize('old_column', ['written_entries', 'datajournal_entries'])
    def test_a_row_under_an_old_column_name_reads_under_buildjournal_entries(self, tmp_path, old_column):
        import os
        dbx.exec("Built(datalake=root, spec={'x': 1}).build()", Built=Built, root=str(tmp_path))
        exec_dir = os.path.join(str(tmp_path), '.exec', '.journal')
        [f] = os.listdir(exec_dir)
        written = pd.read_parquet(os.path.join(exec_dir, f))
        old = written.rename(columns={'buildjournal_entries': old_column})
        old.to_parquet(os.path.join(exec_dir, f))
        dbx.exec("2 + 2")
        rows = dbx.journal(index=None)
        assert old_column not in rows.columns
        assert [len(v) for v in rows['buildjournal_entries']] == [0, 2]
        assert list(rows['buildjournal_entries'].iloc[1]) == list(written['buildjournal_entries'].iloc[0])

    def test_buildjournal_is_a_frame_of_what_it_wrote(self, tmp_path):
        a, b = dbx.exec("a = Built(datalake=root, spec={'x': 1}); b = Built(datalake=root, spec={'x': 2}); "
                        "a.build(); b.build(); (a, b)", Built=Built, root=str(tmp_path))
        entry = dbx.journal(iloc=0)
        frame = entry.buildjournal()
        assert isinstance(frame, BuildJournalFrame)
        assert list(frame['hash']) == [a.hash, a.hash, b.hash, b.hash]
        assert list(frame['id']) == [e['id'] for e in entry.dataentries()]
        assert list(dbx.journal().buildjournal()['hash']) == [a.hash, a.hash, b.hash, b.hash]

    def test_a_command_that_wrote_nothing_has_an_empty_frame(self, tmp_path):
        dbx.exec("1 + 1")
        frame = dbx.journal(iloc=0).buildjournal()
        assert isinstance(frame, BuildJournalFrame) and len(frame) == 0

    def test_rerun_prints_the_shell_line_first(self, tmp_path, capsys):
        dbx.exec("x = \"$HOME\"; 1 + 1  # c", )
        dbx.journal(iloc=0).rerun()
        out = capsys.readouterr().out
        assert out.splitlines()[0] == 'dbx.pprint "x = \\"\\$HOME\\"; 1 + 1  # c"'


class TestFilterPatterns:
    """A filter value is a substring, a regex, or a glob -- any one matching is a match."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    @pytest.fixture
    def ids(self):
        return ['a6ff00', 'b0a6c1', 'c1d2e3']

    @pytest.mark.parametrize('pattern, expected', [
        ('^a6', ['a6ff00']),                  # regex, anchored
        ('a6', ['a6ff00', 'b0a6c1']),         # substring
        ('*a6*', ['a6ff00', 'b0a6c1']),       # glob, anywhere
        ('a6*', ['a6ff00']),                  # glob, at the start
        ('*e3', ['c1d2e3']),                  # glob, at the end
        ('^zz', []),
    ])
    def test_a_frame(self, ids, pattern, expected):
        frame = dbx.journal(pd.DataFrame({'id': ids, 'hash': ['h'] * 3}), id=pattern, index=None)
        assert sorted(frame['id']) == expected

    def test_the_datablock_journal(self, tmp_path):
        b = block(tmp_path)
        b.build()
        entry_id = b.buildjournal(iloc=0)['id']
        assert len(b.buildjournal(id=f'^{entry_id[:4]}')) == 1
        assert len(b.buildjournal(id=f'*{entry_id[2:6]}*')) == 1
        assert len(b.buildjournal(id='^nomatch')) == 0

    def test_the_exec_journal(self, tmp_path):
        dbx.exec("1 + 1")
        row_id = dbx.journal(iloc=0)['id']
        assert len(dbx.journal(id=f'^{row_id[:4]}')) == 1
        assert len(dbx.journal(id=f'*{row_id[3:7]}*')) == 1


class Other(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        fail: bool = False

    def __build__(self):
        if self.var.fail:
            raise RuntimeError("boom")
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('data')


class TestAFailedBuildRecordsWhy:
    """A build that raises writes its exception and traceback into its build:exception entry."""

    def test_the_exception_and_its_traceback(self, tmp_path):
        with pytest.raises(RuntimeError, match='boom'):
            Other(datalake=str(tmp_path), spec={'fail': True}).build()
        entry = Other(datalake=str(tmp_path), spec={'fail': True}).buildjournal(event='build:exception', iloc=0)
        assert entry['exception'] == 'RuntimeError: boom'
        assert entry['traceback'].startswith('Traceback (most recent call last):')
        assert 'raise RuntimeError("boom")' in entry['traceback']

    def test_a_build_that_ends_records_none(self, tmp_path):
        Other(datalake=str(tmp_path)).build()
        j = Other(datalake=str(tmp_path)).buildjournal()
        assert 'exception' not in j.columns or j['exception'].isna().all()


class TestConstructed:
    """What a command CONSTRUCTED: built, redirected, copied in, or noted -- by anchor."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def _run(self, tmp_path):
        return dbx.exec(
            "a = Built(datalake=root, spec={'x': 1}); b = Built(datalake=root, spec={'x': 2}); o = Other(datalake=root); "
            "a.build(); b.build(); o.build(); "
            "n = Built(datalake=root, spec={'x': 3}); n.write_journal_entry(event='note'); (a, b, o)",
            Built=Built, Other=Other, root=str(tmp_path))

    def test_by_anchor(self, tmp_path):
        a, b, o = self._run(tmp_path)
        n = Built(datalake=str(tmp_path), spec={'x': 3})
        entry = dbx.journal(iloc=0)
        assert entry.anchors() == sorted({a.anchor, o.anchor})
        got = entry.constructed()
        assert set(got) == {a.anchor, o.anchor}
        assert sorted(got[a.anchor]['hash']) == sorted([a.hash, b.hash, n.hash]), "a noted datablock is constructed too"
        assert list(got[o.anchor]['hash']) == [o.hash]
        one = entry.constructed(a.anchor)
        assert isinstance(one, BuildJournalFrame) and len(one) == 3
        assert set(one['event']) == {'build:end', 'note'}

    def test_a_failed_build_was_not_constructed(self, tmp_path):
        with pytest.raises(RuntimeError):
            dbx.exec("Other(datalake=root, spec={'fail': True}).build()", Other=Other, root=str(tmp_path))
        entry = dbx.journal(iloc=0)
        assert list(entry.buildjournal()['event']) == ['build:start', 'build:exception']
        assert entry.constructed() == {}

    def test_other_filters_add_to_the_event_default(self, tmp_path):
        a, b, o = self._run(tmp_path)
        entry = dbx.journal(iloc=0)
        assert list(entry.constructed(a.anchor, hash=f"^{b.hash}")['hash']) == [b.hash]
        # event=None drops the default: the note is back, and the builds' starts.
        assert len(entry.constructed(a.anchor, event=None)) == 5

    def test_the_events_are_matched_exactly(self):
        from dbx.journals import _constructed_
        frame = BuildJournalFrame(pd.DataFrame({
            'anchor': ['s.S'] * 11,
            'hash': ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'h7', 'h8', 'h9', 'h10', 'h11'],
            'event': ['UNSAFE_redirect', 'UNSAFE_redirect_datablocks:end', 'build:end',
                      'build_tree:x:end', 'UNSAFE_copy_from:END', 'note', 'note:checked', 'update', 'update:begin',
                      'touch', 'touched'],
        }))
        assert list(_constructed_(frame, 's.S', {})['hash']) == ['h1', 'h3', 'h5', 'h6', 'h8', 'h10']

    def test_over_a_frame_of_commands(self, tmp_path):
        a, b, o = self._run(tmp_path)
        dbx.exec("Built(datalake=root, spec={'x': 9}).build()", Built=Built, root=str(tmp_path))
        got = dbx.journal().constructed()
        assert len(got[a.anchor]) == 4 and len(got[o.anchor]) == 1, "two builds and a note, then a build"


class TestExecJournalBuildJournalParameters:
    """`ExecJournalEntry.buildjournal` / `ExecJournalFrame.buildjournal` take what `dbx.buildjournal` takes."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def _run(self, tmp_path):
        return dbx.exec(
            "a = Built(datalake=root, spec={'x': 1}); o = Other(datalake=root); a.build(); o.build(); "
            "n = Built(datalake=root, spec={'x': 3}); n.write_journal_entry(event='note'); (a, o, n)",
            Built=Built, Other=Other, root=str(tmp_path))

    def test_indexed_by_id_as_buildjournal_is(self, tmp_path):
        a, o, n = self._run(tmp_path)
        frame = dbx.execjournal(iloc=0).buildjournal()
        assert list(frame.index) == list(frame['id'])
        assert list(dbx.execjournal(iloc=0).buildjournal(index=None).index) == [0, 1, 2, 3, 4]

    def test_by_anchor_class_string_or_datablock(self, tmp_path):
        a, o, n = self._run(tmp_path)
        e = dbx.execjournal(iloc=0)
        for anchor in (Built, Built.anchor, a):
            assert sorted(e.buildjournal(anchor)['hash']) == sorted([a.hash, a.hash, n.hash])
        assert list(e.buildjournal(Other)['hash']) == [o.hash, o.hash]
        assert list(dbx.execjournal().buildjournal(Other)['hash']) == [o.hash, o.hash]

    def test_an_anchor_is_exact_not_a_pattern(self, tmp_path):
        self._run(tmp_path)
        assert len(dbx.execjournal(iloc=0).buildjournal(Built.anchor[:-1])) == 0

    def test_filters(self, tmp_path):
        a, o, n = self._run(tmp_path)
        e = dbx.execjournal(iloc=0)
        assert list(e.buildjournal(event='note')['hash']) == [n.hash]
        assert list(e.buildjournal(Built, event='build:end')['hash']) == [a.hash]
        assert list(dbx.execjournal().buildjournal(event='note')['hash']) == [n.hash]
        assert [x.hash for x in e.dataentries(Built, event='build:end')] == [a.hash]

    def test_loc_and_iloc(self, tmp_path):
        a, o, n = self._run(tmp_path)
        e = dbx.execjournal(iloc=0)
        first = e.buildjournal(iloc=0)
        assert isinstance(first, BuildJournalEntry) and first['hash'] == a.hash
        assert e.buildjournal(loc=first['id'])['hash'] == a.hash
        assert e.buildjournal(Other, iloc=0)['hash'] == o.hash
        with pytest.raises(ValueError):
            e.buildjournal(loc=first['id'], iloc=0)


class TestTwoJournals:
    """dbx.buildjournal() and dbx.execjournal() -- and dbx.journal(), which picks one."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def test_each_says_which_it_reads(self, tmp_path):
        from dbx.databits import ExecJournalFrame
        b = block(tmp_path)
        dbx.exec("b.build()", b=b)
        assert isinstance(dbx.buildjournal(Built, datalake=str(tmp_path)), BuildJournalFrame)
        assert isinstance(dbx.buildjournal(b), BuildJournalFrame)
        assert isinstance(dbx.execjournal(), ExecJournalFrame)
        assert dbx.execjournal(iloc=0)['exec'] == 'b.build()'
        assert dbx.buildjournal(b, iloc=0).pretty.hash == b.hash

    def test_journal_picks_the_same_one(self, tmp_path):
        b = block(tmp_path)
        dbx.exec("b.build()", b=b)
        assert dbx.journal(iloc=0)['id'] == dbx.execjournal(iloc=0)['id']
        assert dbx.journal(b, iloc=0)['id'] == dbx.buildjournal(b, iloc=0)['id']

    def test_buildjournal_needs_to_be_told_what(self):
        with pytest.raises(TypeError, match="execjournal"):
            dbx.buildjournal(None)


class Timed(Datablock):
    """Sleeps *delay* seconds, then builds -- or fails, with *fail*."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        delay: float = 0.0
        fail: bool = False

    def __build__(self):
        time.sleep(self.var.delay)
        if self.var.fail:
            raise RuntimeError("boom")
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('data')


class FailingStack(Datastack):
    """Two `Timed` datablocks: the first builds after 6s, the second fails after 3s.

    So the failure reaches the parent first, and the success only while it
    drains the workers -- the result that used to go down with the raise.
    """
    DATABLOCK = Timed
    TOPICS = {'meta': 'meta.txt'}

    @property
    def n_datablocks(self):
        return 2

    def __datablock__(self, idx):
        return Timed(datalake=self.datalake, spec={'delay': 6.0 if idx == 0 else 3.0, 'fail': idx == 1})


def _built_under_the_scope(i, delay=0.0):
    """Top level, so a spawned worker can unpickle it by name."""
    time.sleep(delay)
    b = Built(datalake=os.environ['DBX_DATALAKE'], spec={'x': 100 + i})
    b.build()
    return b.hash


def _fails_after(delay):
    time.sleep(delay)
    raise RuntimeError("boom")


class TestAcrossProcesses:
    """A process executor carries the open scope to its workers and brings what they wrote back."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def test_a_stack_built_in_worker_processes(self, tmp_path):
        s = dbx.exec("s = Stack(datalake=root, parallelization='multiprocessing', n_workers=2); s.build(); s",
                     Stack=Stack, root=str(tmp_path))
        e = dbx.execjournal(iloc=0)
        frame = e.buildjournal()
        built = frame[frame['event'] == 'build:end']
        assert sorted(built['hash']) == sorted([s.hash] + [b.hash for b in s.datablocks()])
        assert set(frame['session']) == {e['session']}

    def test_a_datablock_that_failed_in_a_worker(self, tmp_path):
        with pytest.raises(Exception):
            dbx.exec("FailingStack(datalake=root, parallelization='multiprocessing', n_workers=2).build()",
                     FailingStack=FailingStack, root=str(tmp_path))
        frame = dbx.execjournal(iloc=0).buildjournal()
        events = frame[frame['anchor'] == Timed.anchor]['event']
        # The failed datablock's own entries, from its worker -- the stack records a
        # build:exception of its own, in this process -- and its sibling's,
        # which succeeded after the failure had stopped the collecting.
        assert sorted(events) == ['build:end', 'build:exception', 'build:start', 'build:start']
        # Why it failed is in its own entry, written in the worker: nothing captured output here.
        failed = frame[(frame['anchor'] == Timed.anchor) & (frame['event'] == 'build:exception')].iloc[0]
        assert failed['exception'] == 'RuntimeError: boom'
        assert 'raise RuntimeError("boom")' in failed['traceback'] and 'in __build__' in failed['traceback']

    def test_results_are_the_callables_values(self, tmp_path):
        from dbx.databits import callable_executor
        with BuildJournal() as dj:
            hashes = callable_executor('multiprocessing', n_workers=2).exec_callables(
                [functools.partial(_built_under_the_scope, i) for i in range(2)])
        assert hashes == [block(tmp_path, x=100 + i).hash for i in range(2)]
        assert len(dj.written_entries()) == 4, "each build's start and end"

    def test_with_no_scope_open_the_process_default_is_carried(self, tmp_path):
        """The default is the bottom of every stack: a worker writes under the dispatcher's, not its own."""
        from dbx.databits import callable_executor
        hashes = callable_executor('multiprocessing', n_workers=1).exec_callables(
            [functools.partial(_built_under_the_scope, 0)])
        entry = block(tmp_path, x=100).buildjournal(iloc=0)
        assert hashes == [entry.pretty.hash]
        assert entry.pretty.session == DEFAULT_BUILDJOURNAL.session
        assert entry['id'] in ids(DEFAULT_BUILDJOURNAL.written_entries())

    def test_a_stream_keeps_what_arrived_after_a_failure(self, tmp_path):
        from dbx.databits import callable_executor
        with BuildJournal() as dj:
            stream = callable_executor('multiprocessing', n_workers=2).exec_callables_streaming(
                [functools.partial(_fails_after, 3.0), functools.partial(_built_under_the_scope, 0, 6.0)])
            with pytest.raises(RuntimeError, match="boom"):
                list(stream)
        assert ids(dj.written_entries()) == written_order(block(tmp_path, x=100))

    def test_threads_are_not_wrapped(self):
        from dbx.databits import callable_executor
        with BuildJournal():
            assert callable_executor('multithreading', n_workers=2).exec_callables(
                [lambda: 1, lambda: 2]) == [1, 2]


_CHILD_BUILDS = """
import os
from dataclasses import dataclass
import dbx
from dbx.datablocks import Datablock

class Child(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('child')

%s
"""


def _run_child(body):
    """A process dbx did not start: a plain subprocess, inheriting the environment."""
    import subprocess
    import sys
    subprocess.run([sys.executable, '-c', _CHILD_BUILDS % body], check=True,
                   env={**os.environ, 'DBX_USE_WORK_REPO': 'False', 'DBX_DIRTY_REPO_OK': 'True'})


def _dies_after_building():
    """Top level, for a spawned worker: builds, then exits without a word -- as a killed worker does."""
    _built_under_the_scope(7)
    os._exit(1)


class TestSessionIndex:
    """A command session indexes what is written under it, in storage, from whichever process wrote it."""

    @pytest.fixture(autouse=True)
    def lake(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))

    def test_a_command_indexes_its_entries(self, tmp_path):
        b = dbx.exec("b = Built(datalake=root, spec={'x': 1}); b.build(); b", Built=Built, root=str(tmp_path))
        row = dbx.execjournal(iloc=0)
        assert ids(BuildJournal.session_entries(row['session'], datalake=str(tmp_path))) == written_order(b)

    def test_dbx_reads_a_session_through_the_build_journal(self, tmp_path):
        dbx.exec("b = Built(datalake=root, spec={'x': 1}); b.build(); b", Built=Built, root=str(tmp_path))
        session = dbx.execjournal(iloc=0)['session']
        assert dbx.session_entries(session, datalake=str(tmp_path)) == BuildJournal.session_entries(
            session, datalake=str(tmp_path))
        assert dbx.session_entries(session, datalake=str(tmp_path))

    def test_a_session_outside_a_command_is_indexed_under_its_datablocks_datalake(self, tmp_path):
        """Built without `dbx.exec`, a datablock is found by its session as one built with it is: the process's default, or a `with`'s."""
        default = block(tmp_path)
        default.build()
        with BuildJournal() as dj:
            scoped = block(tmp_path, x=2)
            scoped.build()
        assert ids(BuildJournal.session_entries(DEFAULT_BUILDJOURNAL.session, datalake=str(tmp_path))) == written_order(default, session=DEFAULT_BUILDJOURNAL.session)
        assert ids(BuildJournal.session_entries(dj.session, datalake=str(tmp_path))) == written_order(scoped, session=dj.session)

    def test_a_process_the_command_started_is_part_of_it(self, tmp_path):
        dbx.exec("run(\"Child(datalake=os.environ['DBX_DATALAKE']).build()\")", run=_run_child)
        row = dbx.execjournal(iloc=0)
        frame = row.buildjournal()
        assert list(frame['anchor']) == ['__main__.Child'] * 2
        assert list(frame['session']) == [row['session']] * 2

    def test_a_command_run_in_that_process_joins_the_session(self, tmp_path):
        dbx.exec("run(\"dbx.exec('Child(datalake=os.environ[\\\\'DBX_DATALAKE\\\\']).build()', Child=Child)\")",
                 run=_run_child)
        rows = dbx.execjournal()
        assert rows['session'].nunique() == 1 and len(rows) == 2
        outer = rows[rows['exec'].str.startswith('run(')].iloc[0]
        assert list(dbx.execjournal(id=outer['id'], iloc=0).buildjournal()['anchor']) == ['__main__.Child'] * 2

    def test_a_worker_that_never_returned(self, tmp_path):
        from dbx.databits import callable_executor
        with pytest.raises(Exception):
            dbx.exec("ex.exec_callables([die])", ex=callable_executor('multiprocessing', n_workers=1),
                     die=_dies_after_building)
        row = dbx.execjournal(iloc=0)
        assert list(row['buildjournal_entries']) == []           # it never came back
        frame = row.buildjournal()                                # but its index did
        assert list(frame['hash']) == [block(tmp_path, x=107).hash] * 2

    def test_the_environment_is_restored(self):
        from dbx.journals import SESSION_ENV
        dbx.exec("1 + 1")
        assert SESSION_ENV not in os.environ

    def test_a_row_from_before_the_index(self, tmp_path):
        import shutil
        dbx.exec("Built(datalake=root, spec={'x': 1}).build()", Built=Built, root=str(tmp_path))
        shutil.rmtree(os.path.join(str(tmp_path), '.sessions'))
        assert len(dbx.execjournal(iloc=0).dataentries()) == 2

    def test_a_row_of_paths_compacted_since(self, tmp_path):
        """A row from before references names its entries' files: compacted away, they are its session's entries of the datablock."""
        import shutil
        b = dbx.exec("b = Built(datalake=root, spec={'x': 1}); b.build(); b", Built=Built, root=str(tmp_path))
        row = dbx.execjournal(iloc=0)
        dbx.exec("Built(datalake=root, spec={'x': 1}).write_journal_entry(event='note')  # not this row's",
                 Built=Built, root=str(tmp_path))
        shutil.rmtree(os.path.join(str(tmp_path), '.sessions'))
        exec_dir = os.path.join(str(tmp_path), '.exec', '.journal')
        [f] = [f for f in os.listdir(exec_dir) if row['id'] in f]
        old = pd.read_parquet(os.path.join(exec_dir, f))
        old['buildjournal_entries'] = [list(b.buildjournal(session=row['session'])['journal_entry_path'])]
        old.to_parquet(os.path.join(exec_dir, f))
        BuildJournal.UNSAFE_compact([b.anchor], datalake=str(tmp_path), OVERRIDE=True, allow_unlocked=True)
        entries = dbx.execjournal(id=row['id'], iloc=0).dataentries()
        assert sorted(e['event'] for e in entries) == ['build:end', 'build:start']
        assert {e['session'] for e in entries} == {row['session']}


class Nesting(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        up: Built = None
        n: int = 2

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('nesting')


class TestAnEntryRecordsItsDatablocksManifest:
    """Since 2026-12-07 an entry records its datablock's manifest -- anchor, hash, VERSION, TOPICS, spec -- and its
    spec records each nested datablock as that datablock's manifest: never its whole state."""

    def test_the_manifest_and_the_spec_name_a_nested_datablock_by_its_manifest(self, tmp_path):
        up = Built(datalake=str(tmp_path), spec={'x': 5}, tag='t', n_viz_workers=3)
        up.build()
        b = Nesting(datalake=str(tmp_path), spec={'up': up, 'n': 3})
        b.build()
        e = b.buildjournal(iloc=0)
        child = {'anchor': up.anchor, 'hash': up.hash, 'VERSION': up.version, 'TOPICS': {'output': 'output.txt'},
                 'spec': {'x': 5}}
        assert e.read('spec') == {'n': 3, 'up': child}
        assert e.pretty.manifest == {'anchor': b.anchor, 'hash': b.hash, 'VERSION': b.version,
                                     'TOPICS': {'output': 'output.txt'}, 'spec': {'n': 3, 'up': child}}
        assert list(e.pretty.manifest) == ['anchor', 'hash', 'VERSION', 'TOPICS', 'spec'], "in its own order"
        assert e.pretty.manifest == dbx.journals.manifest(b)
        for column in ('spec', 'manifest'):
            assert not [w for w in ('!!python', 'n_viz_workers', 'storage_options', 'SPECIALIZATIONS') if w in e[column]]

    def test_the_manifest_holds_what_the_identity_does_defaults_included(self, tmp_path):
        up = Built(datalake=str(tmp_path), spec={})
        b = Nesting(datalake=str(tmp_path), spec={'up': up})
        m = dbx.journals.manifest(b)
        assert m['spec'] == {'n': 2, 'up': {**dbx.journals.manifest(up), 'spec': {'x': 1}}}, "every VAR field, as the identity"
        assert b.identity()['signature']['spec'] == {
            'n': 2, 'up': {'spec': {'x': 1}, 'version': None, 'topics': ('topic:output=output.txt',)}}, \
            "a nested datablock by its own identity"
        assert m['VERSION'] == b.version and m['hash'] == b.hash

    def test_a_stacks_manifest_names_its_datablock_class(self, tmp_path):
        m = dbx.journals.manifest(Stack(datalake=str(tmp_path), spec={'n': 2}))
        assert list(m) == ['anchor', 'hash', 'VERSION', 'TOPICS', 'DATABLOCK', 'spec'] and m['DATABLOCK'] == Built.fqcn

    def test_an_entry_from_before_has_no_manifest(self, tmp_path):
        b = block(tmp_path)
        b.build()
        e = b.buildjournal(iloc=0)
        e['manifest'] = None
        assert e.pretty.manifest is None

    def test_a_spec_without_one_is_recorded_as_it_is(self):
        assert dbx.journals.recorded_spec({'x': 1, 'ys': [1, (2, 3)], 'line': '$pkg.f()'}) == {'x': 1, 'ys': [1, (2, 3)],
                                                                                            'line': '$pkg.f()'}


class TestAnEntryRecordsTheDatablockInItself:
    """Since 2026-11-03 an entry records the datablock's spec, ops and renderings in itself, and its environment: no side files."""

    def test_its_renderings_and_dicts_are_in_the_entry(self, tmp_path):
        b = block(tmp_path, n_viz_workers=3)
        assert b.ops == {'n_viz_workers': 3}
        b.build()
        e = b.buildjournal(iloc=0)
        assert (e['quote'], e['cite'], e['repr']) == (b.quote(), b.cite(), b.repr())
        assert (e['signature'], e['identity']) == (b.signaturestr(), b.identitystr())
        assert e.read('spec') == b.spec and e.read('ops') == b.ops
        assert e.pretty.spec == b.spec and e.pretty.ops == b.ops and e.pretty.to_dict()['ops'] == b.ops
        assert e.pretty.quote(pretty=False) == b.quote() and e.pretty.signaturestr() == b.signaturestr()
        sides = ('spec', 'ops', 'kwargs', 'quote', 'cite', 'repr', 'signature', 'type', 'identity')
        assert not [d for d, _, _ in os.walk(tmp_path) if os.path.basename(os.path.dirname(d)) in sides]

    def test_its_environment_with_its_secrets_withheld(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_TEST_PLAIN', 'plain')
        monkeypatch.setenv('SOME_API_TOKEN', 's3cret')
        monkeypatch.setenv('DBX_TEST_URL', 'postgres://u:pw@host/db')
        b = block(tmp_path)
        b.build()
        env = b.buildjournal(iloc=0).read('env')
        assert env['DBX_TEST_PLAIN'] == 'plain'
        assert env['SOME_API_TOKEN'] == env['DBX_TEST_URL'] == '<withheld>'

    def test_its_environment_is_written_once_per_session_and_named_by_each_entry(self, tmp_path, monkeypatch):
        """17 KB of yaml in every entry was most of a journal's bytes: one file per session, the entry its path."""
        monkeypatch.setenv('DBX_TEST_ENV_ONCE', 'once')
        b = block(tmp_path)
        b.build()
        b2 = block(tmp_path, x=2)
        b2.build()
        paths = [d.buildjournal(iloc=0)['env'] for d in (b, b2)]
        assert paths[0] == paths[1] and side_file(paths[0]) == paths[0]
        assert f"{os.sep}{BuildJournal.SESSIONS}{os.sep}" in paths[0] and os.path.exists(paths[0])
        assert b.buildjournal(iloc=0).read('env')['DBX_TEST_ENV_ONCE'] == 'once'

    def test_an_entry_from_before_reads_its_side_files(self, tmp_path):
        """An entry that names side files -- as all did before -- reads them, and compaction keeps them."""
        from dbx.databits import write_str, write_yaml
        b = block(tmp_path)
        b.build()
        entries = [os.path.join(d, f) for d, _, fs in os.walk(tmp_path) for f in fs if '-journal-' in f]
        [f] = [p for p in entries if pd.read_parquet(p)['event'][0] == 'build:end']
        old = pd.read_parquet(f)
        # Before 2026-11-12 the ops column was named kwargs: it is read as ops.
        old = old.rename(columns={'ops': 'kwargs'})
        for name, ext in (('spec', 'yaml'), ('kwargs', 'yaml'), ('quote', 'txt'), ('signature', 'txt')):
            path = BuildJournal.path(b, name, ext)
            (write_yaml if ext == 'yaml' else write_str)(old[name][0] if ext == 'txt' else b.spec if name == 'spec' else b.ops, path)
            old[name] = [path]
        old.to_parquet(f)
        e = b.buildjournal(event='build:end', iloc=0)
        assert e['quote'].endswith('.txt') and e.read('spec') == b.spec and e.read('ops') == b.ops
        assert e.pretty.spec == b.spec and e.pretty.ops == b.ops
        assert e.pretty.quote(pretty=False) == b.quote() and e.pretty.signaturestr() == b.signaturestr()


class TestAPrefixIsEnough:
    """`loc=` -- and a frame's `get` -- take any prefix of exactly one id, where the frame is indexed by id."""

    @pytest.fixture
    def frame(self, tmp_path):
        block(tmp_path, x=1).build()
        block(tmp_path, x=2).build()
        return dbx.buildjournal(Built, datalake=str(tmp_path))

    def test_buildjournal_loc(self, frame, tmp_path):
        full = frame.index[0]
        assert dbx.buildjournal(Built, datalake=str(tmp_path), loc=full[:8])['id'] == full

    def test_a_datablocks_buildjournal_indexed_by_id(self, frame, tmp_path):
        full = frame.index[1]
        assert block(tmp_path, x=1).buildjournal(index='id', loc=full[:6])['id'] == full

    def test_get_takes_the_displayed_form(self, frame):
        full = frame.index[0]
        assert frame.get(f"{full[:8]}…")['id'] == full

    def test_a_wrapped_frame_takes_loc_and_iloc(self, frame):
        full = frame.index[0]
        raw = pd.DataFrame(frame).reset_index(drop=True)
        assert dbx.buildjournal(raw, index='id', loc=full[:8])['id'] == full
        assert dbx.buildjournal(raw, iloc=0)['id'] == full

    def test_not_exactly_one_is_an_error(self, frame, tmp_path):
        with pytest.raises(KeyError, match='of 4'):
            dbx.buildjournal(Built, datalake=str(tmp_path), loc='')
        with pytest.raises(KeyError, match='of 0'):
            dbx.buildjournal(Built, datalake=str(tmp_path), loc='zzzz')

    def test_a_numbered_frame_takes_positions_only(self, frame, tmp_path):
        numbered = block(tmp_path, x=1).buildjournal()
        assert numbered.get(0)['id'] == numbered['id'].iloc[0]
        with pytest.raises(KeyError):
            numbered.get(numbered['id'].iloc[0][:8])


class TestBuildJournalBuildersAreNamedForIt:
    """What builds a BuildJournal or BuildJournalFrame is called `buildjournal`, `BuildJournal`, `*_buildjournal`."""

    def test_the_new_names(self):
        assert callable(Datablock.buildjournal) and callable(Datablock.BuildJournal)
        assert callable(Datastack.datablock_buildjournal) and callable(Datastack.child_specialization_buildjournal)
        assert callable(dbx.Datatable.tablet_buildjournal)

    @pytest.mark.parametrize('old', ['journal', 'Journal', 'Datajournal', 'datablock_journal',
                                     'child_specialization_journal',
                                     'datajournal', 'DataJournal', 'datablock_datajournal',
                                     'child_specialization_datajournal'])
    def test_the_old_names_are_gone(self, old):
        assert not hasattr(Datastack, old)

    @pytest.mark.parametrize('old', ['DataJournal', 'DataJournalFrame', 'DataJournalEntry', 'datajournal',
                                     'DEFAULT_DATAJOURNAL', 'DatablocksJournal'])
    def test_the_dbx_names_are_gone(self, old):
        assert not hasattr(dbx, old) and not hasattr(dbx.journals, old) and not hasattr(dbx.datablocks, old)

    @pytest.mark.parametrize('old', ['journal', 'Journal', 'Datajournal', 'datablock_journal', 'tab_journal',
                                     'child_specialization_journal',
                                     'datajournal', 'DataJournal', 'datablock_datajournal',
                                     'child_specialization_datajournal', 'tablet_datajournal'])
    def test_a_subclass_defining_an_old_name_is_refused(self, old):
        with pytest.raises(TypeError, match=f'{old} -> '):
            type('Old', (Datablock,), {old: lambda self: None})


def test_a_description_is_journaled_and_out_of_the_hash(tmp_path):
    """`description=` says what a datablock is, in words: in its entries, in its quote when given, never in its hash."""
    plain = block(tmp_path)
    described = block(tmp_path, description='one output, for the journal tests')
    assert plain.description is None and described.description == 'one output, for the journal tests'
    assert described.hash == plain.hash and described.anchorkeypath == plain.anchorkeypath
    assert 'description=' not in plain.quote(), "a quote does not say None in every datablock"
    assert dbx.databits.eval(described.quote()).description == described.description
    assert 'description' not in described.ops
    described.build()
    entry = described.buildjournal(event='build:end').get(0)
    assert entry.description == 'one output, for the journal tests'
    assert pickle.loads(pickle.dumps(described)).description == described.description



def test_a_classs_doc_is_journaled_and_out_of_the_hash(tmp_path, monkeypatch):
    """`DOC` says what a class is, in words: nothing unless a subclass says so, in its entries, never in its hash."""
    assert Built.DOC is None
    plain = block(tmp_path).hash
    monkeypatch.setattr(Built, 'DOC', 'one output, said by its class')
    documented = block(tmp_path)
    assert documented.hash == plain
    documented.build()
    entry = documented.buildjournal(event='build:end').get(0)
    assert entry.doc == 'one output, said by its class' and entry.pretty.DOC == entry.doc
    assert entry.pretty.to_dict()['doc'] == entry.doc


class Documented(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        x: Annotated[int, dbx.Doc("how many, never a str")] = 1
        y: Annotated[str, typing_extensions.Doc("a name")] = 'a'
        z: int = 0

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('data')


class Undocumented(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1
        y: str = 'a'
        z: int = 0


def test_a_vars_docs_are_its_annotations_journaled_and_out_of_the_hash(tmp_path):
    """`Annotated[int, Doc(...)]` documents a VAR field: in its entries, beside its value in hyp, never in its hash."""
    assert dbx.var_docs(Documented.VAR) == {'x': 'how many, never a str', 'y': 'a name'}
    assert dbx.var_types(Documented.VAR) == {'x': int, 'y': str, 'z': int}
    documented = Documented(datalake=str(tmp_path), spec={'x': '2'})
    assert "'x': 2" in documented.signaturestr(), "a doc saying str does not stop '2' becoming 2"
    plain = Undocumented(datalake=str(tmp_path), spec={'x': 2})
    assert plain.identitystr().replace('Undocumented', 'Documented') == documented.identitystr()
    assert plain.signaturestr().replace('Undocumented', 'Documented') == documented.signaturestr()
    documented.build()
    entry = documented.buildjournal(event='build:end').get(0)
    assert entry.pretty.var_docs() == {'x': 'how many, never a str', 'y': 'a name'}
    assert Built(datalake=str(tmp_path)).build().buildjournal(event='build:end').get(0).pretty.var_docs() == {}

def test_a_frame_with_the_old_entry_path_is_read_under_journal_entry_path():
    import pandas as pd

    df = pd.DataFrame([{"hash": "h", "datetime": "2026-12-01T00-00-00", "entry_path": "/lake/x.parquet", "event": "build:end"}])
    out = dbx.BuildJournal._normalize_columns_(df)
    assert "entry_path" not in out.columns and list(out["journal_entry_path"]) == ["/lake/x.parquet"]


def test_python_and_host_come_with_env_and_the_repos_at_the_back():
    import pandas as pd

    df = pd.DataFrame([{"host": "h", "python": "p", "hash": "x", "gitrepo": "g", "env": "e", "datetime": "2026-12-01T00-00-00",
                        "log": "l", "event": "note"}])
    cols = list(dbx.BuildJournal._normalize_columns_(df).columns)
    assert cols[cols.index("env"):] == ["env", "python", "host", "gitrepo", "log", "event"]


class _SshLikeFS_:
    """A local filesystem that, as sshfs does, refuses `ls` and `cat_file` of a url with a host, and takes it in `exists`."""

    protocol = ("ssh", "sftp")
    host = "host"

    def __init__(self, root):
        import fsspec

        self.local, self.root = fsspec.filesystem("file"), str(root)

    def _strip_protocol(self, path):
        return path.split("ssh://host", 1)[-1]

    def exists(self, path):
        return self.local.exists(self._strip_protocol(path))

    def ls(self, path, detail=False):
        if "://" in path:
            raise FileNotFoundError(path)
        return self.local.ls(path, detail=detail)

    def cat_file(self, path):
        if "://" in path:
            raise FileNotFoundError(path)
        return self.local.cat_file(path)


def test_a_journal_on_an_ssh_host_is_listed_and_read_by_its_bare_paths_and_named_with_its_host(tmp_path):
    from dbx import Datalog
    from dbx.journals import _expand_levels_

    leaf = tmp_path / "A" / "version=1" / "abcdef12" / ".journal" / "A" / "journal" / "h" / "A-journal-h-1.parquet"
    leaf.parent.mkdir(parents=True)
    import pandas as pd

    pd.DataFrame([{"hash": "h", "event": "build:end"}]).to_parquet(leaf)
    fs = _SshLikeFS_(tmp_path)
    files = _expand_levels_(fs, f"ssh://host{tmp_path}/A/version=1", ["abcdef12*", ".journal", "*", "journal", "h", "*.parquet"])
    assert files == [f"ssh://host{leaf}"], "found, and named as the prefix was given: with its host"
    (df,) = dbx.BuildJournal._read_files_(fs, files, n_workers=1, log=Datalog())
    assert df is not None and list(df["event"]) == ["build:end"]
    assert list(df["journal_entry_path"]) == [f"ssh://host{leaf}"], "named once, its host not doubled"


def test_the_compacted_journal_cache_reads_each_file_once_across_threads(tmp_path, monkeypatch):
    import threading
    import time

    import fsspec
    import pandas as pd

    path = str(tmp_path / "c.parquet")
    pd.DataFrame([{"hash": "h"}]).to_parquet(path)
    fs = fsspec.filesystem("file")
    monkeypatch.setattr(dbx.BuildJournal, "_COMPACTED_FRAMES_", __import__("collections").OrderedDict())
    reads, real = [], pd.read_parquet

    def slow(*a, **k):
        reads.append(1)
        time.sleep(0.2)
        return real(*a, **k)

    monkeypatch.setattr(pd, "read_parquet", slow)
    got = []
    threads = [threading.Thread(target=lambda: got.append(dbx.BuildJournal._compacted_frame_(fs, path))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(reads) == 1 and len(got) == 6 and all(len(g) == 1 for g in got)


def test_a_topics_diff_shows_each_topics_declaration_where_they_differ(tmp_path):
    from dbx.datablocks import DATADIR, DATAFILE

    def make(topics):
        class Declared(dbx.Datablock):
            TOPICS = topics

        Declared.__module__, Declared.__qualname__ = __name__, "Declared"
        return Declared(datalake=str(tmp_path), spec={"n": 1})

    one = make({"rows": DATAFILE("rows.csv", doc="a row per frame"),
                "sr": DATADIR({"{split}": DATAFILE("{scene}.npz")}, over={"split": "train or val"}),
                "same": DATAFILE("same.json")})
    two = make({"rows": DATAFILE("rows.parquet", doc="a row per frame"),
                "sr": DATADIR({"{split}": DATAFILE("{scene}.npz")}, over={"split": "train, val or test"}),
                "same": DATAFILE("same.json"),
                "extra": DATAFILE("extra.txt")})
    assert one.hash != two.hash
    one.note("one")
    two.note("two")
    frame = dbx.BuildJournal.read(one.anchor, datalake=str(tmp_path), index=None)
    assert "topics" in dbx.BuildJournalFrame.DIFF_MODES
    diff = frame.diff([one.hash, two.hash], mode="topics")
    assert list(diff.index) == ["tag", "VERSION", "TOPICS", "rows", "sr", "extra"], "the headers, then each differing topic"
    assert repr(diff.loc["rows", one.hash]) == "DATAFILE('rows.csv', doc='a row per frame')", "its declaration, unquoted"
    assert "rows.parquet" in diff.loc["rows", two.hash]
    assert "train or val" in diff.loc["sr", one.hash] and "train, val or test" in diff.loc["sr", two.hash], "over= included"
    assert diff.loc["extra", one.hash] == dbx.BuildJournalFrame.DIFF_NA


def test_a_compaction_holds_its_anchors_journal_exclusive_and_every_write_shared(tmp_path, monkeypatch):
    """No entry is written while an anchor's journal is compacted: writers share the lock compaction holds alone."""
    import contextlib

    from dbx import db

    taken = []

    @contextlib.contextmanager
    def lock(path, mode='shared', **kwargs):
        taken.append((path, mode, kwargs.get('wait')))
        yield

    monkeypatch.setattr(db, 'lock', lock)
    dblk = block(tmp_path).build()
    journal = os.path.join(str(tmp_path), dblk.anchor, '.journal')
    assert (journal, 'shared', True) in taken
    taken.clear()
    BuildJournal.UNSAFE_compact(dblk.anchor, datalake=str(tmp_path), OVERRIDE=True, allow_unlocked=True)
    assert (journal, 'exclusive', True) in taken
    taken.clear()
    BuildJournal.UNSAFE_compact(dblk.anchor, datalake=str(tmp_path), dry_run=True)
    assert taken == [(journal, 'shared', True)], "a dry run removes nothing: it only shares"


def test_a_copy_brings_the_sources_journal_once_its_entries_marked_with_their_origin(tmp_path):
    """`UNSAFE_copy_from` brings the source's entries, each once; `journal_only=True` brings what is new, and no data."""
    there = block(tmp_path / 'there').build()
    here = block(tmp_path / 'here')
    here.UNSAFE_copy_from(there.anchorkeypath, OVERRIDE=True)
    events = list(here.buildjournal()['event'])
    assert events[0] == 'UNSAFE_copy_from:END', "the copy stays the newest"
    assert {'build:start', 'build:end'} <= set(events)
    copied = here.buildjournal(event='build:end').get(0)
    assert copied.origin.startswith(str(tmp_path / 'there')) and copied.id == there.buildjournal(event='build:end').get(0).id
    there.update('re-recorded there')
    n = len(here.buildjournal())
    here.UNSAFE_copy_from(there.anchorkeypath, OVERRIDE=True, journal_only=True)
    assert len(here.buildjournal()) == n + 2, "the update, and the JOURNAL entry: nothing twice"
    assert here.buildjournal(event='update').get(0).read('note') == 're-recorded there', 'its note copied beside'
    assert here.find_specialization() is None


def test_a_copy_without_its_journal_brings_none(tmp_path):
    there = block(tmp_path / 'there').build()
    here = block(tmp_path / 'here')
    here.UNSAFE_copy_from(there.anchorkeypath, OVERRIDE=True, with_journal=False)
    assert 'build:end' not in set(here.buildjournal()['event'])


def test_journal_only_needs_the_data_here(tmp_path):
    there = block(tmp_path / 'there').build()
    with pytest.raises(ValueError, match='copy its data first'):
        block(tmp_path / 'here').UNSAFE_copy_from(there.anchorkeypath, OVERRIDE=True, journal_only=True)


def test_the_pipeline_and_exec_journals_lock_as_the_build_journal_does(tmp_path, monkeypatch):
    """A pipeline's entry and a journaled command are written shared; their compactions hold the journal exclusive."""
    import contextlib

    from dbx import db
    from dbx.journals import ExecJournal, PipeJournal, write_exec_journal

    taken = []

    @contextlib.contextmanager
    def lock(path, mode='shared', **kwargs):
        taken.append((path, mode))
        yield

    monkeypatch.setattr(db, 'lock', lock)
    lake = str(tmp_path)
    write_exec_journal("dbx.pprint 'x'", datalake=lake)
    exec_dir = ExecJournal.dirpath(lake)
    assert taken == [(exec_dir, 'shared')]
    taken.clear()
    ExecJournal.UNSAFE_compact(datalake=lake, OVERRIDE=True, allow_unlocked=True)
    assert (exec_dir, 'exclusive') in taken
    taken.clear()
    PipeJournal.UNSAFE_compact(['pkg.P'], datalake=lake, OVERRIDE=True, allow_unlocked=True)
    assert (os.path.join(lake, PipeJournal.ANCHOR, 'pkg.P', '.journal'), 'exclusive') in taken
