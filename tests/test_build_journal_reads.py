"""
A stack reads its datablocks' journal ONCE per build, not once per datablock.

A datablock whose TABLET declares SPECIALIZATIONS resolves them as it is formed, and
resolving reads the journal. Each datablock-forming callable used to read it for
itself -- `__datablock__` formed the datablock without the table's shared journal, and
`_adopt_`'s `.set()` formed it again without it -- which on a real lake was a
3700-file read per tablet, repeated for every one of hundreds of tablets.

The parent reads it once, hands it to the executor as a ctx kwarg -- one copy
per worker, not per callable -- and each callable forms its datablock with it.
"""
from dataclasses import dataclass

import pytest

from dbx.datablocks import DIRTOPIC, Datablock, BuildJournal
from dbx.datatables import Datatablet, Datatable


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Tablet(Datatablet):
    TOPICS = {'rows': 'rows.txt', 'extra': 'extra.txt'}
    # Narrower than this tablet, and never built: every tablet tries it and fails to
    # resolve -- the case in which nothing is installed and nothing carries over.
    SPECIALIZATIONS = [Datablock.Specialization(spec={}, topics={'rows': 'rows.txt'})]

    @dataclass
    class VAR(Datatablet.VAR):
        tablet_idx: int = 0

    def __build__(self):
        for topic in ('rows', 'extra'):
            with open(self.path(topic, ensure_dirpath=True), 'w') as f:
                f.write(f"{topic}-{self.var.tablet_idx}")


class Table(Datatable):
    TABLET = Tablet
    TOPICS = {'tab_paths': DIRTOPIC, 'done': 'done'}

    @dataclass
    class VAR(Datatable.VAR):
        n: int = 6

    @property
    def n_tablets(self):
        return self.var.n

    def __tablet__(self, idx, **spec):
        return super().__tablet__(idx, tablet_idx=idx, **spec)


def _count_full_reads(monkeypatch):
    reads = []
    original = BuildJournal.read

    def counting(anchor, *args, **kwargs):
        reads.append(anchor)
        return original(anchor, *args, **kwargs)

    monkeypatch.setattr(BuildJournal, 'read', staticmethod(counting))
    return reads


@pytest.mark.parametrize('parallelization', ['inline', 'multithreading'])
def test_a_table_build_reads_its_tablets_journal_once(tmp_path, monkeypatch, parallelization):
    # Something journalled under the tablets' anchor already, so there is a journal to read.
    Table(datalake=str(tmp_path), spec={'n': 1}).build()
    reads = _count_full_reads(monkeypatch)
    Table(datalake=str(tmp_path), spec={'n': 6}, parallelization=parallelization,
          n_workers=2).build()
    tablet_reads = [a for a in reads if a == Tablet.anchor]
    assert len(tablet_reads) <= 1, f"{len(tablet_reads)} reads of the tablets' journal for 6 tablets"


# ---------------------------------------------------------------------------
# A redirection a specialization installed answers from its record, not the journal
# ---------------------------------------------------------------------------

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from test_specializations import TestOneJournalReadForAWholeTable, adopted, v1table  # noqa: E402


@pytest.fixture
def grown(tmp_path, monkeypatch):
    v1table(tmp_path, spec={'n': 3}).build()
    TestOneJournalReadForAWholeTable._grow_the_tablet(monkeypatch)
    return tmp_path


def test_the_record_carries_the_paths(grown):
    tablet = adopted(v1table(grown, spec={'n': 3}).tablet(0))  # installs, and records
    entry = tablet.buildjournal(event='^UNSAFE_redirect$', hash=tablet.hash, iloc=0, index=None)
    assert 'paths' in entry.pretty.redirection


def test_where_a_specialized_tablet_reads_from_costs_no_journal_read(grown, monkeypatch):
    adopted(v1table(grown, spec={'n': 3}).tablet(0))         # installed, recorded
    reads = _count_full_reads(monkeypatch)
    fresh = v1table(grown, spec={'n': 3}).tablet(0)          # forming it reads nothing at all
    assert fresh.get_redirection().specialization is not None
    fresh.valid()           # False -- the grown `extra` is unbuilt -- and asked cheaply
    assert fresh.redirected_topics() == ['rows']
    assert reads == [], f"{len(reads)} full journal read(s)"


def test_an_older_record_without_paths_answers_from_the_marker(grown, monkeypatch):
    """Records written before the paths were: the .redirection topic holds them."""
    from dbx.datablocks import Datablock
    tablet = adopted(v1table(grown, spec={'n': 3}).tablet(0))
    original = Datablock._recorded_redirection_

    def without_paths(self, journal=None):
        rec = original(self, journal=journal)
        return {k: v for k, v in rec.items() if k != 'paths'} if isinstance(rec, dict) else rec

    monkeypatch.setattr(Datablock, '_recorded_redirection_', without_paths)
    reads = _count_full_reads(monkeypatch)
    fresh = v1table(grown, spec={'n': 3}).tablet(0)          # forming it reads nothing
    red = fresh.get_redirection()
    assert red is not None and red.paths == tablet.get_redirection().paths
    assert reads == []


def test_a_redirected_tablet_formed_again_records_nothing_more(grown):
    table = v1table(grown, spec={'n': 3})
    tablet = adopted(table.tablet(0))
    before = len(tablet.buildjournal(event='^UNSAFE_redirect$', hash=tablet.hash, index=None))
    for _ in range(3):
        adopted(v1table(grown, spec={'n': 3}).tablet(0))   # finds the marker: installs nothing
    after = len(tablet.buildjournal(event='^UNSAFE_redirect$', hash=tablet.hash, index=None))
    assert after == before == 1


@pytest.mark.parametrize('parallelization', ['inline', 'multithreading'])
def test_valid_tablets_reads_the_journal_once(tmp_path, monkeypatch, parallelization):
    Table(datalake=str(tmp_path), spec={'n': 6}).build()
    reads = _count_full_reads(monkeypatch)
    table = Table(datalake=str(tmp_path), spec={'n': 6}, parallelization=parallelization, n_workers=2)
    assert table.valid_tablets().all()
    assert len([a for a in reads if a == Tablet.anchor]) <= 1


def test_a_part_filters_its_built_tablets_in_the_parent_by_default(tmp_path):
    from dbx.dataparts import DatatablePartition
    table = Table(datalake=str(tmp_path / 't'), spec={'n': 4})
    part = DatatablePartition(datalake=str(tmp_path / 'p'), spec=dict(
        datatable=table, fractions=[0.5, 0.5], partition_slice=0)).part(0).pullback()
    assert part.filter_built_tablets is True


# ---------------------------------------------------------------------------
# A table caches its tablets' journal on the instance, never in its state
# ---------------------------------------------------------------------------

import pickle  # noqa: E402


class PlainTablet(Datatablet):
    TOPICS = {'rows': 'rows.txt'}

    @dataclass
    class VAR(Datatablet.VAR):
        tablet_idx: int = 0

    def __build__(self):
        with open(self.path('rows', ensure_dirpath=True), 'w') as f:
            f.write('x')


class PlainTable(Table):
    TABLET = PlainTablet


def test_a_table_carries_no_journal_in_its_state(tmp_path):
    """A cached journal lives on the instance, never in __getstate__: a copy starts clean."""
    import copy
    Table(datalake=str(tmp_path), spec={'n': 2}).build()
    table = Table(datalake=str(tmp_path), spec={'n': 2})
    table.child_specialization_buildjournal()               # read, and cached on the instance
    assert '__child_journal__' in table.__dict__
    state = table.__getstate__()
    assert not any('journal' in k for k in state if k.startswith('__'))
    for twin in (pickle.loads(pickle.dumps(table)), copy.deepcopy(table)):
        assert '__child_journal__' not in twin.__dict__


def test_a_copy_reads_the_journal_once_when_it_needs_it(tmp_path, monkeypatch):
    """A worker's copy reads nothing to form its tablets, and a build of it reads once."""
    Table(datalake=str(tmp_path), spec={'n': 4}).build()
    table = Table(datalake=str(tmp_path), spec={'n': 4})
    blob = pickle.dumps(table)
    reads = _count_full_reads(monkeypatch)
    twin = pickle.loads(blob)
    assert reads == [], "unpickling alone reads nothing"
    for i in range(4):
        twin.tablet(i)
    assert reads == [], "forming tablets resolves nothing, so reads nothing"
    assert twin.child_specialization_buildjournal() is not None
    twin.child_specialization_buildjournal()
    assert len([a for a in reads if a == Tablet.anchor]) == 1


def test_nothing_is_read_for_a_table_whose_tablets_declare_no_specializations(tmp_path, monkeypatch):
    PlainTable(datalake=str(tmp_path), spec={'n': 3}).build()
    reads = _count_full_reads(monkeypatch)
    table = PlainTable(datalake=str(tmp_path), spec={'n': 3})
    pickle.loads(pickle.dumps(table)).tablet(0)
    table.get_tablet_redirections(parallelization='inline')
    assert table.find_tablet_specializations().tolist() == [None, None, None]
    assert reads == []


def test_the_journal_is_not_in_the_tables_definition(tmp_path):
    Table(datalake=str(tmp_path), spec={'n': 2}).build()
    table = Table(datalake=str(tmp_path), spec={'n': 2})
    table.tablet(0)
    assert '__child_journal__' not in table.dfn and 'child_journal' not in table.quote()


def test_already_built_table_shortcircuits_build_and_build_tree(tmp_path, monkeypatch):
    Table(datalake=str(tmp_path), spec={'n': 4}).build()
    reads = _count_full_reads(monkeypatch)
    table = Table(datalake=str(tmp_path), spec={'n': 4})
    assert table.valid()
    table.build()
    assert reads == [], "build() on an already-valid table must not read tablet journals"
    table.build_tree()
    assert reads == [], "build_tree() on an already-valid table must not read tablet journals"


def test_build_tree_deep_asks_every_tablet(tmp_path, monkeypatch):
    """deep=True takes no short cut -- neither the table's validity nor its roll's: every tablet is asked.

    And reads no journal for it: every tablet being valid, none has a specialization to resolve.
    """
    Table(datalake=str(tmp_path), spec={'n': 4}).build()
    reads = _count_full_reads(monkeypatch)
    asked = []
    original = Tablet.valid
    monkeypatch.setattr(Tablet, 'valid', lambda self: asked.append(self.var.tablet_idx) or original(self))

    Table(datalake=str(tmp_path), spec={'n': 4}).build_tree()
    assert asked == [], "the roll vouches for the tablets of a built table"

    Table(datalake=str(tmp_path), spec={'n': 4}).build_tree(deep=True)
    assert sorted(set(asked)) == [0, 1, 2, 3], "build_tree(deep=True) must ask every tablet"
    assert [a for a in reads if a == Tablet.anchor] == []


# ---------------------------------------------------------------------------
# One datablock, on its own: it reads its narrower datablock's entries, not the anchor's.
# ---------------------------------------------------------------------------

class Grown(Datablock):
    """A datablock that grew a topic; its narrower self is reachable by specialization."""
    TOPICS = {'rows': 'rows.txt', 'extra': 'extra.txt'}
    SPECIALIZATIONS = [Datablock.Specialization(spec={}, topics={'rows': 'rows.txt'}, note='extra is new')]

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 0

    def __build__(self):
        for topic in self.ownedtopics():
            with open(self.path(topic, ensure_dirpath=True), 'w') as f:
                f.write(topic)


class Narrow(Datablock):
    TOPICS = {'rows': 'rows.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 0

    def __build__(self):
        with open(self.path('rows', ensure_dirpath=True), 'w') as f:
            f.write('rows')


def _built_narrow(tmp_path, tag, n, keyby='default'):
    Narrow(datalake=str(tmp_path), anchor='Grown', tag=tag, spec={'n': n}, keyby=keyby).build()


@pytest.mark.parametrize('narrow_keyby', ['default', 'tag_version_shorthash'])
def test_a_datablock_on_its_own_reads_only_its_narrower_datablocks_entries(tmp_path, monkeypatch, narrow_keyby):
    """Found by directory whether the narrower datablock is filed beside the untagged or, as
    every datablock was before 'version_shorthash', under its tag."""
    for n in range(5):                          # other datablocks' entries, under the same anchor
        _built_narrow(tmp_path, f't{n}', n, keyby=narrow_keyby)
    reads = _count_full_reads(monkeypatch)
    dblk = Grown(datalake=str(tmp_path), anchor='Grown', tag='t3', spec={'n': 3})
    row = dblk.find_specialization()
    assert row is not None and sorted(row.paths) == ['rows']
    assert reads == [], "found by its directory: the anchor's whole journal is never read"
    dblk.build()                               # adopts `rows`, builds `extra`
    assert dblk.valid() and dblk.redirected_topics() == ['rows']
    assert reads == []


def test_one_filed_under_another_tag_is_still_found(tmp_path, monkeypatch):
    """A specialization resolves to any build of the narrower hash, whatever its tag -- in the exhaustive search
    (`old_identities=True`), which reads the whole journal for it; by default, filed nowhere its hash says, it is not
    looked for."""
    _built_narrow(tmp_path, 'elsewhere', 7, keyby='tag_version_shorthash')
    reads = _count_full_reads(monkeypatch)
    dblk = Grown(datalake=str(tmp_path), anchor='Grown', tag='here', spec={'n': 7})
    assert dblk.find_specialization() is None and reads == []
    assert dblk.find_specialization(old_identities=True) is not None
    assert reads == ['Grown']


# ---------------------------------------------------------------------------
# By hash (the default): no datablock's past is looked for in the whole journal
# ---------------------------------------------------------------------------

def test_a_table_build_of_new_tablets_reads_no_whole_journal(tmp_path, monkeypatch):
    """Each tablet looks its pasts up by hash; none is filed, so none is adopted -- and nothing is read whole."""
    Table(datalake=str(tmp_path), spec={'n': 1}).build()       # a journal under the tablets' anchor
    reads = _count_full_reads(monkeypatch)
    table = Table(datalake=str(tmp_path), spec={'n': 6}, parallelization='multithreading', n_workers=2).build()
    assert table.valid() and all(table.tablet(i).valid() for i in range(6))
    assert [a for a in reads if a == Tablet.anchor] == [], f"{len(reads)} whole-journal read(s)"


def test_a_table_adopts_its_tablets_pasts_by_hash(grown, monkeypatch):
    """The grown tablets find their v1 builds by hash, with no whole-journal read."""
    reads = _count_full_reads(monkeypatch)
    table = v1table(grown, spec={'n': 3}).build()
    assert all(table.tablet(i).redirected_topics() == ['rows'] for i in range(3))
    assert reads == [], f"{len(reads)} whole-journal read(s)"


def test_specialization_use_full_journal_reads_the_whole_journal_once(grown, monkeypatch):
    reads = _count_full_reads(monkeypatch)
    table = v1table(grown, spec={'n': 3}, specialization_use_full_journal=True).build()
    assert all(table.tablet(i).redirected_topics() == ['rows'] for i in range(3))
    assert 1 <= len(reads) <= 2      # the tablets' anchor, and the one a renamed class's specialization names


def test_specialization_use_full_journal_is_operational(tmp_path):
    """Not in the identity, and kept as a stack is re-formed."""
    plain = v1table(tmp_path, spec={'n': 3})
    full = v1table(tmp_path, spec={'n': 3}, specialization_use_full_journal=True)
    assert plain.hash == full.hash
    assert full.set(tag=None).specialization_use_full_journal is True
    assert not getattr(plain, 'specialization_use_full_journal', False)
