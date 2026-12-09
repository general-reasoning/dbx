"""`BuildJournalFrame.diff` -- the datablocks of one journal, side by side: a column per hash, a row per difference.

`BuildJournal.diff` is the same over an anchor's whole journal, read for it.
"""
from dataclasses import dataclass

import pandas as pd
import pytest

from dbx.datablocks import DATAFILE, BuildJournal, BuildJournalFrame, Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch, tmp_path):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
    monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))


class Built(Datablock):
    VERSION = 1
    TOPICS = {'out': DATAFILE('out.txt'), 'data': {'frames': DATAFILE('frames.txt')}}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1
        y: str = 'a'

    def __build__(self):
        with open(self.path('out', ensure_dirpath=True), 'w') as f:
            f.write('data')


class Extra(Built):
    VERSION = 2
    TOPICS = {'out': DATAFILE('renamed.txt'), 'data': {'frames': DATAFILE('frames.txt')}, 'log': DATAFILE('run.log')}


class Several(Built):
    """A field holding a tuple of specs, as a comparison's `evals` does."""

    @dataclass
    class VAR(Datablock.VAR):
        runs: tuple = ()
        names: tuple = ()


ANCHOR = 'diffed'
HEADERS = ['tag', 'VERSION', 'TOPICS']


def built(tmp_path, cls=Built, **kwargs):
    dblk = cls(datalake=str(tmp_path), anchor=ANCHOR, **kwargs)
    dblk.build()
    return dblk


def diff(tmp_path, dblks, mode='signature'):
    return BuildJournal.diff([d.hash for d in dblks], mode, anchor=ANCHOR, datalake=str(tmp_path))


class TestSignature:

    def test_a_row_per_differing_leaf_a_column_per_hash(self, tmp_path):
        a = built(tmp_path, spec=dict(x=1, y='a'))
        b = built(tmp_path, spec=dict(x=2, y='a'))
        d = diff(tmp_path, [a, b])
        assert list(d.columns) == [a.hash, b.hash]
        assert list(d.index) == HEADERS + ['spec.x']
        assert list(d.loc['spec.x']) == [1, 2]

    def test_values_are_typed(self, tmp_path):
        a = built(tmp_path, spec=dict(x=1, y='1'))
        b = built(tmp_path, spec=dict(x=1, y='a'))
        assert list(diff(tmp_path, [a, b]).loc['spec.y']) == ['1', 'a']

    def test_three_hashes(self, tmp_path):
        dblks = [built(tmp_path, spec=spec) for spec in (dict(x=1), dict(x=1, y='b'), dict(x=3))]
        d = diff(tmp_path, dblks)
        assert list(d.index) == HEADERS + ['spec.x', 'spec.y']
        assert list(d.loc['spec.x']) == [1, 1, 3]

    def test_transposed(self, tmp_path):
        a, b = built(tmp_path, spec=dict(x=1)), built(tmp_path, spec=dict(x=2))
        d = diff(tmp_path, [a, b]).transpose()
        assert list(d.index) == [a.hash, b.hash] and list(d.columns) == HEADERS + ['spec.x']

    def test_nothing_differing_is_the_headers_alone(self, tmp_path):
        a = built(tmp_path)
        d = BuildJournal.diff([a.hash, a.hash[:12]], anchor=ANCHOR, datalake=str(tmp_path))
        assert list(d.index) == HEADERS and list(d.columns) == [a.hash, a.hash[:12]]


class TestInsideATupleOfSpecs:
    """A tuple holding dicts is entered item by item: only what differs inside it is a row, not the whole tuple."""

    def test_only_the_entry_that_differs(self, tmp_path):
        a = built(tmp_path, cls=Several, spec=dict(runs=(dict(lr=0.1, n=7), dict(lr=0.2, n=7))))
        b = built(tmp_path, cls=Several, spec=dict(runs=(dict(lr=0.1, n=7), dict(lr=0.3, n=7))))
        d = diff(tmp_path, [a, b])
        assert list(d.index) == HEADERS + ['spec.runs[1].lr']
        assert list(d.loc['spec.runs[1].lr']) == [0.2, 0.3]

    def test_an_item_one_lacks(self, tmp_path):
        a = built(tmp_path, cls=Several, spec=dict(runs=(dict(lr=0.1),)))
        b = built(tmp_path, cls=Several, spec=dict(runs=(dict(lr=0.1), dict(lr=0.2))))
        d = diff(tmp_path, [a, b])
        assert list(d.index) == HEADERS + ['spec.runs[1].lr']
        assert list(d.loc['spec.runs[1].lr']) == [BuildJournal.DIFF_NA, 0.2]

    def test_a_tuple_of_plain_values_stays_whole(self, tmp_path):
        a = built(tmp_path, cls=Several, spec=dict(names=('q', 'k')))
        b = built(tmp_path, cls=Several, spec=dict(names=('q', 'v')))
        assert list(diff(tmp_path, [a, b]).loc['spec.names']) == [('q', 'k'), ('q', 'v')]


class TestTheHeaders:
    """`tag`, `VERSION` and `TOPICS` are always there, first, the same in every hash or not."""

    def test_version_topics_and_tag(self, tmp_path):
        a, b = built(tmp_path, tag='first'), built(tmp_path, cls=Extra)
        d = diff(tmp_path, [a, b])
        assert list(d.loc['VERSION']) == [1, 2]
        assert list(d.loc['TOPICS']) == [('out', 'data'), ('out', 'data', 'log')]
        assert list(d.loc['tag']) == ['first', BuildJournal.DIFF_NA]

    def test_in_ops_too(self, tmp_path):
        a, b = built(tmp_path, spec=dict(x=1)), built(tmp_path, spec=dict(x=2))
        assert list(diff(tmp_path, [a, b], mode='ops').index) == HEADERS


class TestOps:

    def test_the_ops_of_each_hash(self, tmp_path):
        a = built(tmp_path, spec=dict(x=1), n_viz_workers=3)
        b = built(tmp_path, spec=dict(x=2))
        d = diff(tmp_path, [a, b], mode='ops')
        assert list(d.index) == HEADERS + ['n_viz_workers']
        assert list(d.loc['n_viz_workers']) == [3, BuildJournal.DIFF_NA]


class TestRefusals:

    @pytest.mark.parametrize('mode', ['hash', 'version', 'paths'])
    def test_an_unknown_mode(self, tmp_path, mode):
        a = built(tmp_path)
        with pytest.raises(ValueError):
            BuildJournal.diff([a.hash, a.hash], mode, anchor=ANCHOR, datalake=str(tmp_path))

    def test_one_hash(self, tmp_path):
        a = built(tmp_path)
        with pytest.raises(ValueError):
            BuildJournal.diff([a.hash], anchor=ANCHOR, datalake=str(tmp_path))

    def test_an_unknown_hash(self, tmp_path):
        a = built(tmp_path)
        with pytest.raises(LookupError):
            BuildJournal.diff([a.hash, 'f' * 64], anchor=ANCHOR, datalake=str(tmp_path))

    def test_hashes_after_the_list(self, tmp_path):
        a, b = built(tmp_path, spec=dict(x=1)), built(tmp_path, spec=dict(x=2))
        with pytest.raises(TypeError):
            a.buildjournal().diff([a.hash], b.hash)


class TestOnTheFrame:
    """A datablock's `buildjournal()` is a `BuildJournalFrame`, and its `diff` takes the list of hashes alone."""

    def test_a_datablocks_journal(self, tmp_path):
        a, b = built(tmp_path, spec=dict(x=1)), built(tmp_path, spec=dict(x=2))
        d = a.buildjournal().diff([a.hash[:14], b.hash[:11]])
        assert list(d.columns) == [a.hash[:14], b.hash[:11]] and list(d.loc['spec.x']) == [1, 2]

    def test_a_hash_is_a_pattern_as_a_filter_is(self, tmp_path):
        a, b = built(tmp_path, spec=dict(x=1)), built(tmp_path, spec=dict(x=2))
        d = a.buildjournal().diff([f"^{a.hash[:6]}", f"{b.hash[:6]}*"])
        assert list(d.loc['spec.x']) == [1, 2]

    def test_a_pattern_matching_several_hashes_is_refused(self, tmp_path):
        a, b = built(tmp_path, spec=dict(x=1)), built(tmp_path, spec=dict(x=2))
        with pytest.raises(LookupError, match='matches 2 hashes'):
            a.buildjournal().diff(['.*', b.hash])

    def test_pandas_diff_is_still_pandas(self, tmp_path):
        a = built(tmp_path)
        frame = a.buildjournal()
        numbers = frame.assign(n=range(len(frame)))[['n']]
        pd.testing.assert_frame_equal(pd.DataFrame(numbers.diff()), pd.DataFrame(numbers).diff())
        pd.testing.assert_frame_equal(pd.DataFrame(numbers.diff(2)), pd.DataFrame(numbers).diff(2))
        pd.testing.assert_frame_equal(pd.DataFrame(numbers.diff(periods=2)), pd.DataFrame(numbers).diff(periods=2))


class TestRowsAlreadyRead:
    """Rows read once, wrapped as a `BuildJournalFrame`, diff as the journal read for it would -- nothing read again."""

    @pytest.fixture
    def read(self, tmp_path):
        a, b, c = (built(tmp_path, spec=dict(x=x)) for x in (1, 2, 3))
        return (a, b, c), BuildJournal.read(ANCHOR, datalake=str(tmp_path), index=None)

    def test_reads_nothing_again(self, read, monkeypatch):
        (a, b, _), journal = read
        monkeypatch.setattr(BuildJournal, 'read', classmethod(lambda cls, *a, **k: pytest.fail('read again')))
        assert list(journal.diff([a.hash, b.hash]).loc['spec.x']) == [1, 2]

    def test_as_reading_it_would(self, read, tmp_path):
        (a, b, c), journal = read
        hashes = [a.hash[:8], b.hash[:8], c.hash[:8]]
        assert journal.diff(hashes).equals(BuildJournal.diff(hashes, anchor=ANCHOR, datalake=str(tmp_path)))

    def test_a_plain_frame_of_rows(self, read):
        """As hyp holds the pipeline journal: a DataFrame, wrapped."""
        (a, b, _), journal = read
        d = BuildJournalFrame(pd.DataFrame(journal).reset_index(drop=True)).diff([a.hash, b.hash])
        assert list(d.loc['spec.x']) == [1, 2]


class TestADatablockRecordedAsItsRepr:
    """A nested datablock an older entry recorded as its `__repr__` is read as its spec, so it lines up with one recorded as a spec.

    `Datablock.__repr__` writes the whole state -- every operational
    keyword -- and every spec value as the REPR of the value. Read as a
    signature, it used to be split at the first `=`, which lands inside
    `spec=`: one leaf keyed by half a class name, and every other hash
    `DIFF_NA` against it.
    """

    REPR = ("pkg.Up(spec={'views': \"'front3'\", 'n': '3', 'off': 'None'}, "
            "tag=None, info=True, verbose=False, keyby='version_shorthash', SPECIALIZATIONS=[])")

    def structured(self, text):
        return Datablock._structure_from_signature_text_(text)

    def test_a_repr_is_its_spec_alone(self):
        assert self.structured(self.REPR) == {'views': 'front3', 'n': 3, 'off': None}

    def test_a_tuple_of_them_is_entered_item_by_item(self):
        assert self.structured(f"({self.REPR}, {self.REPR})") == [{'views': 'front3', 'n': 3, 'off': None}] * 2

    def test_a_nested_repr_is_its_spec_too(self):
        text = f"pkg.Down(spec={{'up': {self.REPR!r}}}, info=True, keyby='k')"
        assert self.structured(text) == {'up': {'views': 'front3', 'n': 3, 'off': None}}

    def test_a_tuple_of_plain_values_still_reads_whole(self):
        assert self.structured("('q_proj', 'k_proj')") == ('q_proj', 'k_proj')

    def test_a_signature_is_still_parsed_as_one(self):
        """An ordinary call -- no `info=`, no `keyby=` -- is a signature, and keeps its keywords."""
        assert self.structured("pkg.Up(x='1', y='2')") == {'x': "'1'", 'y': "'2'"}


class TestEveryField:
    """`differing=False`: a row per field, whether or not the hashes agree on it."""

    def test_the_fields_they_agree_on_are_rows_too(self, tmp_path):
        a = built(tmp_path, spec=dict(x=1, y='a'))
        b = built(tmp_path, spec=dict(x=2, y='a'))
        d = BuildJournal.diff([a.hash, b.hash], anchor=ANCHOR, datalake=str(tmp_path), differing=False)
        assert list(d.index) == HEADERS + ['spec.x', 'spec.y']
        assert list(d.loc['spec.y']) == ['a', 'a']

    def test_hashes_that_differ_in_nothing(self, tmp_path):
        a = built(tmp_path, spec=dict(x=1, y='a'))
        d = BuildJournal.diff([a.hash, a.hash[:12]], anchor=ANCHOR, datalake=str(tmp_path), differing=False)
        assert list(d.index) == HEADERS + ['spec.x', 'spec.y']

    def test_ops_too(self, tmp_path):
        a = built(tmp_path, spec=dict(x=1), n_viz_workers=3)
        b = built(tmp_path, spec=dict(x=2), n_viz_workers=3)
        d = BuildJournal.diff([a.hash, b.hash], 'ops', anchor=ANCHOR, datalake=str(tmp_path), differing=False)
        assert list(d.index) == HEADERS + ['n_viz_workers']
        assert list(d.loc['n_viz_workers']) == [3, 3]
