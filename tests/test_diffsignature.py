"""
Tests for Datablock.diffnorm(other_norm=None, *, journal=None).

The `journal` selector dict must carry exactly one of `id`,
`iloc`, or `loc`; the matching journal entry supplies the "other" norm.

Verifies:
1. A raw other_norm still diffs key-by-key (no journal).
2. journal={'iloc': -1} reads the last entry's norm.
3. journal={'loc': <label>} reads that entry's norm.
4. journal={'id': <entry id>} reads that entry's norm, wherever it is filed.
5. Comparing a datablock to its own just-built entry yields no diff.
6. Supplying none / more than one selector raises ValueError.

`NormDatablock` does not set `LEGACY_NORM`, so its int spec value renders as
`{'x': 2}` -- repr'd once. A `LEGACY_NORM = True` datablock would render the
same value `{'x': '2'}`, repr'd twice, which is indistinguishable from the
string `'2'`. See `Datablock.LEGACY_NORM`.
"""
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class NormDatablock(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write('data')


def _built_pair(tmp_path):
    """Build `a` (x=1) which writes the journal; return (a, b) where `b`
    (x=2) shares the anchor's journal but is not built."""
    a = NormDatablock(datalake=str(tmp_path), spec={'x': 1})
    a.build()
    b = NormDatablock(datalake=str(tmp_path), spec={'x': 2})
    return a, b


class TestRawOtherNorm:

    def test_diffs_against_string(self, tmp_path):
        a, b = _built_pair(tmp_path)
        diff = b.diffsignature(a.signaturestr())
        assert diff == {'spec': {'x': (2, 1)}}
        # Leaves are typed: the signature text says `2`, not `'2'`, because NormDatablock
        # is not LEGACY_NORM. raw=True gives the source text back.
        assert b.diffsignature(a.signaturestr(), raw=True) == {'spec': {'x': ('2', '1')}}
        # recursive=False restores the flat, whole-subtree-per-key comparison
        assert b.diffsignature(a.signaturestr(), recursive=False) == {
            'spec': ({'x': 2}, {'x': 1})}

    def test_identical_norm_no_diff(self, tmp_path):
        a, b = _built_pair(tmp_path)
        assert a.diffsignature(a.signaturestr()) == {}


class TestJournalSelectors:

    def test_iloc(self, tmp_path):
        a, b = _built_pair(tmp_path)
        assert b.diffsignature(journal={'iloc': -1}) == {'spec': {'x': (2, 1)}}

    def test_loc(self, tmp_path):
        a, b = _built_pair(tmp_path)
        loc = a.buildjournal().index[-1]
        assert b.diffsignature(journal={'loc': loc}) == {'spec': {'x': (2, 1)}}

    def test_id(self, tmp_path):
        a, b = _built_pair(tmp_path)
        id = a.buildjournal(event='build:end')['id'].iloc[-1]
        assert b.diffsignature(journal={'id': id}) == {'spec': {'x': (2, 1)}}

    def test_self_against_own_entry(self, tmp_path):
        a, b = _built_pair(tmp_path)
        assert a.diffsignature(journal={'iloc': -1}) == {}


class TestSelectorValidation:

    def test_empty_raises(self, tmp_path):
        a, b = _built_pair(tmp_path)
        with pytest.raises(ValueError):
            b.diffsignature(journal={})

    def test_multiple_raises(self, tmp_path):
        a, b = _built_pair(tmp_path)
        with pytest.raises(ValueError):
            b.diffsignature(journal={'iloc': 0, 'loc': 0})
