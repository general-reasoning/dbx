"""A tree call reads an anchor's whole journal once, for all its datablocks -- not once per datablock.

A datablock that is not built looks for its pasts by hash; one filed nowhere its hash would be sends it to its
anchor's whole journal, which over a large anchor is thousands of files. `build_tree` and `try_specialize_tree`
share that read among their datablocks (`shares_anchor_journals`); outside one, each datablock reads its own.
"""
from dataclasses import dataclass

import pytest

from dbx.datablocks import DATAFILE, BuildJournal, Datablock, shares_anchor_journals


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Leaf(Datablock):
    TOPICS = {'out': DATAFILE('out.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 1

    def __build__(self):
        with open(self.path('out', ensure_dirpath=True), 'w') as f:
            f.write('x')


@pytest.fixture
def reads(monkeypatch):
    calls, read = [], BuildJournal.read.__func__
    monkeypatch.setattr(BuildJournal, 'read', classmethod(lambda cls, anchor, *a, **k: calls.append(anchor) or
                                                          read(cls, anchor, *a, **k)))
    return calls


def test_inside_a_tree_call_an_anchors_journal_is_read_once(tmp_path, reads):
    url = str(tmp_path)
    Leaf(datalake=url, anchor='Leaf', spec={'n': 0}).build()
    leaves = [Leaf(datalake=url, anchor='Leaf', spec={'n': n}) for n in (1, 2, 3)]

    @shares_anchor_journals
    def tree(_):
        for leaf in leaves:
            assert set(leaf._journal_under_('Leaf')['event']) == {'build:start', 'build:end'}
    tree(leaves[0])
    assert reads == ['Leaf']


def test_outside_one_each_datablock_reads_its_own_and_the_shared_read_is_dropped(tmp_path, reads):
    url = str(tmp_path)
    Leaf(datalake=url, anchor='Leaf', spec={'n': 0}).build()

    @shares_anchor_journals
    def tree(leaf):
        leaf._journal_under_('Leaf')
    tree(Leaf(datalake=url, anchor='Leaf', spec={'n': 1}))
    Leaf(datalake=url, anchor='Leaf', spec={'n': 9}).build()             # written after the call
    for n in (1, 2):
        assert len(Leaf(datalake=url, anchor='Leaf', spec={'n': n})._journal_under_('Leaf')['hash'].unique()) == 2
    assert reads == ['Leaf', 'Leaf', 'Leaf']
