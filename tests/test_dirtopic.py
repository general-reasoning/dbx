"""
`DIRTOPIC` — the self-documenting spelling of a directory topic in dict-TOPICS.

`DIRTOPIC` *is* `None`, so this is a naming change and nothing else: a datablock
written with `DIRTOPIC` and one written with a bare `None` must be
indistinguishable, down to the hash.  These tests pin that equivalence so the
constant cannot quietly drift into a distinct sentinel, which would split every
existing directory topic off its stored artifacts.
"""
import os

import pytest

import dbx
from dbx.datablocks import DIRTOPIC, Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class WithDIR(Datablock):
    TOPICS = {'logs': 'train.log', 'checkpoints': DIRTOPIC}

    def __build__(self):
        self.dirpath('checkpoints', ensure=True)
        with open(self.path('logs', ensure_dirpath=True), 'w') as f:
            f.write('log')
        with open(os.path.join(self.dirpath('checkpoints'), 'ckpt.pt'), 'w') as f:
            f.write('ckpt')


class WithNone(Datablock):
    TOPICS = {'logs': 'train.log', 'checkpoints': None}

    def __build__(self):
        WithDIR.__build__(self)


class TestDIRTOPICIsNone:

    def test_dirtopic_is_none(self):
        assert DIRTOPIC is None

    def test_exported_from_the_package(self):
        assert dbx.DIRTOPIC is DIRTOPIC

    def test_topics_dict_is_literally_the_same(self):
        assert WithDIR.TOPICS == WithNone.TOPICS


class TestDIRTOPICBehavesAsADirectoryTopic:

    @pytest.fixture
    def dblk(self, tmp_path):
        return WithDIR(datalake=str(tmp_path))

    def test_dir_topic_path_is_the_dirpath(self, dblk):
        assert dblk.path('checkpoints') == dblk.dirpath('checkpoints')

    def test_file_topic_path_is_not(self, dblk):
        assert dblk.path('logs') == os.path.join(dblk.dirpath('logs'), 'train.log')

    def test_is_dir_topic(self, dblk):
        assert dblk._is_dir_topic_('checkpoints')
        assert not dblk._is_dir_topic_('logs')

    def test_builds_and_validates(self, dblk):
        dblk.build()
        assert dblk.valid()


class TestDIRTOPICDoesNotChangeIdentity:
    """A rename that moved the hash would orphan every stored artifact."""

    def test_signature_is_unaffected_by_the_spelling(self, tmp_path):
        a = WithDIR(datalake=str(tmp_path), anchor='shared')
        b = WithNone(datalake=str(tmp_path), anchor='shared')
        assert a.signaturestr() == b.signaturestr()
        assert a.hash == b.hash
        assert a.key == b.key

    def test_dir_topic_renders_as_none_in_the_signature(self, tmp_path):
        """The recorded form is still `topic:name=None`, not `topic:name=DIRTOPIC`."""
        assert 'topic:checkpoints=None' in WithDIR(datalake=str(tmp_path)).typestr()


class TestDIRTOPICInTheJournal:

    def test_journal_records_the_dir_topic_as_none(self, tmp_path):
        b = WithDIR(datalake=str(tmp_path))
        b.build()
        entry = b.buildjournal(iloc=-1)
        assert entry.pretty.TOPICS['checkpoints'] is None
        assert entry.pretty.TOPICS['logs'] == 'train.log'
        assert entry.pretty._is_dir_topic_('checkpoints')
        assert not entry.pretty._is_dir_topic_('logs')
