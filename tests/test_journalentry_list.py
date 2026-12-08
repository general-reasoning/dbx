"""
Tests for BuildJournalEntry.ls / .list / .size.

These mirror Datablock.ls/.list/.size but resolve the topic path from
the journal entry's recorded `paths` field rather than a live datablock.

Verifies:
1. entry.pretty.paths() / entry.pretty.topics() parse the recorded stringified dicts.
2. entry.pretty.list() on a single-file topic returns that file's detail dict.
3. entry.pretty.size() equals the file's byte length.
4. entry.pretty.list() on a directory topic recurses (incl. nested files).
5. entry.pretty.size() sums all (nested) file sizes.
6. entry.pretty.ls()/.list()/.size() agree with the datablock's own methods.
7. An unrecorded topic raises KeyError.
"""
import os
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock, BuildJournalEntry


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class SingleTopicDatablock(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = "'hello'"

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write("0123456789")  # 10 bytes


class DirTopicDatablock(Datablock):
    """TOPICS[topic]=None — artifact is a directory with nested files."""
    TOPICS = {'images': None}

    @dataclass
    class VAR(Datablock.VAR):
        pass

    def __build__(self):
        dirpath = self.dirpath('images', ensure=True)
        for i in range(3):
            with open(os.path.join(dirpath, f'file_{i}.bin'), 'wb') as f:
                f.write(b'\x00' * 16)
        nested = os.path.join(dirpath, 'sub')
        os.makedirs(nested, exist_ok=True)
        with open(os.path.join(nested, 'deep.bin'), 'wb') as f:
            f.write(b'\x00' * 32)


def _built(cls, tmp_path):
    """Build a datablock and return (datablock, its last journal entry)."""
    dblk = cls(datalake=str(tmp_path))
    dblk.build()
    entry = dblk.lastbuilt()
    assert isinstance(entry, BuildJournalEntry)
    return dblk, entry


class TestRecordedFields:

    def test_paths_and_topics_single(self, tmp_path):
        dblk, entry = _built(SingleTopicDatablock, tmp_path)
        assert 'output' in entry.pretty.paths()
        assert os.path.basename(entry.pretty.paths()['output']) == 'output.txt'
        assert entry.pretty.topics(short=True) == ['output']   # names, as Datablock
        assert entry.pretty.TOPICS['output'] == 'output.txt'   # what each maps to

    def test_topics_marks_dir(self, tmp_path):
        dblk, entry = _built(DirTopicDatablock, tmp_path)
        assert 'images' in entry.pretty.paths()
        assert entry.pretty.TOPICS['images'] is None            # DIRTOPIC


class TestSingleFileTopic:

    def test_list_returns_the_file(self, tmp_path):
        dblk, entry = _built(SingleTopicDatablock, tmp_path)
        result = entry.pretty.list('output')
        assert len(result) == 1
        assert isinstance(result[0], dict)
        assert os.path.basename(result[0]['name']) == 'output.txt'
        assert os.path.isabs(result[0]['name'])

    def test_topicsize_matches_bytes(self, tmp_path):
        dblk, entry = _built(SingleTopicDatablock, tmp_path)
        assert entry.pretty.size('output') == 10


class TestDirTopic:

    def test_list_recurses(self, tmp_path):
        dblk, entry = _built(DirTopicDatablock, tmp_path)
        result = entry.pretty.list('images')
        basenames = sorted(os.path.basename(e['name']) for e in result)
        assert basenames == ['deep.bin', 'file_0.bin', 'file_1.bin', 'file_2.bin']
        for e in result:
            assert e.get('type') != 'directory'

    def test_topicsize_sums_all(self, tmp_path):
        dblk, entry = _built(DirTopicDatablock, tmp_path)
        # 3 * 16 + 32 = 80
        assert entry.pretty.size('images') == 80


class TestMatchesDatablock:

    def test_agrees_with_datablock_single(self, tmp_path):
        dblk, entry = _built(SingleTopicDatablock, tmp_path)
        assert sorted(entry.pretty.ls('output')) == sorted(dblk.ls('output'))
        assert entry.pretty.size('output') == dblk.size('output')

    def test_agrees_with_datablock_dir(self, tmp_path):
        dblk, entry = _built(DirTopicDatablock, tmp_path)
        assert entry.pretty.size('images') == dblk.size('images')
        entry_names = sorted(os.path.basename(e['name']) for e in entry.pretty.list('images'))
        datablock_names = sorted(os.path.basename(e['name']) for e in dblk.list('images'))
        assert entry_names == datablock_names


class TestMissingTopic:

    def test_unknown_topic_raises(self, tmp_path):
        dblk, entry = _built(SingleTopicDatablock, tmp_path)
        with pytest.raises(KeyError):
            entry.pretty.list('nonexistent')


def test_originst_is_trueinst(monkeypatch):
    """`originst` and `trueinst` name one call, `rinst`, from either side."""
    from dbx.journals import BuildJournalEntry
    seen = []
    monkeypatch.setattr(BuildJournalEntry, 'rinst', lambda self, **kw: seen.append(kw) or 'datablock')
    entry = BuildJournalEntry.__new__(BuildJournalEntry)
    assert entry.originst(revision='abc') == entry.trueinst(revision='abc') == 'datablock'
    assert seen[0] == seen[1] == dict(gitrepo=None, revision='abc', handle=None)


def test_an_old_quote_spelling_url_still_evaluates(tmp_path):
    """Quotes journaled before `url` was renamed `datalake` spell `url=`: Datablock still takes it, for them."""
    from dbx.datablocks import Datablock
    old = Datablock(url=str(tmp_path))
    assert old.datalake == str(tmp_path) and old.hash == Datablock(datalake=str(tmp_path)).hash
