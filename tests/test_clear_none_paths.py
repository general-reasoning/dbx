"""Tests that UNSAFE_clear() handles directory topics correctly.

When TOPICS[topic] = None the artifact is a directory, not a file.
path(topic) returns dirpath(topic) in that case.  UNSAFE_clear must
handle these directory paths correctly.

Also covers mixed TOPICS where some topics have files and some are
directory-only (path → dirpath).
"""
import os
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


# ---------------------------------------------------------------------------
# Sample Datablock subclasses
# ---------------------------------------------------------------------------

class AllDirTopics(Datablock):
    """Every topic is a directory (TOPICS value is None).
    path(topic) returns dirpath(topic) for all topics.
    """
    TOPICS = {'images': None, 'masks': None}

    @dataclass
    class VAR(Datablock.VAR):
        pass

    def __build__(self):
        for topic in self.TOPICS:
            dirpath = self.dirpath(topic, ensure=True)
            with open(os.path.join(dirpath, 'data.bin'), 'wb') as f:
                f.write(b'\x00' * 16)

    def validtopic(self, topic):
        d = self.dirpath(topic)
        return os.path.isdir(d) and bool(os.listdir(d))

    def valid(self):
        return all(self.validtopic(t) for t in self.TOPICS)


class MixedTopics(Datablock):
    """Some topics are files, some are directories (None).
    path('logs') returns a filepath; path('checkpoints') returns dirpath.
    """
    TOPICS = {'logs': 'train.log', 'checkpoints': None}

    @dataclass
    class VAR(Datablock.VAR):
        pass

    def __build__(self):
        # logs topic: write a file
        self.dirpath('logs', ensure=True)
        with open(self.path('logs'), 'w') as f:
            f.write('epoch=1\n')
        # checkpoints topic: write files in a directory
        ckpt_dir = self.dirpath('checkpoints', ensure=True)
        with open(os.path.join(ckpt_dir, 'model.pt'), 'wb') as f:
            f.write(b'\x01' * 32)

    def validtopic(self, topic):
        if self.TOPICS[topic] is not None:
            p = self.path(topic)
            return p is not None and os.path.isfile(p)
        else:
            d = self.dirpath(topic)
            return os.path.isdir(d) and bool(os.listdir(d))

    def valid(self):
        return all(self.validtopic(t) for t in self.TOPICS)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_datablock(cls, tmp_path, **kwargs):
    return cls(datalake=str(tmp_path), **kwargs)


# ---------------------------------------------------------------------------
# Tests: all-directory topics (every path(topic) is None)
# ---------------------------------------------------------------------------

class TestClearAllDirTopics:
    """TOPICS = {'images': None, 'masks': None} — path() always None."""

    def test_path_returns_dirpath_for_dir_topics(self, tmp_path):
        dblk = _make_datablock(AllDirTopics, tmp_path)
        for topic in dblk.TOPICS:
            assert dblk.path(topic) == dblk.dirpath(topic)

    def test_clear_all_does_not_raise(self, tmp_path):
        """UNSAFE_clear() must not crash when path(topic) is None."""
        dblk = _make_datablock(AllDirTopics, tmp_path)
        dblk.__build__()
        assert dblk.valid()
        # This used to raise: AttributeError: 'NoneType' has no attribute 'startswith'
        dblk.UNSAFE_clear(OVERRIDE=True)
        # Should return self
        assert isinstance(dblk.UNSAFE_clear(OVERRIDE=True), AllDirTopics)

    def test_clear_specific_dir_topic_does_not_raise(self, tmp_path):
        """UNSAFE_clear('images') must not crash when path('images') is None."""
        dblk = _make_datablock(AllDirTopics, tmp_path)
        dblk.__build__()
        assert dblk.valid()
        dblk.UNSAFE_clear('images', OVERRIDE=True)

    def test_clear_with_clear_dirpath_removes_dirs(self, tmp_path):
        """clear_dirpath=True should remove the actual topic directories."""
        dblk = _make_datablock(AllDirTopics, tmp_path)
        dblk.__build__()
        assert dblk.valid()
        dblk.UNSAFE_clear(OVERRIDE=True, clear_dirpath=True)
        for topic in dblk.TOPICS:
            assert not os.path.exists(dblk.dirpath(topic))

    def test_clear_returns_self(self, tmp_path):
        dblk = _make_datablock(AllDirTopics, tmp_path)
        dblk.__build__()
        result = dblk.UNSAFE_clear(OVERRIDE=True)
        assert result is dblk


# ---------------------------------------------------------------------------
# Tests: mixed topics (some paths None, some not)
# ---------------------------------------------------------------------------

class TestClearMixedTopics:
    """TOPICS = {'logs': 'train.log', 'checkpoints': None}."""

    def test_path_returns_dirpath_only_for_dir_topic(self, tmp_path):
        dblk = _make_datablock(MixedTopics, tmp_path)
        assert dblk.path('logs') is not None
        assert dblk.path('logs') != dblk.dirpath('logs')  # file topic: path != dirpath
        assert dblk.path('checkpoints') == dblk.dirpath('checkpoints')  # dir topic: path == dirpath

    def test_clear_all_does_not_raise(self, tmp_path):
        """Clearing all topics must handle the None-path topic gracefully."""
        dblk = _make_datablock(MixedTopics, tmp_path)
        dblk.__build__()
        assert dblk.valid()
        dblk.UNSAFE_clear(OVERRIDE=True)

    def test_clear_file_topic_removes_file(self, tmp_path):
        """Clearing the file-based topic should remove its file."""
        dblk = _make_datablock(MixedTopics, tmp_path)
        dblk.__build__()
        log_path = dblk.path('logs')
        assert os.path.isfile(log_path)
        dblk.UNSAFE_clear('logs', OVERRIDE=True)
        assert not os.path.exists(log_path)

    def test_clear_dir_topic_does_not_raise(self, tmp_path):
        """Clearing the dir-based topic (path=None) must not crash."""
        dblk = _make_datablock(MixedTopics, tmp_path)
        dblk.__build__()
        assert dblk.validtopic('checkpoints')
        dblk.UNSAFE_clear('checkpoints', OVERRIDE=True)

    def test_clear_dir_topic_with_clear_dirpath(self, tmp_path):
        """clear_dirpath=True on the dir-based topic removes its directory."""
        dblk = _make_datablock(MixedTopics, tmp_path)
        dblk.__build__()
        ckpt_dir = dblk.dirpath('checkpoints')
        assert os.path.isdir(ckpt_dir)
        dblk.UNSAFE_clear('checkpoints', OVERRIDE=True, clear_dirpath=True)
        assert not os.path.exists(ckpt_dir)
        # logs topic should be untouched
        assert os.path.isfile(dblk.path('logs'))

    def test_rebuild_after_clear(self, tmp_path):
        """Full cycle: build → clear → rebuild."""
        dblk = _make_datablock(MixedTopics, tmp_path)
        dblk.__build__()
        assert dblk.valid()
        dblk.UNSAFE_clear(OVERRIDE=True, clear_dirpath=True)
        dblk.__build__()
        assert dblk.valid()

