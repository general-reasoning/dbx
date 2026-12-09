"""Tests for storage_options threading through BuildJournalEntry and BuildJournalFrame."""
import os
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock

import fsspec

from dbx.databits import parse_storage_options
from dbx.datablocks import (
    BuildJournalEntry,
    BuildJournalFrame,
    Datablock,
    journal,
    default_storage_options,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DATALAKE', '/tmp/dbx')
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
    monkeypatch.delenv('DBX_STORAGE_OPTIONS', raising=False)


# ---------------------------------------------------------------------------
# parse_storage_options / default_storage_options
# ---------------------------------------------------------------------------

class TestDefaultStorageOptions:

    def test_returns_empty_when_env_unset(self):
        assert default_storage_options() == {}

    def test_reads_env_var(self, monkeypatch):
        monkeypatch.setenv('DBX_STORAGE_OPTIONS', 'account_name=acct;key=val')
        assert default_storage_options() == {'account_name': 'acct', 'key': 'val'}


# ---------------------------------------------------------------------------
# BuildJournalEntry storage_options
# ---------------------------------------------------------------------------

def _make_entry(datalake='/tmp/dbx',
                anchor='mod.Datablock',
                hash_='abc123',
                storage_options=None):
    """Helper to construct a BuildJournalEntry with minimal fields."""
    data = {
        'anchor': anchor,
        'hash': hash_,
        'url': datalake,             # recorded as `url` before the rename
        'keyby': 'taghash',
        'tag': None,
    }
    return BuildJournalEntry(pd.Series(data), storage_options=storage_options)


class TestBuildJournalEntryStorageOptions:

    def test_default_storage_options_empty(self):
        entry = _make_entry()
        assert entry.storage_options == {}

    def test_explicit_storage_options_stored(self):
        so = {'account_name': 'myacct'}
        entry = _make_entry(storage_options=so)
        assert entry.storage_options == so

    def test_root_uses_storage_options(self):
        """storage_options should be passed to fsspec.url_to_fs in root property."""
        so = {'account_name': 'test'}
        entry = _make_entry(datalake='memory://bucket/data', storage_options=so)
        # Should not raise; memory:// doesn't care about account_name
        root = entry.pretty.root
        assert 'bucket/data' in root

    def test_anchorkeypath_local(self):
        entry = _make_entry(datalake='/tmp/dbx', anchor='mod.Datablock', hash_='abc123')
        # local paths: no protocol prefix
        path = entry.pretty.anchorkeypath
        assert '/tmp/dbx/mod.Datablock' in path

    def test_anchorkeypath_memory_fs(self):
        entry = _make_entry(datalake='memory://bucket/data', anchor='mod.Datablock',
                            hash_='abc123')
        path = entry.pretty.anchorkeypath
        # Should include protocol for non-local fs
        assert path.startswith('memory://')
        assert 'mod.Datablock' in path

    def test_read_passes_storage_options(self):
        """read() should forward storage_options to read_str."""
        so = {'k': 'v'}
        entry = _make_entry(storage_options=so)
        # Simulate a journal entry with a 'spec' field pointing to a .yaml file
        entry['spec'] = '/tmp/fake_spec.yaml'
        with patch('dbx.journals.read_yaml', return_value={'x': 1}) as mock_read:
            entry.read('spec')
        mock_read.assert_called_once()
        assert mock_read.call_args.kwargs.get('storage_options') == so


# ---------------------------------------------------------------------------
# BuildJournalFrame storage_options propagation
# ---------------------------------------------------------------------------

class TestBuildJournalStorageOptions:

    def test_default_storage_options_empty(self):
        df = pd.DataFrame({'hash': ['a'], 'datetime': ['2026-01-01T00-00-00.000000']})
        frame = BuildJournalFrame(df)
        assert frame.storage_options == {}

    def test_explicit_storage_options(self):
        so = {'key': 'val'}
        df = pd.DataFrame({'hash': ['a'], 'datetime': ['2026-01-01T00-00-00.000000']})
        frame = BuildJournalFrame(df, storage_options=so)
        assert frame.storage_options == so

    def test_get_propagates_storage_options(self):
        """BuildJournalFrame.get() should create BuildJournalEntry with storage_options."""
        so = {'key': 'val'}
        df = pd.DataFrame({
            'hash': ['abc'],
            'datetime': ['2026-01-01T00-00-00.000000'],
            'anchor': ['mod.Datablock'],
            'url': ['/tmp/dbx'],
        })
        frame = BuildJournalFrame(df, storage_options=so)
        entry = frame.get(0)
        assert isinstance(entry, BuildJournalEntry)
        assert entry.storage_options == so

    def test_call_propagates_storage_options(self):
        """BuildJournalFrame.__call__() should also propagate storage_options."""
        so = {'key': 'val'}
        df = pd.DataFrame({
            'hash': ['abc'],
            'datetime': ['2026-01-01T00-00-00.000000'],
            'anchor': ['mod.Datablock'],
            'url': ['/tmp/dbx'],
        })
        frame = BuildJournalFrame(df, storage_options=so)
        entry = frame(0)
        assert isinstance(entry, BuildJournalEntry)
        assert entry.storage_options == so


# ---------------------------------------------------------------------------
# def journal() storage_options
# ---------------------------------------------------------------------------

class TestJournalFunctionStorageOptions:

    def test_dataframe_path_propagates(self):
        """journal(df, storage_options=...) should pass to BuildJournalFrame."""
        df = pd.DataFrame({'hash': ['a'], 'datetime': ['2026-01-01T00-00-00.000000']})
        so = {'k': 'v'}
        result = journal(df, storage_options=so)
        assert isinstance(result, BuildJournalFrame)
        assert result.storage_options == so


# ---------------------------------------------------------------------------
# The exec journal: DBX_STORAGE_OPTIONS by default
# ---------------------------------------------------------------------------

class TestExecJournalStorageOptions:
    """The exec journal is read and written with DBX_STORAGE_OPTIONS when given none.

    An Anyscale datalake is `ssh://<workspace id>/...`, a host only the ssh
    config in DBX_STORAGE_OPTIONS names: without them, `dbx.pprint` failed
    resolving the workspace id as a hostname, writing its own exec journal.
    """

    @pytest.fixture
    def opened(self, tmp_path, monkeypatch):
        """The storage options every exec journal url is opened with, as they are asked for."""
        import dbx.journals
        monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))
        monkeypatch.setenv('DBX_STORAGE_OPTIONS', 'auto_mkdir=True')
        seen = []
        real = fsspec.url_to_fs

        def url_to_fs(url, **kwargs):
            if '/.exec/.journal' in str(url):
                seen.append(kwargs)
            return real(url, **kwargs)

        monkeypatch.setattr(dbx.journals.fsspec, 'url_to_fs', url_to_fs)
        return seen

    def test_written_with_them(self, opened):
        from dbx.journals import write_exec_journal
        write_exec_journal('1 + 1', session='s')
        assert opened and all(kw == {'auto_mkdir': 'True'} for kw in opened)

    def test_read_with_them(self, opened):
        from dbx.journals import execjournal
        execjournal()
        assert opened and all(kw == {'auto_mkdir': 'True'} for kw in opened)
