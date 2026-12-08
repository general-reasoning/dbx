"""
Tests for the DBX_LOCAL / local= resolution invariant on Datablock.

Verifies that DBX_LOCAL (and the local= constructor kwarg) is only ever
consulted when DBX_DATALAKE (i.e. datalake=) points at a non-local
filesystem. When datalake= is already local, local=True must be a no-op:
localfs/localroot alias fs/root regardless of DBX_LOCAL or local=.
"""
import os
import pytest

from dbx.datablocks import Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
    monkeypatch.delenv('DBX_LOCAL', raising=False)


# ---------------------------------------------------------------------------
# datalake= is local: DBX_LOCAL / local= must never be consulted
# ---------------------------------------------------------------------------

class TestLocalUrlIgnoresLocalStaging:

    def test_localfs_and_localroot_alias_fs_and_root(self, tmp_path):
        dblk = Datablock(datalake=str(tmp_path))
        assert dblk.localfs is dblk.fs
        assert dblk.localroot == dblk.root

    def test_dbx_local_env_is_ignored(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_LOCAL', '/tmp/dbx_should_not_be_used')
        dblk = Datablock(datalake=str(tmp_path))
        assert dblk.localroot == dblk.root
        assert dblk.localroot != '/tmp/dbx_should_not_be_used'

    def test_local_kwarg_is_ignored(self, tmp_path):
        dblk = Datablock(datalake=str(tmp_path), local='/tmp/dbx_should_not_be_used')
        assert dblk.localroot == dblk.root
        assert dblk.localroot != '/tmp/dbx_should_not_be_used'

    def test_path_local_true_matches_local_false(self, tmp_path):
        class SingleTopicDatablock(Datablock):
            TOPICS = {'output': 'output.txt'}

        dblk = SingleTopicDatablock(datalake=str(tmp_path))
        assert dblk.path('output', local=True) == dblk.path('output', local=False)
        assert dblk.dirpath('output', local=True) == dblk.dirpath('output', local=False)


# ---------------------------------------------------------------------------
# datalake= is non-local: DBX_LOCAL / local= are consulted
# ---------------------------------------------------------------------------

class TestNonLocalUrlConsultsLocalStaging:

    def test_dbx_local_env_is_used(self, tmp_path, monkeypatch):
        staging = tmp_path / 'staging'
        monkeypatch.setenv('DBX_LOCAL', str(staging))
        dblk = Datablock(datalake="memory://dbx_test_nonlocal")
        assert dblk.localroot == str(staging)
        assert dblk.localfs is not dblk.fs

    def test_local_kwarg_overrides_env(self, tmp_path, monkeypatch):
        env_staging = tmp_path / 'from_env'
        kwarg_staging = tmp_path / 'from_kwarg'
        monkeypatch.setenv('DBX_LOCAL', str(env_staging))
        dblk = Datablock(datalake="memory://dbx_test_nonlocal", local=str(kwarg_staging))
        assert dblk.localroot == str(kwarg_staging)

    def test_defaults_to_tmp_dbx_when_unset(self):
        dblk = Datablock(datalake="memory://dbx_test_nonlocal")
        assert dblk.localroot == '/tmp/dbx'

    def test_path_local_true_differs_from_local_false(self, tmp_path, monkeypatch):
        staging = tmp_path / 'staging'
        monkeypatch.setenv('DBX_LOCAL', str(staging))

        class SingleTopicDatablock(Datablock):
            TOPICS = {'output': 'output.txt'}

        dblk = SingleTopicDatablock(datalake="memory://dbx_test_nonlocal")
        assert dblk.path('output', local=True) != dblk.path('output', local=False)
        assert dblk.path('output', local=True).startswith(str(staging))
