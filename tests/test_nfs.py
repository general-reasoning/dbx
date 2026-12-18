"""`dbx.nfs`: a datalake on an NFS share named by the share, `nfs://`, opened through fsspec where it is mounted."""
from dataclasses import dataclass

import fsspec
import pytest

import dbx
from dbx import Datablock, nfs
from hyp import dbxpipelines


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


@pytest.fixture
def share(monkeypatch, tmp_path):
    """*tmp_path* as this machine's mount of `srv:/export/team`."""
    mount = tmp_path.resolve()
    monkeypatch.setattr(nfs, 'mounts', lambda: {str(mount): 'srv:/export/team'})
    return mount


class Built(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('data')


def test_a_path_on_a_share_is_its_url_and_back(share):
    assert nfs.url(f"{share}/lake/a") == 'nfs://srv/export/team/lake/a'
    assert nfs.path('nfs://srv/export/team/lake/a') == f"{share}/lake/a"
    assert nfs.url('/elsewhere/lake') == '/elsewhere/lake' and nfs.url('gs://b/lake') == 'gs://b/lake'
    # A share mounted at its export's parent, as NFSv4 mounts `server:/`, reaches it too.
    assert nfs.path('nfs://srv/export/team/a', mounts={'/m': 'srv:/'}) == '/m/export/team/a'
    assert nfs.url('/m/team/a', mounts={'/m': 'srv:/export/'}) == 'nfs://srv/export/team/a'


def test_fsspec_opens_a_url_where_its_share_is_mounted_and_nowhere_else(share):
    (share / 'f.txt').write_text('hi')
    fs, p = fsspec.url_to_fs('nfs://srv/export/team/f.txt')
    assert p == f"{share}/f.txt" and fs.cat_file(p) == b'hi'
    with pytest.raises(FileNotFoundError, match='not mounted here'):
        fsspec.url_to_fs('nfs://other/export/f.txt')


def test_an_entry_records_its_datalake_by_its_share_and_its_paths_as_written(share):
    dblk = Built(datalake=str(share / 'lake'), spec={'x': 1}).build()
    entry = dblk.buildjournal(event='build:end').get(0)
    assert entry.datalake == 'nfs://srv/export/team/lake'
    assert entry.anchorkeypath == dblk.anchorkeypath and entry.pretty.root == str(share / 'lake')
    assert dbxpipelines.recorded_lake(dict(entry)) == str(share / 'lake')
    # The writer's path of it from its paths, wherever the reader mounts the share, or none.
    assert nfs.recorded_lake(entry.datalake, '/w/lake/pkg.T/v/h', 'pkg.T', 'v/h') == '/w/lake'


def test_a_datablock_on_an_nfs_datalake_is_at_its_local_path(share):
    dblk = Built(datalake='nfs://srv/export/team/lake', spec={'x': 1}).build()
    assert dblk.anchorkeypath.startswith(f"{share}/lake/") and dblk.valid()
    assert dblk.buildjournal(event='build:end').get(0).datalake == 'nfs://srv/export/team/lake'


def test_an_entrys_paths_are_on_the_share_its_datalake_names_not_at_the_same_path_on_another(share, tmp_path, monkeypatch):
    """Two clusters mount two shares at one path: an entry's recorded paths are read on its own share, or not at all."""
    import pandas as pd

    from dbx.journals import BuildJournalEntry

    monkeypatch.setattr(nfs, '_ROUTES_', {})
    dblk = Built(datalake=str(share / 'lake'), spec={'x': 1}).build()
    home = dblk.buildjournal(event='build:end').get(0)
    assert home.pretty.paths() == dblk.paths(), "this share's entry: its own paths, as they are"
    # The same entry as a pod mounting another share at the same path would have written it.
    there = BuildJournalEntry(pd.Series({**dict(home), 'datalake': 'nfs://lambda/export/team/lake'}))
    url = there.pretty.paths()['output']
    assert url == f"nfs://lambda/export/team/lake{dblk.path('output')[len(str(share / 'lake')):]}", "not the home path"
    nfs.add_route('nfs://lambda/export/team', 'sftp://sftp-lambda/data')
    assert there.pretty.paths()['output'] == url.replace('nfs://lambda/export/team', 'sftp://sftp-lambda/data')


def test_a_cluster_routes_its_shares_over_its_storage(monkeypatch):
    from dbx.kube import KubeCluster

    monkeypatch.setattr(nfs, '_ROUTES_', {})
    KubeCluster('far', storage={'/mnt/team-x': 'sftp://far-host/data'}, mount_sources={'/mnt/team-x': '10.0.0.1:/exp/x'})
    assert nfs.reach('nfs://10.0.0.1/exp/x/lake/a') == 'sftp://far-host/data/lake/a'
    assert nfs.reach('nfs://10.0.0.2/exp/x/lake/a') is None
