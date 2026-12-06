"""dbx.sftp: an SFTP URL opened with `proxy_command` runs the command for each connection's own socket."""
import fsspec
import paramiko
import pytest

import dbx  # noqa: F401 -- registers dbx.sftp for 'sftp'
from dbx.sftp import ProxySFTPFileSystem


@pytest.fixture
def connections(monkeypatch):
    seen = []

    class _Client_:
        def set_missing_host_key_policy(self, policy):
            pass

        def connect(self, host, **kwargs):
            seen.append(dict(kwargs, host=host))

        def open_sftp(self):
            return None

    monkeypatch.setattr(paramiko, 'SSHClient', _Client_)
    monkeypatch.setattr(paramiko, 'ProxyCommand', lambda command: ('proxy', command, object()))
    ProxySFTPFileSystem.clear_instance_cache()
    yield seen
    ProxySFTPFileSystem.clear_instance_cache()


def test_sftp_urls_open_with_dbx_sftp():
    assert fsspec.get_filesystem_class('sftp') is ProxySFTPFileSystem


def test_each_connection_runs_the_proxy_command_for_its_own_socket(connections):
    options = dict(username='u', proxy_command='nc host 22')
    fsspec.core.url_to_fs('sftp://host/data/a', **options)
    fsspec.core.url_to_fs('sftp://host/data/b', **options, timeout=30)     # other options: another connection
    assert len(connections) == 2
    assert all('proxy_command' not in c and c['sock'][:2] == ('proxy', 'nc host 22') for c in connections)
    assert connections[0]['sock'] is not connections[1]['sock']


def test_one_set_of_options_is_one_connection(connections):
    options = dict(username='u', proxy_command='nc host 22')
    a, _ = fsspec.core.url_to_fs('sftp://host/data/a', **options)
    b, _ = fsspec.core.url_to_fs('sftp://host/data/b', **options)
    assert a is b and len(connections) == 1


def test_without_a_proxy_command_it_is_fsspecs_sftp(connections):
    fsspec.core.url_to_fs('sftp://host/data', username='u', port=2222)
    assert connections == [dict(username='u', port=2222, host='host')]
