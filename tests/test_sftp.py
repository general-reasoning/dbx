"""dbx.sftp: an SFTP URL opened with `proxy_command` runs the command for each connection's own socket."""
import fsspec
import paramiko
import pytest

import dbx  # noqa: F401 -- registers dbx.sftp for 'sftp'
from dbx.sftp import ProxySFTPFileSystem


@pytest.fixture
def connections(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setenv('HOME', str(tmp_path))  # no ~/.ssh/config but a test's own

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


def test_what_is_left_unsaid_is_the_hosts_in_ssh_config(connections, tmp_path):
    (tmp_path / '.ssh').mkdir()
    (tmp_path / '.ssh' / 'config').write_text('Host lake\n  User sftp\n  Port 2222\n  HostName lake.example\n')
    fsspec.core.url_to_fs('sftp://lake/data')
    fsspec.core.url_to_fs('sftp://lake/data', username='u')
    assert connections == [dict(username='sftp', port=2222, host='lake.example'), dict(username='u', port=2222, host='lake.example')]


def test_asyncsshs_config_option_is_an_ssh_config_file_here(connections, tmp_path):
    """DBX_STORAGE_OPTIONS=config=..., set for an ssh:// datalake, reaching an sftp:// one."""
    (tmp_path / 'ws').write_text('Host other\n  User o\n')
    fsspec.core.url_to_fs('sftp://lake/data', config=str(tmp_path / 'ws'))
    fsspec.core.url_to_fs('sftp://other/data', config=str(tmp_path / 'ws'))
    assert connections == [dict(host='lake'), dict(host='other', username='o')]


@pytest.mark.parametrize('error, let_in', [(paramiko.SSHException('No authentication methods available'), True),
                                           (paramiko.AuthenticationException('denied'), True),
                                           (paramiko.SSHException('Host key mismatch'), False)])
def test_a_refused_login_is_tried_with_none(error, let_in):
    tried = []

    class _Transport_:
        def is_active(self):
            return True

        def auth_none(self, username):
            tried.append(username)

        def is_authenticated(self):
            return bool(tried)

    class _Client_:
        def get_transport(self):
            return _Transport_()

    assert ProxySFTPFileSystem._authenticated_by_none_(_Client_(), error, 'sftp') is let_in
    assert tried == (['sftp'] if let_in else [])
