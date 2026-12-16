"""fsspec's SFTP, as ssh would connect: by `~/.ssh/config`, with a proxy command run for each connection.

`import dbx` registers `ProxySFTPFileSystem` for 'sftp' (`dbx.kube`), by name, so paramiko is imported only when an
SFTP URL is opened. What the URL and the options leave unsaid -- the user, the port, the key, the host's real name,
the proxy command -- is the host's in `~/.ssh/config`.

With the option `proxy_command` -- an ssh ProxyCommand, e.g. `tailscale nc <host> 22` -- or a `ProxyCommand` there,
each connection runs the command for a socket of its own. A `paramiko.ProxyCommand` handed over as `sock` is one
stream, which carries one connection, while fsspec opens a connection for each thread and each other set of options:
the second one on a shared `sock` never gets the server's banner. The command is a string, so a cluster's options
with it stay one cached connection per thread and set.

The option `config` is asyncssh's, which is what `ssh://` uses: DBX_STORAGE_OPTIONS, set for an `ssh://` datalake,
reaches an `sftp://` one read beside it. paramiko knows no such argument: here it is one more ssh config file, read first.
"""
import getpass
import os

import paramiko
from fsspec.implementations.sftp import SFTPFileSystem

__all__ = ['ProxySFTPFileSystem']


class ProxySFTPFileSystem(SFTPFileSystem):
    """fsspec's SFTP, what its options leave unsaid from `~/.ssh/config`; with a proxy command, each connection runs it for its socket."""

    def _connect(self):
        kwargs = dict(self.ssh_kwargs)
        said = self._ssh_config_(self.host, kwargs.pop('config', None))
        for name, key in (('username', 'user'), ('port', 'port'), ('key_filename', 'identityfile')):
            if key in said and kwargs.get(name) is None:
                kwargs[name] = int(said[key]) if name == 'port' else said[key]
        command = kwargs.pop('proxy_command', None) or said.get('proxycommand')
        if command and command != 'none' and kwargs.get('sock') is None:
            kwargs['sock'] = paramiko.ProxyCommand(command)
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            self.client.connect(said.get('hostname', self.host), **kwargs)
        except paramiko.SSHException as e:
            if not self._authenticated_by_none_(self.client, e, kwargs.get('username')):
                raise
        self.ftp = self.client.open_sftp()

    @staticmethod
    def _ssh_config_(host, config=None):
        """What *config*, an ssh config file, and then `~/.ssh/config` say of *host*, the first to say a thing winning, as ssh has it."""
        read = paramiko.SSHConfig()
        for path in (config, '~/.ssh/config'):
            path = os.path.expanduser(path) if isinstance(path, str) else None
            if path and os.path.isfile(path):
                with open(path) as f:
                    read.parse(f)
        return read.lookup(host)

    @staticmethod
    def _authenticated_by_none_(client, error, username):
        """Whether *client*, refused with *error* for want of a key or password, is let in with neither.

        A server that knows its caller otherwise -- Tailscale's, by the tailnet -- takes ssh's "none", which
        ssh tries and paramiko does not. Only a failed login is tried again: not a wrong host key, say.
        """
        transport = client.get_transport()
        refused = isinstance(error, paramiko.AuthenticationException) or 'No authentication methods' in str(error)
        if not refused or transport is None or not transport.is_active():
            return False
        try:
            transport.auth_none(username or getpass.getuser())
        except paramiko.SSHException:
            return False
        return transport.is_authenticated()
