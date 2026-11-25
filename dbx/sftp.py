"""fsspec's SFTP, with a proxy command run for each connection.

`import dbx` registers `ProxySFTPFileSystem` for 'sftp' (`dbx.kube`), by name, so paramiko is imported only when an
SFTP URL is opened. Without the option `proxy_command` it is fsspec's own. With it -- an ssh ProxyCommand, e.g.
`tailscale nc <host> 22` -- each connection runs the command for a socket of its own. A `paramiko.ProxyCommand`
handed over as `sock` is one stream, which carries one connection, while fsspec opens a connection for each
thread and each other set of options: the second one on a shared `sock` never gets the server's banner. The
command is a string, so a cluster's options with it stay one cached connection per thread and set.
"""
import paramiko
from fsspec.implementations.sftp import SFTPFileSystem

__all__ = ['ProxySFTPFileSystem']


class ProxySFTPFileSystem(SFTPFileSystem):
    """fsspec's SFTP; with `proxy_command` among its options, each connection runs it for its socket."""

    def _connect(self):
        kwargs = dict(self.ssh_kwargs)
        command = kwargs.pop('proxy_command', None)
        if command:
            kwargs['sock'] = paramiko.ProxyCommand(command)
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.client.connect(self.host, **kwargs)
        self.ftp = self.client.open_sftp()
