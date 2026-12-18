"""dbx.nfs -- `nfs://` urls: a datalake on a network share, named by the share, not by where a machine mounts it.

A path on an NFS mount names the storage only on the machine that mounts it there: a workspace, a
cluster's pods and another cluster can mount different shares at the same path, or one share at
different paths, and an Anyscale workspace's hostname names neither. Its `nfs://` url does:

    /mnt/team-scene-representation/dmitry/lake      on a machine mounting
    nfs.crusoecloudcompute.com:/volumes/.../teams/scene-representation at /mnt/team-scene-representation
    ->  nfs://nfs.crusoecloudcompute.com/volumes/.../teams/scene-representation/dmitry/lake

`url` turns a path into it -- the mount's source as `/proc/mounts` says it, with the path on the
share -- and `path` back into this machine's path, wherever it mounts the share. The `nfs`
protocol is registered with fsspec (`NFSMountFileSystem`), so an `nfs://` url is opened as any
other: a local filesystem, rebased onto the mount; on a machine that does not mount the share, it
raises rather than read whatever is at the same path.

A journal entry records its datalake by `url` (`BuildJournal._datablock_record_`): what tells
entries written on different shares apart. Its paths -- `anchorkeypath`, `paths` -- stay as the
writer saw them; `recorded_lake` is the writer's own path of the datalake, from them.
"""
import contextlib
import os

import fsspec
from fsspec.implementations.local import LocalFileSystem
from fsspec.registry import known_implementations

__all__ = []

PROTOCOL = 'nfs'
# What a mount's fstype is, for a share `url` names by `nfs://`.
FSTYPES = ('nfs', 'nfs4')


def mounts() -> dict:
    """This machine's NFS mounts, `{mountpoint: source}`, from `/proc/mounts`; empty where there is none."""
    out = {}
    with contextlib.suppress(OSError), open('/proc/mounts') as f:
        for line in f:
            source, mountpoint, fstype = line.split()[:3]
            if fstype in FSTYPES:
                out[mountpoint.replace('\\040', ' ')] = source
    return out


def mountpoint(path: str, mounts) -> str | None:
    """The longest of *mounts* that *path* is at or under, or None."""
    inside = [m for m in mounts if path == m.rstrip('/') or path.startswith(m.rstrip('/') + '/')]
    return max(inside, key=len, default=None)


def url(path, *, mounts: dict | None = None):
    """*path*'s `nfs://` url when it is on an NFS share; anything else -- a url, a local disk's path, None -- as it is.

    *mounts*, `{mountpoint: source}`, are another machine's NFS mounts -- a cluster's pods'
    (`KubeCluster.mount_sources`) -- and *path* is then as that machine sees it, taken as it is;
    by default they are this machine's, and *path* is resolved here first.
    """
    if not isinstance(path, str) or ('://' in path and not path.startswith('file://')):
        return path
    bare = path.removeprefix('file://')
    if mounts is None:
        mounts, bare = globals()['mounts'](), os.path.realpath(bare)
    else:
        bare = os.path.normpath(bare)
    at = mountpoint(bare, mounts)
    if at is None:
        return path
    server, _, export = mounts[at].partition(':')
    rest = bare[len(at.rstrip('/')):]
    return f"{PROTOCOL}://{server}/{(export.strip('/') + rest).strip('/')}".rstrip('/')


def path(nfs_url: str, *, mounts: dict | None = None) -> str | None:
    """Where *nfs_url* is on this machine -- or on the machine *mounts* are -- or None where its share is not mounted.

    A share mounted at its export's parent -- NFSv4's `server:/` -- reaches it too.
    """
    server, _, rest = nfs_url.removeprefix(f"{PROTOCOL}://").partition('/')
    rest = '/' + rest
    best = None
    for at, source in (mounts if mounts is not None else globals()['mounts']()).items():
        s_server, _, export = source.partition(':')
        export = '/' + export.strip('/')
        if s_server != server or not (rest == export or rest.startswith(export.rstrip('/') + '/')):
            continue
        if best is None or len(export) > len(best[1]):
            best = (at, export)
    if best is None:
        return None
    at, export = best
    return at.rstrip('/') + rest[len(export.rstrip('/')):] if export != '/' else at.rstrip('/') + rest


def is_url(value) -> bool:
    """Whether *value* is an `nfs://` url."""
    return isinstance(value, str) and value.startswith(f"{PROTOCOL}://")


def recorded_lake(datalake, anchorkeypath=None, anchor=None, key=None):
    """The datalake an entry recorded as *datalake*, as its writer saw it: what its paths are under.

    Its `nfs://` url, by its `anchorkeypath` without its `/{anchor}/{key}` -- the writer's own path
    of it, which a reader over ssh puts on the writer's host -- and else where this machine mounts
    the share; anything else as it is.
    """
    if not is_url(datalake):
        return datalake
    if isinstance(anchorkeypath, str) and anchor and key:
        tail = f"/{anchor}/{key}".rstrip('/')
        if anchorkeypath.rstrip('/').endswith(tail):
            return anchorkeypath.rstrip('/')[:-len(tail)]
    return path(datalake) or datalake


# `{nfs:// url of a share: the url it is reached by where it is not mounted}`: a cluster's share, over its SFTP
# (`dbx.kube.KubeCluster`, by its `mount_sources` and `storage`), added as the cluster is declared (`add_route`).
_ROUTES_ = {}


def add_route(share_url: str, url: str):
    """Reach the share *share_url* -- `nfs://server/export` -- at *url* wherever it is not mounted (`reach`)."""
    _ROUTES_[share_url.rstrip('/')] = url.rstrip('/')


def reach(nfs_url: str) -> str | None:
    """Where *nfs_url* is reached from here: its path on this machine's mount of the share, else its url by a route
    a cluster declared (`add_route`), else None."""
    local = path(nfs_url)
    if local is not None:
        return local
    share = max((s for s in _ROUTES_ if nfs_url == s or nfs_url.startswith(s + '/')), key=len, default=None)
    return None if share is None else _ROUTES_[share] + nfs_url[len(share):]


def qualified(recorded, datalake, writer_lake):
    """*recorded*, a path an entry recorded as its writer saw it, where it is from here: under the entry's *datalake*,
    an `nfs://` url, as it is under its *writer_lake* -- this machine's path of it where the share is mounted, else
    its route (`reach`), else the `nfs://` url itself, which opens nowhere it is not mounted rather than at the same
    path on another share. A path not under *writer_lake*, or of an entry whose datalake names no share, as it is.
    """
    if not is_url(datalake) or not isinstance(recorded, str) or not isinstance(writer_lake, str) or not writer_lake:
        return recorded
    base = writer_lake.rstrip('/')
    if not (recorded == base or recorded.startswith(base + '/')):
        return recorded
    url = datalake.rstrip('/') + recorded[len(base):]
    return reach(url) or url


class NFSMountFileSystem(LocalFileSystem):
    """`nfs://server/export/path`: this machine's local filesystem, at where it mounts the share.

    A share not mounted here raises `FileNotFoundError` -- rather than read whatever is at the same
    path. Everything else is `LocalFileSystem`'s, on the local path.
    """
    protocol = (PROTOCOL,)

    @classmethod
    def _strip_protocol(cls, path):
        if isinstance(path, str) and path.startswith(f"{PROTOCOL}:///"):
            path = path[len(f"{PROTOCOL}://"):]  # no server: a local path, as `unstrip_protocol` makes one
        elif isinstance(path, str) and is_url(path):
            local = globals()['path'](path)
            if local is None:
                raise FileNotFoundError(f"{path}: its share is not mounted here (see /proc/mounts)")
            path = local
        return super()._strip_protocol(path)


# Not over another package's `nfs`: a clash renames ours, and consolidation rewrites the entries that recorded it.
if PROTOCOL not in fsspec.registry and PROTOCOL not in known_implementations:
    fsspec.register_implementation(PROTOCOL, NFSMountFileSystem)
