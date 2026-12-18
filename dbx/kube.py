"""A shell command, or a pipeline's build, run as a Kueue Job on a Kubernetes cluster.

A project defines its clusters -- what kubectl calls them, their namespace, Kueue queues, volume
claims and where they mount, and the job options it always wants there -- as values, and passes one
where it submits:

    LAMBDA = dbx.kube.KubeCluster('lambda', namespace='kueue-team-x', queue='x-queue',
                              mounts={'/mnt/team-x': 'default-pvc-team-x'}, image=...)
    run = LAMBDA.submit('python -m my.thing', n_gpus=8)
    run.wait()                      # True when the Job completes; raises with its log tail if it fails

A pipeline runs its own calls (`Pipeline.runner`, `dbx.clusters`) through a `KubeRunner` on a KubeCluster:

    my_pipeline('preset').runner(LAMBDA).build_tree()        # a KubeRun

Where a value cannot be passed -- a `dbx.pprint` one-liner, `dbx.kubejobs` -- a cluster's name
works when a package names it in a `dbx.clusters` entry point (`dbx.clusters.cluster`).

The Job is generated here, so a different command is a different call, never a file to edit. It
runs *command* with bash, after:

- *setup*: shell lines of the caller's;
- *venv*: `source <venv>/bin/activate` -- a venv built for the Job's image;
- *revision*: `'dbx_rev:project_rev'` (or True: both repos' HEADs) cloned from *pin_source* (default
  the repos' own paths, which a cluster mounting them reaches; give git URLs otherwise) and put
  first on `PYTHONPATH`, as `dbx.remote(revision=...)` pins a Ray worker -- so the code it ran is
  the code its record names. Not given, it is the commits this process's work repos were cloned at
  (`DBX_USE_WORK_REPO`), if it runs from them: the Job runs what this process does, not the shared
  checkouts as they are by the time it starts; False runs those. A pinned Job's `DBX_GIT_REPO` is its
  clones, and a *cwd* inside a pinned repo is the same place in its clone -- Ray puts a driver's
  working directory first on its workers' paths;
- *ray*: a single-node Ray head, for code that farms out tasks with `ray.init(address='auto')`
  (`dbx.gpu`).

Where the cluster gets code that is not in git: *workdirs* `{src: target}`. A cluster with no
`storage` mounts the paths this process sees, so a workdir is already there (src == target); one
with `storage` -- its own filesystem, reached by URL with its `storage_options` -- is synced to
first, file by file, skipping those whose size and mtime match, keeping modes (console scripts stay
executable). Or the code is in the image (`dbx.container`).

`anyscale=True` adds what an Anyscale image needs (`dbx.anyscale.job_options`): its image, its
`ray` user, its Ray, its Ray working directory. Off Anyscale, give *image* (or `KubeCluster.image`).

A pipeline's run is journaled on the pipeline (`dbx.clusters`): by the submitter in its datalake's
PipeJournal -- `job:submit`, its note the whole record (cluster, Job, expression, image, revision,
workdirs, session, and the Job's manifest itself), then `job:complete` / `job:fail` when it sees it
finish, `job:cancel` -- and by the run in the PipeJournal of the datalake it runs in: `job:start`,
`job:end`.

Watching: `Run.status()`, `Run.logs(follow=True)`, `KubeRun.reason()` (why Kueue has not
admitted it), `Run.wait()`, `Run.cancel()` -- and, from another process, a `Runner`'s `runs`
(printed, their dash) and `cancel` (`Pipeline.runner`, `dbx.runner`) for the Runs journaled on a datablock, or
on every datablock of a class. `KubeCluster.jobs` is a cluster's Jobs as a table, a pending one with
Kueue's reason, and `KubeCluster.queues` its Kueue queues; `jobs` and `queues` (consoles `dbx.kubejobs`,
`dbx.kubequeues`) are the same over several clusters.
"""
import argparse
import contextlib
import dataclasses
import datetime
import hashlib
import importlib
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid

import fsspec
import fsspec.implementations.local
import pandas as pd
import tqdm

from . import anyscale
from . import clusters as _clusters_
from .clusters import Run, Runner
from . import databits
from . import db
from . import nfs
from .databits import _env_
from .databits import dbx_repos, dbx_revisions


__all__ = ['KubeCluster', 'KubeRun', 'KubeRunner', 'cluster', 'clusters', 'jobs', 'queues']

# A cluster's `storage_options` may name an ssh ProxyCommand (`proxy_command`), which each SFTP connection runs for
# a socket of its own (`dbx.sftp`); registered by name, so paramiko is imported only when an SFTP URL is opened.
fsspec.register_implementation('sftp', 'dbx.sftp.ProxySFTPFileSystem', clobber=True)


@dataclasses.dataclass
class KubeCluster(_clusters_.Cluster):
    """A Kubernetes cluster with Kueue, as a project submits to it.

    *mounts* maps a path in the Job to the volume claim mounted there, *readonly* names the ones
    mounted read-only. *storage* maps a path prefix here to the URL of the same files on the
    cluster's own filesystem -- empty when the cluster mounts what this process sees -- and
    *storage_options* are what fsspec needs to reach those URLs: a dict, or `'module:function'`
    returning one, for options that are not data (an auth strategy) and so cannot be journaled as the
    cluster's record. An SFTP proxy goes as `proxy_command`, a string, which each connection runs for
    its own socket (`dbx.sftp`); a `sock` would be one stream, good for one connection only. *options* are `job` options always given on this cluster
    (`anyscale`, `venv`, `ray`, ...).

    *mount_sources* maps a path in the Job to the network filesystem its pods see mounted there, as
    their `/proc/mounts` says (`server:/export`): what a pod there keys its datablock locks by
    (`dbx.db`), and so what a process here locks the cluster's copy of a path by (`lock_key`) --
    a ship onto its storage, say. Needed only where the cluster's storage is not this process's
    (*storage*).

    What runs here: `submit` (a shell command, as a Job; a pipeline's call is `Pipeline.runner`),
    `job` (its manifest), `sync` (a tree onto the cluster's storage); what is here: `jobs`, `queues`.
    """
    name: str
    context: str | None = None                  # kubectl's name for it; *name* by default
    namespace: str = 'default'
    queue: str | None = None                    # Kueue LocalQueue of Jobs with GPUs
    cpu_queue: str | None = None                # ... and without; *queue* by default
    priority: str | None = None                 # Kueue WorkloadPriorityClass
    mounts: dict = dataclasses.field(default_factory=dict)
    readonly: tuple = ()
    n_cpus_per_gpu: int = 8                     # a Job's CPUs and memory per GPU, by default
    mem_gib_per_gpu: int = 64
    image: str | None = None
    storage: dict = dataclasses.field(default_factory=dict)
    storage_options: 'dict | str' = dataclasses.field(default_factory=dict)
    mount_sources: dict = dataclasses.field(default_factory=dict)
    user: str | None = None                     # prefixes Job names; $USER by default
    options: dict = dataclasses.field(default_factory=dict)
    # 1. Protocol ---------------------------------------------------------------------------- #

    def __post_init__(self):
        self.context = self.context or self.name
        # Its shares, where this process does not mount them, reached through its storage: what an entry written there
        # records as an `nfs://` datalake opens from here over it (`dbx.nfs.reach`).
        if self.storage:
            for mountpoint, source in self.mount_sources.items():
                with contextlib.suppress(ValueError):
                    nfs.add_route(nfs.url(mountpoint, mounts={mountpoint: source}), self.url(mountpoint))

    # 2. Declared API ------------------------------------------------------------------------ #

    def job(self, command: str, **options) -> dict:
        """The Job running *command* here: a `batch/v1` manifest, its name set.

        *options* (see the module doc and `_manifest_`) are over the cluster's own `options`; `env`
        and `setup` add to the cluster's.
        """
        merged = {**self.options, **options}
        for k in ('env', 'setup'):
            if k in self.options and k in options:
                merged[k] = ({**self.options[k], **options[k]} if k == 'env' else [*self.options[k], *options[k]])
        return _manifest_(command, self, **merged)

    def submit(self, command: str, *, dblk=None, expression: str | None = None, **options) -> 'KubeRun':
        """Create the Job running *command* here (`job` for *options*, and `dry_run`); its `KubeRun`.

        *workdirs* are synced first. With *datablock*, the submission is journaled on it (`dbx.clusters`):
        `job:submit` before the Job is created, its note the whole record, the manifest among it, and
        `job:fail` if creating it fails. *expression* is recorded as what *command* evaluates.
        *dry_run*: True submits nothing and contacts nothing; `'server'` has the API server validate the
        Job, and creates nothing. Neither syncs or journals.
        """
        return KubeRunner(None, self, **options)._launch_(command, on=dblk, expression=expression)

    def sync(self, src: str, dst: str | None = None, *, progress: bool | None = None) -> dict:
        """Copy the tree *src* to path *dst* (default *src*) as the cluster sees it; `{'files', 'bytes', 'skipped'}`.

        On a cluster with `storage`, *dst* is reached at its `url`, with `fsspec_options`; on one that
        mounts what this process sees, it is that path, and *src* onto itself copies nothing. Files
        whose size and mtime (to the second) match are skipped; nothing there is deleted (`_sync_`).
        """
        dst = os.path.abspath(dst or src)
        if not self.storage and dst == os.path.abspath(src):
            return dict(files=0, bytes=0, skipped=None)
        return _sync_(src, self.url(dst), storage_options=self.fsspec_options(), progress=progress)

    def jobs(self, *, user: str | None = None, mine_only: bool = False, status: str = 'running') -> pd.DataFrame:
        """The Jobs in the cluster's namespace, as a table, newest first; raises when kubectl cannot reach it.

        One row per Job: `cluster, job, tag` (its pipeline's, `module.fn:preset`, from its `dbx/tag` annotation or
        its expression), `user, status, priority` (its Kueue priority class, None for the queue's default), `n_gpus` (all its pods'), `n_pods`, `pods` (their states,
        `_pods_summary_`), `created, started, ended, command`, and `reason`, why a pending one is not running
        (`_pending_reason_`). A Job is running only once one of its pods is (`_job_status_`): admitted with its pods
        unscheduled, or their containers still being created, it is pending, and its reason says which. Every user's by default; *user*'s when given; with
        *mine_only*, this cluster's `user`'s (else $USER's), whatever *user* says. Kubernetes keeps no creator: `user`
        is what the Job says of itself (`_job_user_`), empty when nothing does, and a Job is a user's by it or by its
        name's `<user>-` prefix. Only those of *status*: 'running' by default, or 'pending', 'complete', 'failed', 'all'.
        """
        if status not in _JOB_STATUSES_:
            raise ValueError(f"status {status!r}: one of {', '.join(_JOB_STATUSES_)}")
        if mine_only:
            user = self.user or os.environ.get('USER') or 'dbx'
        who = _slug_(user, 16) if user is not None else None
        items = json.loads(_kubectl_(self.context, '-n', self.namespace, 'get', 'job', '-o', 'json'))['items']
        reasons = _workload_reasons_(self)
        pods = _job_pods_(self)
        rows = []
        for j in items:
            md, st = j['metadata'], j.get('status', {})
            owner = _job_user_(md)
            # chen.zhou@... is chen's; a Job named <user>-... is <user>'s
            if who is not None and who not in ((owner or '').split('.')[0], owner) and not md['name'].startswith(f"{who}-"):
                continue
            s = _job_status_(j, pods.get(md['name'], []))
            if status != 'all' and s != status:
                continue
            cont = j['spec']['template']['spec']['containers'][0]
            command = md.get('annotations', {}).get('dbx/command') or md.get('annotations', {}).get('sctx/command') or ''
            expression = {e.get('name'): e.get('value') for e in cont.get('env', [])}.get('DBX_SUBMIT_EXPRESSION')
            n_pods = int(j['spec'].get('parallelism') or 1)
            per_pod = int(float(cont.get('resources', {}).get('requests', {}).get('nvidia.com/gpu', 0)))
            tag = md.get('annotations', {}).get('dbx/tag') or _clusters_._tag_of_({'expression': expression})
            rows.append(dict(cluster=self.name, job=md['name'], tag=tag, user=owner, status=s,
                             priority=md.get('labels', {}).get('kueue.x-k8s.io/priority-class'), n_gpus=per_pod * n_pods,
                             n_pods=n_pods,
                             pods=_pods_summary_(pods.get(md['name'], [])),
                             created=md.get('creationTimestamp'), started=st.get('startTime'),
                             ended=st.get('completionTime'), command=(expression or command)[:120],
                             reason=(_pending_reason_(reasons.get(md['name']), pods.get(md['name'], []))
                                     if s == 'pending' else None)))
        df = pd.DataFrame(rows, columns=_JOB_COLUMNS_)
        return df.sort_values('created', ascending=False, na_position='first').reset_index(drop=True)

    def queues(self, *, resource: str = 'nvidia.com/gpu', queues: str | None = None, all: bool = False) -> pd.DataFrame:
        """The Kueue ClusterQueues the cluster's context sees: their *resource* quota, use and workloads; raises when kubectl cannot reach it.

        One row per queue: `cluster, queue, mine, cohort`; *resource*'s `quota, used, free, borrowed, cohort`, summed over
        the queue's flavors and named for it (`n_gpus_quota` for nvidia.com/gpu, `n_cpus_...` for cpu, `mem_gib_...` for
        memory: `_resource_prefix_`); and the workloads -- one per Job -- `n_workloads_pending, n_workloads_admitted`.
        `borrowed` is borrowed BY the queue: what it uses beyond its own quota, from what others in its cohort leave idle, so `used` is
        `quota + borrowed` when it is over its quota (a lender shows only its own low `used`). `mine`: the queue
        a LocalQueue of the cluster's namespace feeds -- where its Jobs go -- or None when the LocalQueues cannot
        be read; `..._cohort`: the quota of the queue's whole cohort, what it can grow to by borrowing what the
        others leave idle (its own quota without a cohort). *queues* is a regex the queue name must match;
        queues with no quota, no use and no workloads are left out unless *all*.
        """
        items = json.loads(_kubectl_(self.context, 'get', 'clusterqueue', '-o', 'json'))['items']
        try:
            local = json.loads(_kubectl_(self.context, '-n', self.namespace, 'get', 'localqueue', '-o', 'json'))['items']
            mine = {lq.get('spec', {}).get('clusterQueue') for lq in local}
        except Exception:
            mine = None
        quota_of = {q['metadata']['name']: sum(_quantity_(r.get('nominalQuota'), resource)
                                               for g in q.get('spec', {}).get('resourceGroups', [])
                                               for f in g.get('flavors', []) for r in f.get('resources', [])
                                               if r['name'] == resource) for q in items}
        cohort_of = {q['metadata']['name']: q.get('spec', {}).get('cohortName', q.get('spec', {}).get('cohort'))
                     for q in items}
        rows = []
        for q in items:
            name = q['metadata']['name']
            if queues and not re.search(queues, name):
                continue
            spec, status = q.get('spec', {}), q.get('status', {})
            quota = quota_of[name]
            cohort_quota = (sum(v for k, v in quota_of.items() if cohort_of[k] == cohort_of[name])
                            if cohort_of[name] else quota)
            used = sum(_quantity_(r.get('total'), resource) for f in status.get('flavorsUsage', [])
                       for r in f.get('resources', []) if r['name'] == resource)
            borrowed = sum(_quantity_(r.get('borrowed'), resource) for f in status.get('flavorsUsage', [])
                           for r in f.get('resources', []) if r['name'] == resource)
            pending, admitted = status.get('pendingWorkloads', 0), status.get('admittedWorkloads', 0)
            if not all and not (quota or used or pending or admitted):
                continue
            r = _resource_prefix_(resource)
            rows.append({'cluster': self.name, 'queue': name, 'mine': name in mine if mine is not None else None,
                         'cohort': cohort_of[name], f"{r}_quota": quota, f"{r}_used": used,
                         f"{r}_free": max(quota - used, 0), f"{r}_borrowed": borrowed, f"{r}_cohort": cohort_quota,
                         'n_workloads_pending': pending, 'n_workloads_admitted': admitted})
        return _integral_(pd.DataFrame(rows, columns=_queue_columns_(resource)))

    def url(self, path: str) -> str:
        """Where *path* is on the cluster: its URL under `storage`, or *path* itself when the cluster mounts it."""
        if not self.storage:
            return path
        path = os.path.abspath(path)
        for local, remote in self.storage.items():
            rel = os.path.relpath(path, local)
            if not rel.startswith('..'):
                return f"{remote.rstrip('/')}/{rel}" if rel != '.' else remote
        raise ValueError(f"{path} is under none of cluster {self.name!r}'s storage: {sorted(self.storage)}")

    def path(self, url: str) -> str:
        """The path a pod sees *url* at, the inverse of `url`: *url* under `storage` mapped back; a path is itself."""
        if '://' not in url:
            return url
        for local, remote in self.storage.items():
            remote = remote.rstrip('/')
            if url == remote or url.startswith(f"{remote}/"):
                return f"{local.rstrip('/')}{url[len(remote):]}"
        raise ValueError(f"{url} is under none of cluster {self.name!r}'s storage: {sorted(self.storage.values())}")

    def lock_key(self, path: str) -> str:
        """The key a pod here locks *path* by (`dbx.db.storage_key`): *path* as a pod sees it, or its `url`.

        By `mount_sources` where one is under it. Otherwise, on a cluster that mounts what this process
        sees (no `storage`), the key this process computes. Otherwise there is no telling, and it raises.
        """
        path = self.path(path)
        with contextlib.suppress(ValueError):
            return db.storage_key(path, mounts=self.mount_sources)
        if not self.storage:
            return db.storage_key(path)
        raise ValueError(f"cluster {self.name!r}: {path} is under none of its mount_sources "
                         f"{sorted(self.mount_sources)}, and its storage is not this process's: add the "
                         f"network filesystem its pods see mounted there, as their /proc/mounts says")

    def fsspec_options(self) -> dict:
        """The fsspec storage options for the cluster's `url`s: `storage_options`, called first when a `'module:function'`."""
        if isinstance(self.storage_options, str):
            module, name = self.storage_options.split(':')
            return dict(getattr(importlib.import_module(module), name)())
        return dict(self.storage_options)

    @contextlib.contextmanager
    def fsspec_defaults(self):
        """Within it, fsspec opens the cluster's `url`s with `fsspec_options` even when not handed them.

        For code that opens a URL with options of its own -- `Datablock.UNSAFE_copy_from` opens its
        source with the datablock's -- and so cannot be given the cluster's. fsspec's config for each of
        `storage`'s protocols is set on the way in and restored on the way out.
        """
        protocols = {fsspec.core.split_protocol(u)[0] for u in self.storage.values()} - {None}
        saved = {p: fsspec.config.conf.get(p) for p in protocols}
        options = self.fsspec_options()
        try:
            for p in protocols:
                fsspec.config.conf[p] = options
            yield options
        finally:
            for p, conf in saved.items():
                if conf is None:
                    fsspec.config.conf.pop(p, None)
                else:
                    fsspec.config.conf[p] = conf


class KubeRun(Run):
    """A submitted Job; `id` is its name."""

    # 2. Declared API ------------------------------------------------------------------------ #

    def logs(self, tail: int = -1, *, follow: bool = False) -> str:
        """The Job's pod log: the last *tail* lines, all when -1; with *follow*, printed as it grows, until the pod ends."""
        if not follow or self.id is None:
            return super().logs(tail)
        subprocess.run(['kubectl', '--context', self.cluster.context, '-n', self.cluster.namespace, 'logs', '-f',
                        f"job/{self.id}", f"--tail={tail}"])
        return ''

    def reason(self) -> str | None:
        """Why the Job is not running yet (`_pending_reason_`): Kueue's message on its Workload (e.g. a quota it waits
        on), else its pods' -- the scheduler's (no node fits it), or their containers' (still being created); None
        once a pod runs."""
        if self.id is None:
            return None
        return _pending_reason_(_workload_reasons_(self.cluster).get(self.id),
                                _job_pods_(self.cluster, self.id).get(self.id, []))

    # 3. Accessors --------------------------------------------------------------------------- #

    @property
    def job(self) -> str | None:
        return self.id

    # 4. Helpers: Run's hooks ---------------------------------------------------------------- #

    def _status_(self) -> str:
        return _job_status_(json.loads(self._kubectl_('get', f"job/{self.id}", '-o', 'json')),
                            _job_pods_(self.cluster, self.id).get(self.id, []))

    def _logs_(self, tail: int) -> str:
        return self._kubectl_('logs', f"job/{self.id}", f"--tail={tail}")

    def _cancel_(self) -> None:
        self._kubectl_('delete', f"job/{self.id}", '--cascade=background')

    def _where_(self) -> str:
        return f"kube:{self.cluster.name} job/{self.id}"

    def _kubectl_(self, *args) -> str:
        return _kubectl_(self.cluster.context, '-n', self.cluster.namespace, *args)


class KubeRunner(Runner):
    """A Runner whose runs are Kueue Jobs on a `KubeCluster`; its options are `job`'s, and `dry_run`.

    `dry_run=True` contacts nothing; `dry_run='server'` has the API server validate the Job and
    create nothing. *workdirs* are synced in `_stage_`, after a dry run would have stopped.
    """
    RUN = KubeRun
    RESUBMIT_OVERRIDES = ('deadline_hours', 'ttl_days', 'priority', 'env')

    # 4. Helpers: Runner's hooks ------------------------------------------------------------- #

    def _check_(self, options: dict) -> None:
        takes = set(inspect.signature(_manifest_).parameters) - {'command', 'c'} | {'dry_run'}
        bad = sorted(set(options) - takes)
        if bad:
            raise TypeError(f"{type(self).__name__}: no option {', '.join(bad)}; it takes {', '.join(sorted(takes))}")

    def _check_options_(self) -> dict:
        return dict(n_gpus=0, n_cpus=2, mem_gib=8, ray=False)

    def _prepare_(self, command: str, **options) -> dict:
        c = self._cluster_
        if options.get('pack', c.options.get('pack')) and c.storage:
            # Planned here, so the Job unpacks what _stage_ will send: each tree's digest names its archive.
            workdirs = {**c.options.get('workdirs', {}), **(options.get('workdirs') or {})}
            options = dict(options, packs=[_pack_plan_(c, src, target, options) for src, target in workdirs.items()])
        manifest = c.job(command, **options)
        container = manifest['spec']['template']['spec']['containers'][0]
        return dict(id=manifest['metadata']['name'], job=manifest['metadata']['name'], cluster=c.name,
                    context=c.context, namespace=c.namespace, image=container['image'],
                    revision=manifest['metadata']['annotations'].get('dbx/revision'),
                    datalake=_bare_({e['name']: e['value'] for e in container['env']}.get('DBX_DATALAKE')),
                    manifest=manifest)

    def _dry_run_(self, record: dict, dry_run) -> None:
        if dry_run == 'server':
            _kubectl_(self._cluster_.context, 'create', '-f', '-', '--dry-run=server', '-o', 'name',
                      input=json.dumps(record['manifest']))

    def _stage_(self, record: dict, **options) -> dict:
        packs = json.loads(record['manifest']['metadata']['annotations'].get('dbx/packs', '[]'))
        if packs:
            return dict(workdirs={p['src']: _send_pack_(self._cluster_, p) for p in packs})
        workdirs = {**self._cluster_.options.get('workdirs', {}), **(options.get('workdirs') or {})}
        return dict(workdirs=_sync_workdirs_(self._cluster_, workdirs) if workdirs else {})

    def _create_(self, record: dict) -> None:
        _kubectl_(self._cluster_.context, 'create', '-f', '-', '-o', 'name', input=json.dumps(record['manifest']))

    def _resubmit_record_(self, record: dict, session: str, **overrides) -> dict:
        """The record's Job again, renamed -- its name's random suffix new, and `DBX_RUN` with it -- joining *session*,
        with *overrides*: `deadline_hours`, `ttl_days`, `priority`, and `env` over its environment."""
        self._refuse_overrides_(overrides)
        manifest = json.loads(json.dumps(record['manifest']))
        name = f"{manifest['metadata']['name'].rsplit('-', 1)[0]}-{uuid.uuid4().hex[:5]}"
        manifest['metadata']['name'] = name
        spec = manifest['spec']
        if 'deadline_hours' in overrides:
            spec['activeDeadlineSeconds'] = int(overrides['deadline_hours'] * 3600)
        if 'ttl_days' in overrides:
            spec['ttlSecondsAfterFinished'] = int(overrides['ttl_days'] * 86400)
        if overrides.get('priority'):
            manifest['metadata']['labels']['kueue.x-k8s.io/priority-class'] = overrides['priority']
        container = spec['template']['spec']['containers'][0]
        env = {e['name']: e['value'] for e in container['env']}
        updates = {k: str(v) for k, v in (overrides.get('env') or {}).items()}
        updates['DBX_RUN'] = name
        if _clusters_.SESSION_ENV in env:  # A pipeline's call joins its submitter's session: now this one.
            updates[_clusters_.SESSION_ENV] = session
        container['env'] = ([{'name': k, 'value': updates.get(k, v)} for k, v in env.items()]
                            + [{'name': k, 'value': v} for k, v in updates.items() if k not in env])
        return dict(record, id=name, job=name, manifest=manifest,
                    datalake=_bare_(updates.get('DBX_DATALAKE', record.get('datalake'))))


KubeCluster.MODE, KubeCluster.RUNNER = 'kube', KubeRunner


# --------------------------------------------------------------------------------------------- #
# Clusters, and what is on them
# --------------------------------------------------------------------------------------------- #


def _bare_(datalake):
    """A pod's `DBX_DATALAKE` without the storage options it may end in: what a record names."""
    return _env_.split_location(datalake)[0] if datalake else datalake


def cluster(c: 'str | KubeCluster') -> KubeCluster:
    """*c* itself when a KubeCluster, else the one of that name among the `dbx.clusters` entry points'."""
    return _clusters_.cluster(c, 'kube')


def clusters() -> dict:
    """The Kube clusters the `dbx.clusters` entry points name, by name."""
    return _clusters_.clusters('kube')


# --------------------------------------------------------------------------------------------- #
# Watching: jobs and queues, over clusters
# --------------------------------------------------------------------------------------------- #

def jobs(clusters_: list | None = None,
         *,
         user: str | None = None,
         mine_only: bool = False,
         status: str = 'running') -> pd.DataFrame:
    """`KubeCluster.jobs` of each of *clusters_* (Clusters, or their names; default every `dbx.clusters` one), as one table, newest first.

    A cluster that cannot be reached is a row with its error.
    """
    cs = [cluster(n) for n in clusters_] if clusters_ else list(clusters().values())
    df = _across_(cs, lambda c: c.jobs(user=user, mine_only=mine_only, status=status), _JOB_COLUMNS_)
    return df.sort_values('created', ascending=False, na_position='first').reset_index(drop=True)


def jobs_main(argv: list | None = None) -> None:
    """`dbx.kubejobs [CLUSTER ...] [-s STATUS|all] [-u USER | -m]`: print `jobs`' table (`jobs` returns it): everyone's running Jobs by default."""
    p = argparse.ArgumentParser(prog='dbx.kubejobs', description=jobs.__doc__.split('\n')[0])
    p.add_argument('clusters', nargs='*', help="clusters to list, by name (default: every one the dbx.clusters entry points name)")
    p.add_argument('-s', '--status', choices=_JOB_STATUSES_, default='running',
                   help="only the Jobs of this status (default: running)")
    who = p.add_mutually_exclusive_group()
    who.add_argument('-u', '--user', help="only this user's Jobs (default: every user's)")
    who.add_argument('-m', '--mine', action='store_true', help="only mine: the cluster's user's, else $USER's")
    a = p.parse_args(argv)
    df = jobs(a.clusters, user=a.user, mine_only=a.mine, status=a.status)
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 250,
                           'display.max_colwidth', 120):
        print(df.to_string(index=False))


def queues(clusters_: list | None = None,
           *,
           resource: str = 'nvidia.com/gpu',
           queues: str | None = None,
           all: bool = False) -> pd.DataFrame:
    """`KubeCluster.queues` of each of *clusters_* (Clusters, or their names; default every `dbx.clusters` one), as one table.

    Clusters sharing a kubectl context are queried once, under the first one's name. A cluster that
    cannot be reached is a row with its error.
    """
    cs = [cluster(n) for n in clusters_] if clusters_ else list(clusters().values())
    cs = list({c.context: c for c in reversed(cs)}.values())[::-1]
    df = _across_(cs, lambda c: c.queues(resource=resource, queues=queues, all=all), _queue_columns_(resource))
    return _integral_(df)


def queues_main(argv: list | None = None) -> None:
    """`dbx.kubequeues [CLUSTER ...] [-r RESOURCE] [-q REGEX] [-a]`: print `queues`' table (`queues` returns it)."""
    p = argparse.ArgumentParser(prog='dbx.kubequeues', description=queues.__doc__.split('\n')[0])
    p.add_argument('clusters', nargs='*', help="clusters to query, by name (default: every one the dbx.clusters entry points name)")
    p.add_argument('-r', '--resource', default='nvidia.com/gpu',
                   help="the resource to tabulate: nvidia.com/gpu (default), cpu, memory, ...")
    p.add_argument('-q', '--queues', help="only the queues whose name matches this regex")
    p.add_argument('-a', '--all', action='store_true', help="include queues with no quota, use or workloads")
    a = p.parse_args(argv)
    df = queues(a.clusters, resource=a.resource, queues=a.queues, all=a.all)
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 200):
        print(df.to_string(index=False))


# --------------------------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------------------------- #

# What `KubeCluster.jobs` can be asked for: a Job's status, or every one.
_JOB_STATUSES_ = ('running', 'pending', 'complete', 'failed', 'all')
# The columns of `KubeCluster.jobs` and `KubeCluster.queues`.
_JOB_COLUMNS_ = ['cluster', 'job', 'tag', 'user', 'status', 'priority', 'n_gpus', 'n_pods', 'pods', 'created', 'started', 'ended', 'reason',
                 'command']
# The quantity columns of `KubeCluster.queues`, by the resource they count: a count, or a quantity with its unit.
_RESOURCE_PREFIXES_ = {'nvidia.com/gpu': 'n_gpus', 'cpu': 'n_cpus', 'memory': 'mem_gib'}
_QUANTITIES_ = ('quota', 'used', 'free', 'borrowed', 'cohort')


def _resource_prefix_(resource: str) -> str:
    """What *resource*'s columns are named with: `n_gpus`, `n_cpus`, `mem_gib`, or the resource's own name."""
    return _RESOURCE_PREFIXES_.get(resource, re.sub(r'\W+', '_', resource))


def _queue_columns_(resource: str) -> list:
    """The columns of `KubeCluster.queues` of *resource*."""
    r = _resource_prefix_(resource)
    return ['cluster', 'queue', 'mine', 'cohort', *(f"{r}_{q}" for q in _QUANTITIES_), 'n_workloads_pending',
            'n_workloads_admitted']

# Size suffixes of a Kubernetes quantity, in bytes.
_BYTES_ = {'k': 1e3, 'M': 1e6, 'G': 1e9, 'T': 1e12, 'P': 1e15, 'Ki': 2 ** 10, 'Mi': 2 ** 20, 'Gi': 2 ** 30,
           'Ti': 2 ** 40, 'Pi': 2 ** 50}


def _manifest_(command: str,
               c: KubeCluster,
               *,
               name: str = 'dbx',
               tag: str | None = None,
               n_gpus: int = 0,
               n_cpus: int | None = None,
               mem_gib: int | None = None,
               disk_gib: int = 100,
               image: str | None = None,
               venv: str | None = None,
               cwd: str | None = None,
               revision=None,
               pin_source=None,
               env: dict | None = None,
               setup: list | None = None,
               anyscale: bool = False,
               ray: bool = False,
               ray_bin: str = 'ray',
               run_as: tuple | None = None,
               priority: str | None = None,
               deadline_hours: float = 24,
               ttl_days: float = 7,
               workdirs: dict | None = None,
               pack: bool = False,
               packs: list | None = None) -> dict:
    """`job`'s manifest, from all its options.

    *n_cpus* and *mem_gib* default to the cluster's per-GPU share times *n_gpus*; lower them when the
    queue's CPU or memory quota, not its GPUs, is what Kueue is waiting on; *disk_gib*, the pod's local disk
    (ephemeral-storage), likewise, for a run whose data is on the mounted claims. *workdirs* are recorded
    on the Job; `submit` syncs them -- or with *pack*, sends each as one archive, which the Job
    unpacks first (*packs*, the plan, is made by `KubeRunner._prepare_`; see `_pack_plan_`).
    """
    env, setup = dict(env or {}), list(setup or [])
    # The datablock locks' database (`dbx.db`): a Job locks where its submitter does.
    if _env_.DBX_DB and 'DBX_DB' not in env:
        env['DBX_DB'] = _env_.DBX_DB
    if anyscale:
        a = _anyscale_options_()
        image = image or a['image']
        run_as = run_as or a['run_as']
        ray_bin = a['ray_bin'] if ray_bin == 'ray' else ray_bin
        env = {**a['env'], **env}
        setup = a['setup'] + setup
    image = image or c.image
    if image is None:
        raise ValueError(f"No image for the Job on {c.name!r}: pass image=, set KubeCluster.image, or anyscale=True "
                         f"in an Anyscale workspace")
    cpu = n_cpus or (c.n_cpus_per_gpu * n_gpus if n_gpus else 8)
    mem = mem_gib or (c.mem_gib_per_gpu * n_gpus if n_gpus else 32)
    user = _slug_(c.user or os.environ.get('USER') or 'dbx', 16)
    jobname = _job_name_(user, name, tag, uuid.uuid4().hex[:5])
    if revision is None and databits.DBX_USE_WORK_REPO is not None:
        revision = databits.gitrevision()
    pins = _pins_(revision, pin_source) if revision else []

    script = ['set -euo pipefail', *(_unpack_lines_(packs) if packs else []), *setup]
    if venv:
        script.append(f"source {shlex.quote(os.path.join(venv, 'bin', 'activate'))}")
    clones = [f"/tmp/dbx-pins/{_slug_(os.path.basename(source.rstrip('/')).removesuffix('.git'), 40)}-{sha[:12]}"
              for source, sha in pins]
    for (source, sha), d in reversed(list(zip(pins, clones))):  # dbx first on PYTHONPATH: prepended last.
        script += [f"git clone --quiet {shlex.quote(_packed_source_(source, packs))} {d}",
                   f"git -C {d} checkout --quiet {sha}",
                   f'export PYTHONPATH={d}${{PYTHONPATH:+:$PYTHONPATH}}']
    if pins:
        script += [f"export DBX_GIT_REPO={':'.join(clones)}",
                   f"export DBX_PINNED_REVISION={':'.join(sha for _, sha in pins)}"]
        if cwd and (moved := _in_clone_(cwd, pins, clones)) != cwd:
            script.append(f"cd {shlex.quote(moved)}")
    if ray:
        script.append(f"{ray_bin} start --head --num-gpus={n_gpus} --num-cpus={cpu} --disable-usage-stats")
    script.append('exec bash -c "$DBX_KUBE_COMMAND"')

    resources = {'cpu': str(cpu), 'memory': f"{mem}Gi", 'ephemeral-storage': f"{disk_gib}Gi", 'nvidia.com/gpu': str(n_gpus)}
    queue = c.queue if n_gpus else (c.cpu_queue or c.queue)
    labels = {'dbx/user': user}
    if queue:
        labels['kueue.x-k8s.io/queue-name'] = queue
    if priority or c.priority:
        labels['kueue.x-k8s.io/priority-class'] = priority or c.priority
    annotations = {'dbx/command': command, 'dbx/image': image}
    if tag:
        annotations['dbx/tag'] = tag
    if env.get('DBX_SUBMIT_EXPRESSION'):
        annotations['dbx/expression'] = env['DBX_SUBMIT_EXPRESSION']
    if pins:
        annotations['dbx/revision'] = ' '.join(f"{s}@{sha}" for s, sha in pins)
    if workdirs:
        annotations['dbx/workdirs'] = json.dumps(workdirs)
    if packs:
        annotations['dbx/packs'] = json.dumps(packs)
    mounts = [{'name': f"v{i}", 'mountPath': path, **({'readOnly': True} if path in c.readonly else {})}
              for i, path in enumerate(c.mounts)]
    volumes = [{'name': f"v{i}", 'persistentVolumeClaim': {'claimName': claim,
                                                           **({'readOnly': True} if path in c.readonly else {})}}
               for i, (path, claim) in enumerate(c.mounts.items())]
    mounts.append({'name': 'dshm', 'mountPath': '/dev/shm'})
    volumes.append({'name': 'dshm', 'emptyDir': {'medium': 'Memory', 'sizeLimit': f"{max(1, min(64, mem // 4))}Gi"}})
    container = {
        'name': 'dbx', 'image': image, 'command': ['bash', '-c', '\n'.join(script)],
        # The run, by cluster and Job: what every journal entry written in it records (`BuildJournal.write`).
        'env': [{'name': 'DBX_KUBE_COMMAND', 'value': command}, {'name': 'DBX_CLUSTER', 'value': c.name},
                {'name': 'DBX_RUN', 'value': jobname}]
               + [{'name': k, 'value': str(v)} for k, v in env.items() if k not in ('DBX_CLUSTER', 'DBX_RUN')],
        'resources': {'requests': resources, 'limits': resources},
        'volumeMounts': mounts,
    }
    if cwd:
        container['workingDir'] = cwd
    pod = {'restartPolicy': 'Never', 'containers': [container], 'volumes': volumes}
    if run_as:
        pod['securityContext'] = {'runAsUser': run_as[0], 'runAsGroup': run_as[1]}
    return {
        'apiVersion': 'batch/v1', 'kind': 'Job',
        'metadata': {'name': jobname, 'namespace': c.namespace, 'labels': labels, 'annotations': annotations},
        'spec': {
            # Created suspended: Kueue unsuspends it when its queue admits it.
            'suspend': bool(queue), 'backoffLimit': 0, 'activeDeadlineSeconds': int(deadline_hours * 3600),
            'ttlSecondsAfterFinished': int(ttl_days * 86400),
            'template': {'spec': pod},
        },
    }


def _anyscale_options_() -> dict:
    # `_manifest_`'s *anyscale* argument shadows the module there.
    return anyscale.job_options()


def _in_clone_(path: str, pins: list, clones: list) -> str:
    """*path* in the clone of the pinned source it is inside (`(source, sha)` of *pins*, cloned at *clones*); else *path*."""
    for (source, _), clone in zip(pins, clones):
        source = os.path.abspath(source)
        if os.path.commonpath([source, os.path.abspath(path)]) == source:
            return os.path.normpath(os.path.join(clone, os.path.relpath(path, source)))
    return path


def _pins_(revision, pin_source) -> list:
    """`[(source, sha), ...]` to clone, dbx first, from *revision* -- `'dbx_rev:project_rev'`, `(dbx_rev, project_rev)`, or True for both HEADs."""
    repos = dbx_repos()
    sources = pin_source.split() if isinstance(pin_source, str) else list(pin_source or repos)
    if revision is True:
        revs = []
        for repo in repos:
            if repo is None:
                revs.append(None)
                continue
            dirty = subprocess.run(['git', '-C', repo, 'status', '--porcelain', '--untracked-files=no'],
                                   capture_output=True, text=True, check=True).stdout.strip()
            if dirty:
                raise ValueError(f"revision=True pins {repo}'s HEAD, which is not what is checked out there: "
                                 f"commit first, or pass the revision")
            revs.append('HEAD')
    else:
        revs = list(dbx_revisions(revision))
    pins = []
    for source, repo, rev in zip(sources, repos, revs):
        if rev is None:
            continue
        if source is None:
            raise ValueError(f"revision {revision!r} pins a repo with no source: set DBX_GIT_REPO or pass pin_source")
        sha = rev
        if repo is not None:  # Resolved where it can be, so the record names a commit, not a branch.
            sha = subprocess.run(['git', '-C', repo, 'rev-parse', rev], capture_output=True, text=True,
                                 check=True).stdout.strip()
        pins.append((source, sha))
    return pins


# The longest a Job's name may be: a DNS label, as its pods' `job-name` label holds it.
JOB_NAME_MAX = 63


def _job_name_(user: str, name: str, tag: str | None, suffix: str) -> str:
    """A Job's name: `<user>-<name>-<suffix>`; for a pipeline's run, tagged `module.fn:preset`, `<user>-<fn>-<preset>-<suffix>`.

    The preset is what tells one run of an entrypoint from the next, and its end what tells presets apart
    (`..._front3_tuned`), so a preset too long for `JOB_NAME_MAX` loses its beginning. *name* -- the
    pipeline's class and its method, by default -- follows the preset only when it fits.
    """
    budget = JOB_NAME_MAX - len(user) - len(suffix) - 2
    if not tag:
        return f"{user}-{_slug_(name, min(40, budget))}-{suffix}"
    fn, _, preset = tag.rpartition(':')
    head, tail = _slug_(fn.rsplit('.', 1)[-1], budget), _slug_(preset, len(preset))
    room = budget - len(head) - 1
    tail = tail[-room:].lstrip('-') if room > 0 else ''
    core = '-'.join(p for p in (head, tail) if p)
    op = _slug_(name, len(name))
    if op and len(core) + 1 + len(op) <= budget:
        core = f"{core}-{op}"
    return f"{user}-{core}-{suffix}"


def _slug_(s: str, n: int = 40) -> str:
    return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')[:n].strip('-')


def _kubectl_(context: str, *args, input: str | None = None) -> str:
    """kubectl's output for *args* in *context*; raises with its stderr when it fails."""
    p = subprocess.run(['kubectl', '--context', context, *args], input=input, text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(f"kubectl --context {context} {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def _sync_(src: str, url: str, *, storage_options: dict | None = None, progress: bool | None = None) -> dict:
    """Copy the tree *src* to *url*, skipping files whose size and mtime (to the second) match; `{'files', 'bytes', 'skipped'}`.

    Modes and mtimes are kept where the filesystem lets them be set (local, sftp), and symlinks are
    made as symlinks there. Nothing at *url* is deleted. *progress* shows a bar of the bytes to copy
    (within a file, too, over sftp), on stderr; by default when stderr is a terminal. A sync killed
    midway resumes: what was copied is skipped, and a file cut short is copied again (its size differs).
    """
    progress = sys.stderr.isatty() if progress is None else progress
    name = os.path.basename(os.path.normpath(src))
    fs, root = fsspec.core.url_to_fs(url, **(storage_options or {}))
    if progress:
        print(f"[sync] {name}: listing {url}", file=sys.stderr, flush=True)
    try:
        there = {p: i for p, i in fs.find(root, detail=True, withdirs=False).items()}
    except FileNotFoundError:
        there = {}
    sftp = getattr(fs, 'ftp', None)
    local = isinstance(fs, fsspec.implementations.local.LocalFileSystem)
    stats = dict(files=0, bytes=0, skipped=0)
    # What to do, before doing it: the bar's total is what there is to copy.
    links, copies = [], []
    for dirpath, dirnames, filenames in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        rdir = root if rel == '.' else f"{root.rstrip('/')}/{rel}"
        for n in filenames + [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]:
            path, rpath = os.path.join(dirpath, n), f"{rdir.rstrip('/')}/{n}"
            st = os.lstat(path)
            if os.path.islink(path):
                if rpath not in there and (sftp or local):
                    links.append((path, rpath, rdir))
                continue
            info = there.get(rpath) or there.get(rpath.lstrip('/'))
            if info and info.get('size') == st.st_size and _mtime_(info) is not None \
                    and int(_mtime_(info)) == int(st.st_mtime):
                stats['skipped'] += 1
                continue
            copies.append((path, rpath, rdir, st))
    bar = tqdm.tqdm(total=sum(st.st_size for *_, st in copies), unit='B', unit_scale=True, unit_divisor=1024,
                    desc=f"[sync] {name}", disable=not progress, dynamic_ncols=True,
                    postfix=dict(files=f"0/{len(copies)}", skipped=stats['skipped']))
    made = set()

    def ensure(rdir):
        if rdir not in made:
            fs.makedirs(rdir, exist_ok=True)
            made.add(rdir)

    with bar:
        for path, rpath, rdir in links:
            ensure(rdir)
            try:
                (sftp.symlink if sftp else os.symlink)(os.readlink(path), rpath)
            except OSError:
                pass  # Already there, as a link the listing does not show.
        for k, (path, rpath, rdir, st) in enumerate(copies):
            ensure(rdir)
            if sftp:
                sent = [0]

                def advance(done, total, sent=sent):
                    bar.update(done - sent[0])
                    sent[0] = done
                sftp.put(path, rpath, callback=advance)
                bar.update(st.st_size - sent[0])
                sftp.chmod(rpath, st.st_mode & 0o7777)
                sftp.utime(rpath, (st.st_atime, st.st_mtime))
            else:
                fs.put_file(path, rpath)
                bar.update(st.st_size)
                if local:
                    os.chmod(rpath, st.st_mode & 0o7777)
                    os.utime(rpath, (st.st_atime, st.st_mtime))
            stats['files'] += 1
            stats['bytes'] += st.st_size
            bar.set_postfix(files=f"{k + 1}/{len(copies)}", skipped=stats['skipped'], refresh=False)
    return stats


def _across_(cs: list, table, columns: list) -> pd.DataFrame:
    """*table* of each cluster of *cs*, as one table of *columns*; a cluster *table* raises on is a row with its error."""
    frames, errors = [], []
    for c in cs:
        try:
            frames.append(table(c))
        except Exception as e:
            errors.append(dict(cluster=c.name, error=str(e).splitlines()[0][:200]))
    frames = [f for f in frames if len(f)] + ([pd.DataFrame(errors)] if errors else [])
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    return df.reindex(columns=columns + (['error'] if errors else []))


def _integral_(df: pd.DataFrame) -> pd.DataFrame:
    """*df* with its quantity columns as integers where every value is one."""
    for col in [c for c in df.columns if c.endswith(tuple(f"_{q}" for q in _QUANTITIES_))]:
        if df[col].dropna().apply(lambda x: float(x).is_integer()).all():
            df[col] = df[col].astype('Int64')
    return df


def _sync_workdirs_(c: KubeCluster, workdirs: dict) -> dict:
    """Make each workdir `{src: target}` the cluster's: synced where it has `storage`, checked where it mounts ours."""
    done = {}
    for src, target in workdirs.items():
        src = os.path.abspath(src)
        if not c.storage:
            if os.path.abspath(target) != src:
                raise ValueError(f"Cluster {c.name!r} mounts the paths this process sees, so workdir {src} is "
                                 f"there already, at {src}, not {target}")
            done[src] = dict(target=target, files=0, bytes=0, skipped=None)
            continue
        done[src] = dict(target=target, **c.sync(src, target))
    return done


# Left out of a packed tree: what Python regenerates, and changes too often to be worth an archive.
_PACK_SKIP_ = ('__pycache__',)
_PACK_SKIP_SUFFIXES_ = ('.pyc',)


def _pack_plan_(c: KubeCluster, src: str, target: str, options: dict) -> dict:
    """What packing workdir *src* for *target* on *c* is: its digest, the archive's name and where the Job finds it.

    The digest is of every file's relative path, size, mtime, mode and link target -- not its bytes --
    so planning is a walk, not a read. The archive goes in `.dbx-packs/` beside *target*, and so does the tree
    unpacked from it. The target is REPLACED by a link to that tree, so a mount point, or a path holding one or the
    datalake, is refused.
    """
    src, target = os.path.abspath(src), os.path.normpath(target)
    held = [m for m in c.mounts if os.path.normpath(m) == target or os.path.normpath(m).startswith(f"{target}/")]
    datalake = (_bare_((options.get('env') or {}).get('DBX_DATALAKE')) or _env_.DBX_DATALAKE or '').rstrip('/')
    if held or (datalake and (datalake == target or datalake.startswith(f"{target}/"))):
        raise ValueError(f"Workdir target {target} would be replaced when its pack is unpacked, and it holds "
                         f"{held or datalake}: pack a narrower tree")
    h = hashlib.sha256()
    for rel, st, link in _pack_walk_(src):
        h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_mode}\0{link or ''}\n".encode())
    digest = h.hexdigest()[:16]
    name = f"{_slug_(os.path.basename(src), 40)}-{digest}.tar.gz"
    return dict(src=src, target=target, digest=digest, archive=f"{os.path.dirname(target)}/.dbx-packs/{name}")


def _send_pack_(c: KubeCluster, plan: dict) -> dict:
    """Pack *plan*'s tree and upload it, unless the cluster has its archive already; what was done."""
    fs, rpath = fsspec.core.url_to_fs(c.url(plan['archive']), **c.fsspec_options())
    tree = fs._strip_protocol(c.url(f"{_pack_tree_(plan)}/.dbx-pack"))
    if fs.exists(tree):                                 # unpacked by a Job before, which removed the archive
        print(f"[pack] {os.path.basename(plan['archive'])}: unpacked on {c.name} already", file=sys.stderr, flush=True)
        return dict(target=plan['target'], archive=plan['archive'], digest=plan['digest'], uploaded=False, bytes=0)
    if fs.exists(rpath):
        print(f"[pack] {os.path.basename(plan['archive'])}: on {c.name} already", file=sys.stderr, flush=True)
        return dict(target=plan['target'], archive=plan['archive'], digest=plan['digest'], uploaded=False,
                    bytes=fs.info(rpath)['size'])
    again = _pack_plan_(c, plan['src'], plan['target'], {})['digest']
    if again != plan['digest']:
        raise RuntimeError(f"{plan['src']} changed while launching (digest {plan['digest']} -> {again}): launch again")
    tmp = databits.staging_dir('dbx-pack-')
    try:
        databits.ensure_room(tmp, databits.tree_bytes(plan['src']), f"pack {plan['src']}")
        local = os.path.join(tmp, os.path.basename(plan['archive']))
        with tarfile.open(local, 'w:gz', compresslevel=1) as tar:
            for rel, _, _ in _pack_walk_(plan['src']):
                tar.add(os.path.join(plan['src'], rel), arcname=rel, recursive=False)
        size = os.path.getsize(local)
        fs.makedirs(os.path.dirname(rpath), exist_ok=True)
        partial = f"{rpath}.partial-{uuid.uuid4().hex[:8]}"         # its own: launches race on one archive
        _upload_(fs, local, partial, f"[pack] {os.path.basename(plan['archive'])}")
        try:
            fs.mv(partial, rpath)
        except OSError:
            if not fs.exists(rpath):
                raise
            fs.rm(partial)                                          # another launch put the same tree there first
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(target=plan['target'], archive=plan['archive'], digest=plan['digest'], uploaded=True, bytes=size)


def _pack_tree_(p: dict) -> str:
    """Where the Job unpacks pack *p*: its own tree, which its target links to only until another Job's newer one."""
    return f"{os.path.dirname(p['target'])}/.dbx-packs/{os.path.basename(p['target'])}-{p['digest']}"


def _packed_source_(source: str, packs: list | None) -> str:
    """The repo *source* a pin clones, as this Job's pack of it (the repo, or its `.git`) if it sent one: its own
    tree, not whatever another session's Job has linked the target to by the time this one clones."""
    for p in packs or []:
        if p['target'] in (os.path.normpath(source), os.path.join(os.path.normpath(source), '.git')):
            return _pack_tree_(p)
    return source


def _pack_walk_(src: str):
    """*src*'s files, links and directories as `(relative path, lstat, link target or None)`, sorted, but `_PACK_SKIP_`."""
    out = []
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(d for d in dirnames if d not in _PACK_SKIP_)
        rel = os.path.relpath(dirpath, src)
        if rel != '.':
            out.append((rel, os.lstat(dirpath), None))
        for n in sorted(filenames) + [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]:
            if n.endswith(_PACK_SKIP_SUFFIXES_):
                continue
            path = os.path.join(dirpath, n)
            link = os.readlink(path) if os.path.islink(path) else None
            out.append((os.path.normpath(os.path.join(rel, n)), os.lstat(path), link))
    return sorted(out, key=lambda e: e[0])


def _upload_(fs, local: str, rpath: str, desc: str) -> None:
    """Put *local* at *rpath* on *fs*, with a progress bar on a terminal (advancing within the file over sftp)."""
    size = os.path.getsize(local)
    with tqdm.tqdm(total=size, unit='B', unit_scale=True, unit_divisor=1024, desc=desc,
                   disable=not sys.stderr.isatty(), dynamic_ncols=True) as bar:
        sftp = getattr(fs, 'ftp', None)
        if sftp:
            sent = [0]

            def advance(done, total):
                bar.update(done - sent[0])
                sent[0] = done
            sftp.put(local, rpath, callback=advance)
            bar.update(size - sent[0])
        else:
            fs.put_file(local, rpath)
            bar.update(size)


def _unpack_lines_(packs: list) -> list:
    """The Job's shell lines making each pack's target its tree: the archive unpacked, once, into a tree of its own
    beside it, `.dbx-packs/<target name>-<digest>`, and the target made a link to that tree, under a lock.

    A tree in use is never replaced or removed: a Job running from the target when another links it to a newer tree
    keeps its files, as the older tree stays (removed after a week unused, each Job touching its own). The archive
    goes once its tree is there -- a launch finding the tree sends none (`_send_pack_`) -- and archives a week old,
    and stray uploads a day old, go too. A target that is
    still a directory, from before trees were kept by digest, is moved into `.dbx-packs/` as `<target name>-old-*`.

    The lock is a directory, as mkdir is atomic across NFS clients; its holder touches it every minute, and one
    untouched for 5 minutes is a dead holder's. The lines hold no `$$`: Kubernetes makes it `$` in a command."""
    lines = ['dbx_unpack() {  # archive target digest',
             '  (',
             '    d="$(dirname "$2")/.dbx-packs"; b="$(basename "$2")"; v="$d/$b-$3"; l="$2.dbx-pack.lock.d"',
             '    mkdir -p "$d"',
             '    until mkdir "$l" 2>/dev/null; do',
             '      if [ -n "$(find "$l" -maxdepth 0 -mmin +5 2>/dev/null)" ]; then rmdir "$l" 2>/dev/null || true; fi',
             '      sleep 5',
             '    done',
             '    ( while sleep 60; do touch "$l"; done ) >/dev/null 2>&1 & h=$!',
             '    trap \'kill "$h"; rmdir "$l"\' EXIT',
             '    rm -rf "$2".unpack-* "$2".old-* "$v".unpack-*',
             '    if [ ! -e "$v/.dbx-pack" ]; then',
             '      t="$(mktemp -d "$v.unpack-XXXXXX")"; chmod 755 "$t"',
             '      if [ ! -e "$1" ]; then echo "[dbx] $1 is gone and $v not there (unused a week): submit again" >&2; exit 1; fi',
             '      tar -xzf "$1" -C "$t"; echo "$3" > "$t/.dbx-pack"; mv -T "$t" "$v"; rm -f "$1"',
             '      echo "[dbx] unpacked $1 -> $v"',
             '    fi',
             '    touch "$v"',
             '    if [ "$(readlink "$2" 2>/dev/null)" != ".dbx-packs/$b-$3" ]; then',
             '      if [ -e "$2" ] && [ ! -L "$2" ]; then o="$(mktemp -u "$d/$b-old-XXXXXX")"; mv -T "$2" "$o"; touch "$o"; fi',
             '      s="$(mktemp -u "$2.link-XXXXXX")"; ln -s ".dbx-packs/$b-$3" "$s"; mv -T "$s" "$2"',
             '      echo "[dbx] linked $2 -> $v"',
             '    fi',
             '    find "$d" -mindepth 1 -maxdepth 1 -type d \\( -name "$b-????????????????" -o -name "$b-old-??????" \\) \\',
             '      -mtime +7 ! -path "$v" -exec rm -rf {} + || true',
             '    find "$(dirname "$1")" -maxdepth 1 -type f \\( -name "*.tar.gz" -mtime +7 -o -name "*.partial-*" -mtime +1 \\) \\',
             '      -delete 2>/dev/null || true',
             '  )',
             '}']
    return lines + [f"dbx_unpack {shlex.quote(p['archive'])} {shlex.quote(p['target'])} {p['digest']}" for p in packs]


def _mtime_(info) -> float | None:
    t = info.get('mtime', info.get('LastModified', info.get('modified')))
    if isinstance(t, datetime.datetime):
        return t.timestamp()
    return float(t) if t is not None else None


def _job_user_(metadata: dict) -> str | None:
    """Who a Job says it is from: its `dbx/user` label, else the local part of a `contact` annotation (an email); None."""
    label = (metadata.get('labels') or {}).get('dbx/user')
    if label:
        return label
    contact = (metadata.get('annotations') or {}).get('contact') or ''
    return contact.split('@')[0] or None


def _workload_reasons_(c: KubeCluster) -> dict:
    """`{job name: Kueue's message}` for each Job of the cluster's namespace whose Workload is not admitted."""
    items = json.loads(_kubectl_(c.context, '-n', c.namespace, 'get', 'workload', '-o', 'json'))['items']
    out = {}
    for w in items:
        owners = [o['name'] for o in w['metadata'].get('ownerReferences', []) if o.get('kind') == 'Job']
        conds = {x['type']: x for x in w.get('status', {}).get('conditions', [])}
        if owners and conds.get('Admitted', {}).get('status') != 'True':
            q = conds.get('QuotaReserved') or conds.get('Admitted') or {}
            out[owners[0]] = q.get('message') or q.get('reason') or 'not admitted'
    return out


def _job_status_(j: dict, pods: list | None = None) -> str:
    """The Job *j*'s status: 'complete' or 'failed' by its conditions; 'pending' while suspended (Kueue has not
    admitted it), with no active pod, or -- given its *pods* -- with none of them running yet (unschedulable, or
    their containers being created); 'running' once one is. Without *pods*, an active Job is taken as running."""
    done = {c['type'] for c in j.get('status', {}).get('conditions', []) if c['status'] == 'True'}
    if 'Complete' in done:
        return 'complete'
    if 'Failed' in done:
        return 'failed'
    if j.get('spec', {}).get('suspend') or not j.get('status', {}).get('active'):
        return 'pending'
    if pods is not None and not any(_pod_state_(p)[0] == 'running' for p in pods):
        return 'pending'
    return 'running'


def _job_pods_(c: KubeCluster, job: str | None = None) -> dict:
    """`{job name: [pod, ...]}` of the cluster's namespace, by each pod's `job-name` label; only *job*'s when given."""
    selector = ['-l', f"job-name={job}"] if job else []
    items = json.loads(_kubectl_(c.context, '-n', c.namespace, 'get', 'pod', '-o', 'json', *selector)).get('items', [])
    out = {}
    for p in items:
        name = p.get('metadata', {}).get('labels', {}).get('job-name')
        if name:
            out.setdefault(name, []).append(p)
    return out


def _pod_state_(p: dict) -> tuple[str, str | None]:
    """A pod's state and why: 'running' (a container started), 'succeeded', 'failed' (its reason); 'unschedulable'
    (the scheduler's message: no node fits it); 'starting' (scheduled, its containers not running yet: the first
    one's waiting reason, ContainerCreating, ImagePullBackOff, ...)."""
    st = p.get('status', {})
    phase = st.get('phase')
    if phase == 'Running':
        return 'running', None
    if phase == 'Succeeded':
        return 'succeeded', None
    if phase == 'Failed':
        return 'failed', st.get('reason') or st.get('message')
    scheduled = {c['type']: c for c in st.get('conditions', [])}.get('PodScheduled', {})
    if scheduled.get('status') == 'False':
        return 'unschedulable', scheduled.get('message') or scheduled.get('reason')
    waiting = [cs['state']['waiting'].get('reason') for cs in st.get('containerStatuses', [])
               if 'waiting' in cs.get('state', {})]
    return 'starting', waiting[0] if waiting else None


def _pods_summary_(pods: list) -> str:
    """*pods*' states, counted: '1 running', '2 running, 1 unschedulable'; 'none' without any. Failed pods beside
    others are earlier attempts the Job retried -- Kubernetes keeps them for their logs -- so said apart: '2 running;
    2 earlier failed'."""
    if not pods:
        return 'none'
    counts = {}
    for p in pods:
        state = _pod_state_(p)[0]
        counts[state] = counts.get(state, 0) + 1
    failed = counts.pop('failed', 0)
    if not counts:
        return f"{failed} failed"
    now = ', '.join(f"{n} {state}" for state, n in counts.items())
    return f"{now}; {failed} earlier failed" if failed else now


def _pending_reason_(workload: str | None, pods: list) -> str | None:
    """Why a Job is not running: Kueue's *workload* message while it is not admitted; else, none of its *pods*
    running, the first one's as '<state>: <why>' -- 'unschedulable: 0/12 nodes are available: ...', 'starting:
    ContainerCreating'; 'no pod yet' when it has none. None once one runs."""
    if workload:
        return workload
    if any(_pod_state_(p)[0] == 'running' for p in pods):
        return None
    for p in pods:
        state, why = _pod_state_(p)
        if state != 'running':
            return f"{state}: {why}" if why else state
    return None if pods else 'no pod yet'


def _quantity_(q, resource: str = '') -> float:
    """A Kubernetes quantity as a number: '24' -> 24, '500m' -> 0.5; a size ('187Gi', '200G') in GiB."""
    if q is None:
        return 0.0
    m = re.fullmatch(r'([0-9.eE+-]+)([A-Za-z]*)', str(q))
    if not m:
        return float('nan')
    n, unit = float(m.group(1)), m.group(2)
    if unit in _BYTES_:
        return n * _BYTES_[unit] / 2 ** 30
    if unit == 'm':
        return n / 1000
    return n / 2 ** 30 if resource in ('memory', 'ephemeral-storage') else n
