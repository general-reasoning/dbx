"""Python functions on GPUs through Ray, one task per call: `run(fn, calls, ...)`.

    results = dbx.gpu.run(build_shard, [dict(shard=i, num_shards=8) for i in range(8)],
                          log_dir=logs, n_gpus=1, n_cpus=20, env=myproject.env.exported())

calls `fn(**kwargs, log=...)` for each `kwargs` of *calls* as a Ray task on a node with `n_gpus`
GPUs free (a MIG slice is one), and returns their results in order. An exception raised by `fn` is
raised here, as the same exception type. Each task's output, and every line it logs, goes to
`log_dir/task<i>.log`.

It joins the Ray cluster at *address* -- 'auto': the one this machine is part of, an Anyscale
workspace's or a Kube Job's own head (`dbx.kube`'s `ray=True`) -- through `dbx.Ray`, so on the
connection a `dbx.remote` made, or makes after: one per process. The tasks run this process's
interpreter, so they import what it imports, and get *env* as their environment variables: the
locations a project resolved here, say, for workers that would resolve them differently. On
Anyscale, *working_dir* defaults to `dbx.anyscale.working_dir()`: without one, its runtime-env hook
snapshots the current directory for every task. It is the connection's, as `dbx.Ray` makes it.

This is the fan-out within one process's work -- a datablock's build across a node's GPUs -- where
`dbx.clusters` ships a whole call to another machine.
"""
import contextlib
import os
import sys


__all__ = ['run']


def run(fn,
        calls: list[dict],
        *,
        log_dir: str,
        n_gpus: float = 1,
        n_cpus: float = 4,
        env: dict | None = None,
        working_dir: str | None = None,
        address: str | None = 'auto') -> list:
    """Call *fn* once per kwargs in *calls*, each as a Ray task with *n_gpus* and *n_cpus*; their results, in order."""
    from .databits import Ray
    # The connection's working_dir, the job's; the interpreter and env, each task's own.
    ray = Ray(address).connect(working_dir=working_dir or 'auto')
    runtime_env = {'py_executable': sys.executable, 'env_vars': dict(env or {})}
    task = ray.remote(num_gpus=n_gpus, num_cpus=n_cpus)(_call_logged_).options(runtime_env=runtime_env)
    return ray.get([task.remote(fn, kwargs, os.path.join(log_dir, f"task{i}.log")) for i, kwargs in enumerate(calls)])


def _call_logged_(fn, kwargs: dict, log_path: str):
    """`fn(**kwargs)` with its output and its `log` lines in *log_path*."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'a') as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        return fn(**kwargs, log=lambda msg: print(msg, flush=True))
