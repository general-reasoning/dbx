"""Journals: what was built (BuildJournal), what was run (ExecJournal), and what was said (Datalog).

- `BuildJournal` -- the handle a datablock writes its build records through,
  and reads them back with; `BuildJournalFrame` / `BuildJournalEntry`
  are those records as a frame and as a row, and `Pretty` is an entry's
  view of the datablock it recorded. `buildjournal` / `journal` read one.
- `execjournal` / `ExecJournalFrame` / `ExecJournalEntry` --
  the record of each `dbx.exec()` run, written by `write_exec_journal`.
- `PipeJournal` / `pipejournal` / `PipeJournalFrame` / `PipeJournalEntry` --
  a BuildJournal kept under `{datalake}/.pipelines`: each creation of a
  `Pipeline`, with the `entrypath` it led to; a frame or row of pipelines
  goes on to its entrypoints' build journal entries (`buildjournal`).
- `filter_journal_frame` -- the column filters (regex, glob, dates) both
  journals are queried with.
- `Datalog` -- the log: level-gated lines, led by the worker that
  wrote them, and the build-tree banners that nest across workers.

Imports `datablocks` as a module and only uses it at call time: `datablocks`
imports from here at the top, so the names in it are not there yet when this
module is executed.
"""
import ast
import collections
import contextlib
import copy
import datetime
import fnmatch
import functools
import hashlib
import importlib
import io
import json
import os
from pprint import pformat
import time
import multiprocessing
import re
import shlex
import shutil
import socket
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Sequence

import fsspec
import fsspec.asyn
import fsspec.implementations.local
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tqdm
import yaml

from . import databits, nfs
from .databits import _env_
from .databits import (
    OutputTee,
    anchors,
    UNSAFE_allowed,
    callable_executor,
    Remote,
    default_datalake,
    default_storage_options,
    eval,
    exec,
    exec_comment,
    fs_full_path,
    gitwrkreposetup,
    list_path,
    ls_path,
    read_str,
    read_yaml,
    remote,
    size,
    write_str,
    write_yaml,
)
from . import datablocks


__eval__ = __builtins__['eval']


# How dbx writes a timestamp: `isoformat()` with `' '` and `':'` replaced
# by `'-'`, so that a timestamp can also be a path component. pandas cannot
# infer it -- dateutil reads the `-` between the hour and the minute as a
# date separator and raises -- so every parse of a journal `datetime` has to
# name it. That is what `_journal_datetimes_` is for.
JOURNAL_DATETIME_FORMAT = '%Y-%m-%dT%H-%M-%S.%f'


# The Datalogs a `with` opened in the main thread: every thread's scope,
# under the ones its own `with` opened.
_PROCESS_DATALOGS = []


_PROCESS_DATALOGS_LOCK = threading.Lock()


# Per thread: `.stack`, the Datalogs a `with` in it opened (any but the
# main thread); `.depth`, how many subtrees deep its build is; `.worker`,
# the name its lines lead with, once a carried Datalog has set it; and
# `.restore`, what that Datalog's exit puts back.
_THREAD_DATALOGS = threading.local()


# `{pid: worker}`: what this process was named by the carried Datalog that
# first entered its main thread -- which a thread it starts on its own, with
# nothing carried, is named under. Keyed by pid, so a forked child does not
# take its parent's name for its own.
_PROCESS_WORKERS = {}


@contextlib.contextmanager
def log_section(log, text, level: str = 'verbose'):
    """Bracket a section of computation in two *level* lines of *log*: `>>>--- text` before it, `<<<--- text` after.

    The closing line is written however the body ends -- ending
    `: raised <Error>` when it raises -- so a section that opened always
    says where it closed. *log* is anything with a *level* method taking a
    message, as a `log=` argument is; a `Datalog` has it as
    `Datalog.section`.
    """
    write = getattr(log, level)
    write(f">>>--- {text}")
    try:
        yield log
    except BaseException as e:
        write(f"<<<--- {text}: raised {type(e).__name__}")
        raise
    write(f"<<<--- {text}")


class Datalog:
    """dbx's log: printf-style lines gated by level, led by the worker that wrote them and when.

    Levels, most to least severe: `ERROR` (always on), `WARNING`, `INFO`,
    `VERBOSE`, `SELECTED`, `DEBUG`, `DETAILED`; and `TREE`, the
    `subtree` banners alone -- `DBX_LOG_TREE=1` -- which, set nowhere,
    follows `VERBOSE`. A line reads:

        main:-------- 2026-10-01T12:03:44.123456: VERBOSE: anchor/key: message

    An instance is a named VIEW of the log: its *name* leads its messages, and
    a level it is given wins over everything else. A level it is not given is
    the current scope's -- the innermost `with Datalog(...)` open in this
    thread that sets it, then the main thread's -- else `DBX_LOG_<LEVEL>`,
    else `DEFAULTS`. It is looked up when a line is written, not when the
    view is made, so a `log=` default made at import still hears:

        with dbx.Datalog(verbose=True):
            stack.build_tree()      # every datablock's VERBOSE lines, however deep

    `Datablock.log` is such a view: named for the datablock, with the datablock's own
    `info`/`verbose`/`debug`/`detailed` over the scope's.

    `subtree` brackets the build of a subtree. Its banners carry no level
    and no name -- only the worker and the time, which are the same width on
    every line -- so they line up, and indent with the nesting:

        main:-------- 2026-...: ------------>>>--- BUILDING SUBTREE at a
        main:-------- 2026-...: ------------------>>>--- BUILDING SUBTREE at b
        main:-------- 2026-...: ------------------<<<--- BUILDING SUBTREE at b
        main:-------- 2026-...: ------------<<<--- BUILDING SUBTREE at a

    The scope and the nesting are per thread, and a dbx executor sends them to
    its workers with the work (`_carry_`, through `JournaledCallable`), as
    it sends the `BuildJournal` session. A worker is `main` in the process and
    thread a command runs in, and a dbx executor's are named under the one that
    dispatched to them: `main:t0` is its thread 0, `main:3` its process 3,
    `main:3:t1` a thread of that.

    Parameters
    ----------
    name : str, optional
        Printed before every message.
    warning, info, verbose, selected, debug, detailed, tree : bool, optional
        This view's level: None takes the scope's, the environment's, or the default
        -- for *tree*, *verbose*'s.
    selection : str or list[str], optional
        Fully-qualified function names that `selected` emits for.
        Comma-separated string or list. None takes the scope's, else
        `DBX_LOG_SELECTION`.
    datetime : bool
        Include an ISO-8601 timestamp (default True).
    stack_depth : int
        Caller-frame offset `selected` names the caller by (default 2).
    """

    LEVELS = ('warning', 'info', 'verbose', 'selected', 'debug', 'detailed', 'tree')

    # Where a level no view, scope or `DBX_LOG_<LEVEL>` sets stands -- `tree` where `verbose` does.
    DEFAULTS = {'warning': True, 'info': True, 'verbose': False,
                'selected': True, 'debug': False, 'detailed': False}

    # The width a worker's name is padded to, so lines -- banners above all --
    # line up across workers.
    WORKER_WIDTH = 12

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self,
                 name: Optional[str] = None,
                 *,
                 warning: bool = None,
                 info: bool = None,
                 verbose: bool = None,
                 debug: bool = None,
                 selected: bool = None,
                 detailed: bool = None,
                 tree: bool = None,
                 selection: 'str | Sequence[str] | None' = None,
                 datetime: bool = True,
                 stack_depth: int = 2):
        self.name = name
        self.datetime = datetime
        self.stack_depth = stack_depth
        given = dict(warning=warning, info=info, verbose=verbose,
                     debug=debug, selected=selected, detailed=detailed, tree=tree)
        self._levels = {k: v for k, v in given.items() if v is not None}
        self._selection = self._selection_list_(selection)
        # Set by _carry_() only: (depth, worker, pid, thread ident) where it was made.
        self._carried = None

    def __repr__(self):
        levels = ', '.join(f"{k}={v!r}" for k, v in self._levels.items())
        return f"dbx.Datalog({self.name!r}{', ' + levels if levels else ''})"

    def __enter__(self):
        stack = self._stack_()
        with _PROCESS_DATALOGS_LOCK:
            stack.append(self)
        if self._carried is not None:
            depth, worker, pid, ident = self._carried
            self._thread_list_('restore').append(
                (Datalog.depth(), getattr(_THREAD_DATALOGS, 'worker', None)))
            _THREAD_DATALOGS.depth = depth
            _THREAD_DATALOGS.worker = self._worker_under_(worker, pid, ident)
        return self

    def __exit__(self, *exc):
        if self._carried is not None:
            _THREAD_DATALOGS.depth, _THREAD_DATALOGS.worker = self._thread_list_('restore').pop()
        stack = self._stack_()
        with _PROCESS_DATALOGS_LOCK:
            # The innermost entry of THIS handle, as `BuildJournal.__exit__`.
            for i in range(len(stack) - 1, -1, -1):
                if stack[i] is self:
                    del stack[i]
                    break
        return False

    # 2. Declared API ------------------------------------------------------

    def ist(self, level: str) -> bool:
        """Whether *level* is on for this view: its own, else the scope's, else `DBX_LOG_<LEVEL>`, else the default.

        `tree`, set nowhere, is `verbose`: the banners were VERBOSE lines, and still come with them.
        """
        v = self._levels.get(level)
        if v is None:
            for scope in reversed(self._scopes_()):
                v = scope._levels.get(level)
                if v is not None:
                    break
        if v is None:
            v = self._env_(f"DBX_LOG_{level.upper()}")
        if v is None:
            v = self.ist('verbose') if level == 'tree' else self.DEFAULTS[level]
        return bool(v)

    def error(self, msg, *args, **kwargs):
        self._print_("ERROR", self._fmt_(msg, args))

    def warning(self, msg, *args, **kwargs):
        self._print_("WARNING", self._fmt_(msg, args))

    def warn(self, msg, *args, **kwargs):
        self._print_("WARNING", self._fmt_(msg, args))

    def info(self, msg, *args, **kwargs):
        self._print_("INFO", self._fmt_(msg, args))

    def debug(self, msg, *args, **kwargs):
        self._print_("DEBUG", self._fmt_(msg, args))

    def verbose(self, msg, *args, **kwargs):
        self._print_("VERBOSE", self._fmt_(msg, args))

    def selected(self, msg, *args, **kwargs):
        selection = self._selection_names_()
        if not selection:
            return
        frame = sys._getframe(self.stack_depth - 1)
        module = frame.f_globals.get('__name__')
        qualname = frame.f_code.co_qualname  # e.g. "MyClass.tag" (Python 3.11+)
        function = frame.f_code.co_name      # e.g. "tag"
        fqn_full  = f"{module}.{qualname}"   # "pkg.mod.MyClass.tag"
        fqn_short = f"{module}.{function}"   # "pkg.mod.tag"
        if fqn_full not in selection and fqn_short not in selection:
            return
        self._print_("SELECTED", self._fmt_(msg, args))

    def detailed(self, msg, *args, **kwargs):
        self._print_("DETAILED", self._fmt_(msg, args))

    def silent(self, msg, *args, **kwargs):
        pass

    @contextlib.contextmanager
    def subtree(self, at):
        """Bracket the build of the subtree *at* in TREE banners, everything built inside one level deeper.

        The closing banner is written however the body ends, and the depth put
        back, so a failed subtree leaves no level behind it.
        """
        self._banner_('>>>', f"BUILDING SUBTREE at {at}")
        depth = Datalog.depth()
        _THREAD_DATALOGS.depth = depth + 1
        try:
            yield self
        finally:
            _THREAD_DATALOGS.depth = depth
            self._banner_('<<<', f"BUILDING SUBTREE at {at}")

    @contextlib.contextmanager
    def section(self, text, level: str = 'verbose'):
        """Bracket a section of computation in two *level* lines: `>>>--- text` before it, `<<<--- text` after.

        The closing line is written however the body ends -- ending
        `: raised <Error>` when it raises -- so a section that opened always
        says where it closed. Unlike `subtree`, the lines are ordinary
        *level* lines, under the view's name, and nest no deeper.
        """
        with log_section(self, text, level):
            yield self

    def skip_subtree(self, at, why: str):
        """The TREE banner of a subtree *at* not built, and *why*, where its `subtree` banners would be."""
        self._banner_('xxx', f"SKIPPING SUBTREE at {at}: {why}")

    @staticmethod
    def depth() -> int:
        """How many subtrees deep this thread's build is: 0 outside any `subtree`."""
        return getattr(_THREAD_DATALOGS, 'depth', 0)

    @staticmethod
    def worker() -> str:
        """The name this thread's lines lead with: the one a carried Datalog gave it, else its own.

        Its own is `main` in the main thread of a process no dbx executor
        started; in another process, the name a carried Datalog gave that
        process, its number -- the `<i>` of an executor's `p<i>` -- else the
        process's name, else its pid; and in a thread other than its process's
        main one, that, `:` the thread's name.
        """
        worker = getattr(_THREAD_DATALOGS, 'worker', None)
        if worker is not None:
            return worker
        pid = os.getpid()
        proc = _PROCESS_WORKERS.get(pid)
        if proc is None:
            proc = 'main' if multiprocessing.parent_process() is None else Datalog._process_label_()
        thread = threading.current_thread()
        return proc if thread is threading.main_thread() else f"{proc}:{thread.name}"

    # 4. Helpers -----------------------------------------------------------

    @staticmethod
    def _carry_() -> 'Datalog':
        """The scope open here, the nesting and the worker, as a Datalog to enter around work sent to another worker.

        Its levels and selection are the scope's, innermost first, as they
        stand now; entering it in a worker opens them there, and sets the
        worker's depth to this one's and its name to this one's, `:` the
        worker's own -- until it exits.
        """
        carried = Datalog()
        for scope in Datalog._scopes_():
            carried._levels.update(scope._levels)
            if scope._selection is not None:
                carried._selection = scope._selection
        carried._carried = (Datalog.depth(), Datalog.worker(), os.getpid(), threading.get_ident())
        return carried

    @staticmethod
    def _worker_under_(worker, pid, ident) -> str:
        """This thread's name under *worker*, which dispatched to it from process *pid*, thread *ident*."""
        if os.getpid() != pid:
            name = f"{worker}:{Datalog._process_label_()}"
            thread = threading.current_thread()
            if thread is threading.main_thread():
                _PROCESS_WORKERS.setdefault(os.getpid(), name)
                return name
            return f"{name}:{thread.name}"
        if threading.get_ident() != ident:
            return f"{worker}:{threading.current_thread().name}"
        return worker

    @staticmethod
    def _process_label_() -> str:
        """This process's number in the log: *i* for the worker an executor named `p<i>`, its pid for one nobody named.

        Bare, as a thread is `t<i>`: `main:12` is the command's process 12, `main:t0` its thread 0.
        """
        name = multiprocessing.current_process().name
        if name == 'MainProcess':
            return str(os.getpid())
        return name[1:] if name[:1] == 'p' and name[1:].isdigit() else name

    @staticmethod
    def _scopes_() -> list:
        """The Datalogs open for this thread, outermost first: the main thread's, then its own."""
        scopes = list(_PROCESS_DATALOGS)
        if threading.current_thread() is not threading.main_thread():
            scopes += getattr(_THREAD_DATALOGS, 'stack', [])
        return scopes

    @staticmethod
    def _stack_() -> list:
        """The stack a `with` opened in THIS thread goes on: the process's in the main thread, else the thread's own."""
        if threading.current_thread() is threading.main_thread():
            return _PROCESS_DATALOGS
        return Datalog._thread_list_('stack')

    @staticmethod
    def _thread_list_(attr) -> list:
        lst = getattr(_THREAD_DATALOGS, attr, None)
        if lst is None:
            lst = []
            setattr(_THREAD_DATALOGS, attr, lst)
        return lst

    def _selection_names_(self):
        if self._selection is not None:
            return self._selection
        for scope in reversed(self._scopes_()):
            if scope._selection is not None:
                return scope._selection
        return self._selection_list_(_env_.DBX_LOG_SELECTION)

    @staticmethod
    def _selection_list_(selection):
        """*selection* as a list of names; None when it names none."""
        if isinstance(selection, str):
            selection = [s.strip() for s in selection.split(',')]
        return list(selection) if selection else None

    @staticmethod
    def _env_(key):
        val = getattr(_env_, key)
        return None if val is None else Datalog._parse_env_(val)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _parse_env_(val):
        try:
            return __eval__(val)
        except (NameError, SyntaxError):
            return val

    def _lead_(self) -> str:
        """What a line leads with: the worker, dashed out to `WORKER_WIDTH`, and the time -- the same width on every line of one worker."""
        lead = f"{(Datalog.worker() + ':').ljust(self.WORKER_WIDTH + 1, '-')} "
        if self.datetime:
            lead += f"{datetime.datetime.now().isoformat(timespec='microseconds')}: "
        return lead

    def _print_(self, level, msg):
        if level != 'ERROR' and not self.ist(level.lower()):
            return
        tag = "" if self.name is None else f"{self.name}: "
        self._write_(f"{self._lead_()}{level}: {tag}{msg}")

    def _banner_(self, marker, text):
        if not self.ist('tree'):
            return
        self._write_(f"{self._lead_()}{'------' * (Datalog.depth() + 2)}{marker}--- {text}")

    @staticmethod
    def _write_(line):
        # One write, newline included: print() writes the line and its end
        # separately, and another worker thread's line can land between them.
        sys.stdout.write(f"{line}\n")

    def _fmt_(self, msg, args):
        """Format message stdlib-style: msg % args when args are provided."""
        if args:
            try:
                return msg % args
            except (TypeError, ValueError):
                return f"{msg} {args}"
        return msg


def write_exec_journal(s: str,
                       datalake: str | None = None,
                       storage_options: dict | None = None,
                       *,
                       comment: str | None = None,
                       session: str | None = None,
                       buildjournal_entries=None,
                       output_captures=None,
                       dt: str | None = None,
                       end_dt: str | None = None,
                       success: bool | None = None,
                       exception: str | None = None,
                       traceback: str | None = None) -> dict:
    """Record an exec expression string in the <datalake>/.exec/.journal/ journal.

    `exec` holds *s* VERBATIM -- the string as it was typed, comment and all,
    so that a journal row can be re-run as it stands. `comment` holds the
    trailing `#` comment on its own, because that is the half that says what
    the command was *for*, and reading it out of the expression again at every
    query is work the journal can do once. Pass *comment* to override what
    `exec_comment` reads off *s*.

    `session` is the `BuildJournal` session the command ran under, and
    `buildjournal_entries` the build journal entries it wrote -- the keys from
    this row to what the command did. `output_captures` are the paths of
    its `OutputCapture`\\ s, the master first: empty for a command that
    captured nothing. *dt* is when the command started --
    `datetime` and `exec:start:datetime` -- and *end_dt* when it finished,
    `exec:end:datetime`: `exec` records the row once it is over.

    `cluster` and `run` are the cluster and the run (a Job) the command ran
    as, from `DBX_CLUSTER` and `DBX_RUN`, which a run's Job sets; None run
    anywhere else. They tell a run's row from the submitting command's when
    both are under one session in one datalake.

    `success` is whether the command returned rather than raised; for one
    that raised, `exception` is what it raised, as `'<Type>: <message>'`,
    and `traceback` where, as Python prints it. Both are None for a command
    that succeeded. Returns the row as written.
    """
    exec_dir = ExecJournal.dirpath(datalake)
    # DBX_STORAGE_OPTIONS by default, as the build journal's: an ssh datalake may be reachable only through them.
    if storage_options is None:
        storage_options = default_storage_options()
    fs, _ = fsspec.url_to_fs(exec_dir, **storage_options)
    try:
        fs.makedirs(exec_dir, exist_ok=True)
    except Exception:
        pass
    id = str(uuid.uuid4())
    file_path = os.path.join(exec_dir, f"exec_{id}.parquet")
    dt = dt or datetime.datetime.now().isoformat().replace(' ', '-').replace(':', '-')
    entry_data = {
        'exec': str(s),
        'datetime': dt,
        'exec:start:datetime': dt,
        'exec:end:datetime': end_dt,
        'success': success,
        'exception': exception,
        'traceback': traceback,
        'id': id,
        'session': session,
        'cluster': _env_.DBX_CLUSTER,
        'run': _env_.DBX_RUN,
        'buildjournal_entries': list(buildjournal_entries or []),
        'output_captures': list(output_captures or []),
        'comment': comment if comment is not None else exec_comment(s),
    }
    df = pd.DataFrame([entry_data])
    # Shared with every other writer, exclusive of a compaction (`ExecJournal._lock_`).
    with ExecJournal._lock_(fs_full_path(fs, fs._strip_protocol(exec_dir)), 'shared'), fs.open(file_path, 'wb') as f:
        df.to_parquet(f)
    return entry_data


def _is_glob_(p: str) -> bool:
    """A filter value is a shell-style glob when it has a wildcard and nothing only a regex would use.

    `'*a6*'` (a6 anywhere) and `'a6*'` (a6 at the start) are globs;
    `'^a6'` and `'a6.*'` are regexes. Deciding it is what keeps `'a6*'`
    meaning what it looks like: read as a regex as well, it would also match
    any 'a' at all.
    """
    return any(ch in p for ch in '*?') and not any(ch in p for ch in '^$\\.+()|{}')


def _match_single_journal_val_(x, p) -> bool:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return False
    if isinstance(p, str) and _is_glob_(p):
        # Anchored, as a glob is: the whole value, not a part of it.
        return fnmatch.fnmatchcase(str(x), p)
    if isinstance(p, str):
        x_str = str(x)
        if p in x_str:
            return True
        if '=' in p:
            k_sub, v_sub = p.split('=', 1)
            k_sub, v_sub = k_sub.strip(), v_sub.strip().strip("'\"")
            pattern_re = rf"['\"]?{re.escape(k_sub)}['\"]?\s*[:=]\s*['\"]?[^,;)\n]*?{re.escape(v_sub)}"
            if re.search(pattern_re, x_str):
                return True
        elif ':' in p:
            k_sub, v_sub = p.split(':', 1)
            k_sub, v_sub = k_sub.strip(), v_sub.strip().strip("'\"")
            pattern_re = rf"['\"]?{re.escape(k_sub)}['\"]?\s*[:=]\s*['\"]?[^,;)\n]*?{re.escape(v_sub)}"
            if re.search(pattern_re, x_str):
                return True
        try:
            if re.search(p, x_str):
                return True
        except re.error:
            pass
        return False
    elif isinstance(p, re.Pattern):
        return bool(p.search(str(x)))
    elif callable(p):
        return bool(p(x))
    else:
        if x == p:
            return True
        return str(p) in str(x)


def _match_journal_filter_(x, spec) -> bool:
    if isinstance(spec, tuple):
        # ANDed
        return all(_match_single_journal_val_(x, p) for p in spec)
    elif isinstance(spec, list):
        # ORed
        return any(_match_journal_filter_(x, item) for item in spec)
    else:
        return _match_single_journal_val_(x, spec)


def _journal_datetimes_(series: pd.Series) -> pd.Series:
    """Coerce a journal `datetime` column to real datetimes.

    A build journal arrives already parsed -- `BuildJournalFrame` does it on the way
    in -- and is handed back untouched. The exec journal does not: it reaches a
    filter holding the raw `JOURNAL_DATETIME_FORMAT` strings, which pandas
    cannot parse unaided.

    Anything the exact format misses is parsed again rather than left as NaT,
    because a filter that quietly drops the rows it could not read is worse
    than one that reads them: `isoformat()` omits `.%f` on a whole second,
    and a frame may carry a timestamp that came from somewhere other than dbx.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    parsed = pd.Series(pd.NaT, index=series.index, dtype='datetime64[ns]')
    todo = series.notna()
    for fmt in (JOURNAL_DATETIME_FORMAT, JOURNAL_DATETIME_FORMAT.removesuffix('.%f'), None):
        if not todo.any():
            break
        parsed[todo] = pd.to_datetime(series[todo], format=fmt, errors='coerce')
        todo &= parsed.isna()
    return parsed


def _journal_datetime_value_(v):
    """Parse one datetime a caller filtered by, dbx's own format first."""
    if isinstance(v, str):
        try:
            return datetime.datetime.strptime(v, JOURNAL_DATETIME_FORMAT)
        except ValueError:
            return pd.to_datetime(v)
    return v


def _journal_date_value_(v) -> datetime.date:
    """Parse one date a caller filtered by. A datetime is truncated to its date."""
    if isinstance(v, datetime.datetime):
        return v.date()
    if isinstance(v, datetime.date):
        return v
    return pd.Timestamp(_journal_datetime_value_(v)).date()


def _journal_date_mask_(dt_series: pd.Series, v) -> pd.Series:
    """Rows of *dt_series* falling on date *v*, or on any date in a list of them."""
    if isinstance(v, (list, tuple)):
        return dt_series.dt.date.isin([_journal_date_value_(x) for x in v])
    return dt_series.dt.date == _journal_date_value_(v)


def filter_journal_frame(df: pd.DataFrame, **filter_kwargs) -> pd.DataFrame:
    """Filter a journal DataFrame by column matching, substring/pattern matching anywhere in the string, and date/datetime.

    A few keys name another column: `var` is `spec` (`var='name=x'`, the VAR field `name`), `entry_code` is `id`,
    `subhash` is `code`, and `date` matches the day of `datetime`. A key ending in `~` keeps the rows that do NOT
    match: `**{'tag~': 'sc_qa'}`, `tag~=sc_qa` in a filter string; where its column is missing, it drops none.
    """
    if df is None or df.empty or not filter_kwargs:
        return df

    for k, v in filter_kwargs.items():
        negated = k.endswith('~')
        k = k[:-1].strip() if negated else k
        if k not in df.columns:
            if k == 'entry_code' and 'id' in df.columns:
                k = 'id'
            elif k == 'subhash' and 'code' in df.columns:
                k = 'code'
            elif k == 'var' and 'spec' in df.columns:  # the spec is the VAR's fields: var=name=x matches its name
                k = 'spec'
            elif k == 'date' and 'datetime' in df.columns:
                pass
            elif negated:
                continue
            else:
                return df.iloc[0:0].reset_index(drop=True)

        if k == 'date':
            mask = _journal_date_mask_(_journal_datetimes_(df['datetime']), v)
        elif k == 'datetime':
            dt_series = _journal_datetimes_(df[k])
            if isinstance(v, (list, tuple)):
                mask = dt_series.isin([_journal_datetime_value_(x) for x in v])
            else:
                mask = dt_series == _journal_datetime_value_(v)
        else:
            mask = df[k].apply(lambda x: _match_journal_filter_(x, v)).astype(bool)
        df = df[~mask if negated else mask]

    df = df.reset_index(drop=True)
    return df


# The events a build journal entry holds when the command that wrote it
# CONSTRUCTED the datablock: built it, made it readable by redirection, copied
# its data in, updated it, touched it, or noted it (`Datablock.note`, whose
# event is 'note' unless told otherwise; `update` and `touch` are notes too). Anchored, because a filter string is a pattern and a bare
# 'UNSAFE_redirect' would also match a stack's 'UNSAFE_redirect_datablocks:end'.
# A datablock instance rewrites its one entry file, so a build that failed ends
# at 'build:exception', and one that never finished at 'build:start': neither
# is here.
CONSTRUCTED_EVENTS = ['^build:end$', '^UNSAFE_redirect$', '^UNSAFE_copy_from:END$', '^update$', '^touch$', '^note$']


def _constructed_(frame, anchor, filters):
    """The rows of a BuildJournalFrame *filters* select: one anchor's, or `{anchor: rows}`."""
    filters = dict(filters)
    filters.setdefault('event', CONSTRUCTED_EVENTS)
    if filters['event'] is None:
        del filters['event']
    storage_options = getattr(frame, 'storage_options', None)
    df = filter_journal_frame(pd.DataFrame(frame), **filters) if len(frame) else pd.DataFrame(frame)

    def of(a):
        rows = df[df['anchor'] == a] if 'anchor' in df.columns else df.iloc[0:0]
        return BuildJournalFrame(rows.reset_index(drop=True), storage_options=storage_options)

    if anchor is not None:
        return of(anchor)
    present = df['anchor'].dropna().unique() if 'anchor' in df.columns else []
    return {a: of(a) for a in sorted(present)}


def _anchors_(frame) -> list:
    return sorted(frame['anchor'].dropna().unique()) if 'anchor' in getattr(frame, 'columns', ()) else []


def _shell_double_quoted_(text: str) -> str:
    """*text* escaped for the inside of a bash double-quoted string: \\, ", $ and `."""
    for ch in ('\\', '"', '$', '`'):
        text = text.replace(ch, '\\' + ch)
    return text


class ExecJournalEntry(pd.Series):
    """One `dbx.exec` command, as the exec journal recorded it.

    The counterpart of `BuildJournalEntry` for the exec journal: its columns
    are `EXEC_JOURNAL_COLUMNS`, from `datetime` and `exec` to `comment`
    and `success`; `dataentries` and `buildjournal`
    follow the command's session to the build journal entries written under
    it -- through the session's index, in every process that wrote one, and
    `buildjournal_entries` for a row from before the index.
    """
    # Carried by pandas across operations that rebuild the object -- see
    # `BuildJournalEntry._metadata`. *datalake* is the one the exec journal was
    # read from, where the command's session index is.
    _metadata = ['storage_options', 'datalake']

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self,
                 series: pd.Series,
                 *,
                 storage_options: dict | None = None,
                 datalake: str | None = None):
        super().__init__(series)
        self.storage_options = storage_options or {}
        self.datalake = datalake

    # 2. Declared API ------------------------------------------------------

    def dataentries(self,
                    anchor=None,
                    *,
                    datalake=None,
                    storage_options=None,
                    log=None,
                    n_workers: int | None = None,
                    unnormalized: bool = False,
                    **filter_kwargs) -> list:
        """The `BuildJournalEntry` of every build journal entry this command wrote, in the order written.

        Narrowed as `buildjournal` narrows them.
        """
        frame = self.buildjournal(anchor, datalake=datalake, storage_options=storage_options, log=log,
                                 n_workers=n_workers, index=None, unnormalized=unnormalized,
                                 **filter_kwargs)
        return [frame.get(i, dropna=True) for i in range(len(frame))]

    def buildjournal(self,
                     anchor=None,
                     loc=None,
                     *,
                     iloc=None,
                     datalake=None,
                     storage_options=None,
                     log=None,
                     n_workers: int | None = None,
                     index: 'str | None' = ...,
                     unnormalized: bool = False,
                     **filter_kwargs):
        """The build journal entries this command wrote, as one `BuildJournalFrame`.

        Takes what `buildjournal` takes, and means the same by it, over
        this command's entries instead of an anchor's whole journal: one row
        per entry, in the order written. *anchor* -- a Datablock class, an
        anchor string or a datablock -- keeps that anchor's entries, and None all
        of them. *filter_kwargs* are build journal filters; *loc* / *iloc*
        answer with the one `BuildJournalEntry`; *index* defaults to `'id'`,
        as there. *datalake* is where the command's
        session index is read -- the datalake its exec journal was read from,
        unless given.
        """
        lake = datalake or self.datalake
        return _written_buildjournal_(
            ExecJournalEntry._written_refs_(self, lake, self.storage_options),
            anchor, loc, iloc, storage_options=self.storage_options if storage_options is None else storage_options,
            log=log, n_workers=n_workers, index=index, unnormalized=unnormalized, filters=filter_kwargs,
            read_from=lake)

    def anchors(self) -> list:
        """Every anchor this command wrote a build journal entry for, sorted."""
        return _anchors_(self.buildjournal(index=None))

    def constructed(self, anchor: str | None = None, **filters):
        """The build journal entries of what this command CONSTRUCTED.

        *anchor* given: that anchor's entries, as a `BuildJournalFrame`. Not
        given: `{anchor: BuildJournalFrame}` for every anchor with any.

        *filters* are `BuildJournalFrame` filters. `event` defaults to
        `CONSTRUCTED_EVENTS` -- a datablock built, redirected, copied in, updated, touched, or noted -- and
        applies alongside any other filter unless given itself;
        `event=None` drops it. A datablock the command found already built was
        not constructed by it, and wrote no entry: it is not here.
        """
        return _constructed_(self.buildjournal(index=None), anchor, filters)

    def rerun(self, **kwargs):
        """Execute this command's `exec` string again, through `dbx.exec`, and return its value.

        A new command, recorded as one: its own exec-journal row, session and
        `written_entries`. It runs against the code as it is NOW -- nothing
        here checks out the revision the original ran under. *kwargs* bind
        names for the statements, as `dbx.exec`'s own do.

        Prints the command first, as the shell line that would run it --
        `dbx.pprint "..."` -- so what is being re-run is on screen, and can be
        pasted.
        """
        print(f'dbx.pprint "{_shell_double_quoted_(self["exec"])}"', flush=True)
        return exec(self['exec'], **kwargs)

    def output(self,
               idx: int | None = None,
               *,
               basename: str | None = None,
               storage_options: dict | None = None) -> None:
        """Print one of this command's captured outputs to stdout: `output_captures[idx]`, or the one *basename* names.

        *idx* defaults to 0, the master capture -- the process that ran the
        command. *basename* is a regular expression matched at the START of
        each capture's file name, so a plain prefix is one too: `'master'`,
        `'worker-node3'`, `'worker-.*-4242-'`. It is matched against every
        capture the command's session holds, not only those the row lists --
        a worker that was killed never sent its path home, but its capture is
        there -- and exactly one must match.
        """
        if idx is not None and basename is not None:
            raise ValueError("Specify at most one of 'idx' and 'basename', not both.")
        storage_options = (storage_options if storage_options is not None
                           else self.storage_options or default_storage_options())
        # Each where the row was read from: the path recorded is the writer's, which, read from
        # elsewhere -- by URL, from another cluster -- names another file, or none.
        listed = [ExecJournalEntry._read_here_(self, p) for p in ExecJournalEntry._output_captures_(self)]
        if basename is None:
            idx = 0 if idx is None else idx
            if not listed:
                raise LookupError(f"Command {self.get('id')!r} captured no output: run it with capture_output=True, "
                                  f"or --capture-output")
            try:
                path = listed[idx]
            except IndexError:
                raise IndexError(f"output_captures has {len(listed)} captures; there is no {idx}") from None
        else:
            # By file name, the listed spelling first: a capture's name is
            # unique in its session, and a glob spells its path its own way.
            candidates = {}
            for p in listed + ExecJournalEntry._session_captures_(self, storage_options):
                candidates.setdefault(os.path.basename(p), p)
            matches = [p for name, p in candidates.items() if re.match(basename, name)]
            if len(matches) != 1:
                names = [os.path.basename(p) for p in matches] or list(candidates)
                raise LookupError(f"basename={basename!r} matches {len(matches)} captures, not 1: "
                                  f"{'these' if matches else 'there are'}: {names}")
            path = matches[0]
        fs, _ = fsspec.url_to_fs(path, **storage_options)
        with fs.open(path, 'r') as f:
            sys.stdout.write(f.read())
        sys.stdout.flush()

    # 4. Helpers -----------------------------------------------------------

    @staticmethod
    def _output_captures_(row) -> list:
        """*row*'s `output_captures`, as a list: empty for a command that captured nothing, or one from before the column."""
        listed = row.get('output_captures')
        if listed is None or (isinstance(listed, float) and pd.isna(listed)):
            return []
        return [str(p) for p in listed]

    @staticmethod
    def _read_here_(row, path: str) -> str:
        """*path*, a capture of *row*'s session, in the datalake *row* was read from: its session's `output/`, by name."""
        session, datalake = row.get('session'), row.datalake or default_datalake() or './dbx'
        if not isinstance(session, str) or not session:
            return path
        return os.path.join(OutputCapture.dirpath(datalake, session), os.path.basename(path))

    @staticmethod
    def _session_captures_(row, storage_options) -> list:
        """Every capture under *row*'s session, sorted: what a worker wrote whether or not it returned."""
        session, datalake = row.get('session'), row.datalake or default_datalake() or './dbx'
        if not isinstance(session, str) or not session:
            return []
        dirpath = OutputCapture.dirpath(datalake, session)
        fs, _ = fsspec.url_to_fs(dirpath, **storage_options)
        try:
            return sorted(fs_full_path(fs, p) for p in fs.glob(os.path.join(dirpath, '*.log')))
        except FileNotFoundError:
            return []

    @staticmethod
    def _written_refs_(row, datalake, storage_options) -> list:
        """The entries of *row*'s command, for `BuildJournal.read_refs`: its session's index, then any `buildjournal_entries` it lacks.

        A row shares its session -- and so these -- with an exec nested in
        it, or run in a process it started. A row from before the index has
        only `buildjournal_entries`; one from before that column, neither.
        One from before entries were referenced by `id` names their paths: a
        path whose file is gone -- compacted since -- is its datablock's entries
        under this session (`_legacy_ref_`).
        """
        listed = row.get('buildjournal_entries')
        if listed is None or (isinstance(listed, float) and pd.isna(listed)):
            listed = []
        session = row.get('session')
        indexed = []
        if isinstance(session, str) and session:
            indexed = BuildJournal.session_entries(session, datalake=datalake,
                                                  storage_options=storage_options or None)
        seen = set(indexed)
        refs = indexed + [str(p) for p in listed if str(p) not in seen]
        return list(dict.fromkeys(ExecJournalEntry._legacy_ref_(r, session, storage_options) for r in refs))

    @staticmethod
    def _legacy_ref_(ref: str, session, storage_options) -> str:
        """*ref* as it is, unless it is a path whose file is gone: then its datablock's entries under *session*.

        The path says the datablock: `<datalake>/<anchor>/.../.journal/<fqcn>/journal/<hash>/<file>`,
        the anchor being the datablock's class, `<fqcn>`.
        """
        if ref.lstrip().startswith('{'):
            return ref
        fs, _ = fsspec.url_to_fs(ref, **(storage_options or default_storage_options()))
        if fs.exists(ref):
            return ref
        head, sep, tail = ref.partition('/.journal/')
        parts = tail.split('/')
        if not sep or len(parts) < 4 or parts[1] != 'journal':
            return ref
        fqcn, hash = parts[0], parts[2]
        datalake, found, _ = head.partition(f'/{fqcn}/') if f'/{fqcn}/' in head else head.rpartition(f'/{fqcn}')
        if not found:
            return ref
        return json.dumps({'anchor': fqcn, 'hash': hash, 'session': session, 'datalake': datalake}, sort_keys=True)


class ExecJournalFrame(pd.DataFrame):
    """The exec journal: one `dbx.exec` command per row, newest first.

    The counterpart of `BuildJournalFrame`. `get` answers with an
    `ExecJournalEntry`, and `dataentries` with the build journal entries
    of every command in the frame -- so a filter narrows to the commands and
    `.dataentries()` goes on to what they wrote:

        dbx.journal(comment='nightly').dataentries()

    It DISPLAYS compactly, and holds everything: an id or session is shown as
    its first 8 characters, a timestamp to the second, a list of paths as how
    many there are; `id` is not repeated beside the index, nor
    `exec:start:datetime` beside an equal `datetime`, and `traceback` --
    whose last line is `exception` -- is left out. It takes the terminal's
    width, however narrow `display.width` is. `show` prints it wider,
    or as it is. A short id is enough to `get` a row by.

    A frame pandas derives from this one -- a column selection, a slice, a
    sort -- is an `ExecJournalFrame` too, with this one's datalake.
    """
    _metadata = ['storage_options', 'datalake']

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self,
                 df: pd.DataFrame | None = None,
                 *,
                 storage_options: dict | None = None,
                 datalake: str | None = None):
        super().__init__(pd.DataFrame() if df is None else df)
        self.storage_options = storage_options or {}
        self.datalake = datalake

    def __call__(self, entry):
        return self.get(entry, dropna=True)

    def __repr__(self):
        with pd.option_context(*self._display_options_()):
            return repr(self._display_frame_(self))

    def _repr_html_(self):
        with pd.option_context(*self._display_options_()):
            return self._display_frame_(self)._repr_html_()

    @property
    def _constructor(self):
        return self._derived_

    # 2. Declared API ------------------------------------------------------

    def show(self,
             *,
             width: int | None = None,
             max_colwidth: int | None = None,
             max_rows: int | None = None,
             full: bool = False) -> None:
        """Print this frame: compactly, as its repr does, or *full* -- every column, every value as it is.

        *width* (default: the terminal's) is how wide a line may be before
        pandas wraps the columns onto another block of lines; *max_colwidth* (default:
        pandas' `display.max_colwidth`) truncates a long value, the `exec`
        string above all; *max_rows* (default: pandas') how many rows before it
        elides the middle, and 0 for every row.
        """
        frame = pd.DataFrame(self) if full else self._display_frame_(self)
        options = list(self._display_options_(width))
        if max_colwidth is not None:
            options += ['display.max_colwidth', max_colwidth]
        if max_rows is not None:
            options += ['display.max_rows', max_rows or None]
        with pd.option_context(*options):
            print(frame)

    def get(self, entry, *, dropna: bool = False) -> ExecJournalEntry:
        """The command at LABEL *entry* (`.loc`). As `BuildJournalFrame.get`.

        Where the index is `id`, a label is also any prefix of one that no
        other id shares -- the short id the frame displays, `…` and all.
        """
        row = self.loc[_index_label_(self.index, entry)]
        if dropna:
            row = row.dropna()
        return ExecJournalEntry(row, storage_options=self.storage_options, datalake=self.datalake)

    def dataentries(self,
                    anchor=None,
                    *,
                    datalake=None,
                    storage_options=None,
                    log=None,
                    n_workers: int | None = None,
                    unnormalized: bool = False,
                    **filter_kwargs) -> list:
        """The build journal entries every command here wrote: row by row, each in the order written.

        Narrowed as `buildjournal` narrows them.
        """
        frame = self.buildjournal(anchor, datalake=datalake, storage_options=storage_options, log=log,
                                 n_workers=n_workers, index=None, unnormalized=unnormalized,
                                 **filter_kwargs)
        return [frame.get(i, dropna=True) for i in range(len(frame))]

    def buildjournal(self,
                     anchor=None,
                     loc=None,
                     *,
                     iloc=None,
                     datalake=None,
                     storage_options=None,
                     log=None,
                     n_workers: int | None = None,
                     index: 'str | None' = ...,
                     unnormalized: bool = False,
                     **filter_kwargs):
        """What `dataentries` reads, as one `BuildJournalFrame`. Takes what `ExecJournalEntry.buildjournal` takes."""
        lake = datalake or self.datalake
        return _written_buildjournal_(
            self._written_refs_(lake),
            anchor, loc, iloc, storage_options=self.storage_options if storage_options is None else storage_options,
            log=log, n_workers=n_workers, index=index, unnormalized=unnormalized, filters=filter_kwargs,
            read_from=lake)

    def anchors(self) -> list:
        """Every anchor the commands here wrote a build journal entry for, sorted."""
        return _anchors_(self.buildjournal(index=None))

    def constructed(self, anchor: str | None = None, **filters):
        """As `ExecJournalEntry.constructed`, over every command here."""
        return _constructed_(self.buildjournal(index=None), anchor, filters)

    # 4. Helpers -----------------------------------------------------------

    @classmethod
    def _derived_(cls, *args, **kwargs) -> 'ExecJournalFrame':
        """A frame pandas made out of one of these -- wrapped, as `__init__` would not take its arguments."""
        return _derived_frame_(cls, {'storage_options': {}, 'datalake': None}, args, kwargs)

    @staticmethod
    def _display_options_(width: int | None = None) -> tuple:
        """pandas options for a display: the terminal's width at least, and every column, wrapped rather than elided."""
        if width is None:
            width = max(pd.get_option('display.width') or 0, shutil.get_terminal_size().columns)
        return ('display.width', width, 'display.max_columns', None)

    @staticmethod
    def _display_frame_(frame) -> pd.DataFrame:
        """What a display of *frame* shows: see the class docstring. A plain DataFrame, and never the data itself."""
        df = pd.DataFrame(frame).copy()

        def short(v):
            return f"{v[:8]}…" if isinstance(v, str) and len(v) > 9 else v

        def to_the_second(v):
            if isinstance(v, str):
                return v.split('.')[0]
            if isinstance(v, datetime.datetime):
                return v.strftime('%Y-%m-%dT%H-%M-%S')
            return v

        def count(v):
            return f"[{len(v)}]" if isinstance(v, (list, tuple, np.ndarray)) else v

        if df.index.name == 'id':
            if 'id' in df.columns and (df['id'].astype(object).values == df.index.values).all():
                df = df.drop(columns=['id'])
            df.index = pd.Index([short(v) for v in df.index], name='id')
        for c in ('id', 'session'):
            if c in df.columns:
                df[c] = df[c].map(short)
        if 'exec:start:datetime' in df.columns and 'datetime' in df.columns and \
                (df['exec:start:datetime'].astype(object).values == df['datetime'].astype(object).values).all():
            df = df.drop(columns=['exec:start:datetime'])
        for c in ('datetime', 'exec:start:datetime', 'exec:end:datetime'):
            if c in df.columns:
                df[c] = df[c].map(to_the_second)
        for c in ('buildjournal_entries', 'output_captures'):
            if c in df.columns:
                df[c] = df[c].map(count)
        return df.drop(columns=['traceback'], errors='ignore')

    def _written_refs_(self, datalake=None) -> list:
        """Every row's, in row order: once each, since rows that share a session share them."""
        refs = {}
        for _, row in self.iterrows():
            for r in ExecJournalEntry._written_refs_(row, datalake or self.datalake, self.storage_options):
                refs.setdefault(r, None)
        return list(refs)


def _index_label_(index, entry):
    """*entry* as a label of a journal frame's *index*: itself, or the one label it is a PREFIX of.

    What `loc=` means to `buildjournal`, `execjournal` and a datablock's
    `buildjournal()`, and a label to `BuildJournalFrame.get` and
    `ExecJournalFrame.get`: an id is long, and its first few characters -- the
    8 an `ExecJournalFrame` displays, `…` and all -- are enough when no other
    label starts with them. A label that is not a string, as in a numbered
    frame, is only ever itself. Raises KeyError unless exactly one label matches.
    """
    if not isinstance(entry, str) or entry in index:
        return entry
    prefix = entry.rstrip('…')
    matches = list(dict.fromkeys(l for l in index if isinstance(l, str) and l.startswith(prefix)))
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"{entry!r} is not a label, nor a prefix of exactly one: it is of {len(matches)}"
                   + (f": {[m[:12] + '…' for m in matches[:5]]}" if matches else ""))


def _derived_frame_(cls, defaults, args, kwargs):
    """A *cls* frame out of what pandas hands a `_constructor`, bypassing *cls*'s own `__init__`.

    A journal frame's `__init__` takes a frame that is still to be read into
    one -- normalized, filtered, indexed -- and a frame pandas derives from it
    already has been: run again, `normalize_journal_frame` would add `type`
    and `signature` columns to a selection that left them out, and copy the
    whole of it to do so. *defaults* are the `_metadata` attributes until
    pandas copies the originating frame's over (`__finalize__`).
    """
    obj = cls.__new__(cls)
    pd.DataFrame.__init__(obj, *args, **kwargs)
    for name, value in defaults.items():
        setattr(obj, name, value)
    return obj


def _written_buildjournal_(refs,
                           anchor,
                           loc,
                           iloc,
                           *,
                           storage_options,
                           log,
                           n_workers,
                           index,
                           unnormalized,
                           filters,
                           read_from=None):
    """The build journal entries *refs* name (`BuildJournal.read_refs`), narrowed and indexed as `buildjournal` would be.

    *read_from* is the datalake *refs* were read from, as `read_refs` takes it.

    *anchor* is matched exactly, as `buildjournal` reads exactly one
    anchor's journal -- not as a filter pattern, where `'a.B'` would also
    keep `'a.BC'`.
    """
    if loc is not None and iloc is not None:
        raise ValueError("Specify at most one of 'loc' and 'iloc', not both.")
    if anchor is not None:
        name = _anchor_of_(anchor)
        filters = {'anchor': lambda a: a == name, **filters}
    frame = BuildJournal.read_refs(refs, storage_options=storage_options or None, log=log,
                                  n_workers=n_workers, index=index, unnormalized=unnormalized,
                                  read_from=read_from, **filters)
    if loc is not None:
        return frame.get(loc, dropna=True)
    if iloc is not None:
        return BuildJournalEntry(frame.iloc[iloc].dropna(), storage_options=frame.storage_options)
    return frame


# The exec journal's columns in the order a frame shows them: when, then the
# command, then what it did; what it was FOR and whether it succeeded last,
# where a glance down the right-hand edge finds them.
EXEC_JOURNAL_COLUMNS = ['datetime', 'exec', 'exec:start:datetime', 'exec:end:datetime',
                        'exception', 'traceback',
                        'id', 'session', 'cluster', 'run', 'buildjournal_entries', 'output_captures', 'comment',
                        'success']

# The columns that stay at the right-hand edge, after any the list does not name.
_EXEC_JOURNAL_TAIL_ = ('comment', 'success')


# What exec-journal rows called `buildjournal_entries` before: read under that name.
_EXEC_JOURNAL_ENTRIES_OLD_NAMES_ = ('written_entries', 'datajournal_entries')


def _exec_journal_columns_(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy column names resolved, and the columns in `EXEC_JOURNAL_COLUMNS` order.

    Any column it does not name goes after the ones it does, and before
    `comment` and `success`. The order is set here rather than taken from the files,
    because a journal read in any order concatenates rows from before a
    column existed with rows after, and pandas puts a new column last.
    """
    # Its names before `buildjournal_entries` -- `written_entries` for a day,
    # then `datajournal_entries` -- taken per row, so a journal holding rows
    # of every kind loses none.
    for old in _EXEC_JOURNAL_ENTRIES_OLD_NAMES_:
        if old not in df.columns:
            continue
        if 'buildjournal_entries' in df.columns:
            df['buildjournal_entries'] = df['buildjournal_entries'].combine_first(df[old])
        else:
            df = df.rename(columns={old: 'buildjournal_entries'})
        df = df.drop(columns=[old], errors='ignore')
    known = [c for c in EXEC_JOURNAL_COLUMNS if c in df.columns and c not in _EXEC_JOURNAL_TAIL_]
    other = [c for c in df.columns if c not in EXEC_JOURNAL_COLUMNS]
    return df[known + other + [c for c in _EXEC_JOURNAL_TAIL_ if c in df.columns]]


def read_exec_journal(datalake: str | None = None,
                      loc: int | None = None,
                      *,
                      iloc: int | None = None,
                      filter: dict | None = None,
                      storage_options: dict | None = None,
                      log: Datalog | None = None,
                      n_workers: int = 8,
                      index: str | None = None,
                      **filter_kwargs):
    """Read recorded dbx.exec() entries from the <datalake>/.exec/.journal/ journal.

    Returns an `ExecJournalFrame`, or the one `ExecJournalEntry` at *loc* or *iloc*.
    """
    if loc is not None and iloc is not None:
        raise ValueError("Specify at most one of 'loc' and 'iloc', not both.")
    if n_workers is None:
        n_workers = 8

    dbx_url = datalake or default_datalake() or './dbx'
    exec_dir = ExecJournal.dirpath(dbx_url)
    # DBX_STORAGE_OPTIONS by default, as the build journal's: an ssh datalake may be reachable only through them.
    if storage_options is None:
        storage_options = default_storage_options()
    fs, _ = fsspec.url_to_fs(exec_dir, **storage_options)
    try:
        if not fs.exists(exec_dir):
            files = []
        else:
            files = fs.glob(os.path.join(exec_dir, '*.parquet'))
    except Exception:
        files = []

    if not files:
        df = pd.DataFrame(columns=EXEC_JOURNAL_COLUMNS)
    else:
        def read_file(file):
            with fs.open(file, 'rb') as f:
                return pd.read_parquet(f, use_threads=False)

        dfs = []
        with ThreadPoolExecutor(max_workers=_threads_(fs, min(n_workers, max(1, len(files))))) as ex:
            futures = [ex.submit(read_file, file) for file in files]
            for future in as_completed(futures):
                try:
                    dfs.append(future.result())
                except Exception as e:
                    if log:
                        log.warning(f"Skipping unreadable exec journal file: {e}")
                    continue
        if not dfs:
            df = pd.DataFrame(columns=EXEC_JOURNAL_COLUMNS)
        else:
            df = _exec_journal_columns_(pd.concat(dfs, ignore_index=True))
            if 'datetime' in df.columns:
                df = df.sort_values('datetime', ascending=False).reset_index(drop=True)

    all_filters = dict(filter or {})
    all_filters.update(filter_kwargs)

    df = filter_journal_frame(df, **all_filters)

    if index is ...:
        # dbx.journal()'s default: by id, where there is one to index by.
        index = 'id' if 'id' in df.columns else None
    if index is not None:
        if index in df.columns:
            df = df.set_index(index, drop=False)
        else:
            raise KeyError(f"Column {index!r} not found in journal DataFrame")

    frame = ExecJournalFrame(df, storage_options=storage_options, datalake=dbx_url)
    if loc is not None:
        return frame.get(loc, dropna=True)
    elif iloc is not None:
        return ExecJournalEntry(frame.iloc[iloc].dropna(), storage_options=storage_options, datalake=dbx_url)
    return frame


class ExecJournal:
    """The exec journal: one entry per `dbx.exec` command, under `{datalake}/.exec/.journal/`.

    Written by `write_exec_journal`, read by `read_exec_journal` -- every `*.parquet`
    file there, each row an entry -- and compacted by `UNSAFE_compact`.
    """

    # The directory under the datalake the journal is kept in, as `PipeJournal.ANCHOR` is the pipelines': a
    # dot-directory, so `dbx.anchors` does not take it for an anchor. Its entries are in its `.journal/`.
    ANCHOR = '.exec'

    # Where the compacted journal is, under the exec journal's directory.
    COMPACTED = 'exec-compacted.parquet'

    @classmethod
    def dirpath(cls, datalake=None) -> str:
        """`{datalake}/.exec/.journal`: *datalake* defaults to `DBX_DATALAKE`."""
        return os.path.join(datalake or default_datalake() or './dbx', cls.ANCHOR, '.journal')

    @classmethod
    def UNSAFE_compact(cls,
                       *,
                       datalake=None,
                       storage_options=None,
                       parallelization='multithreading',
                       n_workers=None,
                       dry_run: bool = False,
                       OVERRIDE: bool = False,
                       allow_unlocked: bool = False,
                       log=None) -> dict:
        """Rewrite the exec journal as one parquet file, to read it in one go. No entry is dropped.

        Every entry file -- the compacted one among them -- is read on a
        *parallelization* executor of *n_workers*, the rows are written back,
        as they are, to `COMPACTED`, and the files read are removed. As in
        `BuildJournal.UNSAFE_compact`, the file is written aside and checked
        against the rows in memory first; *dry_run* writes and checks it,
        then removes it. An unreadable file -- empty, say -- is left as it
        is. Returns what was done: the `files` found, the `entries` read, the
        files `removed` and those left `unreadable`, and `verified`.
        """
        log = log or Datalog()
        if storage_options is None:
            storage_options = default_storage_options()
        exec_dir = cls.dirpath(datalake)
        fs, _ = fsspec.url_to_fs(exec_dir, **storage_options)
        BuildJournal._refuse_unlocked_("ExecJournal.UNSAFE_compact", dry_run, allow_unlocked)
        # No command is journaled meanwhile: every writer waits for it.
        with cls._lock_(fs_full_path(fs, fs._strip_protocol(exec_dir)), 'shared' if dry_run else 'exclusive', log=log):
            return cls._compact_locked_(fs, exec_dir, parallelization, n_workers, dry_run, OVERRIDE, log)

    @staticmethod
    def _lock_(exec_dir: str, mode: str, *, log=None):
        """A *mode* lock on the exec journal at *exec_dir* (`dbx.db`; a no-op without `DBX_DB`): shared by every command
        journaled, exclusive for `UNSAFE_compact`, which removes the files it read. Waited for either way."""
        from . import db  # Circular: dbx.db imports dbx.journals.
        return db.lock(exec_dir.rstrip('/'), mode, wait=True, log=log)

    @classmethod
    def _compact_locked_(cls, fs, exec_dir, parallelization, n_workers, dry_run, OVERRIDE, log) -> dict:
        """`UNSAFE_compact`, under its lock."""
        compacted = os.path.join(fs._strip_protocol(exec_dir), cls.COMPACTED)
        files = sorted(fs.glob(os.path.join(exec_dir, '*.parquet'))) if fs.exists(exec_dir) else []
        result = {'files': len(files), 'entries': 0, 'removed': 0, 'unreadable': 0, 'compacted': compacted}
        if not files or files == [compacted]:
            return result
        if not dry_run and not UNSAFE_allowed(f"ExecJournal.UNSAFE_compact of {len(files)} file(s) in {exec_dir}",
                                              OVERRIDE=OVERRIDE):
            return None
        executor = callable_executor(parallelization, n_workers=n_workers or 8, work_stealing=True,
                                     tag=f"READING {len(files)} exec journal files")
        frames = executor.exec_callables([_ReadParquetCallable(fs, file) for file in files])
        # An unreadable file -- empty, say -- is left as it is, as read_exec_journal skips it.
        read = [(file, df) for file, df in zip(files, frames) if isinstance(df, pd.DataFrame)]
        for file, err in ((f, d) for f, d in zip(files, frames) if not isinstance(d, pd.DataFrame)):
            log.warning(f"ExecJournal.UNSAFE_compact: leaving unreadable {file}: {err}")
        table = BuildJournal._without_duplicates_(pd.concat([df for _, df in read], ignore_index=True))
        removed = [f for f, _ in read if f != compacted]
        result.update(entries=len(table), removed=len(removed), unreadable=len(files) - len(read))
        BuildJournal._write_compacted_(fs, table, compacted, dry_run=dry_run)
        result['verified'] = True
        if dry_run:
            return result
        BuildJournal._remove_files_(fs, removed, desc=f"REMOVING {len(removed)} file(s) [{exec_dir}]")
        log.info(f"ExecJournal.UNSAFE_compact: {len(table)} entries from {len(files)} file(s) into {compacted}")
        return result


class _ReadParquetCallable:
    """Read one parquet file through *fs*: a callable an executor can send to a worker."""

    def __init__(self, fs, path):
        self.fs, self.path = fs, path

    def __call__(self, *args, **kwargs):
        """The file's frame, or what reading it raised, as a str: one bad file does not stop the others."""
        try:
            with self.fs.open(self.path, 'rb') as f:
                return pd.read_parquet(f, engine='pyarrow', use_threads=False)
        except Exception as e:
            return f"{type(e).__name__}: {e}"


def execjournal(loc=None,
                *,
                iloc=None,
                datalake=None,
                storage_options=None,
                log=None,
                n_workers=8,
                index: 'str | None' = ...,
                **filter_kwargs):
    """Read the exec journal: every `dbx.exec` command, newest first, then filtered.

    An `ExecJournalFrame`, or the `ExecJournalEntry` at *loc* / *iloc*. *index*
    defaults to `'id'`, so `loc=` is a command's id; `index=None` numbers
    the rows. Filters are patterns, as on a build journal -- see
    `buildjournal`. *datalake* defaults to
    `DBX_DATALAKE`.
    """
    return read_exec_journal(datalake=datalake, loc=loc, iloc=iloc, storage_options=storage_options,
                             log=log, n_workers=n_workers, index=index, **filter_kwargs)


def _no_value_(v) -> bool:
    """Whether a journal cell holds nothing: None, NaN, empty, or 'None' -- as dbx writes a missing value."""
    if v is None or (isinstance(v, str) and v in ('', 'None')):
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _threads_(fs, n: int) -> int:
    """*n* threads, or 1 on a filesystem whose one connection threads cannot share.

    fsspec's sftp filesystem is one paramiko SFTP client, one connection: requests from several
    threads at once deadlock it, each waiting on a reply another took. Read serially there.
    sshfs -- what an `ssh://` datalake is, the Anyscale one among them -- is not that: it is
    asynchronous, its requests are run on its own event loop over a pool of SFTP channels, and
    threads share it as they share any async filesystem. Read on *n* threads there: one at a
    time, a pipeline journal of 2,000 files took a quarter of an hour over a tunnel.
    """
    protocols = fs.protocol if isinstance(fs.protocol, (tuple, list)) else (fs.protocol,)
    if isinstance(fs, fsspec.asyn.AsyncFileSystem):
        return n
    return 1 if {'sftp', 'ssh'} & set(protocols) else n


class CallableStr(str):
    def __call__(self, *args, **kwargs):
        return str(self)


def normalize_journal_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical `identity`, `signature` and `manifest` columns, decided per ROW.

    The names have meant different things at different times:

        <= 2026-08-03          identity is 'hashstr',   signature is 'norm'
        2026-08-03 .. 08-27    identity is 'signature', signature is 'subsignature'/'norm'
        2026-08-27 .. 12-07    identity is 'type',      signature is 'signature'
        2026-12-07             identity is 'type',      manifest is 'manifest'
        2026-12-08             identity is 'manifest',  manifest is 'passport'
        later                  identity is 'identity',  manifest is 'manifest'

    So a column literally named `signature` holds today's TYPE in the middle
    era. A journal frame concatenates rows from every era and a column is
    frame-wide, so no rename can sort that out: `df['signature']` would still
    mean one thing on some rows and another on the rest. Deciding it per row
    can, and the discriminator is in the data -- a row carrying an `identity`
    or `type` value is a modern one, and a recorded `manifest` is a manifest
    if it reads as one (`_is_recorded_manifest_`), else the identity an entry
    of 2026-12-08 recorded under that name.

    `BuildJournalEntry.COLUMN_CHAINS` resolves the same thing lazily, per
    access, which is why the ACCESSORS are right either way. This is for the
    frame itself, so that filtering on `identity` or reading `df['signature']`
    means what it says -- most of the point of a journal being a DataFrame.
    """
    if hasattr(df, 'journal'):
        df = df.journal
    if df is None or getattr(df, 'empty', True):
        return df

    def col(name):
        return df[name] if name in df.columns else pd.Series(pd.NA, index=df.index)

    # Vectorised, not row-wise: a journal runs to thousands of rows and this
    # happens on every read.
    recorded = col('manifest')
    is_manifest = recorded.astype('string').str.startswith(_MANIFEST_START_).fillna(False).astype(bool)
    identity_col = col('identity')
    identity_col = identity_col.where(identity_col.notna(), recorded.where(~is_manifest))
    identity_col = identity_col.where(identity_col.notna(), col('type'))
    modern = identity_col.notna()
    middle = ~modern & col('signature').notna()
    identity_col = identity_col.where(modern, col('signature').where(middle, col('hashstr')))
    # where(), not fillna(): fillna on an object column warns that its downcast will change.
    middle_signature = col('subsignature')
    sig_col = col('signature').where(
        modern, middle_signature.where(middle_signature.notna(), col('norm')).where(middle, col('norm')))

    df = df.copy()
    df['identity'] = identity_col
    df['signature'] = sig_col
    if 'manifest' in df.columns or 'passport' in df.columns:
        df['manifest'] = recorded.where(is_manifest, col('passport'))
    return df


# How a recorded manifest starts -- its anchor first -- as no identity does: an identity starts with `(`.
_MANIFEST_START_ = 'anchor:'


def _is_recorded_manifest_(value) -> bool:
    """Whether the recorded *value* is a manifest, not an identity: entries of 2026-12-08 recorded their identity as `manifest`."""
    return isinstance(value, str) and value.startswith(_MANIFEST_START_)


def buildjournal(cls_anchor_or_df, loc=None, *, iloc=None, datalake=None, storage_options=None, log=None, n_workers=8, index: 'str | None' = ..., unnormalized: bool = False, **filter_kwargs):
    """Read a build journal, or wrap a frame of one.

    Parameters
    ----------
    cls_anchor_or_df : type | str | Datablock | pd.DataFrame
        A Datablock class, an anchor string, a datablock (whose datalake, storage
        options and log are then the defaults), or a raw DataFrame to wrap.
    loc : int, optional
        If given, return a single `BuildJournalEntry` at this label index.
    iloc : int, optional
        If given, return a single `BuildJournalEntry` at this positional index.
        Mutually exclusive with *loc*.
    datalake : str, optional
        The datalake. Defaults to `DBX_DATALAKE`.
    storage_options : dict, optional
        Storage options for fsspec.  Defaults to `default_storage_options()`.
    log : Datalog, optional
        Datalog view.
    n_workers : int, default 8
        Number of workers for reading journal files.
    index : str or None, default: `'id'` where the journal has one
        Column to index the returned frame by -- so, by default, `loc=` is an
        entry's `id` and `iloc=` its position, newest first. A journal
        with no `id` column (written before ids existed) is left numbered,
        rather than refused. `index=None` always leaves it numbered 0..N-1,
        and then `loc=` is a position too. An explicit column must exist.
        The index column stays a column: an entry keeps its own `id`.
    unnormalized : bool, default False
        Leave the era-dependent `type`/`signature` columns exactly as
        recorded. By default they are resolved per row, so the frame means
        what it says -- see `normalize_journal_frame`.
    **filter_kwargs
        Forwarded to `BuildJournalFrame` for filtering.

    Returns
    -------
    BuildJournalFrame, or the BuildJournalEntry at *loc* / *iloc*. The exec
    journal is `execjournal`.
    """
    if cls_anchor_or_df is None:
        raise TypeError("buildjournal() needs an anchor, a Datablock class or datablock, or a frame; "
                        "the exec journal is execjournal()")
    if loc is not None and iloc is not None:
        raise ValueError("Specify at most one of 'loc' and 'iloc', not both.")
    if isinstance(cls_anchor_or_df, pd.DataFrame):
        frame = BuildJournalFrame(cls_anchor_or_df, storage_options=storage_options, index=index,
                                 unnormalized=unnormalized, **filter_kwargs)
        if loc is not None:
            return frame.get(loc, dropna=True)
        if iloc is not None:
            return BuildJournalEntry(frame.iloc[iloc].dropna(), storage_options=frame.storage_options)
        return frame
    else:
        anchor = _anchor_of_(cls_anchor_or_df)
        if not isinstance(cls_anchor_or_df, (str, type)) and hasattr(cls_anchor_or_df, 'anchor'):
            if datalake is None and hasattr(cls_anchor_or_df, 'datalake'):
                datalake = cls_anchor_or_df.datalake
            if storage_options is None and hasattr(cls_anchor_or_df, 'storage_options'):
                storage_options = cls_anchor_or_df.storage_options
            if log is None and hasattr(cls_anchor_or_df, 'log'):
                log = cls_anchor_or_df.log
        return datablocks.Datablock.BuildJournal(anchor, loc=loc, iloc=iloc, datalake=datalake, storage_options=storage_options, log=log, n_workers=n_workers, index=index, unnormalized=unnormalized, **filter_kwargs)


def _on_fs_of_(path, url):
    """*path*, recorded as its host wrote it, on the filesystem *url* names: `ssh://host` + *path*.

    An entry written on a datalake's host records its side files, its
    `datalake` and its paths as that host's local paths -- no protocol. Read
    from elsewhere, over ssh, its `journal_entry_path` is the one thing that names
    the filesystem in full; a bare absolute *path* is put on it.

    Only a HOST's filesystem -- `ssh://`, `sftp://` -- is one a bare path
    can be local to. A path with a protocol of its own (`abfss://`,
    `gs://`, `s3://`) is global, and is never touched; nor is a bare path
    when *url* is anything but ssh or sftp.
    """
    if not isinstance(path, str) or '://' in path or not path.startswith('/'):
        return path
    m = re.match(r'^((?:ssh|sftp)://[^/]+)/', str(url or ''))
    return m[1] + path if m else path


def _writer_lake_(entry):
    """The datalake *entry* -- a row, an entry -- recorded, as its writer saw it: what its paths are under (`dbx.nfs.recorded_lake`).

    Its `datalake` column names it by its share, `nfs://`, since 2026-12-17; its paths stay the writer's.
    """
    column = functools.partial(BuildJournalEntry.column, entry)
    return nfs.recorded_lake(column('datalake'), column('anchorkeypath'), column('anchor'), column('key'))


def _datalakes_seen_(recorded, read_from):
    """Where a datalake its writer recorded as *recorded* is, to a reader of *read_from*: the likeliest first.

    An ssh datalake is local to its host and remote to everyone else, and is
    recorded as its writer saw it. Written on the host -- a bare path -- and
    read over ssh, it is on *read_from*'s host (`_on_fs_of_`). Written over
    ssh and read anywhere but over ssh -- on the host itself, likeliest --
    it is its bare path, and failing that, the ssh url it was. Anything else
    -- a bare path read locally, a `gs://` or `abfss://` url -- is where it
    says.
    """
    if not isinstance(recorded, str) or not recorded:
        return [recorded]
    on = _on_fs_of_(recorded, read_from)
    if on != recorded:
        return [on]
    m = re.match(r'^(?:ssh|sftp)://[^/]+(/.*)$', recorded)
    if m and not re.match(r'^(?:ssh|sftp)://', str(read_from or '')):
        return [m[1], recorded]
    return [recorded]


# An entry's columns recorded in it as dicts -- the yaml their side files held -- and as text.
RECORDED_DICTS = ('manifest', 'spec', 'ops', 'env')
RECORDED_TEXTS = ('quote', 'cite', 'repr', 'signature', 'identity')


def side_file(value):
    """The path of the side file the journal column *value* names, or None where *value* is what was recorded.

    Entries written before 2026-11-03 recorded spec, kwargs, quote, cite,
    repr, signature and type in side files, and the column held a path;
    those written since hold the thing itself -- text, or a dict's yaml. A
    long note still goes to a side file. A path is one line, with a `/` in
    it, and a file name with a side file's extension and nothing in it a
    rendering has -- no space, quote, `=`, `:` or bracket: a type ends in
    its topics' files, `topic:output=output.txt`, and is no path. It is
    absolute, or a url, as no rendering is -- a type starts with `(`, a
    quote with `$` -- or, relative, its file is named as `BuildJournal.path`
    names one: for its column, `{fqcn}-{column}-{hash}-{dt}.txt`.
    """
    if not isinstance(value, str) or '\n' in value or '/' not in value:
        return None
    name = value.rsplit('/', 1)[1]
    if not _SIDE_FILE_EXT_.search(name) or re.search(r'[\s\'"=:(){}\[\],]', name):
        return None
    if value.startswith('/') or re.match(r'[a-z][a-z0-9+.-]*://', value) or _SIDE_FILE_NAME_.search(name):
        return value
    return None


_SIDE_FILE_EXT_ = re.compile(r'\.(?:txt|yaml|yml|json|log)\Z')
# A side file's name, as `BuildJournal.path` names one: its column's, among the others.
_SIDE_FILE_NAME_ = re.compile(r'(?:\A|[-._])(?:spec|dfn|kwargs|quote|cite|repr|signature|subsignature|norm|type|hashstr'
                              r'|note|message)(?:-.*)?\.(?:txt|yaml|yml|json|log)\Z')


# A variable whose name or value says it holds a secret: recorded withheld.
_SECRET_NAME_ = re.compile(r'KEY|SECRET|TOKEN|PASSW|CREDENTIAL|AUTH|COOKIE|PRIVATE|STORAGE_OPTIONS', re.IGNORECASE)
_SECRET_VALUE_ = re.compile(r'://[^/\s:@]+:[^/\s@]+@')  # a url with a password in it
WITHHELD = '<withheld>'


def recorded_env(environ=None):
    """The environment a build entry records, `env`: every variable of *environ* -- this process's -- by name.

    A journal is read by whoever can read the datalake, so a variable whose
    name or value says it holds a secret -- a key, a token, a password, a
    url with one in it, dbx's storage options -- is recorded as there, but
    its value WITHHELD.
    """
    environ = os.environ if environ is None else environ
    return {k: (WITHHELD if _SECRET_NAME_.search(k) or _SECRET_VALUE_.search(v) else v)
            for k, v in sorted(environ.items())}


def manifest(dblk) -> dict:
    """Who *dblk* is, what it is and what it is made of: `{'anchor', 'hash', 'VERSION', 'TOPICS', ..., 'spec'}`, in that order.

    Its `identity`, unpacked, with its anchor and hash: its spec is the identity's -- every VAR field, defaults
    included, each value its declared type, a specline standing for something else as its line -- but for each
    nested datablock, which is its own manifest: so a datablock's record and its record in a parent read the same,
    and a parent names each child by its hash. TOPICS are each topic's declaration as text; a stack's or table's
    DATABLOCK or TABLET follows them where it has one. Nothing operational: its ops, SPECIALIZATIONS,
    storage_options and where it is read from -- a redirection's paths -- are its entry's to record. An entry records it as `manifest`; as
    `passport` on 2026-12-08, when `manifest` held its identity (`_is_recorded_manifest_`).
    """
    out = {'anchor': dblk.anchor,
           'hash': dblk.hash,
           'VERSION': dblk.version,
           'TOPICS': _recorded_topics_(getattr(dblk, 'TOPICS', None)),
           **dblk._identity_entries_()}
    spec = dblk._typed_specdict_(legacy=False)
    for k in spec:
        value = getattr(dblk.var, k)  # a specline standing for a datablock, evaluated
        if isinstance(value, datablocks.Datablock):
            spec[k] = manifest(value)
    out['spec'] = spec
    return out


def recorded_spec(value):
    """*value* -- a datablock's spec, or anything in it -- as an entry records it: as given, but for each nested datablock, its `manifest`.

    Never yaml's dump of the object -- its whole state, its every kwarg, SPECIALIZATIONS and storage_options -- which
    is what entries written before 2026-12-07 recorded. A dict's keys are sorted, as yaml's dump of a spec sorted
    them; everything else is as it is. The spec as given: the manifest's is the whole VAR.
    """
    if isinstance(value, datablocks.Datablock):
        return manifest(value)
    if isinstance(value, dict):
        items = sorted(value.items()) if all(isinstance(k, str) for k in value) else value.items()
        return {k: recorded_spec(v) for k, v in items}
    if isinstance(value, (list, tuple)):
        return type(value)(recorded_spec(v) for v in value)
    return value


def _recorded_topics_(topics):
    """A TOPICS declaration as `recorded_spec` records it: its nesting as dicts and lists, each marker as its text."""
    if isinstance(topics, dict):
        return {k: _recorded_topics_(v) for k, v in topics.items()}
    if isinstance(topics, list):
        return [_recorded_topics_(v) for v in topics]
    # A marker, DIRTOPIC or any other object: as its text, never yaml's dump of the object.
    return topics if isinstance(topics, (str, int, float, bool, type(None))) else datablocks.render_topics(topics)


def _yaml_text_(data, sort_keys=True):
    """*data* as the yaml its side file would have held: what an entry records in a dict's column."""
    return yaml.dump(data, sort_keys=sort_keys)


def _anchor_of_(cls_or_anchor) -> str:
    """The anchor a Datablock class, an anchor string, or a datablock names."""
    if isinstance(cls_or_anchor, str):
        return cls_or_anchor
    if isinstance(cls_or_anchor, type) and issubclass(cls_or_anchor, datablocks.Datablock):
        return cls_or_anchor.anchor
    if not isinstance(cls_or_anchor, type) and hasattr(cls_or_anchor, 'anchor'):
        return cls_or_anchor.anchor
    return cls_or_anchor.__module__ + "." + cls_or_anchor.__name__


def journal(cls_anchor_or_df=None, loc=None, **kwargs):
    """`buildjournal` for an anchor, class, datablock or frame; `execjournal` with none; `pipejournal` for `'pipelines'`.

    The one entry point both journals used to share, kept so code written
    against it goes on working. Say which journal you mean instead.
    `'pipelines'` -- or `'.pipelines'`, `PipeJournal.ANCHOR` -- is never
    an anchor: an anchor is a class's dotted name.
    """
    if cls_anchor_or_df is None:
        kwargs.pop('unnormalized', None)
        return execjournal(loc, **kwargs)
    if isinstance(cls_anchor_or_df, str) and cls_anchor_or_df in ('pipelines', PipeJournal.ANCHOR):
        kwargs.pop('unnormalized', None)
        return pipejournal(loc, **kwargs)
    return buildjournal(cls_anchor_or_df, loc, **kwargs)


def UNSAFE_consolidate_redirections(anchors=None, **kwargs) -> 'pd.DataFrame | None':
    """`BuildJournal.UNSAFE_consolidate_redirections`: every redirected datablock under *anchors* -- every anchor of
    the datalake by default -- made to own its data (`Datablock.UNSAFE_consolidate_redirection`). A dry run by
    default; *kwargs* are that method's."""
    return BuildJournal.UNSAFE_consolidate_redirections(anchors, **kwargs)


def consolidation_reports(anchors=None, **kwargs) -> 'pd.DataFrame':
    """`BuildJournal.consolidation_reports`: what consolidating redirections did under *anchors* -- every anchor of
    the datalake by default -- newest first; *kwargs* are that method's."""
    return BuildJournal.consolidation_reports(anchors, **kwargs)


def session_entries(session: str, **kwargs) -> list:
    """`BuildJournal.session_entries`: references to the entries written under *session* -- a `dbx.exec` or
    `dbx.pprint` command's, from every process it started -- in the order written, for `read_refs`; *kwargs* are
    that method's."""
    return BuildJournal.session_entries(session, **kwargs)


def constructed(anchor=None,
                *,
                event=...,
                datalake=None,
                storage_options=None,
                n_workers=8,
                **filters) -> 'BuildJournalFrame':
    """The build journal entries of what was CONSTRUCTED: built, redirected, copied in, or noted.

    *anchor* -- a Datablock class, an anchor string or a datablock -- reads that
    anchor's journal; None reads every anchor in the datalake (`anchors`)
    into one frame, newest first. An anchor with no journal contributes
    nothing.

    *event* `...`, the default, is `CONSTRUCTED_EVENTS`; None drops the
    event filter, and anything else is the filter, as `BuildJournalFrame`
    takes one. *filters* are its other filters.
    """
    if event is ...:
        event = CONSTRUCTED_EVENTS
    if event is not None:
        filters['event'] = event
    datalake = datalake
    if anchor is not None:
        return buildjournal(anchor, datalake=datalake, storage_options=storage_options,
                           n_workers=n_workers, **filters)
    frames = []
    for a in databits.anchors(datalake, storage_options=storage_options):
        try:
            frames.append(buildjournal(a, datalake=datalake, storage_options=storage_options,
                                      n_workers=n_workers, **filters))
        except FileNotFoundError:
            continue
    frames = [f for f in frames if len(f)]
    if not frames:
        return BuildJournalFrame(pd.DataFrame(), storage_options=storage_options or {})
    frame = pd.concat(frames)
    if 'datetime' in frame.columns:
        frame = frame.sort_values('datetime', ascending=False, kind='stable')
    return BuildJournalFrame(frame, storage_options=storage_options or {})


class CallableSignature(CallableStr):
    """A signature string already rendered and stored, e.g. on a journal row.

    `legacy=` selects which rendering to PRODUCE, so it has nothing to act
    on here -- the rendering happened before this string was stored. Passing
    it raises rather than being quietly ignored; ask the datablock itself
    (`datablock.signaturestr(legacy=...)`) for the other rendering.
    """

    def __call__(self, *, deslash: bool = False, legacy: bool | None = None, pretty: bool = False, **kwargs):
        if legacy is not None:
            raise TypeError(
                f"{type(self).__name__}: legacy= chooses how a signature is "
                f"rendered, but this one is already rendered and stored. Call "
                f"signaturestr(legacy={legacy!r}) on the datablock instead."
            )
        s = str(self)
        # Before parsing, not after: stripping backslashes from the formatted
        # output would eat repr's escapes inside the leaves.
        if deslash:
            s = s.replace('\\', '')
        if pretty:
            parsed = datablocks.Datablock._parse_signature_(s)
            sig_dict = {k: datablocks.Datablock._structure_from_signature_text_(v) for k, v in parsed.items()}
            return pformat(sig_dict, indent=2, width=120)
        return s


class CallableSig(CallableStr):
    """A signature string already rendered and stored, e.g. on a journal row.

    `legacy=` selects which rendering to PRODUCE, so it has nothing to act
    on here -- the rendering happened before this string was stored. Passing
    it raises rather than being quietly ignored; ask the datablock itself
    (`datablock.signaturestr(legacy=...)`) for the other rendering.
    """

    def __call__(self, *, deslash: bool = False, legacy: bool | None = None, pretty: bool = True, **kwargs):
        if legacy is not None:
            raise TypeError(
                f"{type(self).__name__}: legacy= chooses how a signature is "
                f"rendered, but this one is already rendered and stored. Call "
                f"signaturestr(legacy={legacy!r}) on the datablock instead."
            )
        s = str(self)
        # Before parsing, not after: stripping backslashes from the formatted
        # output would eat repr's escapes inside the leaves.
        if deslash:
            s = s.replace('\\', '')
        if pretty:
            parsed = datablocks.Datablock._parse_signature_(s)
            sig_dict = {k: datablocks.Datablock._structure_from_signature_text_(v) for k, v in parsed.items()}
            return pformat(sig_dict, indent=2, width=120)
        return s


# The keywords `Datablock.__repr__` always writes, operational all: a call that has them is a datablock's repr.
REPR_KEYWORDS = frozenset({'info', 'keyby'})


def cite_specline(text: str, *, deslash: bool = True) -> str:
    """*text* -- an evaluable `$fqcn(...)` specline, a recorded quote -- laid out as `Datablock.cite` lays out a datablock.

    A keyword a line, `spec` an entry a line, and every nested datablock an
    indented block of its own. A nested datablock is a call with keywords: written
    bare, `fqcn(...)`, as a quote writes it now, or -- as recorded before --
    a `'$fqcn(...)'` string, escaped once more at every level, so laid out
    nothing is left to escape. `"$dbx.getenv('X')"` stays as it is. *deslash* strips what
    backslashes are left, last, as `cite` does. Not evaluable, as a cite is
    not. *text* comes back unchanged when it does not parse as a call.
    """
    IND = '    '

    def is_repr(node):
        """Whether the call *node* is a datablock as `Datablock.__repr__` writes it: its operational keywords spelled out."""
        return isinstance(node, ast.Call) and REPR_KEYWORDS <= {kw.arg for kw in node.keywords}

    def call_of(value):
        if not isinstance(value, str):
            return None
        dollar = value.startswith('$')
        try:
            node = ast.parse(value[1:].strip() if dollar else value.strip(), mode='eval').body
        except SyntaxError:
            return None
        if not (isinstance(node, ast.Call) and node.keywords):
            return None
        return node if dollar or is_repr(node) else None

    def datablock_of(node):
        """The call *node* holds when it is a nested datablock: a string holding one, or one written bare."""
        if isinstance(node, ast.Constant):
            return call_of(node.value)
        return node if isinstance(node, ast.Call) and node.keywords else None

    def holds_a_datablock(node):
        return any(datablock_of(n) is not None for n in ast.walk(node))

    def entries(pairs, indent):
        inner = indent + IND
        return '\n'.join(f"{inner}{k}{v}," for k, v in pairs)

    def unquoted(node):
        """A `__repr__`'s spec value, a string holding the repr of the value: the value, where it parses back."""
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            return node
        try:
            parsed = ast.parse(node.value.strip(), mode='eval').body
        except SyntaxError:
            return node
        if holds_a_datablock(parsed):
            return parsed
        try:
            ast.literal_eval(parsed)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return node
        return parsed

    def value(node, indent):
        held = unquoted(node)
        if held is not node and any(is_repr(n) for n in ast.walk(held)):
            node = held  # a string holding datablocks as their `__repr__` writes them: laid out as they are
        if datablock_of(node) is not None:
            return call(datablock_of(node), indent)
        if isinstance(node, ast.Dict) and holds_a_datablock(node):
            pairs = [(f"{ast.unparse(k)}: ", value(v, indent + IND)) for k, v in zip(node.keys, node.values)]
            return '{\n' + entries(pairs, indent) + f'\n{indent}}}'
        if isinstance(node, (ast.List, ast.Tuple)) and holds_a_datablock(node):
            opening, closing = ('[', ']') if isinstance(node, ast.List) else ('(', ')')
            return opening + '\n' + entries([('', value(e, indent + IND)) for e in node.elts], indent) + f'\n{indent}{closing}'
        return ast.unparse(node)

    def spec_entry(kw, indent, cited):
        inner = indent + IND
        spec = [(f"{ast.unparse(k)}: ", value(unquoted(v) if cited else v, inner + IND)) for k, v in zip(kw.value.keys, kw.value.values)]
        return ('spec=', '{\n' + entries(spec, inner) + f'\n{inner}}}')

    def call(node, indent):
        if is_repr(node):
            # As cited: its tag, when it has one, and its spec, each value the value its string is the repr of.
            pairs = []
            for kw in node.keywords:
                if kw.arg == 'tag' and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                    pairs.append(('tag=', ast.unparse(kw.value)))
            for kw in node.keywords:
                if kw.arg == 'spec' and isinstance(kw.value, ast.Dict) and kw.value.keys:
                    pairs.append(spec_entry(kw, indent, cited=True))
            if not pairs:
                return f"${ast.unparse(node.func)}()"
            return f"${ast.unparse(node.func)}(\n" + entries(pairs, indent) + f"\n{indent})"
        pairs = [('', value(a, indent + IND)) for a in node.args]
        for kw in node.keywords:
            if kw.arg == 'spec' and isinstance(kw.value, ast.Dict) and kw.value.keys:
                pairs.append(spec_entry(kw, indent, cited=False))
            else:
                pairs.append((f"{kw.arg}=" if kw.arg else '**', value(kw.value, indent + IND)))
        return f"${ast.unparse(node.func)}(\n" + entries(pairs, indent) + f"\n{indent})"

    root = call_of(text.strip()) if isinstance(text, str) else None
    if root is None:
        return text
    out = call(root, '')
    return out.replace('\\', '') if deslash else out


class Pretty:
    """A `Datablock`-shaped view of one journal entry.

    Everything here is READ OFF THE ROW -- the datablock as it was when the entry
    was written -- and nothing is recomputed. That is the point: a live datablock
    recomputes its identity from today's rendering, which is how
    `inst().paths()` comes back naming a directory that was never written.
    This answers with what was actually built.

    It mimics the parts of `Datablock` the row DETERMINES, and stops there.
    Not the entry: `ls`, `list`, `size` and `read` are the entry's, they go to
    storage, and `Datablock.read` reads a TOPIC while `BuildJournalEntry.read`
    reads a journal COLUMN -- one name with two meanings is worse than no
    name. Nor does it build or validate.

    The API shape is mirrored, not merely the names: what is a property on
    `Datablock` is a property here, what is a method there is a method here.
    So `paths()`, `signature()`, `type()` and their `*str()` renderings
    are calls and `hash`, `anchor`, `key` are not, and code written
    against a live datablock reads one of these unchanged. Accessors with no `Datablock` counterpart
    (`gitrepo`, `id`, `keyby`) are here too, because they
    describe the datablock rather than the journal.
    """

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self, entry: 'BuildJournalEntry'):
        self._entry = entry
        # The live datablock a `Datablock.pretty` reads, for what only it can answer -- `topics(bound=True)`.
        self._datablock = None

    def __repr__(self):
        return f"Pretty({self.anchor}/{self.hash})"

    # 2. Declared API ------------------------------------------------------

    @classmethod
    def of(cls, dblk) -> 'Pretty':
        """*datablock* as an entry written for it now would read: `Datablock.pretty`.

        Over what `BuildJournal.write` records of a datablock (`_datablock_record_`),
        held in memory and written nowhere, so `datablock.pretty.quote()` is the
        `quote()` of the entry its next build writes.
        """
        record = BuildJournal._datablock_record_(dblk)
        pretty = cls(BuildJournalEntry(pd.Series(record, dtype=object),
                                       storage_options=getattr(dblk, 'storage_options', None)))
        pretty._datablock = dblk
        return pretty

    def signaturestr(self, *, deslash: bool = False, **kwargs):
        """The recorded signature TEXT.

        A method, as on `Datablock` -- but with nothing left to render: the row
        holds one rendering, chosen when it was written. `legacy=` and its
        kin therefore raise rather than being ignored.
        """
        self._reject_rendering_choice_('signaturestr', kwargs)
        val = self._signature_text_(self._entry)
        return val.replace('\\', '') if (deslash and val) else val

    def sigstr(self, *, deslash: bool = False, pretty: bool = True, **kwargs):
        val = self._signature_text_(self._entry)
        return CallableSig(val)(deslash=deslash, pretty=pretty) if val else None

    def identitystr(self, *, deslash: bool = False, **kwargs):
        """The recorded identity TEXT."""
        self._reject_rendering_choice_('identitystr', kwargs)
        val = self._identity_text_(self._entry)
        return val.replace('\\', '') if (deslash and val) else val

    def signature(self, *, deslash: bool = False, **kwargs) -> dict:
        """As `Datablock.signature`, over the signature this row records."""
        self._reject_rendering_choice_('signature', kwargs)
        text = self._signature_text_(self._entry) or ''
        if deslash:
            text = text.replace('\\', '')
        parsed = datablocks.Datablock._parse_signature_(text)
        return {k: datablocks.Datablock._structure_from_signature_text_(v) for k, v in parsed.items()}

    def sig(self, *, deslash: bool = False, **kwargs) -> dict:
        return self.signature(deslash=deslash, **kwargs)

    def identity(self, *, deslash: bool = False, **kwargs) -> dict:
        self._reject_rendering_choice_('identity', kwargs)
        version, paths, topics, entries = self.version, None, [], {}
        for part in self._identity_parts_(self._identity_text_(self._entry) or ''):
            if part.startswith('TAB='):
                entries['TAB'] = part[len('TAB='):]      # see Datatable._identity_entries_
            elif part.startswith('topic:'):
                topics.append(part)
            elif part.startswith('_paths_='):
                paths = part[len('_paths_='):]
            elif part.startswith('version='):
                version = self._as_version_(part[len('version='):])
        # As `Datablock.identity` has it; `paths` only where the recorded text has them -- a redirection was
        # in the identity once, and in the hash of what was built then.
        return {'signature': self.signature(deslash=deslash),
                'version': version,
                'topics': tuple(topics),
                **entries,
                **({'paths': paths} if paths is not None else {})}

    # The names from before `type` was `identity`.
    type = identity
    typestr = identitystr

    def paths(self) -> dict:
        """Recorded `{topic: path}` mapping.

        A method, as `Datablock.paths` is -- and the reason this class exists:
        the paths the build actually wrote, not paths derived from an identity
        recomputed under today's rendering.
        """
        return self._qualified_(self._dict_column_(self._entry, 'paths'))

    def _qualified_(self, paths):
        """*paths*, as the entry's writer recorded them, where they are from here (`dbx.nfs.qualified`): on the share its
        `datalake` names -- this machine's path where that is mounted, a cluster's route where it is not -- not at the
        same path on another share."""
        if isinstance(paths, dict):
            return {k: self._qualified_(v) for k, v in paths.items()}
        datalake = BuildJournalEntry.column(self._entry, 'datalake')
        return nfs.qualified(paths, datalake, _writer_lake_(self._entry)) if nfs.is_url(datalake) else paths

    def topics(self, *, short: bool = False, doc: bool = False, bound: bool = False):
        """The recorded TOPICS, laid out a topic a line -- or, *short*, their names, as `Datablock.topics` answers.

        A directory's declared children are indented under it, a directory
        ending in `/`, and a `{placeholder}` stands for any number of names.
        *doc* adds each topic's and child's `doc=`, and the ranges its
        placeholders take (`over=`), as a `#` comment; *bound* -- on a live
        datablock's `pretty` only -- shows a `VAR` range's values, read off the
        datablock. In declaration order throughout, as the identity takes them.
        """
        topics = self._dict_column_(self._entry, 'topics', parse=datablocks.literal_topics)
        if short:
            return list(topics)
        if bound and self._datablock is None:
            raise ValueError("topics(bound=True) reads the datablock's VAR: ask a live datablock, dblk.pretty, "
                             "not a journal entry's")
        rows = []
        Pretty._topic_rows_(topics, 0, rows, doc=doc, dblk=self._datablock if bound else None)
        width = min(max((len(code) for code, _ in rows), default=0), 64)
        return '\n'.join(f"{code:<{width}}  # {comment}" if comment else code for code, comment in rows)

    def quote(self, *, pretty: bool = True, deslash: bool | None = None, specline: bool = True):
        """The recorded `Datablock.quote`, laid out to be read as a cite is, or None.

        *pretty* lays it out as `Datablock.cite` does (`cite_specline`): a
        keyword a line, every nested datablock an indented block of its own,
        nothing left escaped. `pretty=False` is the TEXT as recorded -- the
        evaluable specline. *deslash* strips backslashes: by default when
        *pretty*, as `cite` does, and not otherwise. `specline=False` drops
        the leading specline anchor -- `$`, `@` or `#` -- leaving the call.
        """
        text = self._recorded_text_('quote', False)
        if text is None:
            return None
        if pretty:
            text = cite_specline(text, deslash=True if deslash is None else deslash)
        elif deslash:
            text = text.replace('\\', '')
        return text if specline else self._unanchored_(text)

    def cite(self, *, deslash: bool = False, specline: bool = True):
        """The recorded `Datablock.cite` TEXT, or None.

        `specline=False` drops the leading specline anchor -- `$`, `@` or `#` -- leaving the call.
        """
        text = self._recorded_text_('cite', deslash)
        return text if specline or text is None else self._unanchored_(text)

    def repr(self, *, deslash: bool = False):
        """The recorded `Datablock.repr` TEXT -- every kwarg the datablock had -- or None.

        Rows written before `repr()` existed recorded `__repr__()` in this
        column instead, and that is what they answer with.
        """
        return self._recorded_text_('repr', deslash)

    def note(self):
        """Path to or content of this entry's note, or None."""
        return BuildJournalEntry.column(self._entry, 'note')

    def is_topicgroup(self, *topicpath):
        """True when the recorded entry for *topicpath* is a group of topics."""
        return isinstance(self._walk_(self.TOPICS,
                                     self._normtopic_(topicpath)), dict)

    def ls(self, *topicpath, detail=False):
        """List what is at the recorded path for a topic.

        As `Datablock.ls`, but resolving the path from what the row RECORDED
        rather than from an identity recomputed today. A group concatenates
        its members' listings.
        """
        topicpath = self._normtopic_(topicpath)
        p = self._topic_path_(*topicpath)
        fs = self._fs_(self._entry)
        if isinstance(p, dict):
            return [e for leaf in self._leaf_paths_(p)
                    for e in ls_path(fs, leaf, False, detail=detail)]
        return ls_path(fs, p, self._is_dir_topic_(*topicpath), detail=detail)

    def list(self, *topicpath):
        """Detailed, recursive listing of every file under the topic path.

        As `Datablock.list`, over the recorded paths.
        """
        topicpath = self._normtopic_(topicpath)
        p = self._topic_path_(*topicpath)
        fs = self._fs_(self._entry)
        if isinstance(p, dict):
            return [e for leaf in self._leaf_paths_(p)
                    for e in list_path(fs, leaf, False)]
        return list_path(fs, p, self._is_dir_topic_(*topicpath))

    def size(self, *topicpath):
        """Total bytes under the topic path. As `Datablock.size`."""
        return size(self.list(*self._normtopic_(topicpath)))

    def to_dict(self, *, deslash: bool = False) -> dict:
        d = {name: getattr(self, name) for name in (
            'hash', 'code', 'version', 'revision', 'gitrepo', 'datalake',
            'anchor', 'tag', 'description', 'key', 'keyby', 'tree', 'session', 'id')}
        d['doc'] = self.DOC
        d['vardocs'] = self.var_docs()
        d['note'] = self.note()
        d['spec'], d['ops'] = self.spec, self.ops
        # The TEXT of each rendering, not the path of the file it was written to.
        d['signature'] = self.signaturestr()
        d['identity'] = self.identitystr()
        d['quote'] = self.quote(pretty=False)     # the record: the evaluable text
        d['cite'] = self.cite()
        d['repr'] = self.repr()
        d['paths'] = self.paths()
        d['topics'] = self.topics(short=True)
        if deslash:
            d = {k: v.replace('\\', '') if isinstance(v, str) else v for k, v in d.items()}
        return d

    def fields(self) -> dict:
        return self.to_dict()

    def deslash(self, attr):
        a = getattr(self, attr)
        if callable(a):
            a = a()
        return a.replace('\\', '') if isinstance(a, str) else a

    # 3. Accessors ---------------------------------------------------------

    @property
    def manifest(self) -> 'dict | None':
        """The recorded manifest -- `dbx.journals.manifest` -- or None for an entry from before 2026-12-07."""
        return self._entry.read('manifest') if BuildJournalEntry.column(self._entry, 'manifest') is not None else None

    @property
    def spec(self) -> dict:
        """The recorded spec, as `Datablock.spec`: `entry.read('spec')`."""
        return self._entry.read('spec')

    @property
    def ops(self) -> dict:
        """The recorded operational keyword arguments, as `Datablock.ops`: `entry.read('ops')`."""
        return self._entry.read('ops')

    @property
    def TOPICS(self):
        """The recorded `{topic: filename_or_DIRTOPIC}` mapping.

        Named for `Datablock.TOPICS`, which is the same thing declared rather
        than recorded -- so `topics()` answers with names on both, and this
        carries what each name maps to.
        """
        return self._dict_column_(self._entry, 'topics', parse=datablocks.literal_topics)

    @property
    def anchor(self):
        return self._entry.get('anchor')

    @property
    def DOC(self):
        """What the datablock's class is, in words, as its `DOC` said when this entry was written; None for none.

        Named for `Datablock.DOC`, recorded in the entry as `doc`.
        """
        return BuildJournalEntry.column(self._entry, 'doc')

    def var_docs(self) -> dict:
        """`{field: doc}` of the datablock's VAR as its `Doc`s said when this entry was written (`datablocks.var_docs`); empty for none."""
        text = BuildJournalEntry.column(self._entry, 'vardocs')
        return dict(yaml.safe_load(text) or {}) if isinstance(text, str) else {}

    @property
    def hash(self):
        return self._entry.get('hash')

    @property
    def code(self):
        return self._entry.get('code') or self._entry.get('subhash')

    @property
    def version(self):
        return self._entry.get('version')

    @property
    def tree(self):
        """The build tree that wrote this entry, or None.

        Shared by every entry of that tree, across datablocks -- unlike `id`,
        which is unique per row, and `hash`, which is per datablock.
        """
        return BuildJournalEntry.column(self._entry, 'tree')

    @property
    def session(self):
        """The `BuildJournal` session that wrote this entry, or None.

        A row from before sessions has none -- and on such a row a `session`
        column, if present, is its TREE under that column's old name.
        """
        if self._entry.get('tree') is None or pd.isna(self._entry.get('tree')):
            return None
        return BuildJournalEntry.column(self._entry, 'session')

    @property
    def id(self):
        """This entry's own row id, or None."""
        return self._entry.get('id') or self._entry.get('entry_code')

    @property
    def tag(self):
        return self._entry.get('tag')

    @property
    def description(self):
        """What the datablock is, in words, as its `description=` said when this entry was written; None for none."""
        return BuildJournalEntry.column(self._entry, 'description')

    @property
    def keyby(self):
        return self._entry.get('keyby', 'tag_version_shorthash')

    @property
    def revision(self):
        return self._entry.get('revision')

    @property
    def gitrepo(self):
        """The repo(s) the datablock was built from.

        No live counterpart: a datablock knows which revision produced it only for
        as long as the journal remembers.
        """
        return self._entry.get('gitrepo')

    @property
    def datalake(self):
        """The datalake the datablock was stored in -- recorded as `url` before the rename."""
        return BuildJournalEntry.column(self._entry, 'datalake')

    @property
    def root(self):
        """Protocol-free root derived from `datalake` via `fsspec.url_to_fs`."""
        url = _writer_lake_(self._entry)
        if url is None:
            return self._entry.get('root')  # legacy fallback
        _, root = fsspec.url_to_fs(url, **self._entry.storage_options)
        return root

    @property
    def key(self):
        """The key, recorded if the row has one and reconstructed if not."""
        recorded = BuildJournalEntry.column(self._entry, 'key')
        if recorded is not None:
            return recorded
        return self._key_from_(self.keyby, self.hash, self.tag, self.version,
                              signature=lambda: self.signaturestr())

    @property
    def anchorkey(self):
        key = self.key
        return os.path.join(self.anchor, key) if key else self.anchor

    @property
    def anchorkeypath(self):
        recorded = BuildJournalEntry.column(self._entry, 'anchorkeypath')
        if recorded is not None:
            return recorded
        url = self.datalake
        if url is None:
            root = self._entry.get('root')  # legacy: only 'root' available
            return os.path.join(root, self.anchorkey) if root else self.anchorkey
        fs, root = fsspec.url_to_fs(url, **self._entry.storage_options)
        return fs_full_path(fs, os.path.join(root, self.anchorkey))

    @functools.cached_property
    def redirection(self):
        """Where this entry sends a failed read: an `id`, a filter, or None.

        Unlike `quote`/`signature`/`note`, whose columns hold the PATH of
        a file carrying the value, this column holds the redirection itself --
        a dict recorded as `str(dict)`, the way `paths` and `topics` are.
        There is no file to go missing, so it resolves as long as the journal
        does. None when the row records none, and for every row in a journal
        written before the column existed.
        """
        raw = self._entry.get('redirection')
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return None
        if isinstance(raw, dict):
            return raw
        raw = str(raw)
        if not raw:
            return None
        return ast.literal_eval(raw) if raw.startswith('{') else raw

    # 4. Helpers -----------------------------------------------------------

    # Static, and scoped here rather than left as private methods on the
    # entry: they belong to this class, and a pandas Series shares its
    # attribute namespace with every column name in the journal.
    @staticmethod
    def _fs_(entry):
        url = _writer_lake_(entry) or entry.get('root')  # legacy fallback
        fs, _ = fsspec.url_to_fs(_on_fs_of_(url, entry.get('journal_entry_path')), **entry.storage_options)
        return fs

    @staticmethod
    def _walk_(mapping, topicpath):
        """Descend a recorded mapping one segment per level; None if absent."""
        node = mapping
        for name in topicpath:
            if not isinstance(node, dict) or name not in node:
                return None
            node = node[name]
        return node

    @staticmethod
    def _normtopic_(topicpath):
        if len(topicpath) == 1 and isinstance(topicpath[0], (tuple, list)):
            return tuple(topicpath[0])
        return tuple(topicpath)

    @staticmethod
    def _leaf_paths_(node):
        """Every recorded path at or below *node*, flattened."""
        if isinstance(node, dict):
            return [p for child in node.values() for p in Pretty._leaf_paths_(child)]
        return [node]

    def _topic_path_(self, *topicpath):
        topicpath = self._normtopic_(topicpath)
        paths = self.paths()
        node = self._walk_(paths, topicpath)
        if node is None and self._walk_(self.TOPICS, topicpath) is None:
            raise KeyError(
                f"topic {'/'.join(topicpath)!r} not recorded in this journal entry's "
                f"paths; available topics: {sorted(paths)}"
            )
        return node

    def _is_dir_topic_(self, *topicpath):
        """A directory topic: recorded as `DIRTOPIC` or the `DIR` marker."""
        node = self._walk_(self.TOPICS, self._normtopic_(topicpath))
        return node is datablocks.DIRTOPIC or datablocks.is_topicmarker(node, datablocks.DIR)

    def _is_syntopic_(self, *topicpath):
        """A synthetic topic -- recorded as `SYNTOPIC` or the `SYNTHETIC` marker."""
        node = self._walk_(self.TOPICS, self._normtopic_(topicpath))
        return (isinstance(node, tuple) and len(node) == 0) or datablocks.is_topicmarker(node, datablocks.SYNTHETIC)

    @staticmethod
    def _signature_text_(entry):
        """The signature TEXT, read through the column when it holds a path.

        `Datablock.signature` answers with the signature itself, so this does
        too. The column may hold the text or the path of a file carrying it,
        depending on when the row was written.
        """
        val = entry.read('signature', safe=True)
        if val:
            return val
        raw = BuildJournalEntry.column(entry, 'signature')
        return str(raw) if raw is not None else None

    @staticmethod
    def _identity_text_(entry):
        """The identity TEXT, read through the column when it holds a path."""
        val = entry.read('identity', safe=True)
        if val:
            return val
        raw = BuildJournalEntry.column(entry, 'identity')
        return str(raw) if raw is not None else None

    @staticmethod
    def _topic_rows_(topics, depth, rows, *, doc, dblk):
        """`(code, comment)` for every topic of *topics*, and every child of a directory's, depth-first in order."""
        pad = '  ' * depth
        items = topics.items() if isinstance(topics, dict) else ((t, None) for t in topics)
        for name, node in items:
            if isinstance(node, dict):
                rows.append((f"{pad}{name}:", ''))
                Pretty._topic_rows_(node, depth + 1, rows, doc=doc, dblk=dblk)
            elif datablocks.is_topicmarker(node):
                subdirs = node.__dict__.get('subdirs')
                note = node.__dict__.get('note')
                code = (f"{node.__name__}" + (f"(note={note!r})" if note is not None else "")) if subdirs \
                    else repr(node)
                rows.append((f"{pad}{name}: {code}", Pretty._topic_comment_(node, doc, dblk)))
                Pretty._child_rows_(subdirs or (), depth + 1, rows, doc=doc, dblk=dblk)
            else:
                rows.append((f"{pad}{name}: {node!r}" if node is not None or isinstance(topics, dict)
                             else f"{pad}{name}", ''))

    @staticmethod
    def _child_rows_(subdirs, depth, rows, *, doc, dblk):
        """The rows of a directory's declared children: a file as its marker, a level as its name and `/`."""
        pad = '  ' * depth
        for entry in subdirs:
            if datablocks.is_topicmarker(entry):
                rows.append((f"{pad}{entry!r}", Pretty._topic_comment_(entry, doc, dblk)))
                continue
            name, node = entry
            marker = None if isinstance(node, tuple) else node
            rows.append((f"{pad}{name}/", Pretty._topic_comment_(marker, doc, dblk) if marker else ''))
            Pretty._child_rows_(datablocks._children_(node), depth + 1, rows, doc=doc, dblk=dblk)

    @staticmethod
    def _topic_comment_(marker, doc, dblk) -> str:
        """A marker's documentation as a comment: its `doc=`, then each placeholder's range, bound on *datablock* if given."""
        if not doc:
            return ''
        parts = [marker.__dict__.get('doc')] if marker.__dict__.get('doc') else []
        for field_name, binding in (marker.__dict__.get('over') or {}).items():
            if dblk is not None and isinstance(binding, datablocks._VarRef_):
                try:
                    values = binding._resolve_(dblk)
                    values = list(values) if not isinstance(values, (str, dict)) else values
                    shown = (repr(values) if not isinstance(values, list) or len(values) <= 6
                             else f"[{', '.join(map(repr, values[:3]))}, ... {len(values)} in all]")
                except Exception as e:
                    shown = f"<{binding!r}: {type(e).__name__}: {e}>"
                parts.append(f"{field_name} in {shown}")
            else:
                parts.append(f"{field_name} in {binding!r}" if not isinstance(binding, str)
                             else f"{field_name}: {binding}")
        return '; '.join(parts)

    @staticmethod
    def _dict_column_(entry, field, parse=None):
        """A journal column recorded as `str(dict)`, back as a dict.

        *parse* is how the text is read, `ast.literal_eval` by default and
        `literal_topics` for the topics column, whose values may be topic
        markers rather than literals.
        """
        raw = entry.get(field)
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return {}
        if isinstance(raw, dict):
            return raw
        return (parse or ast.literal_eval)(raw)

    @staticmethod
    def _identity_parts_(text):
        return text.split(os.sep) if os.sep in text else text.split('/')

    @staticmethod
    def _as_version_(text):
        try:
            return int(text)
        except (ValueError, TypeError):
            return None if text == 'None' else text

    @staticmethod
    def _key_from_(keyby, hash, tag, version, signature=None):
        """Reconstruct a key from recorded fields, mirroring `Datablock.key`.

        *signature* is deferred: keying by it is rare, and resolving it may
        read a file the column only names.
        """
        if keyby is None:
            return None
        if keyby == 'hash':
            return hash
        if keyby == 'signature':
            return signature() if signature is not None else None
        if keyby == 'tag':
            return tag
        if keyby in ('taghash', 'tag_hash'):
            return hash if tag is None else f"{tag}/{hash[:8]}"
        if keyby == 'version_hash':
            return f"version={version}/{hash[:8]}" if version is not None else hash
        if keyby == 'version_shorthash':
            return f"version={version}/{hash[:8]}" if version is not None else hash[:8]
        if keyby in ('tag_version_hash', 'tag_version_shorthash'):
            parts = []
            if tag is not None:
                parts.append(tag)
            if version is not None:
                parts.append(f"version={version}")
            parts.append(hash[:8] if (keyby == 'tag_version_shorthash' or parts) else hash)
            return '/'.join(parts)
        return hash  # fallback

    @staticmethod
    def _unanchored_(text):
        """*text* without its leading specline anchor -- `$`, `@` or `#` -- if it has one."""
        stripped = text.lstrip()
        return stripped[1:] if stripped[:1] in ('$', '@', '#') else text

    def _recorded_text_(self, column, deslash):
        """The text of the side file *column* names, or None when the row has none."""
        val = self._entry.read(column, safe=True)
        return val.replace('\\', '') if (deslash and val) else val

    @staticmethod
    def _reject_rendering_choice_(what, kwargs):
        """Refuse `legacy*=` on a rendering that was already produced.

        They choose how a signature is PRODUCED, and this one was produced when
        the entry was written. Accepting and ignoring them would answer a
        question about one rendering with the text of another.
        """
        offending = sorted(k for k in kwargs
                           if k.startswith('legacy') and kwargs[k] is not None)
        if offending:
            raise TypeError(
                f"Pretty.{what}: {offending} choose how a signature is rendered, "
                f"but this row records one already rendered. Ask the datablock "
                f"itself ({what}(legacy_typing=...)) for another rendering."
            )


class BuildJournalEntry(pd.Series):
    """A single row from a Datablock journal, with convenience accessors.

    Inherits from `pandas.Series` so all standard pandas
    operations work, among them attribute access to the row's columns
    (`entry.anchor`, `entry.hash`, `entry.revision`, …) -- the raw
    recorded values, absent where the column was null. The Datablock-shaped
    view of the entry is `datablock`.
    """
    # pandas carries only the attributes named here across operations that
    # rebuild the object -- pickling among them. Without this, an entry that
    # crosses a process boundary (a Ray proxy, a multiprocessing executor)
    # arrives with its data intact but no `logger`, and the next method to log
    # dies with AttributeError. Mirrors `BuildJournalFrame._metadata`.
    _metadata = ['storage_options', 'logger']

    # Column-name chains, oldest spelling last. A journal written before a
    # rename still resolves, and one written after does not pay for the
    # fallback.
    COLUMN_CHAINS = {
        'note': ('note', 'message'),
        'signature': ('signature', 'subsignature', 'norm'),
        'identity': ('identity', 'manifest', 'type', 'signature', 'hashstr'),
        'manifest': ('manifest', 'passport'),
        'tree': ('tree', 'session', 'uuid'),
        'datalake': ('datalake', 'url'),
    }

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self,
                 series: pd.Series,
                 *,
                 storage_options: dict = None,
                 logger: Datalog = Datalog(name="BuildJournalEntry")):
        super().__init__(series)
        self.storage_options = storage_options or {}
        self.logger = logger

    def __tag__(self):
        return f"BuildJournalEntry:{self.get('anchor')}/{self.get('hash')}"

    # 2. Declared API ------------------------------------------------------

    def read(self, *things, raw: bool = False, deslash: bool = False, safe: bool = False):
        def read_thing(thing):
            target_attr = 'signature' if thing == 'norm' else ('note' if thing in ('note', 'message') else thing)
            # The COLUMN, not the accessor: the Datablock-shaped accessors are
            # methods now, and getattr would hand back a bound method whose
            # str() is its repr rather than the path the column holds.
            val = self.column(self, target_attr)
            if (val is not None and not (isinstance(val, float) and pd.isna(val))
                    and target_attr in RECORDED_DICTS + RECORDED_TEXTS and side_file(val) is None):
                # Recorded in the entry itself: a dict as its yaml, which is parsed as its side file was.
                if not raw and target_attr in RECORDED_DICTS and isinstance(val, str):
                    result = yaml.load(val, Loader=yaml.BaseLoader if safe else yaml.UnsafeLoader)
                else:
                    result = str(val)
            elif val is not None and not (isinstance(val, float) and pd.isna(val)):
                # An entry from before: the column names a side file. Where the entry
                # was read from: a host's own path, read over ssh.
                path = _on_fs_of_(str(val), self.get('journal_entry_path'))
                _, _ext = os.path.splitext(path)
                ext = _ext[1:] if _ext else ''
                try:
                    if raw or ext in ('txt', 'log'):
                        result = read_str(path, storage_options=self.storage_options)
                    elif ext == 'yaml':
                        result = read_yaml(path, safe=safe, storage_options=self.storage_options)
                    else:
                        result = str(val)
                except (FileNotFoundError, OSError):
                    self.logger.warning(f"read: {thing}: file not found, returning None: {path}")
                    result = None
            else:
                result = None
            self.logger.detailed(f"read: {thing}: >>\n{result}")
            return result
        if len(things) == 0:
            result = None
        elif len(things) == 1:
            result = read_thing(things[0])
        else:
            result = {thing: read_thing(thing) for thing in things}
        if deslash:
            if isinstance(result, dict):
                result = {k: v.replace('\\', '') if isinstance(v, str) else v for k, v in result.items()}
            elif isinstance(result, str):
                result = result.replace('\\', '')
        return result

    def eval(self, thing, *, debug: bool = False, context={}, eval: bool = False, deslash: bool = False, gitrepo=None, revision=None):
        exc = None
        thingstr = self.read(thing, raw=True)
        if deslash:
            thingstr = thingstr.replace('\\', '')
        r = None
        # Call this here because a new revision may need to be checked out
        gitwrkreposetup(revision=revision, gitrepo=gitrepo, reason=f"because of evaluating a BuildJournalEntry field {thing}")
        try:
            if eval:
                __eval__ = vars(datablocks)['eval']
                r = __eval__(thingstr)
            else:
                r = __eval__(thingstr, vars(datablocks), context)
        except Exception as exc:
            raise exc
        return r

    def instantiate(self, gitrepo=None, revision=None):
        if revision == 'journal_entry':
            revision = self.column(self, 'revision')
            self.logger.verbose(f"Instantiating {self.__tag__()} with revision from journal entry {revision}")
        else:
            self.logger.verbose(f"Instantiating {self.__tag__()} with revision {revision}")
        if gitrepo == 'journal_entry':
            gitrepo = self.column(self, 'gitrepo')
            self.logger.verbose(f"Instantiating {self.__tag__()} with gitrepo from journal entry {gitrepo}")
        else:
            self.logger.verbose(f"Instantiating {self.__tag__()} with gitrepo {gitrepo}")
        return self.eval('quote', eval=True, gitrepo=gitrepo, revision=revision)

    def inst(self, gitrepo=None, revision='journal_entry', *, remote=False, **remote_kwargs):
        """Rebuild this entry's Datablock by re-running its recorded `quote`.

        The default evaluates the quote in THIS interpreter. That can rewind the
        project repo but never `dbx`, which is already imported -- so a datablock
        whose hash depends on `dbx` rendering that has since changed comes back
        with a DIFFERENT hash, and therefore different paths, than the entry
        records. `rinst` (aka `trueinst`, `originst`) is the way around that.

        `remote=True` instantiates on a Ray worker pinned to this entry's own
        revision and returns a proxy (see `rinst`). Pass an existing
        `Remote` instead of `True` to reuse a worker; any other keyword
        arguments are forwarded to `remote`.
        """
        if remote is not False and remote is not None:
            return self.rinst(gitrepo=gitrepo, revision=revision,
                              handle=remote if isinstance(remote, Remote) else None,
                              **remote_kwargs)
        if gitrepo is None:
            gitrepo = databits.DBX_GIT_REPO
        if gitrepo is None:
            gitrepo = 'journal_entry'
        return self.instantiate(gitrepo=gitrepo, revision=revision)

    def rinst(self, gitrepo=None, revision='journal_entry', *, handle=None, **remote_kwargs):
        """Instantiate on a pinned Ray worker; return a proxy to the datablock THERE.

        Exactly equivalent to `inst` with `remote=`; that method does
        nothing but translate `remote=True` to `handle=None` and
        `remote=<Remote>` to `handle=<Remote>`, then call this. Every other
        argument, including *gitrepo*, means the same thing in both and reaches
        `remote` identically -- there is no behaviour reachable through one
        that is not reachable through the other.

        The datablock is constructed in a worker whose `dbx` and project repo were
        both pinned -- before that interpreter started -- to *revision*, which
        defaults to the one this entry recorded. Nothing but a handle comes back,
        so the datablock never has to survive a trip into an interpreter running
        different code. That is what makes the hash come out right:

            i = entry.inst(remote=True)
            i.hash        # == entry.hash, unlike the local inst()
            i.signaturestr()         # forwarded to the worker, result returned here

        *handle* reuses an existing `remote` worker instead of starting one
        per call; it is the caller's job to ensure it was pinned compatibly.

        The worker's `DBX_DATALAKE` is the datalake this entry recorded --
        the one the datablock was built in, as its host names it -- rather than
        this process's, which `remote` would otherwise pass on: a datablock whose
        quote leaves its datalake to the environment then finds its data
        wherever the worker is. Read over ssh, this process's names the host
        from outside, and a worker on that host could not reach it. An
        `env=` of the caller's is laid over it.

        From another machine, the worker is on a Ray cluster where the data
        are -- `SshRay` starts one there over ssh -- with *gitrepo* that
        host's repo paths, in the interpreter the entry records was its
        build's, `python`:

            python = BuildJournalEntry.column(entry, 'python')
            cluster = dbx.SshRay.session('host', python=python)
            datablock = entry.trueinst(address=cluster.address, gitrepo=BuildJournalEntry.column(entry, 'gitrepo'))

        The proxy forwards attribute and method access, but it is a
        `Remote`, not an `IJEPAsaurUSPoseStill`: `isinstance` is false,
        and implicit dunder protocols (`repr`, `len`, `[]`) are looked up on
        the type by the interpreter and so are not forwarded.
        """
        if handle is not None:
            ignored = sorted(remote_kwargs) + (['gitrepo'] if gitrepo is not None else [])
            if ignored:
                raise ValueError(
                    f"rinst: {ignored} configure a NEW worker and cannot be passed alongside "
                    f"an existing handle, whose pinning is already fixed"
                )
        if revision == 'journal_entry':
            revision = self.column(self, 'revision')

        quote = self.read('quote', raw=True)
        if quote is None:
            raise ValueError(f"{self.__tag__()} records no quote to instantiate from")

        if handle is None:
            env = {**({'DBX_DATALAKE': datalake} if (datalake := _writer_lake_(self)) else {}),
                   **(remote_kwargs.pop('env', None) or {})}
            handle = remote(revision=revision, gitrepo=gitrepo, env=env, **remote_kwargs)

        def _build():
            # Runs in the worker. dbx.eval resolves the leading '$' of the quote,
            # importing the project package -- from the pin, since the pin is on
            # that interpreter's path from the moment it started.
            import dbx
            return dbx.eval(quote)

        proxy = handle.run(_build)
        # Keep the pinned worker alive for as long as the caller holds the datablock.
        # The datablock lives in an actor of its own, but its class was imported from
        # the pinned worker's path, and the pin clones are owned by this process.
        if isinstance(proxy, Remote):
            proxy._origin = handle
        return proxy

    def trueinst(self, gitrepo=None, revision='journal_entry', *, handle=None, **remote_kwargs):
        """Alias for `rinst` -- the instantiation whose hash is the recorded one.

        Named for what distinguishes it from `inst`: the local one cannot
        rewind `dbx`, which is already imported, so a datablock whose identity
        depends on rendering that has since changed comes back under a hash the
        entry never had -- and paths that hold nothing. This one is pinned
        before its interpreter starts, so it comes back as the datablock that was
        actually built.
        """
        return self.rinst(gitrepo=gitrepo, revision=revision, handle=handle, **remote_kwargs)

    def originst(self, gitrepo=None, revision='journal_entry', *, handle=None, **remote_kwargs):
        """Alias for `trueinst`, naming the same thing from the other side.

        `trueinst` says which of the two instantiations is the true one; `originst`
        says what it reconstructs -- the ORIGINAL datablock, as the entry recorded it,
        under the rendering of its own revision.
        """
        return self.trueinst(gitrepo=gitrepo, revision=revision, handle=handle,
                             **remote_kwargs)

    @staticmethod
    def column(entry, name):
        """The first present value along *name*'s rename chain, or None.

        The way to read ANY column, rename chain or not. An entry is a Series
        built with `dropna` (see `Datablock.BuildJournal`), so a column that was
        recorded null is not merely None on the row -- its label is gone, and
        `entry.name` raises AttributeError where the reader expected None.
        """
        for candidate in BuildJournalEntry.COLUMN_CHAINS.get(name, (name,)):
            value = entry.get(candidate)
            if value is None or (isinstance(value, float) and pd.isna(value)):
                continue
            # A recorded `manifest` is the identity on 2026-12-08, the manifest otherwise: whichever it reads as.
            if candidate == 'manifest' and _is_recorded_manifest_(value) != (name == 'manifest'):
                continue
            return value
        return None

    # 3. Accessors ---------------------------------------------------------

    @property
    def pretty(self):
        """This entry's `Pretty`: the datablock as it was when the entry was written.

        The Datablock-shaped API lives there and ONLY there: nothing on this
        class forwards to it. `entry.paths` is the row's `paths` column --
        pandas attribute access, a string -- and calling it raises; the
        recorded mapping is `entry.pretty.paths()`.
        """
        return Pretty(self)

    # 4. Helpers -----------------------------------------------------------


class _Declaration_(str):
    """A topic's declaration, as `BuildJournalFrame.diff` compares and shows it: its own text, also as its repr."""

    def __repr__(self):
        return str(self)


class BuildJournalFrame(pd.DataFrame):
    _metadata = ['storage_options', 'logger', 'read_anchor', 'read_datalake', 'by_hash']

    # What `diff` compares, and what it shows for a hash that lacks a row's key.
    DIFF_MODES = ('signature', 'ops', 'topics')
    DIFF_NA = 'N/A'

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self,
                 df: pd.DataFrame|None,
                 *,
                 storage_options: dict = None,
                 parse_datetimes: bool = True,
                 logger: Datalog = Datalog(),
                 index: str | None = None,
                 unnormalized: bool = False,
                 read_anchor: str | None = None,
                 read_datalake: str | None = None,
                 by_hash: bool = False,
                 **filter_kwargs):
        """*df* read into a journal frame: normalized, filtered by *filter_kwargs*, indexed by *index*.

        *read_anchor* and *read_datalake* say what a stack read it for, when it
        hands it to the workers forming its datablocks: a datablock of that anchor, in
        that datalake, resolves its specializations against it, and any other
        datablock reads its own (`dbx.datablocks.forming_with_journal`). *by_hash*,
        for an empty frame read for no one, is `BY_HASH`: each datablock looks its
        own entries up by hash.
        """
        # Guard against an empty journal (no parquet files written yet).
        if df is None:
            df = pd.DataFrame()

        # Before filtering: a filter on 'identity' or 'signature' should mean the
        # same thing on every row, which is what normalising decides.
        if not unnormalized:
            df = normalize_journal_frame(df)

        # Process the dataframe before calling super().__init__()
        if parse_datetimes:
            if 'datetime' in df.columns and len(df) and not isinstance(df['datetime'].iloc[0], datetime.datetime): # TODO: use dtype?
                df['datetime'] = pd.to_datetime(df['datetime'], format=JOURNAL_DATETIME_FORMAT)
        df = filter_journal_frame(df, **filter_kwargs)

        if index is ...:
            index = 'id' if 'id' in df.columns else None
        if index is not None:
            if index in df.columns:
                df = df.set_index(index, drop=False)
            else:
                raise KeyError(f"Column {index!r} not found in journal DataFrame")

        # Initialize the DataFrame first
        super().__init__(df)
        
        # Set custom attributes AFTER super().__init__()
        self.storage_options = storage_options or {}
        self.logger = logger
        self.read_anchor, self.read_datalake, self.by_hash = read_anchor, read_datalake, by_hash

    def __call__(self, entry:int):
        return self.get(entry, dropna=True)

    @property
    def _constructor(self):
        return self._derived_

    # 2. Declared API ------------------------------------------------------

    def get(self, entry:int, *, dropna: bool = False):
        """Return the entry at LABEL *entry* (`.loc`, not `.iloc`).

        What a label is depends on how the frame was indexed. `dbx.buildjournal`
        indexes by `id` by default, so there *entry* is an entry's id.
        So does `ExecJournalEntry.buildjournal`. `index=None` and
        `Datablock.buildjournal` number the frame 0..N-1, and there
        a label is also a position. For a frame you sliced yourself, use
        `.iloc` for a position. A string label may be given by any prefix of it
        that no other label shares: see `_index_label_`.
        """
        entry = self.loc[_index_label_(self.index, entry)]
        if dropna:
            entry = entry.dropna()
        return BuildJournalEntry(entry, storage_options=self.storage_options)

    def diff(self, hashes=None, *args, mode: str = 'signature', differing: bool = True, **kwargs) -> pd.DataFrame:
        """How the datablocks *hashes* of this journal differ, as a frame: a column per hash, a row per difference.

        The first rows are each hash's `tag`, `VERSION` and `TOPICS` --
        their names -- always, whether or not they differ. Then one row per leaf
        of what *mode* compares whose values are not all the same:

            'signature'  the recorded signature, parsed -- `spec.x`, `spec.up.spec.y`,
                         `spec.evals[1].lr` inside a tuple of specs
            'ops'        the recorded ops -- the operational kwargs
            'topics'     the recorded TOPICS, a row per topic -- `masks`, `group.rows` --
                         each its declaration as recorded: its marker, file, columns or
                         schema, children, `over=` and `doc=`. A topic one hash lacks
                         is `DIFF_NA` there; the TOPICS header names them all

        With *differing* False every leaf is a row, whether or not the hashes
        agree on it: what they share, read beside what they do not.

        A hash lacking a row's key holds `DIFF_NA`. Values are compared by
        their `repr`, so `1` and `'1'` differ, as they do in a signature. The
        signature of an upstream datablock is its spec: a different upstream
        class shows as the keys one has and the other lacks. `.transpose()`
        puts the hashes in the rows.

        *hashes* is a list, each a pattern matched as a filter on `hash` is
        -- see `filter_journal_frame` -- so a truncated hash, a regex or a glob
        will do, as long as it matches exactly one hash of the frame. Each is
        read from its newest entry, which is the only one that matters for
        'ops': a hash's signature, version, topics and tag are the same in
        every entry, its ops are not.

        Called as pandas calls it -- no list of hashes -- it is pandas'
        `DataFrame.diff`.
        """
        if not isinstance(hashes, (list, tuple)):
            return super().diff(*([] if hashes is None else [hashes]), *args, **kwargs)
        if args or kwargs:
            raise TypeError(f"BuildJournalFrame.diff(hashes, mode=...): unexpected {args or ''}{kwargs or ''}")
        if mode not in self.DIFF_MODES:
            raise ValueError(f"BuildJournalFrame.diff: unknown mode {mode!r}: one of {self.DIFF_MODES}")
        if len(hashes) < 2:
            raise ValueError(f"BuildJournalFrame.diff: needs at least two hashes to compare, got {len(hashes)}")
        known = list(dict.fromkeys(self['hash'].dropna())) if 'hash' in self.columns else []
        headers, leaves = {}, {}
        for given in hashes:
            matches = [h for h in known if _match_journal_filter_(h, given)]
            if len(matches) != 1:
                raise LookupError(f"BuildJournalFrame.diff: {given!r} matches {len(matches)} hashes of the journal, "
                                  f"not one" + (f": {', '.join(str(h)[:12] for h in matches[:5])}" if matches else ''))
            rows = self[self['hash'] == matches[0]]
            if 'datetime' in rows.columns:
                rows = rows.sort_values('datetime', ascending=False)
            entry = BuildJournalEntry(pd.Series(rows.iloc[0]).dropna(), storage_options=self.storage_options)
            headers[given] = {'tag': entry.get('tag', self.DIFF_NA),
                              'VERSION': entry.get('version', self.DIFF_NA),
                              'TOPICS': tuple(entry.pretty.topics(short=True) or ())}
            leaves[given] = self._diff_leaves_(entry, mode)
        keys = list(dict.fromkeys(key for values in leaves.values() for key in values))
        shown = [key for key in keys
                 if not differing or len({repr(values.get(key, self.DIFF_NA)) for values in leaves.values()}) > 1]
        index = list(headers[hashes[0]]) + shown
        return pd.DataFrame({given: list(headers[given].values())
                                    + [leaves[given].get(key, self.DIFF_NA) for key in shown]
                             for given in hashes},
                            index=pd.Index(index, name=mode), dtype=object)

    def list(self, thing, *, take: str = 'last', sortby: Optional[str] = None, ascending: bool = False, raw: bool = False, safe: bool = False, dropna: bool = False):
        if take == 'last':
            unique_rows = self.groupby('hash').last()
        elif take == 'first':
            unique_rows = self.groupby('hash').first()
        elif take == 'all':
            unique_rows = self.set_index('hash')
        else:
            raise ValueError(f"Unknown take value: {take}")
        hashes = []
        datetimes = []
        entries = []
        for hash, row in unique_rows.iterrows():
            try:
                entry = None
                entry = BuildJournalEntry(row, storage_options=self.storage_options)
                th = None
                th = entry.read(thing, raw=raw, safe=safe)
                entries.append(th)
            except Exception as exc: 
                self.logger.silent(f"BuildJournalFrame: EXCEPTION when reading {thing}: {row=}, {entry=}, {th=}:\nEXCEPTION: {exc}")
                entries.append(pd.Series())
            datetimes.append(row.datetime if 'datetime' in row.index else None)
            hashes.append(hash)
        if raw:
            thingsframe = pd.DataFrame.from_dict({hash: entry for hash, entry in zip(hashes, entries)}, orient='index')
            thingsframe.columns = [thing]
            thingsframe.index.name = 'hash'
            thingsframe = thingsframe.reset_index()
        else:
            thingsframe = pd.DataFrame.from_records(entries)
        thingsframe['hash'] = hashes
        thingsframe['datetime'] = datetimes
        if dropna:
            thingsframe = thingsframe.dropna()
        if sortby is not None and sortby in thingsframe.columns:
            thingsframe = thingsframe.sort_values(sortby, ascending=ascending).set_index(sortby).reset_index() # force sortby to be the first column
        return thingsframe

    # 4. Helpers -----------------------------------------------------------

    @staticmethod
    def _diff_leaves_(entry, mode) -> dict:
        """What `diff` compares of *entry* under *mode*, flattened: `{dotted path: value}`.

        A dict is entered key by key, `spec.x.y`; so is a list or tuple that
        holds one, item by item, `spec.evals[1].adapter.lr` -- else a change
        deep inside a tuple of specs is the whole tuple, twice. A sequence of
        plain values stays one value: `('q_proj', 'k_proj')` reads whole.
        """
        def nested(node):
            return isinstance(node, dict) or (isinstance(node, (list, tuple)) and any(nested(c) for c in node))

        def flatten(node, path, out):
            if isinstance(node, dict) and node:
                for key, child in node.items():
                    flatten(child, f"{path}.{key}" if path else str(key), out)
            elif isinstance(node, (list, tuple)) and path and nested(node):
                for i, child in enumerate(node):
                    flatten(child, f"{path}[{i}]", out)
            elif path:
                out[path] = node
            return out

        if mode == 'ops':
            ops = entry.read('ops')
            return flatten(ops, '', {}) if isinstance(ops, dict) else {}
        if mode == 'topics':
            topics = entry.pretty.TOPICS
            if not isinstance(topics, dict):
                return {}
            return {key: _Declaration_(value._render_(doc=True)) if datablocks.is_topicmarker(value) else value
                    for key, value in flatten(topics, '', {}).items()}
        return flatten(entry.pretty.signature(), '', {})

    @classmethod
    def _derived_(cls, *args, **kwargs) -> 'BuildJournalFrame':
        """A frame pandas made out of one of these -- wrapped, not read again: it already was."""
        return _derived_frame_(cls, {'storage_options': {}, 'logger': Datalog(), 'read_anchor': None,
                                     'read_datalake': None, 'by_hash': False}, args, kwargs)


# The BuildJournals opened by `with` in the MAIN thread, innermost last. Every
# thread's scope unless it opened one of its own, and process-wide for that
# reason: a thread does not inherit context variables, and the datablocks a thread
# pool builds would otherwise write under another session -- silently.
_PROCESS_BUILDJOURNALS = []

# The session env files this process has written or found (`BuildJournal._env_`): each is looked for once.
_SESSION_ENVS_ = {}


# How a command session reaches a process dbx did not start -- a subprocess, a Slurm job, a cluster's
# Job: `dbx.exec` exports it for as long as the command runs, and a process that finds it set at import
# makes that session its default -- its datablocks, and any `dbx.exec` it runs, are the command's. Its
# datalake is the process's own DBX_DATALAKE. See `BuildJournal.command_session`.
SESSION_ENV = 'DBX_SESSION'


_PROCESS_BUILDJOURNALS_LOCK = threading.Lock()


# The BuildJournals opened by `with` in any OTHER thread: `.stack`, that
# thread's own. A thread that opens one does not change what its siblings see.
_THREAD_BUILDJOURNALS = threading.local()


class BuildJournal:
    """The build journal: how its entries are written and read, and the sessions they are written under.

    Reading and writing are class-level: `read`, `read_frame` and
    `read_entries` query storage, and `write` is how a datablock adds
    an entry. Both keep to ONE on-disk layout, which is why they live
    together: an entry of datablock B is:

        {B.anchorkeypath}/.journal/{fqcn}/journal/{hash}/{fqcn}-journal-{hash}-{dt}-{id}.parquet

    with its side files (spec, ops, quote, cite, repr, signature, type, note)
    beside it under `.journal/{fqcn}/{x}/{hash}/` -- see `path` --
    and `read` globs for exactly that under `{datalake}/{anchor}`.

    An INSTANCE is a session: a `session` id written to every entry made
    under it, and references to those entries (`written_entries`,
    `entry_ref`) -- what each is, never where it is filed.
    Constructing one touches no storage. Which session an entry goes under is
    never a datablock's to say -- a datablock has no journal of its own -- but
    `current`'s: the innermost `with BuildJournal()` open for this
    thread; else the innermost the main thread has open; else
    `DEFAULT_BUILDJOURNAL`, one per process, the bottom of every stack. So:

        with BuildJournal() as dj:
            run_pipeline()          # every datablock it builds, however deep
        dj.written_entries()        # ... wrote here, under dj.session: references

    which is how `dbx.exec` puts one command's datablocks under one session.
    Another process has a stack of its own, and a dbx executor that sends
    work there (multiprocessing, torch_multiprocessing, ray) opens the
    current session around it and brings its written entries back
    (`carry`); a multithreading executor does the same for its threads.
    `read_refs` reads the entries back, wherever they are filed by then.
    A session is operational, like `tree`: nothing about it reaches a
    datablock's identity.

    Every session also indexes what is written under it, in storage: one
    marker per entry, under `{datalake}/.sessions/{session}/`. A
    COMMAND session's -- the one a `dbx.exec` runs under, see
    `command_session` -- is under the datalake its exec journal is in; any
    other's -- a process's default, outside `dbx.exec` -- under the datalake
    of the datablock whose entry it is. It is written by whichever process
    writes the entry, so it holds what a worker wrote even when that worker
    never returned -- killed, or started by something other than a dbx
    executor -- and `session_entries` reads it back.
    """

    # The directory under a datalake the sessions are kept in, as `.pipelines` and `.exec` keep theirs: a
    # dot-directory, so `dbx.anchors` does not take it for an anchor.
    SESSIONS = '.sessions'

    # An anchor of more entry files than this is compacted one at a time, whatever `n_workers`
    # (`_one_large_at_a_time_`): its table, and the copies compaction makes, can be gigabytes, and eight
    # of them at once filled a 32 GiB container. Smaller ones go on alongside it.
    _LARGE_FILES_ = 5000
    _LARGE_LOCK_ = threading.Lock()

    # The rows `_write_compacted_` checks at a time, against what it read back.
    _CHECKED_ROWS_ = 10_000

    # What `diff` compares, and what it shows for a hash that lacks a row's key: `BuildJournalFrame`'s.
    DIFF_MODES = BuildJournalFrame.DIFF_MODES
    DIFF_NA = BuildJournalFrame.DIFF_NA

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self):
        self._session = str(uuid.uuid4())
        self._written = {}      # entry reference -> None: a set that keeps write order
        self._written_lock = threading.Lock()
        # Where this session's index goes; None for a session that keeps none.
        # Set by command_session(), and pinned then: a worker must index where
        # the command's exec journal is, not where its own environment says.
        self._datalake = None

    def __repr__(self):
        return f"dbx.BuildJournal(session={self._session!r})"

    def __getstate__(self):
        # The session and where it is indexed: a handle crosses process
        # boundaries with the work an executor sends out, and the copy that
        # arrives is the same journal session, not a new one -- otherwise one
        # command would be written under many. Its written entries stay here: the
        # copy collects its own, and the executor brings them back (collect()).
        return {'session': self._session, 'datalake': self._datalake}

    def __setstate__(self, state):
        self.__init__()
        self._session = state.get('session') or self._session
        self._datalake = state.get('datalake')

    def __enter__(self):
        stack = self._stack_()
        with _PROCESS_BUILDJOURNALS_LOCK:
            stack.append(self)
        return self

    def __exit__(self, *exc):
        stack = self._stack_()
        with _PROCESS_BUILDJOURNALS_LOCK:
            # The innermost entry of THIS handle: nesting one handle in itself
            # is legal, and exits out of order must not pop someone else's.
            for i in range(len(stack) - 1, -1, -1):
                if stack[i] is self:
                    del stack[i]
                    break
        return False

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # One handle per journal session, shared rather than copied: a copy
        # would split the session's written_entries() across objects nobody
        # holds.
        return self

    # 2. Declared API ------------------------------------------------------

    @staticmethod
    def current() -> 'BuildJournal':
        """The session an entry written NOW goes under: this thread's innermost `with`, the main thread's, or the default.

        Never None: `DEFAULT_BUILDJOURNAL` is the bottom of every stack.
        """
        own = getattr(_THREAD_BUILDJOURNALS, 'stack', None)
        with _PROCESS_BUILDJOURNALS_LOCK:
            if own:
                return own[-1]
            if _PROCESS_BUILDJOURNALS:
                return _PROCESS_BUILDJOURNALS[-1]
        return DEFAULT_BUILDJOURNAL

    @classmethod
    def command_session(cls) -> 'BuildJournal':
        """The session a `dbx.exec` command runs under: the one open, or a new one.

        Joined, not opened, when a session other than an unindexed default is
        current: an exec inside an exec, a command in a worker a dbx executor
        sent it to, or one in a process whose default is a command's (see
        `SESSION_ENV`). Either way it is indexed from here on, under
        the datalake the exec journal is written to.
        """
        dj = cls.current()
        if dj is DEFAULT_BUILDJOURNAL and dj._datalake is None:
            dj = cls()
        if dj._datalake is None:
            dj._datalake = default_datalake() or './dbx'
        return dj

    @contextlib.contextmanager
    def exported(self):
        """While open, this session is the default of every process started from this one.

        Through the environment -- `SESSION_ENV` -- which a subprocess, a Slurm
        job and a spawned worker inherit. What was set before is restored on exit.
        """
        saved = os.environ.get(SESSION_ENV)
        os.environ[SESSION_ENV] = self._session
        try:
            yield self
        finally:
            if saved is None:
                os.environ.pop(SESSION_ENV, None)
            else:
                os.environ[SESSION_ENV] = saved

    @classmethod
    def session_entries(cls,
                        session: str,
                        *,
                        datalake: str | None = None,
                        storage_options: dict | None = None) -> list:
        """The entry references indexed under *session*, in the order written; empty where there is no index.

        A session indexed before entries were referenced by `id` holds their
        paths instead: those are returned as they are, for `read_refs`.

        Every process's, from the index a command session keeps in storage --
        what `written_entries` cannot see in another process. *datalake* is
        where the exec journal is: `DBX_DATALAKE` by default.
        """
        datalake = datalake or default_datalake() or './dbx'
        fs, _ = fsspec.url_to_fs(datalake, **(storage_options if storage_options is not None
                                              else default_storage_options()))
        index = cls._index_dirpath_(datalake, session)
        try:
            markers = fs.glob(os.path.join(index, '*.txt'))
        except FileNotFoundError:
            return []
        if not markers:
            return []

        def read_marker(path):
            with fs.open(path, 'r') as f:
                dt, _, entry = f.read().partition('\n')
            return dt, entry.strip()

        with ThreadPoolExecutor(max_workers=_threads_(fs, min(8, len(markers)))) as ex:
            rows = list(ex.map(read_marker, markers))
        return [entry for _, entry in sorted(rows) if entry]

    @classmethod
    def list(cls,
             anchor,
             *,
             datalake=None,
             storage_options=None,
             log=None,
             n_workers=None,
             progress=None) -> 'list[str]':
        """Every entry file of *anchor*'s journal under *datalake*, sorted: what `read` reads.

        Full paths, protocol and all, as `read_frame` takes them -- so that a
        caller can list first, to know how many there are, and then read them.
        *progress*, a callable, is told `progress(desc, n, None)` as each
        directory level is listed, *n* the files found so far; there is no
        total until the listing is done. An exception it raises -- the user
        interrupting -- stops the listing. Raises FileNotFoundError when
        *anchor* has no directory under *datalake*.
        """
        log = log or Datalog()
        fs, anchordirpath, _ = cls._anchordir_(anchor, datalake,
                                               storage_options, log)
        return [fs_full_path(fs, f) for f in cls._list_(fs, anchordirpath, anchor, n_workers=n_workers or 8,
                                                        log=log, progress=progress)]

    @classmethod
    def read(cls,
             anchor,
             loc: int = None,
             *,
             iloc: int = None,
             datalake=None,
             storage_options=None,
             log=None,
             n_workers=None,
             index=None,
             unnormalized: bool = False,
             desc=None,
             progress=None,
             **filter_kwargs):
        """Read *anchor*'s journal under *datalake*: every entry, newest first, then filtered.

        The files `list` lists. *progress*: whether to show the read -- an INFO
        line around listing the files and a bar over reading them. None, the
        default, shows them only when *log* is verbose; a caller whose read
        the user is waiting on -- a stack resolving its datablocks'
        specializations -- passes True. A callable is told instead, as
        `progress(desc, done, total)`: while listing, *total* None and *done*
        the files found so far, as `list` tells it; while reading, the files
        read of *total*. An exception it raises stops the read and reaches
        the caller.

        Returns a `BuildJournalFrame`, or the one `BuildJournalEntry` at *loc*
        (a label) or *iloc* (a position). *datalake*
        defaults to `DBX_DATALAKE`.
        """
        log = log or Datalog()
        n_workers = n_workers or 8
        if loc is not None and iloc is not None:
            raise ValueError("Specify at most one of 'loc' and 'iloc', not both.")
        fs, anchordirpath, storage_options = cls._anchordir_(anchor, datalake,
                                                             storage_options, log)
        report = progress if callable(progress) else None

        with log_section(log, f"Retrieving journal files from {anchordirpath=}"):
            if progress is True:
                log.info(f"Listing the {anchor} journal files under {anchordirpath} ...")
            listing_started = time.time()
            parquet_files = cls._list_(fs, anchordirpath, anchor, n_workers=n_workers, log=log, progress=report)
            log.verbose(f"Retrieved {len(parquet_files)} parquet_files")
            if progress is True:
                log.info(f"Listed {len(parquet_files)} {anchor} journal files in {time.time() - listing_started:.0f} s; reading them")

        log.detailed(f"READING JOURNAL: from {anchordirpath=}, files: {parquet_files}")
        df = None
        desc = desc or f"Reading {anchor} journal files"
        if len(parquet_files) > 0:
            dfs = [d for d in BuildJournal._read_files_(fs, parquet_files, n_workers=n_workers, log=log, desc=desc,
                                                       progress=progress)
                   if d is not None]
            if dfs:
                df = pd.concat(dfs, ignore_index=True)
                df = BuildJournal._normalize_columns_(df)
            else:
                df = None
        frame = BuildJournalFrame(df, storage_options=storage_options, index=index,
                              unnormalized=unnormalized, **filter_kwargs)
        if loc is not None:
            result = BuildJournalEntry(frame.loc[_index_label_(frame.index, loc)].dropna(),
                                      storage_options=storage_options)
        elif iloc is not None:
            result = BuildJournalEntry(frame.iloc[iloc].dropna(), storage_options=storage_options)
        else:
            result = frame
        return result

    @classmethod
    def read_hash(cls,
                  anchor,
                  hash: str,
                  *,
                  tag: str | None = None,
                  version=None,
                  keyby: str | None = 'tag_version_shorthash',
                  datalake=None,
                  storage_options=None,
                  log=None,
                  n_workers=None) -> 'BuildJournalFrame | None':
        """The entries *anchor*'s journal holds for one datablock hash -- read from where that datablock's are filed.

        `read` reads every entry under *anchor* -- a walk of every datablock's
        directory -- and is then filtered. A datablock resolving its own
        specialization wants one hash's entries, and the path says where those
        are: `<anchor>/.dbx/<anchor>/journal/<hash>/` (where they were filed
        first) and the datablock's own `<anchor>/[<tag>/]version=<version>/<hash...>
        /.journal/<anchor>/journal/<hash>/`. The tag is in that path when
        *keyby* puts it there; when it does not, the directory under the tag
        is listed as well, where a build keyed by tag -- as every datablock was
        before 'version_shorthash' -- is filed. Those directories, and no
        others, are listed here.

        An anchor whose journal was compacted (`UNSAFE_compact`) holds its
        entries in one file, `COMPACTED`, and no longer in those directories:
        that file's rows for *hash* are read too -- only those, filtered as the
        file is read.

        None when none of them holds an entry -- the datablock was built under
        another tag, say, as a specialization allows -- and the caller reads
        the whole journal instead.
        """
        log = log or Datalog()
        if storage_options is None:
            storage_options = default_storage_options()
        url = datalake if datalake is not None else default_datalake()
        if datablocks.Datablock.is_specline(url):
            url = eval(url)
        fs, root = fsspec.url_to_fs(url, **(storage_options or {}))
        base = fs_full_path(fs, os.path.join(root, anchor))
        # Not the untagged directory for a tag-keyed datablock: one of thousands
        # under its anchor -- as tablets were, until 2026-10-17 -- and listing the
        # anchor for each is what looking by hash is there to avoid.
        if not tag:
            keydirs = [base]
        elif keyby in cls._TAG_KEYBYS_:
            keydirs = [os.path.join(base, tag)]
        else:
            keydirs = [base, os.path.join(base, tag)]
        datablock_dirs = [d for k in keydirs
                     for d in ([os.path.join(k, f"version={version}")] if version is not None else []) + [k]]
        # Expanded a level at a time, listing only where a level is a wildcard:
        # fs.glob walks everything under a pattern's last literal directory --
        # all of `.dbx/`, every datablock's journal -- to match a handful of files.
        patterns = [(base, [".dbx", "*", "journal", hash, "*.parquet"])] + [
            (d, [f"{hash[:8]}*", ".journal", "*", "journal", hash, "*.parquet"]) for d in datablock_dirs]
        files = []
        for prefix, levels in patterns:
            try:
                files.extend(f for f in _expand_levels_(fs, prefix, levels) if f not in files)
            except Exception as e:
                log.detailed(f"BuildJournal.read_hash: {prefix}/{'/'.join(levels)}: {e}")
        compacted = cls._read_compacted_hash_(fs, base, anchor, hash, log=log)
        if not files and compacted is None:
            return None
        log.detailed(f"BuildJournal.read_hash: {anchor} {hash[:8]}: {len(files)} file(s)"
                     + (f", {len(compacted)} compacted entr(ies)" if compacted is not None else ""))
        dfs = [d for d in cls._read_files_(fs, files, n_workers=n_workers or 8, log=log,
                                           desc=f"Reading {anchor} journal for {hash[:8]}") if d is not None]
        if compacted is not None:
            dfs.insert(0, compacted)
        if not dfs:
            return None
        df = cls._normalize_columns_(pd.concat(dfs, ignore_index=True))
        return BuildJournalFrame(df, storage_options=storage_options, hash=hash)

    @classmethod
    def diff(cls,
             hashes,
             mode: str = 'signature',
             *,
             differing: bool = True,
             anchor,
             datalake=None,
             storage_options=None,
             log=None,
             n_workers=None) -> pd.DataFrame:
        """`BuildJournalFrame.diff` of *anchor*'s whole journal: how the datablocks *hashes* differ in *mode*, every field with *differing* False."""
        frame = cls.read(anchor, datalake=datalake, storage_options=storage_options, log=log,
                         n_workers=n_workers, index=None)
        return frame.diff(list(hashes), mode=mode, differing=differing)

    @classmethod
    def read_frame(cls,
                   paths,
                   *,
                   storage_options=None,
                   log=None,
                   n_workers=None,
                   index: str | None = None,
                   unnormalized: bool = False,
                   progress=None,
                   **filter_kwargs) -> 'BuildJournalFrame':
        """The entries at *paths* -- journal entry files, as `written_entries` lists them.

        One row per path, in the order given, and read exactly as `read`
        reads a journal: the same legacy columns resolved, the same
        `journal_entry_path` recorded, and *index*, *unnormalized* and
        *filter_kwargs* taken as it takes them. With no *index* the rows are
        numbered 0..N-1. A path that cannot be read -- cleared since, say --
        is skipped with a warning, as `read` skips one. *progress* is
        taken as `read` takes it, for the reading.
        """
        paths = [str(p) for p in paths]
        if not paths:
            return BuildJournalFrame(None, storage_options=storage_options, index=index,
                                    unnormalized=unnormalized, **filter_kwargs)
        log = log or Datalog()
        n_workers = n_workers or 8
        if storage_options is None:
            storage_options = default_storage_options()
        fs, _ = fsspec.url_to_fs(paths[0], **storage_options)
        dfs = []
        for order, (path, d) in enumerate(zip(paths, BuildJournal._read_files_(
                fs, paths, n_workers=n_workers, log=log, progress=progress))):
            if d is not None:
                d['journal_entry_path'] = path
                d['__order__'] = order
                dfs.append(d)
        if not dfs:
            return BuildJournalFrame(None, storage_options=storage_options, index=index,
                                    unnormalized=unnormalized, **filter_kwargs)
        df = BuildJournal._normalize_columns_(pd.concat(dfs, ignore_index=True))
        df = df.sort_values('__order__').drop(columns=['__order__']).reset_index(drop=True)
        return BuildJournalFrame(df, storage_options=storage_options, index=index,
                                unnormalized=unnormalized, **filter_kwargs)

    @classmethod
    def read_entries(cls, paths, *, storage_options=None, log=None, n_workers=None) -> 'list[BuildJournalEntry]':
        """What `read_frame` reads, one `BuildJournalEntry` per path, in the order given."""
        frame = cls.read_frame(paths, storage_options=storage_options, log=log, n_workers=n_workers)
        return [frame.get(i, dropna=True) for i in range(len(frame))]

    @staticmethod
    def entry_ref(dblk, entry_id, journal=None) -> str:
        """The entry *entry_id* of *datablock*, as what it is and not where it is filed: a JSON string.

        Its datablock -- `anchor`, `hash` -- and its `id`, with what finding a
        datablock's entries by hash takes (`version`, `tag`, `keyby`,
        `datalake`): `read_refs` finds it again in its own file or, compacted
        since, in its anchor's compacted journal. *journal* is the directory
        under the datalake a journal of another kind keeps its anchors in --
        `PipeJournal.ANCHOR` -- and is left out for a datablock's own.
        """
        ref = {'anchor': dblk.anchor, 'hash': dblk.hash, 'id': entry_id, 'version': dblk.version,
               'tag': dblk.tag, 'keyby': dblk.keyby, 'datalake': dblk.datalake}
        if journal is not None:
            ref['journal'] = journal
        return json.dumps(ref, sort_keys=True, default=str)

    @classmethod
    def read_refs(cls,
                  refs,
                  *,
                  storage_options=None,
                  log=None,
                  n_workers=None,
                  index: str | None = None,
                  unnormalized: bool = False,
                  read_from: str | None = None,
                  **filter_kwargs) -> 'BuildJournalFrame':
        """The entries *refs* name, in the order given, as one `BuildJournalFrame`: as `read_frame` reads files.

        A reference is `entry_ref`'s: one entry. One with a `session`
        and no `id` is every entry of its datablock written under that session.
        Each datablock's entries are read once, by hash (`read_hash`), or from its
        anchor's whole journal when it is filed nowhere `read_hash` looks. A
        reference recording its `journal` -- a pipeline's, `PipeJournal.ANCHOR`
        -- is looked for there; one from before references recorded it, under
        its anchor and then under `PipeJournal.ANCHOR`.

        A reference records its `datalake` as its writer saw it, and
        *read_from* -- the datalake the references were read from -- says how
        the reader sees it (`_datalakes_seen_`): a datalake on an ssh host,
        written on the host as a bare path, is read over ssh from elsewhere,
        and one written over ssh is read as a bare path on the host itself. A
        datalake with a protocol of its own -- `gs://`, `abfss://` -- is the
        same to every reader.

        A path -- what a session recorded before references -- is read as
        `read_frame` reads one; `ExecJournalEntry` turns one whose file is gone
        into a session reference. An entry that cannot be found is skipped with
        a warning, as `read_frame` skips an unreadable file.
        """
        log = log or Datalog()
        if storage_options is None:
            storage_options = default_storage_options()
        parsed = [json.loads(str(r)) if str(r).lstrip().startswith('{') else str(r) for r in refs]
        keys = ('datalake', 'journal', 'anchor', 'hash', 'tag', 'version', 'keyby')
        dblks = {}
        for ref in parsed:
            if isinstance(ref, dict):
                dblks.setdefault(tuple(str(ref.get(k)) for k in keys), ref)
        def read_datablock(ref):
            # Where its journal keeps the anchor: said, or -- a reference from before it was -- a datablock's, then a pipeline's.
            places = ([os.path.join(ref['journal'], ref['anchor'])] if ref.get('journal')
                      else [ref['anchor'], os.path.join(PipeJournal.ANCHOR, ref['anchor'])])
            for lake in _datalakes_seen_(ref.get('datalake'), read_from):
                for anchor in places:
                    found = cls._read_datablock_({**ref, 'datalake': lake}, anchor, storage_options=storage_options,
                                             log=log, n_workers=1)  # the datablocks are read in parallel: not their files too
                    if found is not None:
                        return found
            return None

        # The datablocks at once, *n_workers* at a time: each is a few round trips to the datalake, over ssh seconds each.
        with ThreadPoolExecutor(max_workers=max(1, min(n_workers or 8, len(dblks)))) as pool:
            entries = dict(zip(dblks, pool.map(read_datablock, dblks.values())))
        dfs = []
        for ref in parsed:
            if isinstance(ref, str):
                path = _on_fs_of_(ref, read_from)
                fs, _ = fsspec.url_to_fs(path, **storage_options)
                (d,) = cls._read_files_(fs, [path], n_workers=1, log=log)
            else:
                rows = entries[tuple(str(ref.get(k)) for k in keys)]
                if rows is None or rows.empty:
                    d = None
                elif ref.get('id') is not None:
                    d = rows[rows['id'] == ref['id']]
                else:
                    d = rows[rows['session'] == ref.get('session')].sort_values('datetime')
                if d is None or d.empty:
                    log.warning(f"BuildJournal.read_refs: no entry {ref.get('id') or 'of session ' + str(ref.get('session'))} "
                                f"of {ref['anchor']}/{str(ref['hash'])[:8]}: skipped")
                    d = None
            if d is not None:
                d = d.copy()
                d['__order__'] = len(dfs)
                dfs.append(d)
        if not dfs:
            return BuildJournalFrame(None, storage_options=storage_options, index=index,
                                    unnormalized=unnormalized, **filter_kwargs)
        df = cls._normalize_columns_(pd.concat(dfs, ignore_index=True))
        df = df.sort_values('__order__', kind='stable').drop(columns=['__order__']).reset_index(drop=True)
        return BuildJournalFrame(df, storage_options=storage_options, index=index,
                                unnormalized=unnormalized, **filter_kwargs)

    @classmethod
    def write(cls,
              dblk,
              event: str,
              *,
              note: str = None,
              inline_note: bool = False,
              message: str = None,
              inline_message: bool = False,
              journal_prefix: str = '',
              redirection: 'str | dict | None' = None,
              columns: dict | None = None,
              cluster: str | None = None,
              run: str | None = None,
              id: str | None = None):
        """Write one journal entry for *event*, under `current`'s session, and return its `id`.

        `id` is a fresh uuid per call, and it is the only field that
        identifies a *row*.  Everything else on an entry describes the datablock
        or the moment: `hash` and `key` are shared by every entry of that
        datablock, `tree` by every entry of one build tree, and `datetime`
        is only as unique as its resolution -- two entries written inside the
        same microsecond, or by two processes at once, collide.  So a caller
        holding an `id` can address exactly the row it wrote, wherever it
        is filed -- its own file, or a compacted journal:

            id = datablock.write_journal_entry(event='note')
            entry = datablock.buildjournal(id=id, iloc=0)

        *id* is for an entry whose `id` is known before it is written: a
        pipeline's `create` entry has the pipeline's `id`, which the entries
        of its tree record as `pipeline`.

        Every call keeps its entry: each is a file of its own, named by its
        `id`, so a build leaves its `build:start` and its `build:end`.
        The session records the entry by reference -- `entry_ref`, what
        it is and not where it is filed -- for `read_refs` to find again.
        *journal_prefix* only prefixes the file's name.

        The datablock's spec, kwargs, quote, cite, repr, signature and type are
        recorded IN the entry -- the dicts as their yaml -- and so is the
        environment it was built in, `env`, as a dict, with the values of
        its secrets withheld: see `recorded_env`. Entries written before
        recorded the datablock's in side files, and the column the path; `read`
        reads either. Only a *note* not `inline_note` is still a side file.

        *redirection* -- an `entry_code` or a journal filter, normally passed
        by `UNSAFE_redirect` rather than directly -- is recorded IN the
        entry, in the `redirection` column. A redirection is what `read`
        falls back to when the data it wanted is gone, so it must not itself
        depend on a second file still being there.

        *cluster* and *run* say where the entry was written from: the name of the
        cluster and the id of the run on it (a Kube Job's name) -- by default
        `DBX_CLUSTER` and `DBX_RUN`, which a run's Job sets, so every entry its
        build writes carries them; None when written from no run. `job:*`
        entries name the run they are about (`dbx.clusters`).

        *columns* are recorded in the entry beside its own -- read back, they
        sit ahead of `event` -- for what a journal of another kind adds to
        every entry it writes, as `PipeJournal` adds `entrypath`. One may not
        replace a column of the entry's own.
        """
        if note is None and message is not None:
            note = message
        if not inline_note and inline_message:
            inline_note = inline_message

        if redirection is not None and not isinstance(redirection, (str, dict)):
            raise TypeError(
                f"redirection must be an entry_code str or a journal filter dict, "
                f"got {type(redirection).__name__}: {redirection!r}"
            )
        # A dict goes in as str(dict), the way 'paths' and 'topics' do -- one
        # parquet column cannot hold both a string and a mapping.
        redirection_value = redirection if (redirection is None or isinstance(redirection, str)) else str(redirection)
        dj = cls.current()
        entry_id = id if id is not None else (uuid.uuid4().hex[:16] if getattr(dblk, '_uuid16_', False)
                                              else str(uuid.uuid4()))
        dt = datetime.datetime.now().isoformat().replace(' ', '-').replace(':', '-')
        code_seed = f"{dblk.hash}:{dblk.tree}:{dt}:{event}:{entry_id}"
        code = hashlib.sha256(code_seed.encode('utf-8')).hexdigest()[:32]

        # A note is the entry's own, not the instance's: named by the entry's id too, so a second note
        # from the same instance -- same `datablock.dt` -- is a file of its own, not the first one overwritten.
        if note is not None and not inline_note:
            cls._write_text_(dblk, 'note', note, filename_prefix=f"{entry_id}-")
            note_path = cls.path(dblk, 'note', 'txt', filename_prefix=f"{entry_id}-")
            note_val = note_path
        else:
            note_val = note
        # The capture this process's output is going to, if any -- a datablock
        # does no capturing of its own. Its path is recorded before it exists:
        # a capture is uploaded when it closes, after the build that wrote here.
        capture = OutputCapture.current()
        record = cls._datablock_record_(dblk)
        # A file per entry, named by it: no entry overwrites another, whatever instance writes it.
        journal_dir = cls.dirpath(dblk, 'journal')
        cls._lake_(dblk)[0].makedirs(journal_dir, exist_ok=True)
        journal_path = os.path.join(journal_dir,
                                    f'{journal_prefix}{dblk.fqcn}-journal-{dblk.hash}-{dt}-{entry_id}.parquet')
        df = pd.DataFrame.from_records([{'datetime': dt,
                                         'build:start:datetime': dblk._build_start_dt,
                                         'build:end:datetime': dblk._build_end_dt,
                                         **{k: record[k] for k in ('version', 'dbx_version', 'revision', 'datalake',
                                                              'anchor', 'doc', 'vardocs', 'hash', 'keyby', 'key',
                                                              'anchorkeypath', 'code', 'tree', 'pipeline')},
                                         'session': dj.session,
                                         'id': entry_id,
                                         'cluster': cluster if cluster is not None else _env_.DBX_CLUSTER,
                                         'run': run if run is not None else _env_.DBX_RUN,
                                         **{k: record[k] for k in ('tag', 'description', 'topics', 'paths', 'slices')},
                                         'log': capture.path if capture is not None else None,
                                         'event': event,
                                         'redirection': redirection_value,
                                         **{k: record[k] for k in ('manifest', 'spec', 'ops', 'quote', 'cite', 'signature',
                                                              'identity', 'repr')},
                                         'env': dj._env_(getattr(dblk, 'datalake', None),
                                                         getattr(dblk, 'storage_options', None)),
                                         'note': note_val,
                                         'gitrepo': databits.DBX_GIT_REPO,
                                         'wrkrepo': databits.DBX_USE_WORK_REPO,
                                         # The interpreter that wrote this -- the build's own, in
                                         # whatever env it ran -- and its host: where trueinst()
                                         # can run the datablock again, its code pinned by revision.
                                         'python': sys.executable,
                                         'host': socket.gethostname(),
        }])
        if columns:
            clash = sorted(set(columns) & set(df.columns))
            if clash:
                raise ValueError(f"{cls.__name__}.write: columns {clash} are the entry's own")
            for name, value in columns.items():
                df[name] = [value]
        fs, _, keydir = cls._lake_(dblk)
        # Shared with every other writer, exclusive of a compaction of the anchor (`_journal_lock_`).
        with cls._journal_lock_(cls._anchor_dir_of_(keydir, dblk.key), 'shared', log=dblk.log), \
                fs.open(journal_path, 'wb') as f:
            df.to_parquet(f)
        ref = cls.entry_ref(dblk, entry_id, journal=getattr(cls, 'ANCHOR', None))
        if dj._record_(ref):
            dj._index_(dblk, ref, entry_id, dt)
        
        tagstr = f"with tag {repr(dblk.tag)} " if dblk.tag is not None else ""
        dblk.log.debug(f"WROTE JOURNAL entry {entry_id} for event {repr(event)} {tagstr}"
                         f"to journal_path {journal_path}")
        return entry_id

    def written_entries(self):
        """A reference to every journal entry written under this session, in the order written: see `entry_ref`.

        In another process the session is a copy, which collects its own list;
        work sent there by a dbx executor brings that list back: see
        `carry`. `read_refs` reads the entries.
        """
        with self._written_lock:
            return list(self._written)

    def carry(self, callables, output_capture: 'OutputCapture | None' = None) -> 'list':
        """*callables* wrapped to run under this session in a worker: `JournaledCallable`\\ s.

        For an executor about to hand work to another process, which this
        one's stack does not reach, or to another thread, which may have
        opened a `with` of its own. Each wrapper runs its callable inside
        this handle -- in another process, a copy with the same session --
        and returns its value with the entries it wrote, a
        `JournaledResult`, for `collect` to take back here.

        *output_capture*, the `OutputCapture` open here, if any, goes with
        them: a call that lands in another process runs inside a capture of
        its own, and its result carries that capture's path home too, for
        `OutputCapture.collect`.
        """
        return [JournaledCallable(c, self, output_capture) for c in callables]

    def collect(self, payload):
        """The value a `carry` wrapper returned, its written entries added to this handle's.

        Anything that is not a `JournaledResult` is handed back unchanged:
        the None of a result that never arrived, say.
        """
        if not isinstance(payload, JournaledResult):
            return payload
        for ref in payload.buildjournal_entries:
            self._record_(ref)
        return payload.value

    def collect_raised(self, exc: BaseException) -> None:
        """Add the entries behind an executor's *exc* to this handle's: the failed call's, and its siblings'.

        A failed build writes an entry too -- `build:exception` -- and the
        `carry` wrapper sends its entries home on the exception, as
        `buildjournal_entries`, since an exception is all a failure returns.
        The calls that succeeded before it are on the exception as well, as
        `executor_payloads`: an executor that raises returns no results, and
        keeps the ones that arrived there instead.
        """
        self.collect(JournaledResult(None, getattr(exc, 'buildjournal_entries', None) or []))
        for payload in getattr(exc, 'executor_payloads', None) or []:
            self.collect(payload)

    @classmethod
    def path(cls, dblk, x, ext=None, *, ensure_dirpath: bool = True, filename_prefix: str = ''):
        """The file *datablock*'s artefact *x* is written to: `.journal/{fqcn}/{x}/{hash}/`, per instance.

        Named by `datablock.dt`, which is fixed per live instance -- so every
        write of *x* from one instance lands on the same file.
        """
        xdir = cls.dirpath(dblk, x)
        if ensure_dirpath:
            cls._lake_(dblk)[0].makedirs(xdir, exist_ok=True)
        if ext is None:
            ext = x
        return os.path.join(xdir, f'{filename_prefix}{dblk.fqcn}-{x}-{dblk.hash}-{dblk.dt}.{ext}')

    @classmethod
    def dirpath(cls, dblk, x='journal'):
        """The directory holding *datablock*'s artefact *x* -- for `'journal'`, this datablock's entries and no others."""
        return os.path.join(cls._lake_(dblk)[2], ".journal", dblk.fqcn, x, dblk.hash)

    @classmethod
    def write_as(cls,
                 entry: 'BuildJournalEntry',
                 event: str,
                 *,
                 note: str | None = None,
                 redirection: 'str | dict | None' = None,
                 columns: dict | None = None,
                 cluster: str | None = None,
                 run: str | None = None,
                 storage_options=None) -> str:
        """Write an entry for *event* for the datablock *entry* records, as `write` would, from the entry alone.

        For a datablock with no live instance to write through -- its class
        renamed or gone, or rendering since changed its hash -- as
        `Datablock.UNSAFE_consolidate_redirection` redirects back to where its
        data went. What the entry records of the datablock -- identity, paths,
        spec, quote and the rest -- is copied; the moment (`datetime`, `id`,
        `session`, `event`) and the process (`env`, `host`, `python`) are
        this write's. *note* (a side file), *redirection*, *columns*, *cluster*
        and *run* as `write`'s. Filed where the datablock's own entries are,
        under its `anchorkeypath` (`_journals_of_`); returns its `id`.
        """
        if storage_options is None:
            storage_options = default_storage_options()
        akp = BuildJournalEntry.column(entry, 'anchorkeypath')
        anchor = BuildJournalEntry.column(entry, 'anchor')
        hash = BuildJournalEntry.column(entry, 'hash')
        fs, _ = fsspec.url_to_fs(akp, **storage_options)
        journals = cls._journals_of_(entry)
        fqcns = [os.path.basename(p.rstrip('/')) for p in fs.ls(journals, detail=False)] if fs.exists(journals) else []
        fqcn = fqcns[0] if len(fqcns) == 1 else anchor
        dj = cls.current()
        entry_id = str(uuid.uuid4())
        dt = datetime.datetime.now().isoformat().replace(' ', '-').replace(':', '-')
        row = {k: BuildJournalEntry.column(entry, k) for k in cls._DATABLOCK_COLUMNS_}
        row.update({'datetime': dt,
                    'session': dj.session,
                    'id': entry_id,
                    'cluster': cluster if cluster is not None else _env_.DBX_CLUSTER,
                    'run': run if run is not None else _env_.DBX_RUN,
                    'event': event,
                    'redirection': redirection if (redirection is None or isinstance(redirection, str))
                    else str(redirection),
                    'env': dj._env_(_writer_lake_(entry), storage_options),
                    'gitrepo': databits.DBX_GIT_REPO,
                    'wrkrepo': databits.DBX_USE_WORK_REPO,
                    'python': sys.executable,
                    'host': socket.gethostname()})
        if columns:
            clash = sorted(set(columns) & set(row))
            if clash:
                raise ValueError(f"{cls.__name__}.write_as: columns {clash} are the entry's own")
            row.update(columns)
        if note is not None:
            note_dir = os.path.join(journals, fqcn, 'note', hash)
            fs.makedirs(note_dir, exist_ok=True)
            row['note'] = os.path.join(note_dir, f'{entry_id}-{fqcn}-note-{hash}-{dt}.txt')
            write_str(note, row['note'], storage_options=storage_options)
        journal_dir = os.path.join(journals, fqcn, 'journal', hash)
        fs.makedirs(journal_dir, exist_ok=True)
        path = os.path.join(journal_dir, f'{fqcn}-journal-{hash}-{dt}-{entry_id}.parquet')
        anchor_dir = cls._anchor_dir_of_(os.path.dirname(journals.rstrip('/')), BuildJournalEntry.column(entry, 'key'))
        with cls._journal_lock_(anchor_dir, 'shared'), fs.open(path, 'wb') as f:
            pd.DataFrame.from_records([row]).to_parquet(f)
        return entry_id

    @staticmethod
    def _journals_of_(entry) -> str:
        """The `.journal` directory the datablock *entry* records keeps its entries in: under its `anchorkeypath`."""
        return os.path.join(BuildJournalEntry.column(entry, 'anchorkeypath'), '.journal')

    @classmethod
    def owner_entry(cls, path: str, *, datalake=None, storage_options=None) -> 'BuildJournalEntry | None':
        """The newest journal entry of the datablock whose directory holds *path*, or None.

        Found by its journal, never its class: the nearest directory above *path*
        with a `.journal` of entries for itself is that datablock's
        `anchorkeypath`; a datablock whose entries were compacted
        (`UNSAFE_compact`) is found in its anchor's journal, the first directory
        of *path* under *datalake*.
        """
        datalake = datalake or default_datalake()
        if storage_options is None:
            storage_options = default_storage_options()
        fs, root = fsspec.url_to_fs(datalake, **storage_options)
        root = fs._strip_protocol(root).rstrip('/')
        path = fs._strip_protocol(path).rstrip('/')
        if not path.startswith(root + '/'):
            return None
        d = os.path.dirname(path)
        while d.startswith(root + '/'):
            files = fs.glob(os.path.join(d, '.journal', '*', 'journal', '*', '*.parquet'))
            frames = [df for df in cls._read_files_(fs, files, n_workers=8, log=Datalog()) if df is not None]
            entry = (cls._newest_at_(cls._normalize_columns_(pd.concat(frames, ignore_index=True)), d)
                     if frames else None)
            if entry is not None:
                return entry
            d = os.path.dirname(d)
        anchor = os.path.relpath(path, root).split(os.sep)[0]
        try:
            journal = cls.read(anchor, datalake=datalake, storage_options=storage_options)
        except FileNotFoundError:
            return None
        if journal is None or len(journal) == 0 or 'anchorkeypath' not in journal.columns:
            return None
        akps = journal['anchorkeypath'].astype(str).map(lambda a: fs._strip_protocol(a).rstrip('/'))
        holding = akps[akps.map(lambda a: path.startswith(a + '/'))]
        if holding.empty:
            return None
        return cls._newest_at_(journal, max(holding, key=len))

    @classmethod
    def redirection_references(cls, anchors=None, *, datalake=None, storage_options=None) -> dict:
        """Every redirected datablock under *anchors* -- every anchor of *datalake* by default -- and where it reads:
        `{anchorkeypath: {topic: path}}`, a group's topics as `group/topic`.

        A datablock is redirected while its hidden `.redirection` topic is there
        (`Datablock.redirected`), and reads what its `paths.yaml` names: it is
        what is listed, a few directory levels under each anchor, rather than
        every journal read. What these name is what removing data must spare
        (`UNSAFE_consolidate_redirection`'s *clear*).
        """
        datalake = datalake or default_datalake()
        if storage_options is None:
            storage_options = default_storage_options()
        fs, root = fsspec.url_to_fs(datalake, **storage_options)
        if anchors is None:
            anchors = cls._anchors_(datalake, storage_options)
        anchors = [anchors] if isinstance(anchors, str) else list(anchors)
        with ThreadPoolExecutor(max_workers=_threads_(fs, max(1, min(16, len(anchors))))) as ex:
            found = list(ex.map(lambda anchor: cls._redirected_dirs_(fs, os.path.join(root, anchor)), anchors))
        references = {}
        for akp in (akp for dirs in found for akp in dirs):
            paths = read_yaml(fs_full_path(fs, os.path.join(akp, '.redirection', 'paths.yaml')),
                              storage_options=storage_options) or {}
            references[fs_full_path(fs, akp)] = dict(cls._flat_paths_(paths))
        return references

    @classmethod
    def UNSAFE_consolidate_redirections(cls,
                                        anchors=None,
                                        *,
                                        clear: bool = False,
                                        redirect_back: bool = False,
                                        link: bool = True,
                                        overwrite: bool = False,
                                        dry_run: bool = True,
                                        datalake=None,
                                        storage_options=None,
                                        OVERRIDE: bool = False) -> pd.DataFrame:
        """`Datablock.UNSAFE_consolidate_redirection` for every redirected datablock under *anchors*, every anchor by
        default: one row per datablock, its report.

        Each is found by its hidden `.redirection` topic (`redirection_references`)
        and constructed from its newest journal entry's quote, here, at this
        revision; one that does not construct, or comes back as another datablock
        -- its class renamed or gone, its rendering changed -- is skipped, and
        says so, as is one whose redirected data is not there, or that another
        process holds a lock on (`dbx.db`). With *clear*, what
        every other redirection in the whole lake reads is spared -- not only
        those under *anchors* -- and a datablock consolidated stops counting as a
        reader, so data two datablocks read goes with the second of them.

        A dry run by default: says what would be done, and journals nothing.
        Otherwise every outcome is journaled on its datablock -- one not
        constructed, through its entry (`write_as`) -- and
        `consolidation_reports` reads them back. *clear*, *redirect_back*,
        *link* and *overwrite* are `UNSAFE_consolidate_redirection`'s.
        """
        from . import db  # Circular: dbx.db imports dbx.journals.
        datalake = datalake or default_datalake()
        if storage_options is None:
            storage_options = default_storage_options()
        references = cls.redirection_references(datalake=datalake, storage_options=storage_options)
        if anchors is None:
            candidates = sorted(references)
        else:
            anchors = [anchors] if isinstance(anchors, str) else list(anchors)
            candidates = sorted(cls.redirection_references(anchors, datalake=datalake,
                                                           storage_options=storage_options))
        if not dry_run and not UNSAFE_allowed(
                f"{cls.__name__}.UNSAFE_consolidate_redirections of {len(candidates)} datablock(s) under {datalake}",
                OVERRIDE=OVERRIDE):
            return None
        rows = []
        for akp in candidates:
            entry = cls.owner_entry(os.path.join(akp, '.redirection'), datalake=datalake,
                                    storage_options=storage_options)
            dblk, why = cls._consolidating_datablock_(entry, akp)
            if dblk is None:
                report = {'anchor': BuildJournalEntry.column(entry, 'anchor') if entry is not None else None,
                          'hash': BuildJournalEntry.column(entry, 'hash') if entry is not None else None,
                          'anchorkeypath': akp,
                          'status': 'skipped',
                          'why': why}
                if entry is not None and not dry_run:
                    cls.write_as(entry, 'UNSAFE_consolidate_redirection:SKIPPED',
                                 columns={'consolidation': yaml.safe_dump(report, sort_keys=False)},
                                 storage_options=storage_options)
                rows.append(report)
                continue
            try:
                report = dblk.UNSAFE_consolidate_redirection(clear=clear, redirect_back=redirect_back, link=link,
                                                             overwrite=overwrite, references=references,
                                                             dry_run=dry_run, OVERRIDE=True)
            except db.LockHeld as e:
                # Another process builds or reads it: left as it is, for a later pass.
                report = {'anchor': dblk.anchor, 'hash': dblk.hash, 'anchorkeypath': akp, 'status': 'skipped',
                          'why': str(e)}
            if report['status'] == 'consolidated':
                references.pop(akp, None)
            rows.append(report)
        return pd.DataFrame(rows)

    @classmethod
    def consolidation_reports(cls,
                              anchors=None,
                              *,
                              datalake=None,
                              storage_options=None,
                              n_workers=None) -> pd.DataFrame:
        """What consolidating redirections did under *anchors* -- every anchor of *datalake* by default -- newest first:
        one row per journaled outcome, its report's fields as columns.

        `UNSAFE_consolidate_redirection` journals each consolidation, or why it
        was skipped (`event` `UNSAFE_consolidate_redirection`, `...:SKIPPED`),
        and each datablock it redirected back (`UNSAFE_redirect`, with
        `consolidated_into`): every entry with a `consolidation` report.
        """
        datalake = datalake or default_datalake()
        if storage_options is None:
            storage_options = default_storage_options()
        if anchors is None:
            anchors = cls._anchors_(datalake, storage_options)
        anchors = [anchors] if isinstance(anchors, str) else list(anchors)
        rows = []
        for anchor in anchors:
            try:
                journal = cls.read(anchor, datalake=datalake, storage_options=storage_options, n_workers=n_workers)
            except FileNotFoundError:
                continue
            if journal is None or 'consolidation' not in journal.columns:
                continue
            for _, entry in journal[journal['consolidation'].notna()].iterrows():
                rows.append({'datetime': entry.get('datetime'),
                             'anchor': entry.get('anchor'),
                             'hash': entry.get('hash'),
                             'anchorkeypath': entry.get('anchorkeypath'),
                             'event': entry.get('event'),
                             'session': entry.get('session'),
                             **(yaml.safe_load(entry['consolidation']) or {})})
        columns = ['datetime', 'anchor', 'hash', 'anchorkeypath', 'event', 'session', 'status', 'why', 'topics',
                   'cleared', 'kept', 'redirected_back', 'consolidated_into', 'topic', 'from', 'to']
        frame = pd.DataFrame(rows)
        frame = frame.reindex(columns=[c for c in columns if c in frame.columns]
                              + [c for c in frame.columns if c not in columns])
        return frame.sort_values('datetime', ascending=False, ignore_index=True) if len(frame) else frame

    # 3. Accessors ---------------------------------------------------------

    @property
    def session(self):
        """This handle's session: generated when it is constructed, and fixed for its lifetime.

        Written to every entry made under it, so a journal can be cut by the
        command -- or whoever opened the `with` -- that wrote it, across
        build trees and processes. Survives pickling and copying with the handle.
        """
        return self._session

    # 4. Helpers -----------------------------------------------------------

    # What an entry records of its datablock (`_datablock_record_`'s columns, and the repo it came from): what
    # `write_as` copies from an entry to the next one it writes.
    _DATABLOCK_COLUMNS_ = ('version', 'dbx_version', 'revision', 'datalake', 'anchor', 'doc', 'vardocs', 'hash',
                           'keyby', 'key', 'anchorkeypath', 'code', 'tree', 'pipeline', 'tag', 'description', 'topics', 'paths',
                           'slices', 'manifest', 'spec', 'ops', 'quote', 'cite', 'signature', 'identity', 'repr')
    # How many directory levels under its anchor a datablock's `anchorkeypath` may be, at most
    # (`redirection_references`): `version=<v>/<hash>`, a tag above it, a Datastack's datablock below.
    _MAX_KEY_DEPTH_ = 5

    @staticmethod
    def _refuse_unlocked_(what: str, dry_run: bool, allow_unlocked: bool):
        """Refuse *what*, a compaction, without `DBX_DB`: its exclusive lock is then a no-op, and an entry written while
        it runs may be removed unread. A dry run removes nothing; *allow_unlocked* is the caller's word that nothing
        writes to the journal meanwhile."""
        from . import db  # Circular: dbx.db imports dbx.journals.
        if not dry_run and not allow_unlocked and not db.enabled():
            raise RuntimeError(f"{what}: DBX_DB is not set, so the journal is not locked and an entry written meanwhile "
                               f"may be removed unread. Source the DBX_DB file (dbx.db) and run it again, or pass "
                               f"allow_unlocked=True when nothing writes to the journal while it runs.")

    @staticmethod
    def _without_duplicates_(table):
        """*table* without a second row of an `id` it holds already: what a compaction stopped between writing its file
        and removing the files it read leaves for the next one. Rows without an id all stay."""
        if 'id' not in getattr(table, 'columns', ()):
            return table
        return table[~(table['id'].notna() & table['id'].duplicated())].reset_index(drop=True)

    @staticmethod
    def _journal_lock_(anchor_dir: str, mode: str, *, log=None):
        """A *mode* lock on the journal of the anchor at *anchor_dir* (`dbx.db`; a no-op without `DBX_DB`): shared by every
        entry written, exclusive for its compaction (`UNSAFE_compact`), which removes the entry files it read -- so no
        entry lands while one runs, to be removed unread or left out. Waited for either way: a write is a moment, and a
        compaction minutes. Keyed by `{anchor_dir}/.journal`, apart from any datablock's lock.
        """
        from . import db  # Circular: dbx.db imports dbx.journals.
        return db.lock(os.path.join(anchor_dir.rstrip('/'), '.journal'), mode, wait=True, log=log)

    @staticmethod
    def _anchor_dir_of_(keydir: str, key) -> str:
        """The anchor's directory of a datablock's *keydir*, `{anchor dir}/{key}`: where its anchor's journal is compacted."""
        keydir = str(keydir).rstrip('/')
        key = str(key or '').strip('/')
        return keydir[:-len(key) - 1] if key and keydir.endswith(f"/{key}") else os.path.dirname(keydir)

    @staticmethod
    def _flat_paths_(paths: dict, prefix: str = ''):
        """`(topic, path)` for each leaf of *paths*, a redirection's `{topic: path}`; a group's as `group/topic`."""
        for name, path in (paths or {}).items():
            topic = f"{prefix}{name}"
            if isinstance(path, dict):
                yield from BuildJournal._flat_paths_(path, f"{topic}/")
            elif isinstance(path, str):
                yield topic, path

    @classmethod
    def _redirected_dirs_(cls, fs, anchordirpath: str) -> list:
        """The directories of the redirected datablocks under *anchordirpath*: those with `.redirection/paths.yaml`.

        Walked level by level, and not below a datablock's own directory -- one
        with a `.journal` or a `.redirection` -- so a datablock's topics, a
        thousand videos say, are never listed; nor below `_MAX_KEY_DEPTH_`.
        The anchor's own directory is walked whatever it holds: its `.journal`
        is the compacted journal (`UNSAFE_compact`), not a datablock's.
        """
        redirected, level = [], [anchordirpath]
        for depth in range(cls._MAX_KEY_DEPTH_):
            below = []
            for d in level:
                try:
                    entries = fs.ls(d, detail=True)
                except (FileNotFoundError, NotADirectoryError):
                    continue
                names = {os.path.basename(e['name'].rstrip('/')): e for e in entries}
                if '.redirection' in names and fs.exists(os.path.join(d, '.redirection', 'paths.yaml')):
                    redirected.append(d)
                if depth and ('.journal' in names or '.redirection' in names):
                    continue
                below.extend(e['name'] for name, e in names.items()
                             if e['type'] == 'directory' and not name.startswith('.'))
            level = below
        return redirected

    @staticmethod
    def _newest_at_(frame: pd.DataFrame, akp: str) -> 'BuildJournalEntry | None':
        """The newest of *frame*'s entries whose `anchorkeypath` is *akp* -- the protocol aside -- or None."""
        if 'anchorkeypath' not in frame.columns:
            return None
        bare = lambda a: str(a).split('://', 1)[-1].rstrip('/')
        rows = frame[frame['anchorkeypath'].map(bare) == bare(akp)]
        if rows.empty:
            return None
        row = rows.sort_values('datetime', ascending=False).iloc[0]
        return BuildJournalEntry(row.dropna())

    @staticmethod
    def _consolidating_datablock_(entry: 'BuildJournalEntry | None', akp: str) -> tuple:
        """The datablock at *akp*, constructed from its newest *entry* here: `(it, None)`, or `(None, why not)`."""
        if entry is None:
            return None, "no journal entry of it to construct it from"
        try:
            dblk = entry.instantiate()
        except Exception as e:
            return None, f"does not construct at this revision: {type(e).__name__}: {e}"
        bare = lambda a: str(a).split('://', 1)[-1].rstrip('/')
        if bare(dblk.anchorkeypath) != bare(akp):
            return None, (f"constructs at this revision as another datablock, {dblk.anchorkeypath}: its class or "
                          f"its rendering changed")
        return dblk, None

    @staticmethod
    def _datablock_record_(dblk) -> dict:
        """What an entry records of *datablock* itself, column by column, as `write` records it.

        The datablock's half of an entry: not the moment (`datetime`, `event`,
        `session`, `id`), nor the process (`env`, `log`, `host`). A live
        datablock's `pretty` is a `Pretty` over this, so it reads as an entry
        written for it now would.
        """
        TOPICS = getattr(dblk, 'TOPICS', None)
        topics = ({name: copy.deepcopy(node) for name, node in TOPICS.items()} if isinstance(TOPICS, dict)
                  else {topic: datablocks.DIRTOPIC for topic in dblk.topics()})
        # What can be read from it, which a table's TOPICS do not say: its tablets' slices, and upstream's.
        readable = getattr(dblk, 'readable_slices', None)
        slices = readable() if readable is not None else None
        return {'version': dblk.version,
                'dbx_version': dblk.dbx_version,
                'revision': dblk.revision,
                # By its share, where it is on one (`dbx.nfs`): what tells apart lakes mounted at one path.
                'datalake': nfs.url(dblk.datalake),
                'anchor': dblk.anchor,
                'doc': dblk.DOC,
                # Its VAR fields' `Doc`s, `{field: doc}`; None for none.
                'vardocs': _yaml_text_(docs, sort_keys=False) if (docs := datablocks.var_docs(dblk.VAR)) else None,
                'hash': dblk.hash,
                'keyby': dblk.keyby,
                'key': dblk.key,
                'anchorkeypath': dblk.anchorkeypath,
                'code': dblk.code,
                'tree': dblk.tree,
                'pipeline': dblk.pipeline,
                'tag': dblk.tag,
                'description': dblk.description,
                'topics': datablocks.render_topics(topics, doc=True),
                'paths': str(dblk.paths()),
                'slices': str(slices) if slices is not None else None,
                'manifest': _yaml_text_(manifest(dblk), sort_keys=False),  # in its own order: who, then of what
                'spec': _yaml_text_(recorded_spec(dblk.spec)),
                'ops': _yaml_text_(dblk.ops),
                'quote': dblk.quote(),
                'cite': dblk.cite(),
                'signature': dblk.signaturestr(),
                'identity': dblk.identitystr(),
                'repr': dblk.repr()}

    @classmethod
    def _read_datablock_(cls, ref, anchor, *, storage_options, log, n_workers):
        """The entries of the datablock *ref* names under *anchor* -- by hash, else from the anchor's whole journal -- as a DataFrame; None for none."""
        found = cls.read_hash(anchor, ref['hash'], tag=ref.get('tag'), version=ref.get('version'),
                              keyby=ref.get('keyby') or 'tag_version_shorthash', datalake=ref.get('datalake'),
                              storage_options=storage_options, log=log, n_workers=n_workers)
        if found is None:
            try:
                found = cls.read(anchor, datalake=ref.get('datalake'), storage_options=storage_options,
                                 log=log, n_workers=n_workers, hash=ref['hash'])
            except FileNotFoundError:
                found = None
        found = pd.DataFrame(found).reset_index(drop=True) if found is not None else None
        return found if found is not None and not found.empty else None

    # Relative to an anchor's directory: an entry file -- under
    # `**/.journal/{fqcn}/journal/`, or the legacy `.dbx/{fqcn}/journal/`
    # -- and a sibling of `journal/` under `{fqcn}/`, which is not entered.
    @staticmethod
    def _write_compacted_(fs, table, compacted, *, dry_run: bool) -> None:
        """Write *table* aside of *compacted*, read it back, and check it is *table*; then move it over *compacted*.

        Nothing an entry file holds is removed before its rows are read back
        from the compacted file as they are in memory: a frame that will not
        write, or comes back otherwise, raises here, with the journal as it
        was. With *dry_run*, the file is written and checked, then removed.
        """
        aside = f"{compacted}.{uuid.uuid4().hex[:8]}.tmp"
        fs.makedirs(os.path.dirname(compacted), exist_ok=True)
        try:
            with fs.open(aside, 'wb') as f:
                table.to_parquet(f, engine='pyarrow')
            with fs.open(aside, 'rb') as f:
                back = pd.read_parquet(f, engine='pyarrow', use_threads=False)
            # Values, not dtypes or how a missing one is spelled: a column of strings and Nones,
            # object in memory, reads back as strings with NaN for None.
            def values(df):
                return df.astype(object).where(df.notna(), None)
            # A slice of rows at a time: the object copies `values` makes of a whole table were two
            # more tables in memory, beside the table and what was read back.
            if len(back) != len(table):
                raise AssertionError(f"{aside}: {len(back)} rows read back, {len(table)} written")
            for i in range(0, max(len(table), 1), BuildJournal._CHECKED_ROWS_):
                pd.testing.assert_frame_equal(values(back.iloc[i:i + BuildJournal._CHECKED_ROWS_]),
                                              values(table.iloc[i:i + BuildJournal._CHECKED_ROWS_]), check_dtype=False)
            del back
        except BaseException:
            fs.rm(aside) if fs.exists(aside) else None
            raise
        if dry_run:
            fs.rm(aside)
        else:
            # Moved over the old one: a reader sees the old file or the new, never half of one.
            fs.mv(aside, compacted)

    # An anchor's compacted journal, under its directory: where `read` lists entry files, so it is read as one.
    COMPACTED = os.path.join('.journal', '{anchor}', 'journal', '{anchor}-journal-compacted.parquet')

    @classmethod
    def _read_compacted_hash_(cls, fs, base, anchor, hash, *, log) -> 'pd.DataFrame | None':
        """The rows for *hash* of *anchor*'s compacted journal under *base*, filtered as the file is read; None for none.

        A compacted journal is every datablock's entries of an anchor -- tens of
        thousands of rows, for a table's tablets -- so only the rows of one hash
        are read, by pyarrow's filter on the `hash` column. It is named by the
        anchor's last component: a pipeline's anchor is `.pipelines/{fqcn}`,
        and its compacted journal `{fqcn}`'s, as `PipeJournal.UNSAFE_compact` names it.
        """
        path = os.path.join(base, cls.COMPACTED.format(anchor=os.path.basename(anchor)))
        try:
            if not fs.exists(path):
                return None
            whole = cls._compacted_frame_(fs, path)
        except Exception as e:
            log.warning(f"BuildJournal.read_hash: skipping unreadable compacted journal {path}: {e}")
            return None
        df = whole[whole['hash'] == hash].reset_index(drop=True) if 'hash' in whole.columns else whole.iloc[:0]
        if df.empty:
            return None
        df['journal_entry_path'] = fs_full_path(fs, path)
        return df

    # The compacted journals this process has read, whole, by their file -- path, size,
    # modification time -- the most recent `_COMPACTED_KEPT_` of them. See `_compacted_frame_`.
    _COMPACTED_FRAMES_: 'collections.OrderedDict' = collections.OrderedDict()
    _COMPACTED_KEPT_ = 16
    # Guards `_COMPACTED_FRAMES_` and `_COMPACTED_READING_`: `read_refs` reads datablocks from several threads at once.
    _COMPACTED_LOCK_ = threading.Lock()
    # {key: lock} of the files being read: a second thread asking for one waits for the first's read, not reads it again.
    _COMPACTED_READING_: dict = {}

    @classmethod
    def _compacted_frame_(cls, fs, path) -> pd.DataFrame:
        """The compacted journal at *path*, whole: read once per process, while the file is as it was.

        Looking for a datablock's pasts reads one anchor's compacted journal for
        every past of every tablet -- the same file, hundreds of times a stack
        -- so it is read once and filtered by hash in memory, which a filtered
        read did on every call. Keyed by the file's path, size and
        modification time, so a journal compacted again is read again.
        Without Arrow's thread pool (`use_threads=False`): a filtered read
        of an open file through it once waited forever on a task no pool
        thread held, in one worker of a stack's specialization pass.
        Callers filter it -- a new frame -- and never change it.
        Safe across threads: each file is read by one of them, and the others
        asking for it meanwhile wait for that read.
        """
        info = fs.info(path)
        key = (fs_full_path(fs, path), info.get('size'), info.get('mtime', info.get('last_modified')))
        frames = cls._COMPACTED_FRAMES_
        with cls._COMPACTED_LOCK_:
            if key in frames:
                frames.move_to_end(key)
                return frames[key]
            reading = cls._COMPACTED_READING_.setdefault(key, threading.Lock())
        with reading:
            with cls._COMPACTED_LOCK_:
                if key in frames:
                    return frames[key]
            with fs.open(path, 'rb') as f:
                df = pd.read_parquet(f, engine='pyarrow', use_threads=False)
            with cls._COMPACTED_LOCK_:
                frames[key] = df
                while len(frames) > cls._COMPACTED_KEPT_:
                    frames.popitem(last=False)
                cls._COMPACTED_READING_.pop(key, None)
        return df

    @classmethod
    def UNSAFE_compact(cls,
                       anchors=None,
                       *,
                       datalake=None,
                       storage_options=None,
                       parallelization='multithreading',
                       n_workers=None,
                       dry_run: bool = False,
                       OVERRIDE: bool = False,
                       allow_unlocked: bool = False,
                       **kwargs) -> pd.DataFrame:
        """Rewrite each of *anchors*' journals as one parquet file, to read it in one go. No entry is dropped.

        Every entry file under an anchor -- as `read` lists them, the anchor's
        compacted file among them -- is read, and its rows are written back,
        as they are, to `COMPACTED`; the entry files read are removed, with the
        directories under the anchor they leave empty -- an
        entry recording a redirection too, since a datablock finds its own by
        hash (`read_hash`), compacted or not. An unreadable entry file -- empty,
        say -- is left as it is. Side files are not touched. *anchors* -- anchor names, Datablock classes or datablocks, one or several, as `buildjournal` takes them -- default to `dbx.anchors`, and the anchors are
        compacted on a *parallelization* executor of *n_workers*.

        The compacted file is written aside, read back and checked against the
        rows in memory before it replaces the old one and the entry files are
        removed; a mismatch raises, the journal as it was. *dry_run* writes and
        checks it, then removes it, and touches nothing else. Returns one row
        per anchor: its `files`, the `entries` read, the files `removed` and
        those left `unreadable`, and `verified`.
        """
        datalake = datalake or default_datalake()
        if datalake is None:
            raise ValueError(f"No datalake for {cls.__name__}.UNSAFE_compact(): pass datalake= or set DBX_DATALAKE")
        cls._refuse_unlocked_(f"{cls.__name__}.UNSAFE_compact", dry_run, allow_unlocked)
        if storage_options is None:
            storage_options = default_storage_options()
        if anchors is None:
            anchors = cls._anchors_(datalake, storage_options)
        # Named as `buildjournal` takes them: an anchor, a Datablock class, a datablock, or several.
        one = isinstance(anchors, (str, type)) or hasattr(anchors, 'anchor')
        anchors = [_anchor_of_(a) for a in ([anchors] if one else anchors)]
        if not anchors:
            return pd.DataFrame(columns=['anchor', 'files', 'entries', 'unreadable', 'removed', 'compacted', 'dirs'])
        if not dry_run and not UNSAFE_allowed(
                f"{cls.__name__}.UNSAFE_compact of {len(anchors)} anchor(s) under {datalake}", OVERRIDE=OVERRIDE):
            return None
        n_workers = n_workers or 8
        executor = callable_executor(parallelization, n_workers=n_workers, work_stealing=True,
                                     tag=f"COMPACTING {len(anchors)} journal(s) [{cls.__name__}]")
        rows = executor.exec_callables([_CompactAnchorCallable(cls, anchor, datalake, storage_options, dry_run, **kwargs)
                                        for anchor in anchors])
        return pd.DataFrame(rows)

    @classmethod
    def _anchors_(cls, datalake, storage_options) -> list:
        """The anchors `UNSAFE_compact` compacts by default: `dbx.anchors`."""
        return anchors(datalake, storage_options=storage_options)

    @classmethod
    def _compact_anchor_(cls, anchor, datalake, storage_options, dry_run, log=None) -> dict:
        """Compact one anchor's journal -- see `UNSAFE_compact` -- and say what was done."""
        log = log or Datalog()
        fs, root = fsspec.url_to_fs(datalake, **storage_options)
        anchordirpath = os.path.join(root, anchor)
        compacted = os.path.join(anchordirpath, cls.COMPACTED.format(anchor=anchor))
        # Its path in every bar and line: the one to look into when it holds things up.
        where = fs_full_path(fs, anchordirpath)
        log.info(f"{cls.__name__}.UNSAFE_compact: compacting {where}")
        # No entry is written meanwhile: every writer waits for it (`_journal_lock_`).
        with cls._journal_lock_(where, 'shared' if dry_run else 'exclusive', log=log):
            return cls._compact_anchor_locked_(fs, anchor, anchordirpath, compacted, where, dry_run, log)

    @classmethod
    def _compact_anchor_locked_(cls, fs, anchor, anchordirpath, compacted, where, dry_run, log) -> dict:
        """`_compact_anchor_`, under its lock."""
        files = cls._journal_files_(fs, anchordirpath, n_workers=8, log=log)
        with cls._one_large_at_a_time_(len(files)):
            read, unreadable, table = cls._read_table_(fs, files, where=where, log=log)
            row = {'anchor': anchor, 'files': len(files), 'entries': len(table),
                   'unreadable': len(unreadable), 'removed': 0, 'compacted': compacted}
            if not read or (len(read) == 1 and fs_full_path(fs, read[0]) == fs_full_path(fs, compacted)):
                return row
            removed = [f for f in read if fs_full_path(fs, f) != fs_full_path(fs, compacted)]
            row['removed'] = len(removed)
            cls._write_compacted_(fs, table, compacted, dry_run=dry_run)
            del table
        row['verified'] = True
        if dry_run:
            return row
        cls._remove_files_(fs, removed, desc=f"REMOVING {len(removed)} file(s) [{where}]")
        row['dirs'] = cls._remove_emptied_dirs_(fs, removed, anchordirpath, desc=where)
        log.info(f"{cls.__name__}.UNSAFE_compact: {anchor}: {row['entries']} entries from {len(read)} file(s) "
                 f"into {compacted}; {len(unreadable)} unreadable left, {row['dirs']} emptied dir(s) removed")
        return row

    @classmethod
    def _read_table_(cls, fs, files, *, where, log) -> tuple:
        """*files* read into one table for compaction: `(read, unreadable, table)`, the files read, those that would not be -- left as they are -- and their rows.

        Each file's frame is let go once concatenated, and `journal_entry_path`,
        which `_read_files_` adds, is dropped in place: no second table.
        """
        frames = cls._read_files_(fs, files, n_workers=8, log=log, progress=True,
                                  desc=f"READING {len(files)} file(s) [{where}]")
        read = [f for f, df in zip(files, frames) if df is not None]
        unreadable = [f for f, df in zip(files, frames) if df is None]
        frames = [df for df in frames if df is not None]
        table = cls._without_duplicates_(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()
        del frames
        table.drop(columns=['journal_entry_path'], errors='ignore', inplace=True)
        return read, unreadable, table

    @classmethod
    def _one_large_at_a_time_(cls, n_files):
        """A lock held while an anchor of more than `_LARGE_FILES_` entry files compacts, so only one such is in memory; none for a smaller one."""
        return cls._LARGE_LOCK_ if n_files > cls._LARGE_FILES_ else contextlib.nullcontext()

    @staticmethod
    def _remove_files_(fs, files, *, desc) -> None:
        """Remove *files*, a hundred at a time, with a bar counting them: thousands take minutes on NFS."""
        with tqdm.tqdm(total=len(files), desc=desc, disable=not files) as bar:
            for i in range(0, len(files), 100):
                fs.rm(files[i:i + 100])
                bar.update(len(files[i:i + 100]))

    @staticmethod
    def _remove_emptied_dirs_(fs, files, root, *, desc=None, n_workers=16) -> int:
        """Remove the directories, strictly under *root*, that removing *files* left empty; return how many.

        Each removed file's directory, and its parents up to -- not including
        -- *root*, are removed deepest first while they are empty: a directory
        holding anything else -- a datablock's data, another entry -- stays, and so
        do its parents. One that is no longer there, or will not go -- a
        writer's file landed in it, say -- is left as it is. A bar, *desc*
        the path of what is compacted, counts the directories as each is looked at.

        A level at a time, deepest first, each on *n_workers* threads: one
        pipeline's 129k emptied directories took 15 minutes one by one over NFS,
        two round trips each. On a local filesystem -- NFS among them -- a
        directory is removed outright: `rmdir` refuses one that is not empty,
        so a file a writer lands meanwhile keeps it, and nothing need be listed
        first. Elsewhere it is listed, and removed only when empty. Never a
        subtree at once: that would take an entry written during compaction
        with it.
        """
        root = os.path.normpath(fs._strip_protocol(root))
        dirs = set()
        for f in files:
            d = os.path.dirname(os.path.normpath(fs._strip_protocol(f)))
            while d.startswith(root + os.sep):
                dirs.add(d)
                d = os.path.dirname(d)
        local = isinstance(fs, fsspec.implementations.local.LocalFileSystem)

        def remove(d):
            try:
                if not local:
                    fs.invalidate_cache(d)
                    if fs.ls(d, detail=False):
                        return 0
                fs.rmdir(d)
                return 1
            except OSError:   # not empty, or gone: FileNotFoundError among them
                return 0

        levels = {}
        for d in dirs:
            levels.setdefault(d.count(os.sep), []).append(d)
        count = 0
        bar_desc = f"REMOVING {len(dirs)} dir(s) if emptied" + (f" [{desc}]" if desc else "")
        with (tqdm.tqdm(total=len(dirs), desc=bar_desc, disable=not dirs) as bar,
              ThreadPoolExecutor(max_workers=_threads_(fs, n_workers)) as ex):
            for depth in sorted(levels, reverse=True):
                for removed in ex.map(remove, levels[depth]):
                    count += removed
                    bar.update(1)
        return count

    _ENTRY_FILE_ = re.compile(r'^(?:\.dbx|(?:.*/)?\.journal)/[^/]+/journal/.*\.parquet$')
    _NOT_JOURNAL_DIR_ = re.compile(r'^(?:\.dbx|(?:.*/)?\.journal)/[^/]+/(?!journal$)[^/]+$')

    @staticmethod
    def _anchordir_(anchor, datalake, storage_options, log):
        """`(fs, anchordirpath, storage_options)`: where *anchor*'s journal is under *datalake*, `DBX_DATALAKE` by default."""
        url = datalake if datalake is not None else default_datalake()
        # A url may arrive as a specline -- a datablock's `_url_` is one whenever it
        # was constructed with env(...) -- and it is resolved here as
        # __setstate__ resolves a datablock's own. Without this, fsspec takes
        # "$dbx.getenv('LAKE')" for a protocol-less relative path and roots the
        # journal at the CWD: a directory that cannot exist, reported as a
        # journal that is merely missing.
        if datablocks.Datablock.is_specline(url):
            resolved = eval(url)
            log.detailed(f"Journal: resolved url specline {url!r} to {resolved!r}")
            url = resolved
        if storage_options is None:
            storage_options = default_storage_options()
        fs, root = fsspec.url_to_fs(url, **(storage_options or {}))
        return fs, fs_full_path(fs, os.path.join(root, anchor)), storage_options

    @staticmethod
    def _list_(fs, anchordirpath, anchor, *, n_workers, log, progress=None) -> 'list[str]':
        """`_journal_files_`, and FileNotFoundError where *anchor* has no directory at all."""
        files = BuildJournal._journal_files_(fs, anchordirpath, n_workers=n_workers, log=log, progress=progress,
                                            desc=f"Listing {anchor} journal files")
        if len(files) == 0 and not fs.exists(anchordirpath):
            raise FileNotFoundError(
                f"Journal directory not found for {anchor!r}: {anchordirpath}\n"
                f"Check that the class name / anchor and url are correct."
            )
        return files

    @staticmethod
    def _journal_files_(fs, anchordirpath, *, n_workers, log, progress=None, desc=None) -> 'list':
        """Every entry file under *anchordirpath*, listed a directory level at a time, in parallel.

        What the globs `{anchordir}/.dbx/*/journal/**/*.parquet` and
        `{anchordir}/**/.journal/*/journal/**/*.parquet` find. But a `**`
        glob lists the tree one directory at a time, and on a remote
        filesystem every listing is a round trip: over ssh, a datalake's
        pipeline journal of 233 entries took 77 s to list that way. Here every
        directory of a level is listed at once, on *n_workers* threads. And
        `journal/`'s siblings under `.journal/{fqcn}/` -- `spec/`,
        `kwargs/`, and `dfn/` of entries from before, with parquet files of
        their own that are not entries -- are never entered.

        *progress*, if given, is told `progress(desc, n, None)` as each
        directory is listed, *n* the files found so far: a level of an anchor
        with thousands of datablocks is thousands of round trips, and is not
        passed in silence. An exception it raises cancels the directories not
        yet begun, and is raised on.
        """
        root = fs._strip_protocol(anchordirpath).rstrip('/')
        found = BuildJournal._found_remotely_(fs, root, log=log)
        if found is not None:
            files = [f for f in found if BuildJournal._ENTRY_FILE_.match(f[len(root):].lstrip('/'))]
            if progress is not None:
                progress(desc or 'Listing journal files', len(files), None)
            return sorted(files)

        def listing(d):
            try:
                return fs.ls(d, detail=True)
            except FileNotFoundError:
                return []

        files, level = [], [root]
        with ThreadPoolExecutor(max_workers=_threads_(fs, max(1, n_workers))) as ex:
            while level:
                futures = [ex.submit(listing, d) for d in level]
                level = []
                try:
                    for future in as_completed(futures):
                        for info in future.result():
                            name = info['name'].rstrip('/')
                            rel = name[len(root):].lstrip('/')
                            if info['type'] == 'directory':
                                if not BuildJournal._NOT_JOURNAL_DIR_.match(rel):
                                    level.append(name)
                            elif BuildJournal._ENTRY_FILE_.match(rel):
                                files.append(name)
                        if progress is not None:
                            progress(desc or 'Listing journal files', len(files), None)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
                log.detailed(f"Listing journal files under {anchordirpath}: {len(files)} so far, {len(level)} directories next")
        return sorted(files)

    @staticmethod
    def _found_remotely_(fs, root, *, log) -> 'list[str] | None':
        """Every parquet file under *root*, from one `find` run on an ssh filesystem's host; None to walk instead.

        On ssh the walk is one round trip per directory, made one at a time
        (`_threads_`), and compacting removes a journal's files but none of
        its directories: a pipeline journal of thousands of entry directories
        took minutes to list over a tunnel, compacted or not. One `find` on
        the host is one round trip. None on a filesystem that is not ssh, or
        where the command fails -- no `find`, an unreadable directory -- and
        the walk lists it as before.
        """
        protocols = fs.protocol if isinstance(fs.protocol, (tuple, list)) else (fs.protocol,)
        if not {'sftp', 'ssh'} & set(protocols):
            return None
        command = f"find {shlex.quote(root)} -type f -name '*.parquet'"
        try:
            if callable(getattr(fs, 'execute', None)):
                # sshfs (asyncssh): what an `ssh://` datalake is, the Anyscale one among them.
                done = fs.execute(command, check=False)
                out, err, status = done.stdout or '', done.stderr or '', done.exit_status
            elif callable(getattr(getattr(fs, 'client', None), 'exec_command', None)):
                # fsspec's own sftp (paramiko).
                _, stdout, stderr = fs.client.exec_command(command)
                out = stdout.read().decode()
                status = stdout.channel.recv_exit_status()
                err = stderr.read().decode()
            else:
                return None
        except Exception as e:
            log.detailed(f"Listing journal files under {root}: remote find failed ({e!r}); walking instead")
            return None
        if status != 0:
            err = err.strip()
            if 'No such file or directory' in err and not out:
                return []
            log.detailed(f"Listing journal files under {root}: remote find exited {status} ({err!r}); walking instead")
            return None
        return [line for line in out.splitlines() if line]

    # The keybys that put a datablock's tag in its path.
    _TAG_KEYBYS_ = ('tag', 'taghash', 'tag_hash', 'tag_version_hash', 'tag_version_shorthash')

    @staticmethod
    def _lake_(dblk):
        """Where *datablock*'s entries go: `(fs, storage_options, anchorkeypath)`, the last the directory `.journal` is under.

        The datablock's own. A journal kept elsewhere -- `PipeJournal` -- says so
        here, and every path, side file and entry it writes follows.
        """
        return dblk.fs, dblk.storage_options, dblk.anchorkeypath

    @classmethod
    def _write_text_(cls, dblk, name, text, *, filename_prefix: str = ''):
        fs, storage_options, _ = cls._lake_(dblk)
        path = cls.path(dblk, name, 'txt', filename_prefix=filename_prefix)
        write_str(text, path, storage_options=storage_options)
        assert fs.exists(path), f"scopepath {path} does not exist after writing"
        dblk.log.detailed(f"WROTE: {name.upper()}: txt: {path}")

    def _record_(self, ref) -> bool:
        """Add the entry reference *ref* to `written_entries`; True when it was not there already."""
        with self._written_lock:
            if ref in self._written:
                return False
            self._written[ref] = None
            return True

    def _index_(self, dblk, ref, entry_id, dt):
        """Drop this session's marker for the entry *ref*, written at *dt*.

        Under the datalake a command session is pinned to, where its exec
        journal is; under *datablock*'s own, for a session no command opened --
        a process's default, outside `dbx.exec`, or a `with BuildJournal()`
        -- so that its datablocks too are found by session. One file per entry,
        named by its *entry_id*, so concurrent writers never share one. A
        failure is a warning: the build it records has already succeeded.
        """
        if self._datalake is not None:
            datalake, storage_options = self._datalake, default_storage_options()
        else:
            datalake, storage_options = getattr(dblk, 'datalake', None), getattr(dblk, 'storage_options', None) or {}
        if not datalake:
            return
        marker = os.path.join(self._index_dirpath_(datalake, self._session), f"{entry_id}.txt")
        try:
            fs, _ = fsspec.url_to_fs(datalake, **storage_options)
            fs.makedirs(os.path.dirname(marker), exist_ok=True)
            with fs.open(marker, 'w') as f:
                f.write(f"{dt}\n{ref}")
        except Exception as exc:
            dblk.log.warning(f"Journal session index: could not write {marker}: {exc}")

    def _env_(self, datalake, storage_options) -> str:
        """An entry's `env`: the path of this session's file of `recorded_env()`, written once; the yaml itself where there is none.

        The environment is the same for every entry a process writes, and
        about 17 KB of yaml: recorded in each entry, it was most of every
        journal's bytes -- 1.05 of the 1.23 GB a pipeline's compacted journal
        held in memory. So it is written once, beside the session's index (see
        `_index_`, which picks the datalake the same way), as
        `env/env-{sha}.yaml`, named by its content's sha256: a variable set
        later in the process gets a file of its own, and the entry names the
        one it was written under. `read('env')` reads it as it reads any side
        file. Without a datalake, or where the file will not write, the entry
        records the yaml, as all did before.
        """
        text = _yaml_text_(recorded_env())
        if self._datalake is not None:
            datalake, storage_options = self._datalake, default_storage_options()
        if not datalake:
            return text
        name = hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
        try:
            fs, _ = fsspec.url_to_fs(datalake, **(storage_options or {}))
            path = fs_full_path(fs, fs._strip_protocol(
                os.path.join(self._index_dirpath_(datalake, self._session), 'env', f"env-{name}.yaml")))
            if path not in _SESSION_ENVS_:
                if not fs.exists(path):
                    fs.makedirs(os.path.dirname(fs._strip_protocol(path)), exist_ok=True)
                    with fs.open(path, 'w') as f:
                        f.write(text)
                _SESSION_ENVS_[path] = None
            return path
        except Exception as exc:
            Datalog(name='BuildJournal').warning(f"Journal session env: could not write it under {datalake}, recording it in the entry: {exc}")
            return text

    @classmethod
    def _index_dirpath_(cls, datalake, session):
        """`{datalake}/.sessions/{session}`: the session's index, its output captures and its env files."""
        return os.path.join(datalake, cls.SESSIONS, session)

    @staticmethod
    def _stack_() -> 'list':
        """The stack a `with` opened in THIS thread goes on: the process's in the main thread, else the thread's own."""
        if threading.current_thread() is threading.main_thread():
            return _PROCESS_BUILDJOURNALS
        stack = getattr(_THREAD_BUILDJOURNALS, 'stack', None)
        if stack is None:
            stack = _THREAD_BUILDJOURNALS.stack = []
        return stack

    @staticmethod
    def _read_files_(fs, files, *, n_workers, log, desc=None, progress=None):
        """One frame per entry file, aligned with *files*; None where one could not be read.

        *progress*: a bool, whether to show a bar -- see `read` -- or a
        callable told `progress(desc, done, total)` as each file is read. An
        exception the callable raises cancels the files not yet begun -- only
        those under way are waited for -- and is raised on.
        """
        def read_entry_file(file):
            # Through `fs`, not by path: a glob returns paths as that
            # filesystem names them -- protocol-stripped -- so handing one to
            # pandas reads it off the LOCAL disk, where a memory:// or remote
            # journal file is not. Every entry then "skipped as unreadable" and
            # the journal came back empty rather than failing.
            # The whole file at once: one open, read and close, where reading
            # through a file object pays a round trip per seek and read over ssh.
            # By its bare path: sshfs's `cat_file` takes no `ssh://host/...` (see `_expand_levels_`).
            return pd.read_parquet(io.BytesIO(fs.cat_file(fs._strip_protocol(file))), engine='pyarrow', use_threads=False)

        desc = desc or 'Reading journal files'
        report = progress if callable(progress) else None
        # Progress on reading a journal is VERBOSE detail, as its log lines are --
        # unless the caller says the user is waiting on it (*progress*).
        quiet = (report is not None or not progress) if progress is not None \
            else not (hasattr(log, 'ist') and log.ist('verbose'))
        results = [None] * len(files)
        with ThreadPoolExecutor(max_workers=_threads_(fs, max(1, min(n_workers, len(files))))) as ex:
            futures = {ex.submit(read_entry_file, file): i for i, file in enumerate(files)}
            try:
                for done, future in enumerate(tqdm.tqdm(as_completed(futures), desc=desc, total=len(files),
                                                        disable=quiet), 1):
                    i = futures[future]
                    try:
                        _df = future.result()
                        _df['journal_entry_path'] = fs_full_path(fs, files[i])
                    except Exception as e:
                        log.warning(f"Skipping unreadable journal file {files[i]}: {e}")
                    else:
                        results[i] = _df
                    if report is not None:
                        report(desc, done, len(files))
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        return results

    @staticmethod
    def _normalize_columns_(df):
        """Legacy column names and the canonical column order, on a frame just read."""
        if 'revision' not in df.columns:
            df = df.rename(columns={'version': 'revision',})
        # Backward compat: rename legacy 'context' column to 'note' and alias 'message'
        if 'context' in df.columns and 'note' not in df.columns:
            df = df.rename(columns={'context': 'note'})
        if 'message' in df.columns:
            # Replaced by 'note'. Old rows are read under the new name;
            # the old one is not carried forward.
            if 'note' not in df.columns:
                df = df.rename(columns={'message': 'note'})
            else:
                df = df.drop(columns=['message'])
        # Backward compat: rename legacy 'build_datetime' to 'build:end:datetime'
        if 'build_datetime' in df.columns and 'build:end:datetime' not in df.columns:
            df = df.rename(columns={'build_datetime': 'build:end:datetime'})
        if 'build_datetime' in df.columns:
            if 'build:end:datetime' not in df.columns:
                df['build:end:datetime'] = df['build_datetime']
            if 'datetime' not in df.columns:
                df['datetime'] = df['build_datetime']
            df = df.drop(columns=['build_datetime'])
        # Renamed columns, each applied only when the new name is
        # absent -- a journal spanning the rename has both, and the
        # new one is the one that was written deliberately.
        for legacy, current in (('entry_code', 'id'),
                                ('subhash', 'code'),
                                ('entry_path', 'journal_entry_path')):
            if legacy in df.columns and current not in df.columns:
                df = df.rename(columns={legacy: current})
            elif legacy in df.columns:
                df = df.drop(columns=[legacy])
        df = BuildJournal._legacy_tree_(df)
        # Merged, not dropped: `ops` was `kwargs` until 2026-11-12, and a journal spanning the rename has both, each
        # row filled in one.
        for legacy, current in (('kwargs', 'ops'),):
            if legacy in df.columns:
                df[current] = df[current].where(df[current].notna(), df[legacy]) if current in df.columns else df[legacy]
                df = df.drop(columns=[legacy])
        if 'url' in df.columns:
            # `datalake` was `url` until it was renamed; a journal spanning the
            # rename has both, each row filled in one.
            if 'datalake' in df.columns:
                df['datalake'] = df['datalake'].where(df['datalake'].notna(), df['url'])
            else:
                df = df.rename(columns={'url': 'datalake'})
            df = df.drop(columns=['url'], errors='ignore')
        columns = [c for c in datablocks.Datablock.JOURNAL_COLUMNS
                   if c in df.columns and c != 'event']
        # Anything unlisted keeps its place at the back, ahead of
        # 'event', so a column added later still shows up.
        columns += [c for c in df.columns if c not in set(columns + ['event'])]
        if 'event' in df.columns:
            columns.append('event')
        df = df.sort_values('datetime', ascending=False)[columns].reset_index(drop=True)
        df = df.rename(columns={'build_log': 'log'})
        return df

    @staticmethod
    def _legacy_tree_(df):
        """The build-tree id, recorded as `uuid`, then `session`, now `tree`.

        Decided per ROW, not per frame, because `session` is a column again:
        the BuildJournal session, written beside `tree`. So a row with no
        `tree` is from before the rename and its `session` IS its tree --
        moved across, leaving no session, which that row never had -- while a
        row with a `tree` keeps its `session` as written.
        """
        if 'tree' not in df.columns:
            df['tree'] = None
        for legacy in ('session', 'uuid'):
            if legacy not in df.columns:
                continue
            old = df['tree'].isna() & df[legacy].notna()
            df.loc[old, 'tree'] = df.loc[old, legacy]
            if legacy == 'session':
                df.loc[old, 'session'] = None
            else:
                df = df.drop(columns=[legacy])
        if df['tree'].isna().all():
            df = df.drop(columns=['tree'])
        return df


class _CompactAnchorCallable:
    """One anchor of a `BuildJournal.UNSAFE_compact`: a callable an executor can send to a worker."""

    def __init__(self, journal_cls, anchor, datalake, storage_options, dry_run, **kwargs):
        self.journal_cls, self.anchor, self.datalake = journal_cls, anchor, datalake
        self.storage_options, self.dry_run, self.kwargs = storage_options, dry_run, kwargs

    def __call__(self, *args, **kwargs):
        return self.journal_cls._compact_anchor_(self.anchor, self.datalake, self.storage_options, self.dry_run,
                                                 **self.kwargs)


class PipeJournal(BuildJournal):
    """The pipeline journal: a `BuildJournal` anchored under `{datalake}/.pipelines`.

    An entry of pipeline P is laid out as any datablock's is, with
    `{datalake}/.pipelines/{P.anchorkey}` standing where `P.anchorkeypath`
    -- `{datalake}/{P.anchorkey}` -- would:

        {datalake}/.pipelines/{anchor}/{key}/.journal/{fqcn}/journal/{hash}/...parquet

    so every pipeline in a datalake is found by scanning one directory. The
    datalake is the pipeline's own, resolved as any datablock's is. Each entry
    records one more column than a datablock's: `entrypath`, the
    anchorkeypath of the entrypoint the creation returned.
    """

    # The directory under the datalake the journal is kept in: a dot-directory,
    # so `dbx.anchors` does not take it for an anchor.
    ANCHOR = '.pipelines'

    # The events in an entrypoint's OWN journal that make its entrypath count
    # under `collect(constructed_entrypoints_only=True)`: `CONSTRUCTED_EVENTS`' -- built,
    # redirected, copied in, updated, touched, or noted -- matched exactly here too.
    ENTRYPOINT_EVENTS = ('build:end', 'UNSAFE_redirect', 'UNSAFE_copy_from:END', 'update', 'touch', 'note')

    # Under `collect(journaled_entrypoints_only=True)` any entry at all in an entrypoint's own journal counts: a
    # datablock the pipeline created and did something with -- built, or only started to, noted,
    # cleared, shipped. Whether it has its data is not told by its journal: only the datablock itself,
    # constructed, can say.

    # `collect`'s options under their old names, and what replaced each.
    _RENAMED_OPTIONS_ = {
        'construct_only': "'constructed_entrypoints_only'",
        'constructed_only': "'constructed_entrypoints_only'",
        'created_only': "'journaled_entrypoints_only'",
        'valid_only': "gone: 'journaled_entrypoints_only' or 'constructed_entrypoints_only', and dblk.valid() for the data",
        'built_only': "gone: 'journaled_entrypoints_only' or 'constructed_entrypoints_only', and dblk.valid() for the data",
    }

    # 2. Declared API ------------------------------------------------------

    @classmethod
    def write(cls, dblk, event: str, *, entrypath: str, **kwargs):
        """Write one entry for pipeline *datablock*'s *event*, recording *entrypath*. See `BuildJournal.write`."""
        return super().write(dblk, event, columns={'entrypath': entrypath}, **kwargs)

    @classmethod
    def collect(cls,
                *,
                constructed_entrypoints_only: bool = False,
                journaled_entrypoints_only: bool = False,
                extra_construction_events=(),
                datalake=None,
                storage_options=None,
                log=None,
                n_workers=None,
                progress=None,
                **filters) -> 'PipeJournalFrame':
        """Every pipeline in the journal, one row each, with every entrypath it was created to: a `PipeJournalFrame`.

        Only its `create` entries count -- not the `job:*` entries of its runs (`dbx.clusters`).
        The entries are read and *filters* applied as `BuildJournal.read`
        applies them, then grouped by the pipeline they are of -- its
        `anchorkeypath`, with the identity columns that go with it -- and
        each group is its NEWEST entry, its `entrypath` column replaced by
        `entrypaths`: every distinct one the group recorded, newest first.
        Grouping by every other column instead would leave a group per entry,
        since `datetime`, `id` and the side-file paths differ in each; and
        `revision` differs precisely where a changed `__create__` led
        to a new entrypath.

        *constructed_entrypoints_only* keeps only the entrypaths whose own journals -- the
        `.journal` under each -- hold an `ENTRYPOINT_EVENTS` entry, and
        drops a pipeline left with none. *extra_construction_events* count as
        well: each an event's name, matching it alone or followed by `=`
        or `:` and the rest, as dbx names events -- `ckpt` matches every
        `ckpt=<tag>` a `Still` writes as it checkpoints.

        *journaled_entrypoints_only* is looser: it keeps the entrypaths whose own journals
        hold any entry at all -- a datablock that was not only named by the
        pipeline's `create` but did something: built, or only started to, was
        noted, cleared, shipped -- and drops a pipeline left with none. Every
        entry counts, so *extra_construction_events* add nothing to it. With
        both, *constructed_entrypoints_only* decides. A datablock that reaches an earlier
        build only by specialization records nothing in its own journal, and
        is not among either.

        *datalake* defaults to `DBX_DATALAKE`.
        Rows are numbered 0..N-1, newest first. *progress* is taken as
        `BuildJournal.read` takes it, for reading the journal.
        """
        # Old names would pass on as column filters, matching nothing: refuse them by name.
        for old, new in cls._RENAMED_OPTIONS_.items():
            if old in filters:
                raise TypeError(f"PipeJournal.collect(): '{old}' is now {new}")
        datalake = datalake or default_datalake()
        if datalake is None:
            raise ValueError("No datalake for PipeJournal.collect(): pass datalake= or set DBX_DATALAKE")
        if storage_options is None:
            storage_options = default_storage_options()
        log = log or Datalog()
        n_workers = n_workers or 8
        try:
            df = pd.DataFrame(cls.read(cls.ANCHOR, datalake=datalake, storage_options=storage_options,
                                       log=log, n_workers=n_workers, index=None, progress=progress, **filters))
        except FileNotFoundError:
            df = pd.DataFrame()
        if not df.empty and 'event' in df.columns:  # Creations only: a pipeline's runs are journaled here too.
            df = df[df['event'] == 'create']
        if df.empty or 'entrypath' not in df.columns:
            return PipeJournalFrame(pd.DataFrame(), storage_options=storage_options, unnormalized=True)

        keys = [c for c in cls._PIPELINE_COLUMNS_ if c in df.columns]
        rows, entrypaths = [], []
        # Read newest first, and sort=False keeps the order groups first appear in.
        for _, group in df.groupby(keys, sort=False, dropna=False):
            rows.append(group.iloc[0])
            entrypaths.append(list(dict.fromkeys(group['entrypath'].dropna())))
        if constructed_entrypoints_only or journaled_entrypoints_only:
            built = cls._constructed_entrypaths_({p for ps in entrypaths for p in ps}, datalake=datalake,
                                                 storage_options=storage_options, n_workers=n_workers, log=log,
                                                 extra_events=extra_construction_events,
                                                 created=not constructed_entrypoints_only)
            entrypaths = [[p for p in ps if p in built] for ps in entrypaths]
            rows, entrypaths = (zip(*[(r, ps) for r, ps in zip(rows, entrypaths) if ps])
                                if any(entrypaths) else ([], []))
        out = pd.DataFrame(list(rows)).reset_index(drop=True).drop(columns=['entrypath'], errors='ignore')
        at = out.columns.get_loc('event') if 'event' in out.columns else len(out.columns)
        out.insert(at, 'entrypaths', pd.Series(list(entrypaths), index=out.index, dtype=object))
        return PipeJournalFrame(out, storage_options=storage_options, unnormalized=True)

    @classmethod
    def UNSAFE_compact(cls,
                       anchors=None,
                       *,
                       unjournaled: bool = False,
                       spare=(),
                       datalake=None,
                       storage_options=None,
                       parallelization='multithreading',
                       n_workers=None,
                       dry_run: bool = False,
                       OVERRIDE: bool = False,
                       allow_unlocked: bool = False) -> pd.DataFrame:
        """Each pipeline class's journal as one parquet file, without the entries `collect` would read only to drop.

        Of each pipeline's entries, the newest `create` -- by its `datetime`
        -- of every distinct `entrypath` is kept, and every entry of another
        event -- a run's `job:*` -- is kept as it is, with its side files
        (spec, ops, quote, cite, repr, signature, type, note); every other
        entry is dropped, side files and all. The kept entries are written, as
        `BuildJournal.UNSAFE_compact` writes an anchor's, to the class's
        `COMPACTED` file -- checked against them before anything is removed --
        and the entry files read are removed, with the directories under the
        class's they leave empty. A compacted file is read as any
        entry file, so compacting again drops the duplicates written since.
        `collect` reads the same pipelines, each with the same entrypaths,
        before and after.

        *anchors* are pipeline classes' fqcns, every one under `.pipelines`
        by default. *unjournaled* also removes every `create` entry of every
        pipeline -- all but its runs' -- whose class -- imported by its fqcn -- has `Pipeline.JOURNAL`
        False, but those named in *spare* (fqcns, or class names); a class
        that does not import here -- renamed, removed, or importable only at
        a pinned revision -- has its `JOURNAL` unchecked, and is compacted as
        any other. As
        `BuildJournal.UNSAFE_compact`, the anchors go to a *parallelization*
        executor of *n_workers*, and *dry_run* writes and checks the compacted
        file, removes nothing, and says what would go. Returns one row per
        pipeline class: its `entries` and those `dropped`, its files
        `before`, `removed` and `after` -- an unreadable one, empty say, left
        as it is and counted in `unreadable` -- what was done with it, and a `note`
        -- with *unjournaled*, that a class not importable here had its
        `JOURNAL` unchecked.
        """
        return super().UNSAFE_compact(anchors, datalake=datalake, storage_options=storage_options,
                                      parallelization=parallelization, n_workers=n_workers, dry_run=dry_run,
                                      OVERRIDE=OVERRIDE, allow_unlocked=allow_unlocked, unjournaled=unjournaled,
                                      spare=tuple(spare))

    @classmethod
    def _anchors_(cls, datalake, storage_options) -> list:
        """Every pipeline class with a journal under `{datalake}/.pipelines`."""
        return anchors(os.path.join(datalake, cls.ANCHOR), storage_options=storage_options)

    @classmethod
    def _compact_anchor_(cls,
                         anchor,
                         datalake,
                         storage_options,
                         dry_run,
                         *,
                         unjournaled=False,
                         spare=(),
                         log=None) -> dict:
        """Compact one pipeline class's journal -- see `UNSAFE_compact` -- and say what was done; no entry is written
        meanwhile: every writer waits for it (`_journal_lock_`)."""
        fs, lake = fsspec.url_to_fs(datalake, **storage_options)
        with cls._journal_lock_(fs_full_path(fs, os.path.join(lake, cls.ANCHOR, anchor)),
                                'shared' if dry_run else 'exclusive', log=log):
            return cls._compact_pipeline_anchor_(anchor, datalake, storage_options, dry_run,
                                                 unjournaled=unjournaled, spare=spare, log=log)

    @classmethod
    def _compact_pipeline_anchor_(cls,
                                  anchor,
                                  datalake,
                                  storage_options,
                                  dry_run,
                                  *,
                                  unjournaled=False,
                                  spare=(),
                                  log=None) -> dict:
        """`_compact_anchor_`, under its lock."""

        log = log or Datalog()
        fs, lake = fsspec.url_to_fs(datalake, **storage_options)
        anchor_dir = os.path.join(lake, cls.ANCHOR, anchor)
        compacted = os.path.join(anchor_dir, cls.COMPACTED.format(anchor=anchor))

        def journaled(fqcn):
            module, _, name = fqcn.rpartition('.')
            try:
                pipeline_cls = getattr(importlib.import_module(module), name)
            except (ImportError, AttributeError):
                return None
            return getattr(pipeline_cls, 'JOURNAL', None)

        def norm(path):
            return os.path.normpath(fs._strip_protocol(path))

        def sides(rows):
            # The side files *rows* name, under every extension one is written in: spec and kwargs are
            # written as YAML -- the one named -- and as parquet.
            named = {norm(p) for c in cls._SIDE_COLUMNS_ if c in rows.columns
                     for p in (side_file(v) for v in rows[c]) if p}
            return named | {os.path.splitext(p)[0] for p in named}

        # Its path in every bar and line: the one to look into when it holds things up.
        where = fs_full_path(fs, anchor_dir)
        log.info(f"PipeJournal.UNSAFE_compact(): compacting {where}")
        files = fs.find(anchor_dir) if fs.exists(anchor_dir) else []
        on = journaled(anchor)
        # An unjournaled class's creations all go; its runs' entries stay, as every class's do.
        creations = not (unjournaled and on is False and anchor not in spare and anchor.rpartition('.')[2] not in spare)
        entry_files = cls._journal_files_(fs, anchor_dir, n_workers=8, log=log) if files else []
        with cls._one_large_at_a_time_(len(entry_files)):
            # An unreadable file -- empty, say -- is left as it is, as `read` skips it.
            read, unreadable, table = cls._read_table_(fs, entry_files, where=where, log=log)
            n_entries = len(table)
            # The newest create of each entrypath of each pipeline, by its own datetime, and every entry of
            # another event: found on the few columns that say it, not on copies of the whole table.
            event = (table['event'].fillna('create') if 'event' in table.columns
                     else pd.Series('create', index=table.index))
            keep = (event != 'create').to_numpy(copy=True)
            if creations and n_entries:
                keys = [c for c in ('hash', 'entrypath') if c in table.columns]
                created = table.loc[~keep, keys + [c for c in ('datetime',) if c in table.columns]]
                if 'datetime' in created.columns:
                    created = created.assign(_dt_=created['datetime'].astype(str)).sort_values('_dt_', ascending=False)
                newest = created.drop_duplicates(keys) if keys else created.iloc[:1]
                keep |= table.index.isin(newest.index)
                del created, newest
            n_dropped = int((~keep).sum())
            # A side file goes with the entries naming it, unless a kept entry names it too.
            side_columns = [c for c in cls._SIDE_COLUMNS_ if c in table.columns]
            gone, staying = sides(table.loc[~keep, side_columns]), sides(table.loc[keep, side_columns])
            kept = table[keep].reset_index(drop=True)
            del table
            side_files = [f for f in files if (names := {norm(f), os.path.splitext(norm(f))[0]}) & gone
                          and not names & staying]
            merged = [f for f in read if norm(f) != norm(compacted)]
            if not n_dropped and len(read) <= 1:
                # One file -- its compacted one, or a single entry -- or none: as compact as it gets.
                removed, action = [], 'unchanged'
            else:
                # Without a kept row the compacted file holds nothing, and goes with the rest.
                removed = merged + side_files + ([f for f in read if norm(f) == norm(compacted)] if kept.empty else [])
                action = 'removed: not journaled' if not creations and n_dropped else 'compacted'
                if not kept.empty:
                    cls._write_compacted_(fs, kept, compacted, dry_run=dry_run)
            n_kept = len(kept)
            del kept
        # The files, then the directories they leave empty -- but the pipeline's own, kept even with no entries.
        dirs = 0
        if removed and not dry_run:
            cls._remove_files_(fs, removed, desc=f"REMOVING {len(removed)} file(s) [{where}]")
            dirs = cls._remove_emptied_dirs_(fs, removed, anchor_dir, desc=where)
        written = n_kept > 0 and bool(removed) and norm(compacted) not in {norm(f) for f in files}
        after = len(files) - len(removed) + written
        # Only *unjournaled* asks for `JOURNAL`; a class not importable here can't say it, and so keeps its creations.
        note = 'not importable here; JOURNAL unchecked' if unjournaled and on is None else ''
        log.info(f"PipeJournal.UNSAFE_compact(): {anchor}: {action}, {n_dropped} of {n_entries} entries dropped, "
                 f"{len(removed)} of {len(files)} files, {dirs} emptied dir(s) removed, {len(unreadable)} unreadable left"
                 f"{' (dry run)' if dry_run else ''}{f' ({note})' if note else ''}")
        return {'pipeline': anchor, 'journal': on, 'entries': n_entries, 'dropped': n_dropped,
                'before': len(files), 'removed': len(removed), 'after': after, 'unreadable': len(unreadable), 'dirs': dirs,
                'action': action, 'note': note}

    # 4. Helpers -----------------------------------------------------------

    # What names one pipeline, and so one row of `collect`.
    _PIPELINE_COLUMNS_ = ('datalake', 'anchor', 'hash', 'keyby', 'key', 'anchorkeypath', 'tag', 'version')

    # An entry's columns naming its side files: what it keeps, beside itself.
    # `dfn` no entry records now -- `Pretty.quote` says it -- but those from before do, and keep it; `kwargs`, `ops`
    # until 2026-11-12, is named here too, as compaction reads the files as written.
    _SIDE_COLUMNS_ = ('spec', 'dfn', 'ops', 'kwargs', 'quote', 'cite', 'signature', 'type', 'repr', 'note')

    @staticmethod
    def _is_event_(names):
        """A pattern an event fully matches when it is one of *names*: alone, or followed by `=` or `:` and the rest; None for no names."""
        names = [n for n in ([names] if isinstance(names, str) else names or ()) if n]
        return rf"(?:{'|'.join(map(re.escape, names))})(?:[=:].*)?" if names else None

    @classmethod
    def _journals_of_(cls, entry) -> str:
        """`{datalake}/.pipelines/{anchor}/{key}/.journal`: where the pipeline *entry* records keeps its entries."""
        column = functools.partial(BuildJournalEntry.column, entry)
        return os.path.join(_writer_lake_(entry), cls.ANCHOR, column('anchor'), column('key'), '.journal')

    @classmethod
    def _lake_(cls, dblk):
        """`(fs, storage_options, {datalake}/.pipelines/{anchorkey})`, in *datablock*'s own datalake."""
        return (dblk.fs, dblk.storage_options,
                fs_full_path(dblk.fs, os.path.join(dblk.root, cls.ANCHOR, dblk.anchorkey)))

    @classmethod
    def _entrypoint_entries_(cls, entrypath, datalake, *, storage_options, n_workers, log) -> 'pd.DataFrame | None':
        """The build journal entries of the datablock at *entrypath*, as read from its files; None for none.

        Its own, under `{entrypath}/.journal/`, and its anchor's compacted
        journal's rows of it (`BuildJournal.UNSAFE_compact`), by `anchorkeypath`.
        A bare *entrypath* is on *datalake*'s filesystem, as
        `_constructed_entrypaths_` looks for one.
        """
        lake_fs, lake_root = fsspec.url_to_fs(datalake, **storage_options)
        fs, root = fsspec.url_to_fs(entrypath, **storage_options) if '://' in entrypath else (lake_fs, entrypath)
        files = _expand_levels_(fs, root, ['.journal', '*', 'journal', '*', '*.parquet'])
        dfs = [d for d in BuildJournal._read_files_(fs, files, n_workers=n_workers, log=log,
                                                    desc=f"Reading the journal of {entrypath}") if d is not None]
        rel = os.path.relpath(root, lake_root)
        if fs is lake_fs and not rel.startswith('..'):
            anchor = rel.split(os.sep)[0]
            path = os.path.join(lake_root, anchor, BuildJournal.COMPACTED.format(anchor=anchor))
            try:
                whole = BuildJournal._compacted_frame_(fs, path) if fs.exists(path) else None
            except Exception as e:
                log.warning(f"PipeJournal: skipping unreadable compacted journal {path}: {e}")
                whole = None
            if whole is not None and 'anchorkeypath' in whole.columns:
                rows = whole[whole['anchorkeypath'] == root].reset_index(drop=True)
                if len(rows):
                    rows['journal_entry_path'] = fs_full_path(fs, path)
                    dfs.insert(0, rows)
        return pd.concat(dfs, ignore_index=True) if dfs else None

    @classmethod
    def _constructed_entrypaths_(cls,
                                 entrypaths,
                                 *,
                                 datalake,
                                 storage_options,
                                 n_workers,
                                 log,
                                 extra_events=(),
                                 created=False) -> set:
        """The *entrypaths* whose own journal holds an `ENTRYPOINT_EVENTS` entry, or one `_is_event_` of *extra_events*.

        *created*: any entry at all instead, *extra_events* adding nothing.

        An entrypath is recorded as the host that wrote it named it: without a
        protocol when the datalake is that host's own disk. Read from anywhere
        else -- an `ssh://` datalake -- such a path is on the DATALAKE's
        filesystem, not this machine's, and is looked for there.
        """
        lake_fs, lake_root = fsspec.url_to_fs(datalake, **storage_options)
        extra = cls._is_event_(extra_events)
        compacted, compacted_lock = {}, threading.Lock()

        def counts(df):
            if created:
                return len(df) > 0
            events = df['event']
            return events.isin(cls.ENTRYPOINT_EVENTS).any() or (extra and events.astype(str).str.fullmatch(extra).any())

        def read_events(f):
            names = pq.ParquetFile(f).schema_arrow.names
            f.seek(0)
            return pd.read_parquet(f, columns=[c for c in ('anchorkeypath', 'event') if c in names],
                                   use_threads=False)

        def compacted_events(fs, root):
            # An entrypoint's entries may be in its anchor's compacted journal -- BuildJournal.UNSAFE_compact.
            rel = os.path.relpath(root, lake_root)
            if fs is not lake_fs or rel.startswith('..'):
                return None
            anchor = rel.split(os.sep)[0]
            with compacted_lock:
                if anchor not in compacted:
                    path = os.path.join(lake_root, anchor, BuildJournal.COMPACTED.format(anchor=anchor))
                    try:
                        with fs.open(path, 'rb') as f:
                            compacted[anchor] = read_events(f)
                    except (FileNotFoundError, KeyError, ValueError):
                        compacted[anchor] = None
            df = compacted[anchor]
            return None if df is None or 'anchorkeypath' not in df.columns else df[df['anchorkeypath'] == root]

        def constructed(entrypath):
            if '://' in entrypath:
                fs, root = fsspec.url_to_fs(entrypath, **storage_options)
            else:
                fs, root = lake_fs, entrypath
            rows = compacted_events(fs, root)
            if rows is not None and 'event' in rows.columns and counts(rows):
                return True
            for file in fs.glob(os.path.join(root, '.journal', '*', 'journal', '*', '*.parquet')):
                try:
                    with fs.open(file, 'rb') as f:
                        rows = read_events(f)
                except Exception as e:
                    log.warning(f"Skipping unreadable journal file {file}: {e}")
                    continue
                if 'event' in rows.columns and counts(rows):
                    return True
            return False

        entrypaths = sorted(entrypaths)
        if not entrypaths:
            return set()
        with ThreadPoolExecutor(max_workers=max(1, min(n_workers, len(entrypaths)))) as ex:
            return {p for p, yes in zip(entrypaths, ex.map(constructed, entrypaths)) if yes}


class PipeJournalEntry(BuildJournalEntry):
    """One pipeline, as `PipeJournal.collect` gathers it: its newest `create` entry, with its `entrypaths`.

    The counterpart of `ExecJournalEntry` for the pipeline journal: as an
    exec entry follows its command to the build journal entries written
    under it, `buildjournal` and `dataentries` follow the pipeline to those
    of its entrypoints -- every datablock it was created to, read where each
    files its entries. A raw pipeline journal row, with one `entrypath`,
    is followed to that one.
    """

    # 2. Declared API ------------------------------------------------------

    def dataentries(self,
                    anchor=None,
                    *,
                    datalake=None,
                    storage_options=None,
                    log=None,
                    n_workers: int | None = None,
                    unnormalized: bool = False,
                    **filter_kwargs) -> list:
        """The `BuildJournalEntry` of every build journal entry of this pipeline's entrypoints, newest first.

        Narrowed as `buildjournal` narrows them.
        """
        frame = self.buildjournal(anchor, datalake=datalake, storage_options=storage_options, log=log,
                                 n_workers=n_workers, index=None, unnormalized=unnormalized, **filter_kwargs)
        return [frame.get(i, dropna=True) for i in range(len(frame))]

    def buildjournal(self,
                     anchor=None,
                     loc=None,
                     *,
                     iloc=None,
                     datalake=None,
                     storage_options=None,
                     log=None,
                     n_workers: int | None = None,
                     index: 'str | None' = ...,
                     unnormalized: bool = False,
                     **filter_kwargs):
        """The build journal entries of this pipeline's entrypoints, as one `BuildJournalFrame`, newest first.

        Takes what `buildjournal` takes, and means the same by it, over the
        entries of the pipeline's entrypoints -- each of its `entrypaths` --
        instead of an anchor's whole journal. *anchor* -- a Datablock class,
        an anchor string or a datablock -- keeps that anchor's entries, and None
        all of them; *filter_kwargs* are build journal filters; *loc* /
        *iloc* answer with the one `BuildJournalEntry`; *index* defaults to
        `'id'`, as there. *datalake* is where an entrypath recorded without a
        protocol is looked for: the pipeline's own, its `datalake` column,
        unless given.
        """
        return _entrypoint_buildjournal_(
            PipeJournalEntry._places_(self, datalake), anchor, loc, iloc,
            storage_options=self.storage_options if storage_options is None else storage_options,
            log=log, n_workers=n_workers, index=index, unnormalized=unnormalized, filters=filter_kwargs)

    def anchors(self) -> list:
        """Every anchor of this pipeline's entrypoints' build journal entries, sorted."""
        return _anchors_(self.buildjournal(index=None))

    def constructed(self, anchor: str | None = None, **filters):
        """As `ExecJournalEntry.constructed`, over this pipeline's entrypoints' entries."""
        return _constructed_(self.buildjournal(index=None), anchor, filters)

    # 4. Helpers -----------------------------------------------------------

    @staticmethod
    def _places_(row, datalake=None) -> list:
        """`[(entrypath, datalake), ...]` of *row*: its `entrypaths` -- or its one `entrypath` -- and where to look for each."""
        paths = row.get('entrypaths')
        if paths is None or (isinstance(paths, float) and pd.isna(paths)):
            one = row.get('entrypath')
            paths = [one] if isinstance(one, str) and one else []
        lake = datalake or _writer_lake_(row) or default_datalake()
        return [(str(p), lake) for p in paths]


class PipeJournalFrame(BuildJournalFrame):
    """The pipeline journal as `PipeJournal.collect` gathers it: one pipeline per row, newest first.

    The counterpart of `ExecJournalFrame`. `get` answers with a
    `PipeJournalEntry`, and `buildjournal` and `dataentries` with the build
    journal entries of every pipeline's entrypoints -- so a filter narrows to
    the pipelines and `.buildjournal()` goes on to their builds:

        dbx.pipejournal(tag='nuplan-v1.1_test_hard.*').buildjournal(event='build:end')

    A frame pandas derives from this one -- a selection, a slice, a sort --
    is a `PipeJournalFrame` too.
    """

    # 2. Declared API ------------------------------------------------------

    def get(self, entry, *, dropna: bool = False) -> PipeJournalEntry:
        """The pipeline at LABEL *entry*, as a `PipeJournalEntry`. As `BuildJournalFrame.get`."""
        return PipeJournalEntry(super().get(entry, dropna=dropna), storage_options=self.storage_options)

    def dataentries(self,
                    anchor=None,
                    *,
                    datalake=None,
                    storage_options=None,
                    log=None,
                    n_workers: int | None = None,
                    unnormalized: bool = False,
                    **filter_kwargs) -> list:
        """The build journal entries of every pipeline's entrypoints here, newest first. As `PipeJournalEntry.dataentries`."""
        frame = self.buildjournal(anchor, datalake=datalake, storage_options=storage_options, log=log,
                                 n_workers=n_workers, index=None, unnormalized=unnormalized, **filter_kwargs)
        return [frame.get(i, dropna=True) for i in range(len(frame))]

    def buildjournal(self,
                     anchor=None,
                     loc=None,
                     *,
                     iloc=None,
                     datalake=None,
                     storage_options=None,
                     log=None,
                     n_workers: int | None = None,
                     index: 'str | None' = ...,
                     unnormalized: bool = False,
                     **filter_kwargs):
        """What `dataentries` reads, as one `BuildJournalFrame`. Takes what `PipeJournalEntry.buildjournal` takes."""
        places = [p for _, row in self.iterrows() for p in PipeJournalEntry._places_(row, datalake)]
        return _entrypoint_buildjournal_(
            places, anchor, loc, iloc,
            storage_options=self.storage_options if storage_options is None else storage_options,
            log=log, n_workers=n_workers, index=index, unnormalized=unnormalized, filters=filter_kwargs)

    def anchors(self) -> list:
        """Every anchor of the entrypoints' build journal entries here, sorted."""
        return _anchors_(self.buildjournal(index=None))

    def constructed(self, anchor: str | None = None, **filters):
        """As `ExecJournalEntry.constructed`, over every pipeline's entrypoints here."""
        return _constructed_(self.buildjournal(index=None), anchor, filters)


def _entrypoint_buildjournal_(places,
                              anchor,
                              loc,
                              iloc,
                              *,
                              storage_options,
                              log,
                              n_workers,
                              index,
                              unnormalized,
                              filters):
    """The build journal entries of the datablocks *places* name -- `(entrypath, datalake)` -- newest first, narrowed and indexed as `buildjournal` would be.

    *anchor* is matched exactly, as in `_written_buildjournal_`. An entry
    read twice -- an entrypath two pipelines share -- is kept once.
    """
    if loc is not None and iloc is not None:
        raise ValueError("Specify at most one of 'loc' and 'iloc', not both.")
    if anchor is not None:
        name = _anchor_of_(anchor)
        filters = {'anchor': lambda a: a == name, **filters}
    log = log or Datalog()
    if storage_options is None:
        storage_options = default_storage_options()
    n_workers = n_workers or 8
    places = list(dict.fromkeys(places))
    df = None
    if places:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(places))) as ex:
            dfs = [d for d in ex.map(lambda p: PipeJournal._entrypoint_entries_(
                       *p, storage_options=storage_options, n_workers=n_workers, log=log), places)
                   if d is not None]
        if dfs:
            df = BuildJournal._normalize_columns_(pd.concat(dfs, ignore_index=True))
            if 'id' in df.columns:
                df = df.drop_duplicates('id')
            if 'datetime' in df.columns:
                df = df.sort_values('datetime', ascending=False, kind='stable')
            df = df.reset_index(drop=True)
    frame = BuildJournalFrame(df, storage_options=storage_options, index=index, unnormalized=unnormalized,
                              **filters)
    if loc is not None:
        return frame.get(loc, dropna=True)
    if iloc is not None:
        return BuildJournalEntry(frame.iloc[iloc].dropna(), storage_options=frame.storage_options)
    return frame


def pipejournal(loc=None,
                *,
                iloc=None,
                constructed_entrypoints_only: bool = False,
                journaled_entrypoints_only: bool = False,
                extra_construction_events=(),
                datalake=None,
                storage_options=None,
                log=None,
                n_workers=8,
                progress=None,
                **filter_kwargs):
    """Read the pipeline journal: every `Pipeline` created, one row each, newest first, then filtered.

    `PipeJournal.collect`: a `PipeJournalFrame` with an `entrypaths` column,
    every entrypath the pipeline was created to -- with *constructed_entrypoints_only*,
    only those built, redirected or noted, or with an event of
    *extra_construction_events* (`'ckpt'`, say); with *journaled_entrypoints_only*, only
    those whose own journals hold any entry at all -- or the `PipeJournalEntry` at *loc* /
    *iloc*, both positions here, as the rows are numbered. Either goes on to
    the build journal entries of its entrypoints, `buildjournal`:

        dbx.pipejournal(id='82f6c', iloc=0).buildjournal() Filters are
    patterns, as on a build journal -- see `buildjournal`. *datalake*
    defaults to `DBX_DATALAKE`. *progress* is taken
    as `BuildJournal.read` takes it.
    """
    if loc is not None and iloc is not None:
        raise ValueError("Specify at most one of 'loc' and 'iloc', not both.")
    frame = PipeJournal.collect(constructed_entrypoints_only=constructed_entrypoints_only,
                                journaled_entrypoints_only=journaled_entrypoints_only,
                                extra_construction_events=extra_construction_events,
                                datalake=datalake,
                                storage_options=storage_options, log=log, n_workers=n_workers, progress=progress,
                                **filter_kwargs)
    if loc is not None:
        return frame.get(loc, dropna=True)
    if iloc is not None:
        return PipeJournalEntry(frame.iloc[iloc].dropna(), storage_options=frame.storage_options)
    return frame


# The OutputCaptures open in this process, innermost last. One stack for the
# whole process, not one per thread as `BuildJournal` keeps: a capture
# redirects file descriptors 1 and 2, and every thread writes through those.
_PROCESS_CAPTURES = []
_PROCESS_CAPTURES_LOCK = threading.RLock()


class OutputCapture:
    """One process's share of a command's stdout and stderr: tee'd to a local file while open, uploaded to `path` on close.

    `dbx.exec(..., capture_output=True)` -- `--capture-output` on the
    command line -- opens the MASTER capture, in the process that runs the
    command, and closes it when the command is over. Capturing is at the file
    descriptor level (`OutputTee`), so it mirrors rather than swallows, and
    holds what C extensions and subprocesses write as well as Python's own.

    Descriptors belong to a process, so there is one capture open at a time
    per process, and `current` answers for every thread in it. A worker
    thread's output is in the master capture; a worker PROCESS gets a capture
    of its own around each callable a dbx executor sends it -- a
    `JournaledCallable` opens it -- and the executor brings its path back
    (`collect`), as it brings back the journal entries the call wrote.
    A worker's descriptors are often its parent's (fork, spawn), in which case
    what it prints is in the master capture too; a Ray worker's are not, and
    its capture is the only record.

    Every capture of a command is written under its session,
    `{datalake}/.sessions/{session}/output/`, named by its role, host
    and pid: `master-{host}-{pid}-{dt}.log`, `worker-{host}-{pid}-{dt}.log`.
    `paths` is this one's path followed by every capture collected into
    it, in the order collected: what the exec journal records as
    `output_captures`, with the master at index 0.

    A datablock records `current`'s path in its journal entry, as `log`: it
    does not capture anything itself.
    """

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self, path, *, storage_options: dict | None = None):
        self._path_ = path
        self._storage_options_ = storage_options
        # Which process opened it: a capture carried to a worker is opened
        # there as a new one, never reopened -- see _is_this_process_().
        self._host = socket.gethostname()
        self._pid = os.getpid()
        self._collected = {}    # worker capture path -> None: a set that keeps order
        self._collected_lock = threading.Lock()
        self._depth = 0         # re-entries: a nested exec joins, and does not reopen
        self._tee = None
        self._local = None

    def __repr__(self):
        return f"dbx.OutputCapture(path={self._path_!r})"

    def __getstate__(self):
        # Where it goes and who opened it: a carried capture names the
        # directory a worker's goes in. Never the tee, which is this process's.
        return {'path': self._path_, 'storage_options': self._storage_options_,
                'host': self._host, 'pid': self._pid}

    def __setstate__(self, state):
        self.__init__(state['path'], storage_options=state.get('storage_options'))
        self._host = state.get('host', self._host)
        self._pid = state.get('pid', self._pid)

    def __enter__(self):
        with _PROCESS_CAPTURES_LOCK:
            if self._depth == 0:
                self._open_()
                _PROCESS_CAPTURES.append(self)
            self._depth += 1
        return self

    def __exit__(self, *exc):
        with _PROCESS_CAPTURES_LOCK:
            self._depth -= 1
            if self._depth > 0:
                return False
            for i in range(len(_PROCESS_CAPTURES) - 1, -1, -1):
                if _PROCESS_CAPTURES[i] is self:
                    del _PROCESS_CAPTURES[i]
                    break
        self._close_()
        return False

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    # 2. Declared API ------------------------------------------------------

    @staticmethod
    def current() -> 'OutputCapture | None':
        """The capture open in this process, innermost; None when nothing is being captured."""
        with _PROCESS_CAPTURES_LOCK:
            return _PROCESS_CAPTURES[-1] if _PROCESS_CAPTURES else None

    @classmethod
    def command_capture(cls, buildjournal: 'BuildJournal') -> 'OutputCapture':
        """The capture a `dbx.exec` command runs under: the one open in this process, or a new master under *buildjournal*'s session.

        Joined, not opened, when one is open: an exec inside an exec, or a
        command inside `command`, which `dbx.pprint` opens so that
        what it prints of the result is captured too.
        """
        capture = cls.current()
        if capture is not None:
            return capture
        datalake = buildjournal._datalake or default_datalake() or './dbx'
        return cls(os.path.join(cls.dirpath(datalake, buildjournal.session), cls._basename_('master')))

    @classmethod
    @contextlib.contextmanager
    def command(cls):
        """Open the command session and its capture, for a caller with more of the command to capture than `dbx.exec` runs.

        `dbx.pprint` prints the result after `exec` has returned; opened
        around both, this is the capture `exec` joins:

            with dbx.OutputCapture.command():
                r = dbx.exec(s, capture_output=True)
                print(r)
        """
        dj = BuildJournal.command_session()
        with dj, cls.command_capture(dj) as capture:
            yield capture

    def _worker_capture_(self) -> 'OutputCapture':
        """A new capture for a worker process this one's command sent work to: beside this one, named for that process."""
        return type(self)(os.path.join(os.path.dirname(self._path_), self._basename_('worker')),
                          storage_options=self._storage_options_)

    def _is_this_process_(self) -> bool:
        """Whether this capture was opened by -- or for -- the process asking; False for a copy carried to a worker."""
        return (self._host, self._pid) == (socket.gethostname(), os.getpid())

    def collect(self, payload):
        """Add the capture paths a `BuildJournal.carry` wrapper returned to this one's; anything else is ignored."""
        if isinstance(payload, JournaledResult):
            for path in getattr(payload, 'output_captures', None) or []:
                self._record_(path)

    def collect_raised(self, exc: BaseException) -> None:
        """Add the capture paths behind an executor's *exc* to this one's: the failed call's, and its siblings'.

        As `BuildJournal.collect_raised`: the failed call's are on the exception,
        as `output_captures`, and those of the calls that succeeded before it
        on its `executor_payloads`.
        """
        for path in getattr(exc, 'output_captures', None) or []:
            self._record_(path)
        for payload in getattr(exc, 'executor_payloads', None) or []:
            self.collect(payload)

    def collected(self) -> list:
        """Every worker capture collected into this one, in the order collected."""
        with self._collected_lock:
            return list(self._collected)

    def paths(self) -> list:
        """This capture's path, then every one collected into it: what the exec journal records as `output_captures`."""
        return [self._path_] + self.collected()

    @staticmethod
    def dirpath(datalake, session) -> str:
        """Where the captures of *session* are written: beside its journal index."""
        return os.path.join(BuildJournal._index_dirpath_(datalake, session), 'output')

    # 3. Accessors ---------------------------------------------------------

    @property
    def path(self) -> str:
        """Where this capture is uploaded when it closes -- fixed when it is made, so it can be recorded before."""
        return self._path_

    # 4. Helpers -----------------------------------------------------------

    @staticmethod
    def _basename_(role) -> str:
        dt = datetime.datetime.now().isoformat().replace(' ', '-').replace(':', '-')
        return f"{role}-{socket.gethostname()}-{os.getpid()}-{dt}.log"

    def _record_(self, path) -> None:
        with self._collected_lock:
            self._collected.setdefault(path, None)

    def _open_(self):
        # Written locally and uploaded on close: a remote filesystem cannot be
        # relied on to take a streaming write.
        self._local = tempfile.NamedTemporaryFile(mode='w', suffix='.log', prefix='dbx_capture_',
                                                  delete=False, encoding='utf-8')
        self._tee = OutputTee(self._local)

    def _close_(self):
        try:
            self._tee.close()
        finally:
            self._local.close()
            self._tee = None
            try:
                storage_options = (self._storage_options_ if self._storage_options_ is not None
                                   else default_storage_options())
                fs, _ = fsspec.url_to_fs(self._path_, **storage_options)
                fs.makedirs(os.path.dirname(self._path_), exist_ok=True)
                fs.put(self._local.name, self._path_)
            except Exception as exc:
                # The command it recorded has run: losing its output is a warning.
                Datalog(name='OutputCapture').warning(f"Could not upload captured output to {self._path_}: {exc}")
            finally:
                os.unlink(self._local.name)
                self._local = None


class JournaledCallable:
    """A callable handed to a worker with the `BuildJournal` session it was dispatched under.

    A worker process has a stack of its own, and a worker thread sees the main
    thread's but not the dispatching thread's: a datablock built there would write
    under another session -- and to paths nobody in the dispatcher lists. Made by
    `BuildJournal.carry`, this runs the callable inside the handle it carries
    and returns a `JournaledResult` -- its value, and the entries the call
    wrote -- for `BuildJournal.collect` to take back into the handle it came
    from. Only this call's paths: a worker that runs several callables holds
    one unpickled handle for all of them, and under `fork` that handle is a
    copy of the parent's, holding its entries already.

    A call that raises sends its entries home on the exception, as
    `buildjournal_entries`, for `BuildJournal.collect_raised`.

    The `Datalog` scope goes out with it too, made where the callable was
    wrapped (`Datalog._carry_`): the call runs at the levels set there, as
    many subtrees deep, and its lines are led by that worker's name `:` its
    own. Nothing of it comes back.

    With an *output_capture* -- the `OutputCapture` open where it was
    dispatched -- a call that runs in another process runs inside a new
    capture of that process's (`OutputCapture._worker_capture_`), and sends its
    path home with the entries, as `output_captures`: the worker capture's,
    then any it collected from workers of its own. In a thread of the
    dispatching process there is nothing to open -- the capture there already
    has what the thread writes -- and nothing to send.
    """

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self, fn, buildjournal: 'BuildJournal', output_capture: 'OutputCapture | None' = None):
        self.fn = fn
        self.buildjournal = buildjournal
        self.output_capture = output_capture
        self.datalog = Datalog._carry_()

    def __call__(self, *args, **kwargs):
        dj = self.buildjournal
        before = len(dj.written_entries())
        capture = self.output_capture
        if capture is not None and capture._is_this_process_():
            capture = None
        elif capture is not None:
            capture = capture._worker_capture_()
        with self.datalog, dj, (capture if capture is not None else contextlib.nullcontext()):
            try:
                value = self.fn(*args, **kwargs)
            except BaseException as exc:
                exc.buildjournal_entries = dj.written_entries()[before:]
                exc.output_captures = capture.paths() if capture is not None else []
                raise
        return JournaledResult(value, dj.written_entries()[before:],
                               capture.paths() if capture is not None else [])

    # 2. Declared API ------------------------------------------------------

    def to(self, device):
        """`fn.to(device)` where *fn* has one, as a torch executor moves a callable; self either way."""
        to = getattr(self.fn, 'to', None)
        if callable(to):
            self.fn = to(device)
        return self


class JournaledResult:
    """What a `JournaledCallable` returns: the call's *value*, the *buildjournal_entries* it wrote, and its *output_captures*."""

    # 1. Protocol and hooks ------------------------------------------------

    def __init__(self, value, buildjournal_entries, output_captures=()):
        self.value = value
        self.buildjournal_entries = list(buildjournal_entries)
        self.output_captures = list(output_captures)


# The session an entry goes under when no `with` is open: one per process,
# and the bottom of every stack. No command's -- it indexes its entries under
# each datablock's datalake -- unless this process was started while a command
# ran, and so is part of it.
DEFAULT_BUILDJOURNAL = BuildJournal()
if _env_.DBX_SESSION:
    # A process started while a command ran: its default is the command's, in its own datalake.
    DEFAULT_BUILDJOURNAL._session = _env_.DBX_SESSION
    DEFAULT_BUILDJOURNAL._datalake = default_datalake() or './dbx'


def _expand_levels_(fs, prefix: str, levels: list[str]) -> list[str]:
    """The paths under *prefix* matching *levels*, one path component each -- listing a directory only for a wildcard."""
    paths = [prefix]
    for level in levels:
        nxt = []
        for path in paths:
            if any(c in level for c in '*?['):
                # Listed by its bare path, and named under *path* as given: sshfs's `ls` takes no
                # `ssh://host/...` -- it raised FileNotFoundError, as for a missing directory, so
                # every ssh `read_hash` found nothing and read the anchor's whole journal -- where
                # its `exists` does, and a path keeps its host, as `fs_full_path` gives it.
                try:
                    entries = fs.ls(fs._strip_protocol(path), detail=False)
                except (FileNotFoundError, NotADirectoryError):
                    continue
                names = (os.path.basename(e.rstrip('/')) for e in entries)
                nxt.extend(os.path.join(path, n) for n in names if fnmatch.fnmatchcase(n, level))
            else:
                candidate = os.path.join(path, level)
                if fs.exists(candidate):
                    nxt.append(candidate)
        paths = nxt
        if not paths:
            break
    return paths


# Each reader carries its journal's compaction, so it is called as the journal is read --
# `dbx.buildjournal.UNSAFE_compact(anchors)` -- without reading a frame first, which would
# read every entry file, the cost compacting saves, and would suggest that only a filtered
# frame's rows are compacted, when an anchor's whole journal is.
execjournal.UNSAFE_compact = ExecJournal.UNSAFE_compact
buildjournal.UNSAFE_compact = BuildJournal.UNSAFE_compact
pipejournal.UNSAFE_compact = PipeJournal.UNSAFE_compact
