"""Hyp over a journal of a dbx datalake (`HypDbxJournal`): its pipelines, `hyp --journal`, or an anchor's datablocks, `hyp --journal ANCHOR`.

`dbx.pipejournal()` reads the datalake's pipeline journal and aggregates it:
one row per pipeline, its newest entry, with `entrypaths` -- every entrypoint
it was created to. Each row is a point, embedded from the pipeline's class
(`anchor`, its fqcn) and its spec and signature (or type) side files.

Right click opens the row. Its header has two menus: the pipeline journal's
other entries with the same tag, by datetime, to switch to; and the
entrypoints dbx found constructed (`pipejournal(constructed_entrypoints_only=True)`), each
opening its own journal in a window over this one. Both are read in the
background once the points are up.

The datalake is dbx's -- `DBX_DATALAKE` -- and the corpus is kept in it,
under `{datalake}/.hyp`. It may be any fsspec url; over `ssh://host/path`,
sshfs connects through asyncssh, which resolves `host` from
`~/.ssh/config`. Side file paths are recorded as the host wrote them,
without a protocol, and are read through the protocol and host of the row's
`journal_entry_path`.
"""

import ast
import functools
import json
import os
import posixpath
import pprint
import re
import shlex
import threading
import time
import traceback
import weakref
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from types import SimpleNamespace

import fsspec
from fsspec.registry import known_implementations
from fsspec.core import split_protocol
import numpy as np
import pandas as pd
import pygame
import yaml

from . import dashboard, layout, mediaview, store, topicview
from .app import STATUS, Button, DiskViewer, Dropdown, Hyp, SideWindow, TextField, TextViewer, mouse_pos
from .thinkview import FONTS, DocViewer, MarkdownDoc, Message

# Columns shown first, in this order; the rest follow as the frame has them,
# then the side files, then TAIL_COLUMNS.
HEAD_COLUMNS = ("anchor", "doc", "tag", "description", "key", "event", "datetime", "entrypaths")
TAIL_COLUMNS = ("cluster", "run", "log", "python", "host", "gitrepo", "wrkrepo", "journal_entry_path")
# Columns holding what the datablock recorded -- in the entry, or, before
# 2026-11-03, in side files they hold the paths to: shown, in this order,
# below the table -- cite first, the manifest -- who it is, what it is and of what, since
# 2026-12-07 -- or else the spec, the identity, right after it, then
# ops, then quote and dfn, which only entries from before 2026-11 record;
# env, the environment, last. `ops` -- the
# operational kwargs, against `spec`, the identity -- is what entries from
# before its rename record as `kwargs`, and is shown under its name now. The note is shown in the table, right after what can be
# read from the datablock: NOTE_AFTER.
# In the order a window shows them: what it is and how to make it again, then its configuration, then the forms it
# is hashed and diffed by. A dfn, from before November 2026, is a quote of its own; kwargs, ops' old name.
SIDE_FILES = ("cite", "manifest", "spec", "ops", "kwargs", "quote", "dfn", "signature", "identity", "repr", "env")
# The note follows the first of these the row has: as dbx records it.
NOTE_AFTER = ("slices", "paths", "topics")
# Side files shown deslashed: a dfn's speclines are dumped with their quotes escaped.
DESLASHED = ("dfn",)
# Those that are yaml dumps of dicts: shown as the dicts they hold.
DICT_FILES = ("manifest", "spec", "dfn", "ops", "kwargs", "env")
# Path columns shown relative to the datalake, which is shown once.
LAKE_PATHS = ("anchorkeypath", "entrypaths")
# A datalake on an NFS share, as dbx records it and a dashboard may name it: `nfs://` (`dbx.nfs`), read where the share
# is mounted -- registered by name, so that hyp opens one without importing dbx.
if "nfs" not in fsspec.registry and "nfs" not in known_implementations:
    fsspec.register_implementation("nfs", "dbx.nfs.NFSMountFileSystem")
# Columns holding a dict's repr: shown one key per line.
DICT_COLUMNS = ("topics", "paths", "slices", "redirection")
# Dict columns shown as a section of their own, below the table, rather than in it: each after the side file named.
DICT_SECTIONS = {"redirection": "quote"}
# A topic marker call longer than this, on one line, is laid out an argument a line.
TOPIC_WIDTH = 60
SIDE_FILE_LIMIT = 16_000
# The line a side file cut short at SIDE_FILE_LIMIT ends with, where it is cut: a click on it, or its item in the
# read menu, opens it in full. CUT_LINE reads the column back off it.
CUT_SHORT = "… cut short at {limit:,} characters -- click here, or pick it from read, for all of {column}"
CUT_LINE = re.compile(r"^… cut short at [\d,]+ characters -- click here, or pick it from read, for all of (\S+)$")
# What a `read` item for a text cut short is tagged with -- a topic's is its path -- a name no topic has.
CUT = "\0cut"
# What a `view` item for a DATADIR of pictures and videos is tagged with, to pick a file of it from: a name no topic has.
MEDIA = "\0media"
# What stands for a topic that is one file in a `view` menu's items, opened when picked: `(FILE, its path)`.
FILE = "\0file"
# A `view` item: a DATAFRAME's rows, as a table a page at a time; a DATADIR's pictures, as a gallery a page at a time.
TABLE = "\0table"
GALLERY = "\0gallery"
# A captured output longer than this is shown by its end: what a run came to.
OUTPUT_LIMIT = 1_000_000
# How the line saying what an output or a read left out ends: a click on it opens all of it.
ALL_OF_IT = " -- click here for all of it"
# The repr of what a topic reads is cut short past this.
READ_LIMIT = 200_000
# A slice's disk samples about this many rows unless told otherwise: "auto".
AUTO_ROWS = 4000
# Of a table's tablets, "auto" reads this many: each one costs a construction.
AUTO_TABLETS = 64
# The fractions of each tablet's rows, and of a table's tablets, the menus offer; None is auto.
ROW_FRACTIONS = (None, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
TABLET_FRACTIONS = (None, 0.01, 0.1, 0.25, 0.5, 1.0)
# Processes the pinned worker forks to read tablets in parallel; 1 reads them in it.
WORKERS = (1, 4, 8, 16, 32)
DEFAULT_WORKERS = 16
# The interpreter on the datalake's host whose Ray -- started there, for the
# session, by dbx.SshRay -- trueinst() instantiates datablocks in: it needs dbx,
# ray (the version this one is) and the project's package. An entry records
# the one its build ran in, `python`, and that one is used; HYP_REMOTE_PYTHON
# -- or --remote-python, for one launch -- overrides it, and FALLBACK_PYTHON
# stands in where an entry, written before entries recorded it, does not say.
REMOTE_PYTHON = __import__("os").environ.get("HYP_REMOTE_PYTHON") or None
FALLBACK_PYTHON = "python3"
EMBED_LIMIT = 4_000


class LabelFirstEmbedder:
    """An embedder for texts whose first line is a label: texts sharing a label are made to cluster.

    Each vector is two unit vectors side by side: the label's own, *weight*
    times over, and *base*'s embedding of the rest of the text. Under the
    cosine metric the layout uses, two texts with one label are then at
    least `(w**2 - 1) / (w**2 + 1)` alike -- 0.8 for the default 3 --
    however their rests differ, so they lie together; their rests place
    them within that. A label's vector is its character trigrams, hashed
    into `DIM` dimensions: one label is one vector, and labels sharing
    words -- `gigapath_probe`, `gigapath_probe_partition` -- lie near.
    """

    DIM = 256

    def __init__(self, base, weight=3.0):
        self.base = base
        self.weight = weight
        self.name = f"label-first({weight:g}):{base.name}"

    def prepare(self, progress=print):
        self.base.prepare(progress)

    def __call__(self, texts):

        if not texts:
            return np.zeros((0, self.DIM), dtype=np.float32)
        parts = [(t.split("\n", 1) + [""])[:2] for t in texts]
        rest = np.asarray(self.base([r or l for l, r in parts]), dtype=np.float32)
        rest = rest / np.maximum(np.linalg.norm(rest, axis=1, keepdims=True), 1e-12)
        labels = np.stack([self.label_vector(l) for l, _ in parts])
        return np.concatenate([self.weight * labels, rest], axis=1).astype(np.float32)

    @classmethod
    def label_vector(cls, label):
        """*label* as a unit vector: its character trigrams, each hashed to a dimension and a sign."""


        v = np.zeros(cls.DIM, dtype=np.float32)
        padded = f"_{label.strip().lower()}_"
        for i in range(max(1, len(padded) - 2)):
            h = zlib.crc32(padded[i : i + 3].encode())
            v[h % cls.DIM] += 1.0 if (h >> 16) & 1 else -1.0
        return v / max(float(np.linalg.norm(v)), 1e-12)


@dataclass(frozen=True)
class Entry:
    key: str  # the pipeline's anchorkeypath: what a re-sync matches by
    text: str  # every column and side file, shown on right click
    embed: str  # the label, on a line of its own; then anchor, spec, and signature or type
    summary: str  # the tag's last component and the datetime: the tooltip
    extra: dict = field(default_factory=dict)  # stored with the point


def rebase(path, url):
    """*path*, as the datalake's host recorded it, as a url readable from here.

    *url* is any url on the datalake's filesystem: dbx's `journal_entry_path`, the
    journal file a row was read from, names it in full.
    """
    m = re.match(r"^([a-z0-9+]+://[^/]+)/", str(url))
    if m and isinstance(path, str) and path.startswith("/"):
        return m[1] + path
    return path


def recorded_lake(row):
    """The datalake *row* recorded, as its writer saw it: what its paths are under; "" for none.

    Since 2026-12-17 dbx records a datalake on an NFS share by the share, `nfs://server/export/...`
    (`dbx.nfs`), and its paths as the writer saw them: the writer's path of it is its `anchorkeypath`
    without its `/{anchor}/{key}`, as `dbx.nfs.recorded_lake` has it, without importing dbx.
    """
    lake = row.get("datalake")
    lake = "" if _is_blank_(lake) else str(lake)
    if not lake.startswith("nfs://"):
        return lake
    akp, anchor, key = (str(row.get(c, "")) for c in ("anchorkeypath", "anchor", "key"))
    tail = f"/{anchor}/{key}".rstrip("/")
    if anchor and key and not _is_blank_(row.get("key")) and akp.rstrip("/").endswith(tail):
        return akp.rstrip("/")[: -len(tail)]
    return lake


def relocated(row, lake):
    """*row*, an entry read from the datalake at url *lake*, its paths there: those under the datalake it was recorded in, put under *lake*'s path.

    A cluster's job sees its datalake mounted at one path, and the cluster's
    sftp serves it at another.
    """
    recorded, here = recorded_lake(row).rstrip("/"), re.sub(r"^[a-z0-9+]+://[^/]+", "", str(lake)).rstrip("/")
    if not recorded.startswith("/") or recorded == here:
        return row
    return {k: here + v[len(recorded):] if isinstance(v, str) and (v == recorded or v.startswith(recorded + "/")) else v
            for k, v in row.items()}


def entry_anchor(h, lake, options, n_workers):
    """The anchor of the entry datablock whose hash begins with *h*, by the entrypaths of the pipeline journal in the
    datalake at *lake* -- `{datalake}/{anchor}/{key}`, the key naming the hash -- or None for none there."""
    dbx = _dbx_()
    df = pd.DataFrame(dbx.PipeJournal.read(dbx.PipeJournal.ANCHOR, datalake=lake, storage_options=options,
                                           n_workers=n_workers, index=None))
    for row in df.to_dict("records"):
        paths = row.get("entrypaths")
        paths = [row.get("entrypath")] if paths is None or (isinstance(paths, float) and pd.isna(paths)) else list(paths)
        base = recorded_lake(row).rstrip("/")
        for p in (str(p) for p in paths if isinstance(p, str)):
            if re.search(rf"/{re.escape(h[:8])}", p) and base and p.startswith(base + "/"):
                return p[len(base) + 1 :].split("/")[0]
    return None


def hash_entries(anchor, h, lake, options, n_workers):
    """The entries of *anchor*'s datablocks whose hash begins with *h*, in the datalake at *lake*, from their own directories alone; None for none there.

    For an sftp datalake, where `dbx.BuildJournal.read` has no `find` to run
    and lists every directory of every datablock, its topics' among them, a
    round trip each. A datablock filed by its tag alone, and a compacted
    journal, are not found here: they are `read`'s to find.
    """
    dbx = _dbx_()
    fs, root = fsspec.url_to_fs(f"{lake.rstrip('/')}/{anchor}", **options)

    def directories(d):
        try:
            return [i["name"].rstrip("/") for i in fs.ls(d, detail=True) if i["type"] == "directory"]
        except FileNotFoundError:
            return []

    found, level = [], [root]
    for _ in range(3):  # [<tag>/]version=<version>/<hash>
        children = [c for d in level for c in directories(d)]
        found += [c for c in children if posixpath.basename(c).startswith(h[:8])]
        if found:
            break
        level = [c for c in children if not posixpath.basename(c).startswith(".")]
        level = [c for c in level if posixpath.basename(c).startswith("version=")] or level
    journals = [j for d in found for j in directories(f"{d}/.journal/{anchor}/journal") if posixpath.basename(j).startswith(h)]
    files = [f for j in journals for f in fs.ls(j, detail=False) if f.endswith(".parquet")]
    frames = [f for f in dbx.BuildJournal._read_files_(fs, files, n_workers=n_workers, log=dbx.Datalog()) if f is not None] if files else []
    if not frames:
        return None
    df = dbx.BuildJournal._normalize_columns_(pd.concat(frames, ignore_index=True))
    return pd.DataFrame(dbx.BuildJournalFrame(df, storage_options=options, index=None))


def when(dt, seconds=False):
    """A journal datetime -- a Timestamp, or dbx's path-safe 2026-10-12T10-45-20 -- as 2026-10-12 10:45[:20]."""
    m = re.match(r"(\d{4}-\d{2}-\d{2})[T ](\d{2})[-:](\d{2})[-:](\d{2})", str(dt))
    if not m:
        return str(dt)
    return f"{m[1]} {m[2]}:{m[3]}" + (f":{m[4]}" if seconds else "")


def dict_lines(text, indent="    "):
    """A dict's repr, one key per line at every level, as lines.

    `topics` and `paths` are recorded as `str(dict)` -- with
    `DATAFILE(...)` in them, so not literals to parse back -- and are laid
    out by their brackets instead: a dict opens a level, its commas end a
    line; tuples, lists and calls stay on one.
    """
    out, stack, quote = [], [], None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            out.append(ch)
            if ch == quote and text[i - 1] != "\\":
                quote = None
        elif ch in "'\"":
            quote = ch
            out.append(ch)
        elif ch == "{" and text[i + 1 : i + 2] == "}":
            out.append("{}")
            i += 1
        elif ch == "{":
            stack.append(ch)
            out.append("{\n" + indent * len(stack))
            while text[i + 1 : i + 2] == " ":
                i += 1
        elif ch == "}" and stack:
            stack.pop()
            out.append("\n" + indent * len(stack) + "}")
        elif ch in "([":
            stack.append(ch)
            out.append(ch)
        elif ch in ")]" and stack:
            stack.pop()
            out.append(ch)
        elif ch == "," and stack and stack[-1] == "{":
            out.append(",\n" + indent * len(stack))
            while text[i + 1 : i + 2] == " ":
                i += 1
        else:
            out.append(ch)
        i += 1
    return "".join(out).split("\n")


# The setting showing a point's tag in full, `module.qualname:name`, rather than `qualname:name`.
QUALIFIED = "qualified names"
# The setting showing the topics' documentation -- each marker's `doc=` -- in a window's `topics`.
DOCS = "docs"
# A topic marker's keywords that are commentary, and hidden with the docs: `doc=` alone. `over=`, the range of a
# `{placeholder}`, says how the topic is laid out, and is always shown.
TOPIC_DOC_KWARGS = ("doc",)


def drop_kwargs(text, names):
    """*text*, in call syntax, less every keyword argument named in *names* -- each `, name=value` -- its strings and brackets respected."""
    kwarg = re.compile(r",\s*(?:%s)=" % "|".join(map(re.escape, names)))
    out, i, quote = [], 0, None
    while i < len(text):
        ch = text[i]
        if quote:
            out.append(text[i : i + 2] if ch == "\\" else ch)
            i += 2 if ch == "\\" else 1
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "," and (m := kwarg.match(text, i)):
            i = _value_end_(text, m.end())
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def drop_annotations(text):
    """*text*, in call syntax, with each `Annotated[value, Doc(...)]` -- a documented DATADICT key or DATAFRAME column, as
    dbx records it -- as its value alone, at every depth; its strings and brackets respected."""
    out, i, quote = [], 0, None
    while i < len(text):
        ch = text[i]
        if quote:
            out.append(text[i : i + 2] if ch == "\\" else ch)
            i += 2 if ch == "\\" else 1
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif text.startswith("Annotated[", i) and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            start = i + len("Annotated[")
            end = _value_end_(text, start)  # the comma before the Doc(...)
            close = _value_end_(text, end + 1) if end < len(text) and text[end] == "," else end
            out.append(drop_annotations(text[start:end]))
            i = close + 1  # past its ]
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _value_end_(text, i):
    """Where the value starting at *i* of *text* ends: at the comma or closing bracket that is not its own."""
    depth, quote = 0, None
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return i
            depth -= 1
        elif ch == "," and depth == 0:
            return i
        i += 1
    return i


# A line of a nested datablock's TOPICS: `'name': "MARKER(...)"` as `dict_lines` lays one out, `'name': MARKER(...)` as
# `documented_topics` shows one -- a call, as the entry's own topics are -- or `'name': {` opening a group.
_TOPIC_LINE_ = re.compile(r"""^( *)'([^']*)': (?:(\{)|((["']).*\5)|([A-Z]\w*(?:\(.*\))?))(,?)$""")
_TOPICS_OPEN_ = re.compile(r"""^( *)'TOPICS': \{$""")
_HASH_FIELD_ = re.compile(r"""^( *)'hash': '([0-9a-f]{8,64})',?$""")


def _nested_topics_(text, change, docs=None):
    """*text* with each marker of every nested `'TOPICS'` -- a manifest's, a spec's nested datablock's -- as
    `change(path, marker)` has it: *path* the topic's names, *marker* its text; with *docs*, `change` is asked only of
    the TOPICS of a hash *docs* has, and given `(hash, path, marker)`."""
    lines = text.split("\n")
    out, block = [], None  # block: (indent, hash, [names])
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip(" "))
        if block is not None and (indent <= block[0] or not line.strip()):
            block = None
        if block is None:
            if m := _TOPICS_OPEN_.match(line):
                block = (len(m[1]), _dict_hash_(lines, i, len(m[1])), [])
            out.append(line)
            continue
        m = _TOPIC_LINE_.match(line)
        if m is None:
            out.append(line)
            continue
        depth = (indent - block[0]) // 4 - 1
        names = block[2][:depth] + [m[2]]
        if m[3]:
            block[2][:] = names  # a group: its topics below it
            out.append(line)
            continue
        h = block[1]
        if docs is not None and h not in docs:
            out.append(line)
            continue
        try:
            marker = m[6] or ast.literal_eval(m[4])
        except (SyntaxError, ValueError):
            out.append(line)
            continue
        changed = change(h, tuple(names), marker) if docs is not None else change(tuple(names), marker)
        if changed == marker:
            out.append(line)  # left as it was
            continue
        # A marker changed is shown as a call, its quotes unescaped, laid out as the entry's own topics are.
        try:
            changed = laid_out(ast.parse(changed, mode="eval").body, m[1])
        except SyntaxError:
            pass
        out.append(f"{m[1]}'{m[2]}': {changed}{m[7]}")
    return "\n".join(out)


def _dict_hash_(lines, i, indent):
    """The `'hash'` of the dict *lines*[*i*] is an entry of, at *indent*: before it, as a manifest has it, or after it,
    as a spec, its keys sorted, does; None where it has none."""
    for step in (-1, 1):
        j = i + step
        while 0 <= j < len(lines) and lines[j].strip():
            at = len(lines[j]) - len(lines[j].lstrip(" "))
            if at < indent:
                break  # out of the dict
            if at == indent and (m := _HASH_FIELD_.match(lines[j])):
                return m[2]
            j += step
    return None


def documented_topics(text, docs):
    """*text* with every nested datablock's TOPICS documented -- each marker's `doc=` and `over=` -- from *docs*,
    `{hash: {path: the marker as its own entry records it, documented}}`; a marker only where its identity is the
    one recorded here, so that nothing but its documentation is changed."""
    def documented(h, path, marker):
        found = docs[h].get(path)
        return found if found is not None and drop_kwargs(found, ("doc", "over")) == drop_kwargs(marker, ("doc", "over")) else marker

    return _nested_topics_(text, documented, docs)


def with_var_docs(text, docs, *, under=None, indent="    "):
    """*text*, a dict laid out by `dict_lines`, each of *docs*' fields followed by `  # its doc`: dbx's VAR `Doc`s, `vardocs`.

    The fields are the dict's own keys -- or, *under* a key, that key's dict's -- as a manifest holds the spec.
    """
    lines, depth = text.split("\n"), 1
    if under is not None:
        at = next((i for i, ln in enumerate(lines) if ln == f"{indent}{under!r}: {{"), None)
        if at is None:
            return text
        depth, end = 2, next((i for i in range(at + 1, len(lines)) if lines[i] == f"{indent}}}" or lines[i] == f"{indent}}},"), len(lines))
        span = range(at + 1, end)
    else:
        span = range(len(lines))
    pad = indent * depth
    for i in span:
        ln = lines[i]
        if not ln.startswith(pad) or ln[len(pad) : len(pad) + 1] in (" ", ""):
            continue
        name = next((f for f in docs if ln[len(pad) :].startswith(f"{f!r}:")), None)
        if name is not None:
            lines[i] = f"{ln}  # {' '.join(str(docs[name]).split())}"
    return "\n".join(lines)


def topic_docs(topics_text):
    """`{path: marker text, documented}` of a `topics` column as an entry records it -- `doc=` and `over=` included."""
    from dbx.datablocks import is_topicmarker, literal_topics, render_topics  # dbx, as hyp imports it: when a datablock is read

    out = {}

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, (*path, str(k)))
        elif is_topicmarker(node) or path:
            out[path] = render_topics(node, doc=True)

    walk(literal_topics(str(topics_text)), ())
    return out


def datablock_topics(h, anchor, row, n_workers=16):
    """The `topics` the newest entry of *anchor*'s datablock of hash *h* in *row*'s datalake records, documented; None where its journal has none."""
    dbx = _dbx_()
    here = rebase(recorded_lake(row), row.get("journal_entry_path", ""))
    found = dbx.BuildJournal._read_datablock_({"hash": h, "datalake": here}, anchor, storage_options=dbx.default_storage_options(),
                                              log=dbx.Datalog(), n_workers=n_workers)
    if found is None or "topics" not in found:
        return None
    newest = (found.sort_values("datetime", key=_as_times_) if "datetime" in found else found).iloc[-1]
    return None if _is_blank_(newest["topics"]) else str(newest["topics"])


def without_docs(text):
    """An entry's text, as `entry` lays it out, without its docs: its `doc` row, its topics' (`without_topic_docs`), and the
    `# doc` after a VAR field's value (`with_var_docs`)."""
    lines = without_topic_docs(text).split("\n")
    out, skipping = [], False
    for line in lines:
        if re.match(r"doc +\S", line):
            skipping = True  # the row, and its lines after the first
            continue
        if skipping and line.startswith(" "):
            continue
        skipping = False
        out.append(_without_var_doc_(line))
    return "\n".join(out)


def _without_var_doc_(line):
    """*line* of a dict laid out by `dict_lines` without the `  # doc` `with_var_docs` put after a key's value: the last
    `  # ` outside the value's quotes."""
    if not re.match(r"\s+'[^']*': ", line):
        return line
    at = line.rfind("  # ")
    while at > 0 and line[:at].replace("\\'", "").count("'") % 2:
        at = line.rfind("  # ", 0, at)
    return line[:at] if at > 0 else line


def without_topic_docs(text):
    """An entry's text, as `entry` lays it out, with its `topics` less their documentation: `TOPIC_DOC_KWARGS`, and each
    documented key's `Annotated[..., Doc(...)]` (`drop_annotations`).

    Only the `topics` column is touched -- its first line to the next column -- so a `doc=` anywhere else stays.
    """
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if re.match(r"topics +\S", line)), None)
    if start is None:
        return text
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].startswith(" ")), len(lines))
    dropped = drop_annotations(drop_kwargs("\n".join(lines[start:end]), TOPIC_DOC_KWARGS))
    # Laid out again, as `entry` lays them out: a call a doc= made long may fit on one line without it.
    pad = re.match(r"topics +", lines[start]).end()
    value = "\n".join(line[pad:] for line in dropped.split("\n"))
    try:
        ast.parse(value.strip(), mode="eval")
        relaid = topic_lines(value)
        dropped = "\n".join((lines[start][:pad] if i == 0 else " " * pad) + line for i, line in enumerate(relaid))
    except SyntaxError:
        pass  # as dropped
    return "\n".join(lines[:start] + [dropped] + lines[end:])


def _sections_(
    sides,
    dicts,
):
    """The sections below an entry's table, as `(name, text)`: *sides* in SIDE_FILES order, each of *dicts* right
    after the side file DICT_SECTIONS names, or where it would be when the entry has none."""
    out = []
    for name, text in dicts.items():
        after = SIDE_FILES.index(DICT_SECTIONS[name])
        out.append((after + 0.5, name, text))
    out += [(SIDE_FILES.index(c), c, t) for c, t in sides.items()]
    return [(c, t) for _, c, t in sorted(out, key=lambda o: o[0])]


def topic_lines(text, indent="    "):
    """A `topics` column -- `str(dict)` of topic markers -- a topic a line, each marker call laid out by `laid_out`.

    Not a literal, but an expression: parsed as one. One that does not parse is laid out by `dict_lines`.
    """
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return dict_lines(text, indent)
    if not isinstance(node, ast.Dict) or not node.keys or None in node.keys:
        return dict_lines(text, indent)
    items = [f"{indent}{ast.unparse(k)}: {laid_out(v, indent)}" for k, v in zip(node.keys, node.values)]
    return ["{", *",\n".join(items).split("\n"), "}"]


def laid_out(node, indent="", width=TOPIC_WIDTH):
    """The expression *node* as text, its lines after the first at *indent*: a call or dict longer than *width* on one
    line an argument or entry a line, a level deeper, recursively -- a call's leading positional left on its opening
    line, as a DATADICT call is written -- and anything shorter on one line; but a call with a `doc=` always an
    argument a line, its documentation on a line of its own."""
    flat = ast.unparse(node)
    documented = isinstance(node, ast.Call) and any(kw.arg in TOPIC_DOC_KWARGS for kw in node.keywords)
    if (len(flat) <= width and not documented) or not isinstance(node, (ast.Call, ast.Dict)):
        return flat
    inner = indent + "    "
    if isinstance(node, ast.Dict):
        parts = [f"{'**' if k is None else ast.unparse(k) + ': '}{laid_out(v, inner, width)}" for k, v in zip(node.keys, node.values)]
        return "{\n" + "".join(f"{inner}{p},\n" for p in parts) + f"{indent}}}"
    args = list(node.args)
    head = ast.unparse(node.func) + "("
    if args and isinstance(args[0], ast.Constant):
        head += ast.unparse(args.pop(0)) + ","
    parts = [laid_out(a, inner, width) for a in args]
    parts += [f"{kw.arg + '=' if kw.arg else '**'}{laid_out(kw.value, inner, width)}" for kw in node.keywords]
    if not parts:
        return flat
    return head + "\n" + "".join(f"{inner}{p},\n" for p in parts) + f"{indent})"


def tail(tag):
    """*tag* without its module: `qualname:name` of a pipeline's `module.qualname:name`, the class of `module.Class`.

    Only what is before the `:` is cut, as the preset name after it may hold dots of its own (`nuscenes-v1.0_val`).
    """
    head, colon, name = str(tag).partition(":")
    return head.rsplit(".", 1)[-1] + colon + name


def _as_times_(datetimes):
    """A column of datetimes, to sort by: as it is, unless it holds both text and timestamps -- entries joined from
    several journals do -- which do not compare; then all as times, NaT where none."""
    kinds = {isinstance(v, str) for v in datetimes if not _is_blank_(v)}
    if len(kinds) < 2:
        return datetimes
    return pd.to_datetime(datetimes.map(lambda v: None if _is_blank_(v) else str(v)), errors="coerce", utc=True, format="mixed")


def _is_blank_(v):

    if isinstance(v, str):
        return v in ("", "None")  # dbx writes a missing value as "None"
    try:
        return bool(pd.isna(v))  # None, NaN, NaT
    except (TypeError, ValueError):  # array-likes: pd.isna answers elementwise
        return False


class _Tagged_:
    """A python object a yaml dump records -- `!!python/object:...` and kin -- as its tag and contents: never made."""

    def __init__(self, name, value):
        self.name, self.value = name, value

    def __repr__(self):
        return self.name if self.value is None else f"{self.name}({self.value!r})"


def unpacked_spec(value):
    """A recorded spec, *value*, with each nested datablock as dbx records one now (`dbx.journals.recorded_spec`).

    An entry written before 2026-12-07 recorded a nested datablock as yaml's dump of the object -- its whole state,
    every kwarg, SPECIALIZATIONS and storage_options among them -- which `_inert_loader_` reads as a `_Tagged_`. It
    is shown as its anchor and its spec alone: what identifies it, but for the TOPICS and VERSION such a dump does
    not hold.
    """
    if isinstance(value, _Tagged_) and isinstance(value.value, dict) and "spec" in value.value:
        anchor = value.value.get("anchor")
        return {"anchor": anchor if not _is_blank_(anchor) else value.name, "spec": unpacked_spec(value.value["spec"])}
    if isinstance(value, dict):
        return {k: unpacked_spec(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(unpacked_spec(v) for v in value)
    return value


def _inert_loader_():
    """A yaml loader making only data of a dbx dump: tuples as tuples, any other python tag as a `_Tagged_` -- importing and running nothing.

    The unsafe loader, which dbx reads its dumps back with, makes the objects
    a dump names -- a datablock's dfn holds its upstream datablocks, and making them
    instantiates each, here, with whatever of their code this process has.
    """

    class Loader(yaml.SafeLoader):
        pass

    def tagged(loader, suffix, node):
        if suffix == "tuple":
            return tuple(loader.construct_sequence(node, deep=True))
        name = suffix.split(":", 1)[-1]
        if isinstance(node, yaml.MappingNode):
            return _Tagged_(name, loader.construct_mapping(node, deep=True))
        if isinstance(node, yaml.SequenceNode):
            return _Tagged_(name, loader.construct_sequence(node, deep=True))
        value = loader.construct_scalar(node)
        return _Tagged_(name, value or None)

    Loader.add_multi_constructor("tag:yaml.org,2002:python/", tagged)
    return Loader


def read_dump(path):
    """The yaml dump at *path* -- a spec, dfn or kwargs side file -- as data, with `_inert_loader_`."""
    from dbx.databits import read_str

    return load_dump(read_str(path))


def load_dump(text):
    """The yaml dump *text* -- a spec, dfn, kwargs or env, from a side file or the entry itself -- as data, with `_inert_loader_`."""
    return yaml.load(text, Loader=_inert_loader_())


def recorded(value, url):
    """The text a journal column's *value* records: read from the side file it names -- an entry from before 2026-11-03 -- or itself.

    None where a side file it names cannot be read.
    """
    from dbx.databits import read_str
    from dbx.journals import side_file

    path = side_file(value)
    if path is None:
        return value
    try:
        return read_str(rebase(path, url), storage_options=_dbx_().default_storage_options())
    except (FileNotFoundError, OSError):
        return None


def cite_text(anchor, tag, spec):
    """A cite of *anchor*, laid out as the `spec` section is: `tag=` a line, `spec=` the dict a key a line, a level per four spaces.

    Made of the spec DATA the entry records, not of the cite text it
    records: the recorded cite holds each nested datablock as one long
    `__repr__` of its whole state, which is what made a cite unreadable --
    every operational keyword in it, every value quoted once more at every
    level. `unpacked_spec` has the same data the `spec` section is laid out
    from, so the two read alike and nothing is parsed back out of text.
    """
    rest = [] if _is_blank_(tag) else [("tag", repr(tag))]
    return specline_text(f"${anchor}", spec, rest)


def specline_text(head, spec, rest=()):
    """A specline `head(...)` laid out as the `spec` section is: `spec=` the dict a key a line, a level per four spaces.

    *rest* is the line's other keywords, `[(name, its text)]`, each a line of
    its own after the spec: a quote's operational kwargs, a cite's tag.
    """
    body = dict_lines(repr(unpacked_spec(spec)))
    lines = [f"{head}("]
    lines.append(f"    spec={body[0]}")
    lines.extend(f"    {line}" for line in body[1:])
    lines[-1] += ","
    lines.extend(f"    {name}={value}," for name, value in rest)
    lines.append(")")
    return "\n".join(lines)


def specline_parts(text):
    """A recorded specline *text* as `(head, its keywords but spec)`, or None where it is not a call with a spec.

    *head* is what it calls, `$fqcn` as recorded; a keyword is `(name, its
    text)`, so that `specline_text` lays the line out again from the spec the
    entry records -- the only form of it that is data, not a `__repr__`.
    """
    stripped = text.strip()
    try:
        node = ast.parse(stripped[1:] if stripped.startswith("$") else stripped, mode="eval").body
    except SyntaxError:
        return None
    if not (isinstance(node, ast.Call) and any(kw.arg == "spec" for kw in node.keywords)):
        return None
    head = ast.unparse(node.func)
    return ("$" if stripped.startswith("$") else "") + head, [(kw.arg, ast.unparse(kw.value))
                                                              for kw in node.keywords if kw.arg not in (None, "spec")]


@functools.lru_cache(maxsize=64)  # an entry's cite, manifest and quote each ask
def _quoted_spec_(quote):
    """The `spec` of the recorded specline *quote*, as its syntax tree; None where it is not a call with one."""
    stripped = quote.strip()
    try:
        node = ast.parse(stripped.removeprefix("$"), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None
    return next((kw.value for kw in node.keywords if kw.arg == "spec"), None) if isinstance(node, ast.Call) else None


def tagged_spec(spec, node):
    """*spec*, as `unpacked_spec` has one, each nested datablock's `tag` after its `anchor`, however deep, from *node*, the same spec in the entry's quote.

    A manifest names a nested datablock by its anchor and hash and leaves its
    tag out; the quote the entry records is the call that makes it, tag and
    all. One the quote gives no tag, or has as something else, is left as it is.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("$"):
        return _tagged_datablock_(spec, node.value)
    if isinstance(spec, dict) and "anchor" in spec and "spec" in spec:
        if not (isinstance(node, ast.Call) and ast.unparse(node.func).rsplit(".", 1)[-1] == str(spec["anchor"]).rsplit(".", 1)[-1]):
            return spec
        given = {kw.arg: kw.value for kw in node.keywords}
        tag, out = given.get("tag"), {}
        for k, v in spec.items():
            out[k] = tagged_spec(v, given.get("spec")) if k == "spec" else v
            if k == "anchor" and "tag" not in spec and isinstance(tag, ast.Constant) and tag.value is not None:
                out["tag"] = tag.value
        return out
    if isinstance(spec, dict) and isinstance(node, ast.Dict):
        nodes = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
        return {k: tagged_spec(v, nodes.get(k)) for k, v in spec.items()}
    if isinstance(spec, (list, tuple)) and isinstance(node, (ast.List, ast.Tuple)) and len(spec) == len(node.elts):
        return type(spec)(tagged_spec(v, n) for v, n in zip(spec, node.elts))
    return spec


def _tagged_datablock_(spec, line):
    """`tagged_spec` of a nested datablock the quote has as a specline of its own, *line*."""
    try:
        return tagged_spec(spec, ast.parse(line[1:], mode="eval").body)
    except (SyntaxError, ValueError, RecursionError):
        return spec


def _side_file_(column, value, url, limit=SIDE_FILE_LIMIT, row=None):
    """What the column *column* records, *value* -- in the entry, or in the side file it names -- as `(shown, compact)` text; None where it cannot be read.

    For DICT_FILES, *shown* is the dict one key per line, a level per four
    spaces -- so that a viewer folds it by level -- and *compact* the dict
    pretty-printed, as points have always been embedded from: a change to
    how it is shown must not move every point. A spec's nested datablocks
    are shown unpacked (`unpacked_spec`), each with its tag, from the quote
    *row* records (`tagged_spec`), as in the manifest. A cite and a quote are laid out
    from the spec *row* records, as the spec section is (`cite_text`,
    `specline_text`) -- a quote keeping its operational keywords, which are
    what it is for; one whose entry records no spec is laid out from its own
    text instead, a keyword a line, each nested datablock indented
    (`dbx.journals.cite_specline`). Both are embedded as recorded. Otherwise
    both are the text.
    A note recorded in the entry is not read here: it is shown as it is.
    """
    from dbx.journals import side_file

    if not isinstance(value, str) or (side_file(value) is None and column not in SIDE_FILES):
        return None
    text = recorded(value, url)
    if text is None:
        return None
    shown = compact = text
    quote = text if column == "quote" else row.get("quote") if isinstance(row, dict) else None
    # One in a side file of its own, as before 2026-11-03, is not read for its tags: another read for each entry.
    quoted = _quoted_spec_(quote) if isinstance(quote, str) and side_file(quote) is None else None
    if column in ("cite", "quote") and text.lstrip().startswith("$") and isinstance(row, dict) and isinstance(row.get("spec"), str):
        recorded_spec = recorded(row["spec"], url)
        try:
            if recorded_spec is None:
                raise TypeError(f"{column}: the spec it is laid out from cannot be read")
            spec = tagged_spec(unpacked_spec(load_dump(recorded_spec)), quoted)
            if column == "cite":
                shown = cite_text(row.get("anchor"), row.get("tag"), spec)
            else:
                head, rest = specline_parts(text)  # its ops kept: a quote is the line that runs it again
                shown = specline_text(head, spec, rest)
        except (yaml.YAMLError, AttributeError, TypeError, IndexError):
            pass  # laid out from its own text instead, below
        else:
            return limited_text(shown, limit, column), limited_text(compact, limit, column)
    if column in DICT_FILES and (side_file(value) is None or value.endswith((".yaml", ".yml"))):
        try:
            # As data: the dumps hold python tuples, which the safe
            # loader does not make, and datablocks, which must not be made.
            data = load_dump(text)
            # Shown with each nested datablock unpacked; embedded as recorded, which moves no point.
            spec = tagged_spec(unpacked_spec(data), quoted) if column == "spec" else data
            if column == "manifest" and isinstance(data, dict):
                spec = {k: tagged_spec(v, quoted) if k == "spec" else v for k, v in data.items()}
            shown = "\n".join(dict_lines(repr(spec)))
            compact = pprint.pformat(data, width=100, sort_dicts=False)
        except yaml.YAMLError:
            pass  # shown as the yaml it is
    elif column in ("cite", "quote"):
        from dbx.journals import cite_specline

        try:
            shown = cite_specline(text)
        except Exception:
            pass  # shown as recorded: a cite or quote cite_specline cannot lay out

    return limited_text(shown, limit, column), limited_text(compact, limit, column)


def limited_text(text, limit, column):
    """*text* cut short at *limit* characters, ending in the line saying where the rest of *column* is read."""
    if limit is None or len(text) <= limit:
        return text
    return f"{text[:limit]}\n{CUT_SHORT.format(limit=limit, column=column)}"


def cut_columns(text):
    """The side files an entry's window *text* shows cut short at SIDE_FILE_LIMIT, in the order it shows them.

    Read off the text, so that a window shown from a corpus -- its text
    made when the corpus was -- has them as well: a section cut short ends
    with its CUT_SHORT line, or, made before there was one, with a bare `…`.
    """
    cut = []
    for c in SIDE_FILES:
        head = f"\n── {c} ──\n"
        if (at := text.find(head)) < 0:
            continue
        body = text[at + len(head) :]
        if (end := body.find("\n── ")) >= 0:
            body = body[:end]
        if any(line == "…" or cut_column(line) == c for line in body.split("\n")):
            cut.append(c)
    return cut


def cut_column(line):
    """The side file whose CUT_SHORT *line* is, or None for any other line."""
    m = CUT_LINE.match(line)
    return m[1] if m else None


def side_text(row, column):
    """The side file *column* of *row*'s entry, as its window shows it but never cut short; None where it cannot be read."""
    value = row.get(column)
    if _is_blank_(value) and column == "ops":
        value = row.get("kwargs")  # as dbx reads an entry from before the rename
    if _is_blank_(value):
        return None
    read = _side_file_(column, str(value), str(row.get("journal_entry_path", "")), limit=None, row=dict(row))
    if read is None:
        return None
    return read[0].replace("\\", "") if column in DESLASHED else read[0]


def var_name(row):
    """The pipeline's `VAR.name`, from the spec *row* records -- in the entry, or a side file; None where it has none, or it cannot be read."""

    value = row.get("spec")
    if not isinstance(value, str):
        return None
    try:
        text = recorded(value, row.get("journal_entry_path", ""))
        spec = load_dump(text) if text is not None else None
    except yaml.YAMLError:
        return None
    name = spec.get("name") if isinstance(spec, dict) else None
    return None if name is None or str(name) == "" else str(name)


def is_manifest(value):
    """Whether a recorded *value* is a manifest, not an identity -- its anchor first, as no identity, which starts with
    `(`, has it: entries of 2026-12-08 recorded their identity as `manifest`, and their manifest as `passport`."""
    return isinstance(value, str) and value.startswith("anchor:")


def renamed(row):
    """*row*, a journal row, its columns under today's names: `identity` what entries record as `type` (before
    2026-12-08) or as a `manifest` that is no manifest (on 2026-12-08), and `manifest` what those record as `passport`."""
    row = dict(row)
    if "manifest" in row and not _is_blank_(row["manifest"]) and not is_manifest(row["manifest"]):
        identity = row.pop("manifest")
        if _is_blank_(row.get("identity")):
            row["identity"] = identity
    if "passport" in row:
        manifest = row.pop("passport")
        if _is_blank_(row.get("manifest")):
            row["manifest"] = manifest
    if "type" in row:
        identity = row.pop("type")
        if _is_blank_(row.get("identity")):
            row["identity"] = identity
    return row


def entry(row):
    """One `dbx.pipejournal()` row, or any journal row, with its side files read, as an Entry."""
    row = {k: v for k, v in dict(row).items() if not _is_blank_(v)}
    if "kwargs" in row and "ops" not in row:  # as dbx reads an entry from before the rename
        row["ops"] = row.pop("kwargs")
    row = renamed(row)
    url = row.get("journal_entry_path", "")
    read = {c: t for c in SIDE_FILES if c in row and (t := _side_file_(c, row[c], url, row=row))}
    sides = {c: shown.replace("\\", "") if c in DESLASHED else shown for c, (shown, _) in read.items()}
    hidden = set()
    if "manifest" in sides:
        sides.pop("spec", None)  # the manifest's spec is all of it, the nested datablocks the same way
        hidden.add("spec")  # nor shown as a row: its recorded text, unread
    # The note, inline or in a side file of its own: shown as its text.
    note = row.get("note")
    if isinstance(note, str) and (t := _side_file_("note", note, url)):
        note = t[0]
    compact = {c: text for c, (_, text) in read.items()}
    lake = recorded_lake(row)
    # The VAR fields' docs, beside their values in the spec -- the manifest's, where it holds the spec.
    docs = yaml.safe_load(row["vardocs"]) if isinstance(row.get("vardocs"), str) else None
    if isinstance(docs, dict) and docs and ("manifest" in sides or "spec" in sides):
        hidden.add("vardocs")  # shown beside the values instead
        for c, under in (("manifest", "spec"), ("spec", None)):
            if c in sides:
                sides[c] = with_var_docs(sides[c], docs, under=under)

    def shown(c):
        v = row[c]
        if c == "datalake" and str(v).startswith("nfs://") and lake != str(v):  # by its share: where its writer had it too
            return [str(v), f"at {rebase(lake, url)}"]
        if c == "datalake" and (here := rebase(v, url)) != v:  # as its host recorded it: a path only there
            return [here, f"recorded as {v}"]
        if c in LAKE_PATHS:
            paths = [v] if isinstance(v, str) else list(v)
            return [p[len(lake) :].lstrip("/") if lake and str(p).startswith(lake) else str(p) for p in paths]
        if c == "topics":
            return topic_lines(str(v))
        if c in DICT_COLUMNS:
            return dict_lines(str(v))
        if c == "note":
            return str(note).rstrip().split("\n")
        if c == "description":
            return str(v).rstrip().split("\n")
        return str(v).rstrip().split("\n")

    cols = [c for c in HEAD_COLUMNS if c in row] + [c for c in row if c not in HEAD_COLUMNS + TAIL_COLUMNS]
    cols = [c for c in cols if c not in sides and c not in hidden and c not in DICT_SECTIONS and c != "note"]
    if note is not None:
        after = next((c for c in NOTE_AFTER if c in cols), None)
        cols.insert(cols.index(after) + 1 if after else len(cols), "note")
    tails = [c for c in TAIL_COLUMNS if c in row]
    width = max((len(c) for c in cols + tails), default=0)

    def table(columns):
        return [f"{(c if i == 0 else '').ljust(width)}  {v}" for c in columns for i, v in enumerate(shown(c))]

    lines = table(cols)
    for c, t in _sections_(sides, {c: "\n".join(dict_lines(str(row[c]))) for c in DICT_SECTIONS if c in row}):
        lines += ["", f"── {c} ──", t.rstrip()]
    if tails:
        lines += [""] + table(tails)

    key = str(row.get("anchorkeypath") or f"{row.get('anchor')}/{row.get('hash')}")
    label = tail(row.get("tag", row.get("anchor", "?")))
    # The label first, on a line of its own: what LabelFirstEmbedder clusters by.
    embed = [label, str(row.get("anchor", ""))]
    embed += [compact[c] for c in ("spec",) if c in compact]
    embed += [compact[c] for c in ("signature", "identity") if c in compact][:1]
    name = var_name(row)
    return Entry(
        key=key,
        text="\n".join(lines),
        embed="\n".join(embed)[:EMBED_LIMIT],
        summary=f"{label} · {when(row['datetime'])}" if "datetime" in row else label,
        extra={"anchor": str(row.get("anchor", "")), "label": label, "name": name, "row": {k: str(v) for k, v in row.items()}},
    )


def _dbx_():
    # Imported when a corpus is read, not with hyp: the seed corpus needs no
    # dbx, and importing it takes seconds.
    import dbx

    return dbx


def datalake():
    """dbx's datalake -- `DBX_DATALAKE` -- where hyp reads the pipelines and keeps its corpus."""
    lake = _dbx_().default_datalake()
    if not lake:
        raise SystemExit("hyp --journal: no datalake; set DBX_DATALAKE")
    return lake


def _counted_(progress, msg):
    """A progress callback for dbx's journal reads -- `(desc, done, total)` -- telling *progress* *msg*, with the counts.

    `BuildJournal.read` lists the journal's files before it reads them: while
    it does, there is no total, and *done* is the files found so far.
    """
    return lambda desc, done, total: progress(msg if total is not None else f"{msg}: listing the journal files", done, total)


def _entries_(df, progress, msg, n_workers):
    """`entry` of each row of *df*, in order, on *n_workers* threads: *msg*, and how many are done, told to *progress* as each is.

    An exception *progress* raises -- the user interrupting -- cancels the
    rows not yet begun, and is raised on.
    """
    out = [None] * len(df)
    progress(msg, 0, len(df))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(entry, df.iloc[i]): i for i in range(len(df))}
        try:
            for done, future in enumerate(as_completed(futures), 1):
                out[futures[future]] = future.result()
                progress(msg, done, len(df))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return out


# Which pipelines `--journal` shows, by their entry datablocks: `ENTRYPOINTS[0]` all of them, else
# those with one journaled -- that has written any build journal entry, as `dbx.pipejournal(journaled_entrypoints_only=True)`
# keeps it -- or constructed: built, redirected,
# copied in, updated, touched or noted, or with an --ece event.
ENTRYPOINTS = ("all", "journaled", "constructed")


def pipelines(progress=print, n_workers=16, filters=None, entrypoints="all", extra_events=()):
    r"""Every pipeline in dbx's datalake, from `dbx.pipejournal()`, newest first.

    *entrypoints*, `'journaled'` or `'constructed'` (`ENTRYPOINTS`), keeps the
    pipelines with an entry datablock that was, each with only those
    entrypaths, as `dbx.pipejournal(journaled_entrypoints_only=True)` or
    `(constructed_entrypoints_only=True)` keeps them; *extra_events* count as constructed.
    Journaled is any entry at all in the entry datablock's own journal.
    Checked after *filters*, so only the pipelines they keep have their entry
    datablocks' journals read, and before the specs and renderings are, and
    embedded.

    *filters* -- `{column: pattern}`, as `parse_filters` makes them -- are
    passed to `dbx.pipejournal`, which keeps the `create` entries whose column
    matches its pattern anywhere, as a regex
    (`dbx.journals.filter_journal_frame`), before it folds them into one row
    per pipeline: `tag=^myproject\.` those tagged in a module of `myproject`.
    The whole journal is still read.

    *n_workers* threads list and read the journal -- `dbx.pipejournal()`
    parallelizes with threads only, which suits it: the work is round trips
    to the datalake -- and then read the side files. *progress* is told
    each stage and, where they are counted, how many files of it are read.
    """
    progress("dbx.pipejournal()")
    dbx = _dbx_()
    # The filters are dbx.pipejournal's own: matched to every creation, before a pipeline's are folded into one row --
    # as an anchor's are to every entry before a datablock's newest is taken -- so that `journal_call` reads the same.
    df = dbx.pipejournal(n_workers=n_workers, progress=_counted_(progress, "dbx.pipejournal()"), **(filters or {}))
    if entrypoints not in ENTRYPOINTS:
        raise ValueError(f"entrypoints={entrypoints!r}: one of {ENTRYPOINTS}")
    if entrypoints != "all" and len(df):
        df = _constructed_(pd.DataFrame(df).reset_index(drop=True), progress, n_workers, extra_events, journaled=entrypoints == "journaled")
    return _entries_(df, progress, f"reading the specs and renderings of {len(df):,} pipelines", n_workers)


def _constructed_(df, progress, n_workers, extra_events=(), journaled=False):
    """The rows of *df* -- pipelines, with their `entrypaths` -- that have a constructed one -- *journaled*, a journaled one -- each with only those."""
    dbx = _dbx_()
    entrypaths = [list(ps) if isinstance(ps, (list, tuple, np.ndarray)) else [] for ps in df["entrypaths"]]
    every = {p for ps in entrypaths for p in ps}
    progress(f"which of {len(every):,} entry datablocks of {len(df):,} pipelines were {'journaled' if journaled else 'constructed'}")
    kept_paths = dbx.PipeJournal._constructed_entrypaths_(every,
                                                    datalake=datalake(),
                                                    storage_options=dbx.default_storage_options(),
                                                    n_workers=n_workers,
                                                    log=dbx.journals.Datalog(),
                                                    extra_events=extra_events,
                                                    created=journaled)
    kept = [[p for p in ps if p in kept_paths] for ps in entrypaths]
    out = df.assign(entrypaths=pd.Series(kept, index=df.index, dtype=object))
    return out[[bool(ps) for ps in kept]].reset_index(drop=True)


def datablocks(anchor, progress=print, n_workers=16, filters=None):
    """Every datablock of *anchor* in dbx's datalake, from its build journal: one each, its newest entry, newest first.

    *filters* -- `{column: pattern}`, as `parse_filters` makes them -- are
    the journal's own: `BuildJournal.read` applies them, to the entries, before
    a datablock's newest is taken. A pipeline's entries -- filed under the pipeline
    journal, `.pipelines` -- are not among them.
    """

    filters = dict(filters or {})
    BuildJournal = _dbx_().BuildJournal
    # Listed first, as a stage of its own, so that the read has a total to count against.
    listing = f"dbx.BuildJournal.list({anchor!r})"
    progress(listing)
    try:
        files = BuildJournal.list(anchor, datalake=datalake(), n_workers=n_workers,
                                 progress=lambda desc, n, total: progress(listing, n, None))
    except FileNotFoundError as e:
        raise FileNotFoundError(f"no journal of {anchor} in {datalake()}: {e}") from e
    reading = f"dbx.BuildJournal.read_frame({len(files):,} journal files of {anchor}" \
              f"{''.join(f', {k}={v!r}' for k, v in filters.items())})"
    progress(reading, 0, len(files))
    df = pd.DataFrame(BuildJournal.read_frame(files, n_workers=n_workers, index=None,
                                             progress=lambda desc, done, total: progress(reading, done, total), **filters))
    if not len(df):
        return []
    if "journal_entry_path" in df.columns:
        df = df[~df["journal_entry_path"].astype(str).str.contains("/.pipelines/", regex=False)]
    if "datetime" in df.columns:
        df = df.sort_values("datetime", key=_as_times_, ascending=False, kind="stable")
    if "anchorkeypath" in df.columns:
        df = df.drop_duplicates("anchorkeypath", keep="first")
    df = df.reset_index(drop=True)
    return _entries_(df, progress, f"reading the specs and renderings of {len(df):,} datablocks of {anchor}", n_workers)


def execs(progress=print, n_workers=16, filters=None):
    """Every `dbx.exec` command in dbx's datalake, from `dbx.execjournal()`, newest first: one Entry each.

    *filters* -- `{column: pattern}`, as `parse_filters` makes them -- are
    the exec journal's own: `comment=nightly`, `success=False`.
    """
    progress("dbx.execjournal()")
    dbx, lake = _dbx_(), datalake()
    try:
        df = pd.DataFrame(dbx.execjournal(datalake=lake, n_workers=n_workers, index=None, **(filters or {})))
    except FileNotFoundError:
        df = pd.DataFrame()
    progress(f"reading {len(df):,} dbx.exec commands", 0, len(df))
    return [exec_entry(r, lake) for _, r in df.iterrows()]


def exec_entry(row, lake):
    """One exec journal row -- a `dbx.exec` command -- as an Entry: labeled by its comment, embedded by it and the command.

    Its row carries what a journal entry's does for the windows: `datalake`
    *lake*, an `journal_entry_path` on its filesystem -- through which the session
    index and the captures are read -- and `log`, its master capture.
    """
    command = {k: v for k, v in dict(row).items() if not _is_blank_(v)}
    captures = command.get("output_captures", [])
    captures = [captures] if isinstance(captures, str) else [str(c) for c in captures]
    text = exec_text(command)
    stored = {k: (str(list(v)) if isinstance(v, (list, tuple, np.ndarray)) else str(v)) for k, v in command.items()}
    stored.update(datalake=str(lake), journal_entry_path=_dbx_().ExecJournal.dirpath(str(lake).rstrip('/')))
    if captures:
        stored["log"] = captures[0]
    said = str(command.get("exec", ""))
    label = str(command.get("comment") or tail_text(said, 60))
    return Entry(
        key=str(command.get("id") or f"{command.get('datetime')}:{said}"),
        text=text,
        embed=f"{label}\n{said}"[:EMBED_LIMIT],
        summary=exec_label(command),
        extra={"anchor": "", "label": label, "name": None, "row": stored},
    )


# What the journal menu calls the pipeline journal and the exec journal: no anchor can be named
# either, starting with a dot.
PIPELINES = ".pipelines"
EXEC = ".exec"
FILTERS_KEPT = 20  # how many filters applied before are kept, the newest


class _DataViewer_(DocViewer):
    """A json or yaml file of a datablock, laid out: a `DocViewer` that one picked from the same list takes the place of,
    as a picture or a video does."""

    def close(self):
        """Nothing to let go of: the file was read whole."""


class _PagedViewer_(DocViewer):
    """A document shown a page at a time -- a DATAFRAME's rows, a DATADIR's pictures: its `render(page)` gives
    `(doc, pages)`, and its links `page:<n>` turn to page *n*, `open:<i>` open its *i*-th file (`open`)."""

    render = None
    open = None

    def close(self):
        """Nothing to let go of: a page is read whole."""


class _DashboardViewer_(DocViewer):
    """The dashboard, rendered: a `DocViewer` filling its window, with a button, *toggle*, at its title's right."""

    def __init__(self, title, toggle):
        super().__init__(title)
        self.toggle = toggle

    def handle(self, ev):
        """Returns "close" or None."""
        return None if self.toggle.handle(ev) else super().handle(ev)

    def draw(self, surf, font, mono, numbers=False):
        small = FONTS.get(12)
        width = self.toggle.width(small)
        self.window.header_reserve = width + 16
        self.rect = surf.get_rect()
        self.window.draw(surf, self.rect, font, small)
        self.header_bottom = self.window.body.top
        x = self.window.close.x - small.size(f"{self.window.zoom:.0%}")[0] - 22 - width
        self.toggle.draw_button(surf, small, x, self.rect.y + 11, STATUS)


def anchor_of(journal):
    """The anchor `--journal` names: None for the pipelines -- none named, `pipelines` or `.pipelines` --
    and `EXEC` for the exec journal, `exec` or `.exec`."""
    if journal in ("exec", EXEC):
        return EXEC
    return None if journal in (None, "pipelines", PIPELINES) else journal


def corpus_dir(anchor=None):
    """Where a journal's corpus is kept: the pipelines', `{datalake}/.hyp`; the exec journal's, `{datalake}/.hyp/exec`;
    an anchor's, `{datalake}/.hyp/anchors/{anchor}`."""
    lake = datalake().rstrip("/")
    if anchor is None:
        return f"{lake}/.hyp"
    return f"{lake}/.hyp/exec" if anchor == EXEC else f"{lake}/.hyp/anchors/{anchor}"


def journal_call(anchor=None, filters=None, entrypoints="all", extra_events=()):
    """The dbx call that reads what `--journal` shows with these choices, as a line of Python: one row per point.

    The pipelines are `dbx.pipejournal(...)`, the exec journal `dbx.execjournal(...)`, and an anchor's datablocks
    its `dbx.buildjournal(...)`, each datablock's newest entry -- the frame is newest first -- as its point is.
    """

    filters = dict(filters or {})
    args = []
    if anchor is None:
        if entrypoints != "all":
            args.append(f"{entrypoints}_entrypoints_only=True")
            if entrypoints == "constructed" and extra_events:
                args.append(f"extra_construction_events={tuple(extra_events)!r}")
    elif anchor != EXEC:
        args.append(repr(anchor))
    plain = {k: v for k, v in filters.items() if k.isidentifier()}
    args += [f"{k}={v!r}" for k, v in plain.items()]
    if len(plain) < len(filters):  # a column named as no keyword can be: exec:start:datetime
        args.append(f"**{ {k: v for k, v in filters.items() if k not in plain}!r}")
    call = ", ".join(args)
    if anchor is None:
        return f"dbx.pipejournal({call})"
    if anchor == EXEC:
        return f"dbx.execjournal({call})"
    return f"dbx.buildjournal({call}).drop_duplicates('anchorkeypath')"


def journal_source(anchor=None, filters=None, n_workers=16, entrypoints="all", extra_events=()):
    """The corpus source of a journal: the pipelines -- by their *entrypoints* (`ENTRYPOINTS`) -- the `dbx.exec` commands,
    or *anchor*'s datablocks, with *filters*."""
    if anchor is None:
        return lambda progress: pipelines(progress, n_workers=n_workers, filters=filters, entrypoints=entrypoints,
                                          extra_events=extra_events)
    if anchor == EXEC:
        return lambda progress: execs(progress, n_workers=n_workers, filters=filters)
    return lambda progress: dblks(anchor, progress, n_workers=n_workers, filters=filters)


def entrypoints_of(args):
    """`ENTRYPOINTS`' choice of the command line: --pipelines-all, --pipelines-with-journaled-entrypoints-only, or else
    -- --pipelines-with-constructed-entrypoints-only, or no flag -- the pipelines with a constructed entry datablock."""
    if getattr(args, "pipelines_all", False):
        return "all"
    if getattr(args, "pipelines_with_journaled_entrypoints_only", False):
        return "journaled"
    return "constructed"


def parse_filters(text):
    """`key=value, key=value, ...` as `{key: value}`: each value a pattern, as the journal's filters take them.

    `key~=value` keeps what does NOT match: `{"key~": value}`, as `dbx.journals.filter_journal_frame` takes it.

    A comma splits only before another `key=`, so a value may hold one --
    `tag=a{1,3}` -- and `|` alternates, as in any pattern: `event=build:end|note`.
    """
    out = {}
    for part in re.split(r",\s*(?=[\w.:-]+\s*~?=)", (text or "").strip()):
        part = part.strip().rstrip(",").strip()
        if not part:
            continue
        key, eq, value = part.partition("=")
        if not eq or not key.strip():
            raise ValueError(f"{part!r} is not key=value")
        key = key.strip()
        out[key[:-1].strip() + "~" if key.endswith("~") else key] = value.strip()
    return out


def format_filters(filters):
    return ", ".join(f"{k}={v}" for k, v in (filters or {}).items())


def filter_history(path):
    """The filters applied before, as `format_filters` writes them, newest first, from *path*; none where there is no such file, or it is no list."""
    try:
        with open(path) as f:
            said = json.load(f)
    except (OSError, ValueError):
        return []
    return [t for t in said if isinstance(t, str)][:FILTERS_KEPT] if isinstance(said, list) else []


def keep_filter(path, text):
    """Put the filter *text* first in the history at *path*, once, its oldest past FILTERS_KEPT let go."""
    if not text:
        return
    kept = [text, *(t for t in filter_history(path) if t != text)][:FILTERS_KEPT]  # read anew: another hyp may have added to it
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{path}.{os.getpid()}", "w") as f:
        json.dump(kept, f, indent=1)
    os.replace(f.name, path)


def journal_entries(n_workers=16):
    """Every entry of the pipeline journal, unaggregated, newest first, as a DataFrame.

    With a `name` column: each entry's `var_name`, read from its spec side
    file on *n_workers* threads -- what tells apart the runs the tag menu lists.
    """

    dbx = _dbx_()
    df = dbx.PipeJournal.read(dbx.PipeJournal.ANCHOR, datalake=datalake(), n_workers=n_workers, index=None)
    df = pd.DataFrame(df).reset_index(drop=True)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        df["name"] = list(ex.map(lambda i: var_name(df.iloc[i]), range(len(df))))
    return df


def _hash_rows_(df, h):
    """The rows of *df*, a journal's entries, whose hash begins with *h*, newest first."""
    if not len(df):
        return df
    df = df[df["hash"].astype(str).str.startswith(h)]
    return df.sort_values("datetime", key=_as_times_, ascending=False) if "datetime" in df else df


def constructed_entrypaths(n_workers=16, extra_events=()):
    """`{anchorkeypath: [entrypath]}`: each pipeline's entry datablocks that were built, redirected or noted -- or have an event of *extra_events*."""
    df = _dbx_().pipejournal(constructed_entrypoints_only=True, extra_construction_events=extra_events, n_workers=n_workers)
    if not len(df):
        return {}
    return {str(r["anchorkeypath"]): [str(p) for p in r["entrypaths"]] for _, r in df.iterrows()}


def journaled_entrypaths(paths, n_workers=16):
    """Those of the entry datablocks *paths* with an entry in their own journals, of any event, in the order given."""
    dbx = _dbx_()
    kept = dbx.PipeJournal._constructed_entrypaths_(set(paths), datalake=datalake(), storage_options=dbx.default_storage_options(),
                                                    n_workers=n_workers, log=dbx.journals.Datalog(), created=True)
    return [p for p in paths if p in kept]


def has_output(row):
    """Whether the process that wrote *row*'s entry had its output captured: dbx records where, as `log`."""
    return bool(row) and not _is_blank_(row.get("log", None))


def has_quote(row):
    """Whether *row*'s entry recorded its datablock's quote -- the specline that makes the datablock again -- as dbx does, in a side file."""
    return bool(row) and not _is_blank_(row.get("quote", None))


def quote_text(row):
    """The quote *row*'s entry recorded, in full: in the entry, or -- before 2026-11-03 -- in a side file, read through the protocol and host of its `journal_entry_path`."""
    text = recorded(row["quote"], row.get("journal_entry_path", ""))
    if text is None:
        raise FileNotFoundError(f"the quote's side file is gone: {row['quote']}")
    return text.strip()


def rerun_line(quote, cite=False, revision=None):
    """A bash line that makes the datablock *quote* names again and prints it -- `dbx.pprint "..."` -- or, with *cite*, prints its cite.

    The quote is evaluated as `dbx.eval` evaluates a specline, not as
    Python: its nested datablocks are written bare, and only `dbx.eval` reads
    them back as the speclines they were -- run as Python, they would be made
    into datablocks, and the datablock made would not be the one quoted. The cite is
    made from the quote, as the datablock's `.cite()`: the quote is the faithful
    form, and a cite recorded before dbx kept speclines in it named this
    machine's values. With *revision* -- an entry's `dbxsha:projsha` -- it
    runs pinned to it, `--revision=`, as the datablock was built; without, at
    today's checkout.
    """

    from dbx.journals import _shell_double_quoted_

    # A python string in double quotes: a quote is full of single ones, which it then leaves as they are.
    text = quote.strip().replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    expr = f'dbx.eval("{text}")'
    if cite:
        expr += ".cite()"
    pin = f"--revision={shlex.quote(revision)} " if revision else ""
    return f'dbx.pprint {pin}"{_shell_double_quoted_(expr)}"'


def output_text(row, limit=OUTPUT_LIMIT):
    """The captured stdout and stderr of the process that wrote *row*'s entry, as text: its end, past *limit* bytes; all of it, with None.

    `log` is recorded as the datalake's host wrote it and is read, as the
    side files are, through the protocol and host of the row's
    `journal_entry_path`. A capture is uploaded when its command ends, so one not
    there yet may be of a command still running. Escape codes are dropped,
    and a line redrawn with carriage returns -- a progress bar -- is shown as
    it was last drawn.
    """

    path = rebase(row["log"], row.get("journal_entry_path", ""))
    fs, p = fsspec.url_to_fs(path, **_dbx_().default_storage_options())
    try:
        size = fs.size(p)
    except FileNotFoundError:
        return f"{path}\n\nNot there. A capture is uploaded when its command ends: it may still be running."
    with fs.open(p, "rb") as f:
        cut = limit is not None and size > limit
        if cut:
            f.seek(size - limit)
        data = f.read()
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", data.decode("utf-8", errors="replace"))
    lines = [ln.rstrip("\r").split("\r")[-1] for ln in text.split("\n")]
    head = [path] + ([f"… its first {size - limit:,} of {size:,} bytes left out{ALL_OF_IT}"] if cut else [])
    return "\n".join(head + [""] + lines)


def _nested_(spec):
    """The nested datablocks a recorded spec names, outermost only -- each a dict with an `anchor` and a `spec`, and,
    in a manifest, a `hash` -- in the order the spec has them; a nested one's own are its own."""
    if isinstance(spec, dict) and "anchor" in spec and "spec" in spec:
        return [spec]
    values = spec.values() if isinstance(spec, dict) else spec if isinstance(spec, (list, tuple)) else ()
    return [n for v in values for n in _nested_(v)]


def _recorded_spec_(read):
    """The spec an entry -- *read*, its row as read -- records: its manifest's, or, before there were any, its spec
    unpacked (`unpacked_spec`); None where neither can be read."""
    read = renamed(read)
    url = str(read.get("journal_entry_path", ""))
    for column in ("manifest", "spec"):
        value = read.get(column)
        if _is_blank_(value) or (text := recorded(str(value), url)) is None:
            continue
        try:
            data = load_dump(text)
        except yaml.YAMLError:
            continue
        return data.get("spec") if column == "manifest" and isinstance(data, dict) else unpacked_spec(data)
    return None


def tree_children(reads):
    """`{anchorkeypath: [anchorkeypath, ...]}`: the datablocks of a build tree -- *reads*, each's newest entry as
    read -- each with those of them its spec nests, in the order it nests them.

    A child is found by the hash a parent's manifest names it by; in an entry from before manifests, by its anchor
    and its spec, which the parent's records as the child's own entry does.
    """
    by_hash, specs = {}, {}
    for r in reads:
        path = str(r.get("anchorkeypath", ""))
        by_hash[str(r.get("hash", ""))] = path
        specs[path] = (str(r.get("anchor", "")), _recorded_spec_(r))
    children = {}
    for r in reads:
        path, found = str(r.get("anchorkeypath", "")), []
        for nested in _nested_(specs[path][1]):
            if nested.get("hash") is not None:
                child = by_hash.get(str(nested["hash"]))
            else:
                child = next((p for p, (anchor, spec) in specs.items()
                              if p != path and anchor == str(nested["anchor"]) and spec == nested["spec"]), None)
            if child is not None and child != path and child not in found:
                found.append(child)
        children[path] = found
    return children


def tree_order(paths, children):
    """*paths* as a tree: `[(depth, path)]`, each root -- nested in none of them -- followed by what it nests, a
    level deeper, depth first; a datablock nested in two is shown under both, and one in a cycle once."""
    nested = {c for p in paths for c in children.get(p, [])}
    out = []

    def walk(path, depth, above):
        out.append((depth, path))
        for child in children.get(path, []):
            if child not in above:
                walk(child, depth + 1, above | {child})

    roots = [p for p in paths if p not in nested] or paths[:1]
    for root in roots:
        walk(root, 0, {root})
    shown = {p for _, p in out}
    for p in paths:  # in a cycle with no root above it: shown once, at the top
        if p not in shown:
            walk(p, 0, {p})
            shown |= {q for _, q in out}
    return out


def _pipeline_ref_(ref):
    """Whether *ref*, a session index's reference, names a pipeline's `create` entry: left out of its datablocks unread.

    Read, each is looked for in its pipeline's journal, and one compaction has since dropped -- it keeps a pipeline's
    newest -- is looked for through the whole of it: minutes, for an entry that would be left out anyway.
    """
    import json

    if not str(ref).lstrip().startswith("{"):
        return False
    try:
        return json.loads(str(ref)).get("journal") == _dbx_().PipeJournal.ANCHOR
    except ValueError:
        return False


def session_datablocks(row, n_workers=16):
    """The datablocks journaled under *row*'s session: `[(anchorkeypath, last event, trees, pipelines)]`, in the order
    first written -- *trees* and *pipelines* the `tree` and `pipeline` ids its entries there record, as sets.

    From the index a `dbx.exec` command keeps of every entry written under
    its session, by any process -- `BuildJournal.session_entries` -- under
    `{datalake}/.sessions/{session}/`. The index and the entries it
    lists are recorded as the datalake's host wrote them, and are read, as the
    side files are, through the row's `journal_entry_path`. A session outside
    `dbx.exec` is indexed too, under its datablocks' datalake, since 2026-11-03;
    one from before has no index, and no datablocks.
    A pipeline's entries are left out: they are its creations, filed in the
    pipeline journal, and its datablock directory holds none of them.
    """

    dbx = _dbx_()
    session, lake, url = row.get("session"), recorded_lake(row), row.get("journal_entry_path", "")
    if _is_blank_(session) or not lake:
        return []
    options = dbx.default_storage_options()
    here = rebase(lake, url)
    refs = [r for r in dbx.BuildJournal.session_entries(session, datalake=here, storage_options=options) if not _pipeline_ref_(r)]
    if not refs:
        return []
    # References to entries -- anchor, hash, id -- not their files' paths, but for a session indexed before references
    # were: read_refs reads both, wherever each entry is filed now, a compacted anchor's included.
    df = pd.DataFrame(dbx.BuildJournal.read_refs(refs, storage_options=options, n_workers=n_workers, read_from=here))
    dblks = {}
    for r in df.to_dict("records"):
        r = relocated(r, here)
        if not _is_blank_(r.get("anchorkeypath")) and "/.pipelines/" not in str(r.get("journal_entry_path", "")):
            event, trees, pipes = dblks.get(str(r["anchorkeypath"]), (None, set(), set()))
            trees |= {str(r["tree"])} if not _is_blank_(r.get("tree")) else set()
            pipes |= {str(r["pipeline"])} if not _is_blank_(r.get("pipeline")) else set()
            dblks[str(r["anchorkeypath"])] = (str(r.get("event", "")), trees, pipes)
    return [(p, event, trees, pipes) for p, (event, trees, pipes) in dblks.items()]


# An exec window's table, in this order; its other columns follow, then its exception and traceback.
EXEC_SHOWN = ("exec", "datetime", "exec:start:datetime", "exec:end:datetime", "success", "comment", "id", "session",
              "output_captures", "buildjournal_entries")


def session_execs(lake, url, n_workers=16, storage_options=None):
    """The exec journal of the datalake *lake* as `{session: [command]}`: each `dbx.exec` command a dict of its columns, newest first.

    Read, as the side files are, through *url* -- an entry's `journal_entry_path`.
    The whole journal, once: it is read whole even to filter it.
    """

    dbx = _dbx_()
    options = dbx.default_storage_options() if storage_options is None else storage_options
    df = dbx.execjournal(datalake=rebase(lake, url), storage_options=options, n_workers=n_workers, index=None)
    out = {}
    for _, r in pd.DataFrame(df).iterrows():
        command = {k: v for k, v in r.items() if not _is_blank_(v)}
        if "session" in command:
            out.setdefault(str(command["session"]), []).append(command)
    return out


def pipeline_sessions(row, journal, n_workers=16):
    """Every session that touched the pipeline *row* is an entry of: newest first.

    Those of its own entries in *journal* -- the pipeline journal, every
    entry -- each a command that created it, and those of every entry of each
    entry datablock it was created to, read as `entrypoint_text` reads one: the
    commands that built them, and any that read them since.
    """

    dbx = _dbx_()
    key, lake, url = str(row.get("anchorkeypath", "")), recorded_lake(row), row.get("journal_entry_path", "")
    mine = pd.DataFrame(journal) if journal is not None else pd.DataFrame()
    if len(mine) and "anchorkeypath" in mine.columns:
        mine = mine[mine["anchorkeypath"].astype(str) == key]
    found = [(str(r.get("datetime", "")), str(r["session"])) for _, r in mine.iterrows() if not _is_blank_(r.get("session"))]
    if not _is_blank_(row.get("session")):
        found.append((str(row.get("datetime", "")), str(row["session"])))
    entrypaths = {str(p) for p in (mine["entrypath"] if "entrypath" in mine.columns else []) if not _is_blank_(p)}

    def datablock_sessions(entrypath):
        if not lake or not entrypath.startswith(lake):
            return []
        try:
            df = pd.DataFrame(dbx.BuildJournal.read(entrypath[len(lake) :].strip("/"), datalake=rebase(lake, url),
                                                    n_workers=n_workers, index=None))
        except FileNotFoundError:
            return []
        if "anchorkeypath" in df.columns:
            df = df[df["anchorkeypath"].astype(str) == entrypath]
        return [(str(r.get("datetime", "")), str(r["session"])) for _, r in df.iterrows() if not _is_blank_(r.get("session"))]

    if entrypaths:
        with ThreadPoolExecutor(max_workers=min(8, len(entrypaths))) as ex:
            for sessions in ex.map(datablock_sessions, sorted(entrypaths)):
                found += sessions
    newest = {}
    for dt, session in sorted(found, reverse=True):
        newest.setdefault(session, dt)
    return list(newest)


def exec_label(command):
    """A `dbx.exec` command as a menu item: when, whether it succeeded, and the command."""
    ok = command.get("success")
    status = "running or killed" if ok is None else ("ok" if bool(ok) else "failed")
    return f"{when(command.get('datetime', ''), seconds=True)}   {status}   {tail_text(str(command.get('exec', '')), 100)}"


def tail_text(text, n):
    """*text* on one line, its first *n* characters."""
    one = " ".join(text.split())
    return one if len(one) <= n else one[: n - 1] + "…"


# What a diff window compares, as its mode menu offers it: BuildJournalFrame.DIFF_MODES, each said.
DIFF_MODES = (("signature", "signature: the leaves of the recorded signature"),
              ("ops", "ops: the operational kwargs"),
              ("topics", "topics: each topic's declaration, as recorded"))
# The rows BuildJournalFrame.diff puts first, in every mode, whether or not they differ.
DIFF_HEADERS = ("tag", "VERSION", "TOPICS")
# The most characters a cell of a diff's table shows: a longer value is cut short, and read whole in the list layout.
DIFF_CELL = 60
# A diff window's layouts, as its layout menu says them.
DIFF_LAYOUTS = {"table": "a row per hash, a column per field",
                "tree": "a row per field, nested and foldable, a column per hash",
                "list": "a block per field, each value whole"}
# How deep a nested field is indented in the tree layout, a level: the viewer folds by its own indentation.
DIFF_INDENT = 4
# The last item of a window's diff menu: not a second hash, but the diff window with its tag's every hash picked.
DIFF_SEVERAL = "several"
# The last items of a session datablocks menu: a disk of their own for the session's datablocks, for those of the shown
# entry's pipeline, and for those of its tree -- `SESSION_DISKS[group]`, the menu item that opens it.
SESSION_DISKS = {group: f"\0{group} disk" for group in ("session", "pipeline", "tree")}


def diff_hashes(journal, row, tag_only=True):
    """The hashes a diff of the pipeline *row* chooses among, newest first: `{hash: its newest entry}`.

    Every hash of *row*'s anchor in *journal*, or with *tag_only*, of its tag too;
    with no *row*, every hash in *journal*, whatever its anchor.
    """
    if journal is None or "hash" not in journal.columns:
        return {}
    rows = journal[journal["anchor"].astype(str) == str(row.get("anchor"))] if row is not None and "anchor" in journal.columns else journal
    if row is not None and tag_only and "tag" in rows.columns:
        rows = rows[rows["tag"].astype(str) == str(row.get("tag"))]
    if "datetime" in rows.columns:
        rows = rows.sort_values("datetime", key=_as_times_, ascending=False, kind="stable")
    out = {}
    for _, r in rows.iterrows():
        h = r.get("hash")
        if not _is_blank_(h) and str(h) not in out:
            out[str(h)] = dict(r)
    return out


def diff_label(h, newest, shown=None):
    """One hash of a diff, as its menu and its legend say it: short hash, when, VAR name, tag; `*` marks *shown*, the window's own."""
    name = newest.get("name")
    parts = [f"{'*' if h == shown else ' '} {h[:8]}", when(newest.get("datetime", ""), seconds=True),
             name if isinstance(name, str) and name else None, tail(newest.get("tag", ""))]
    return "   ".join(p for p in parts if p)


def diff_frame(journal, hashes, mode, differing=True):
    """How the *hashes* of *journal* -- rows already read, the pipeline journal's -- differ in *mode*: `BuildJournalFrame.diff`.

    With *differing* False every field is a row, whether or not they differ.
    """
    dbx = _dbx_()
    rows = dbx.BuildJournalFrame(pd.DataFrame(journal).reset_index(drop=True), storage_options=dbx.default_storage_options())
    return rows.diff(list(hashes), mode=mode, differing=differing)


def diff_agree(diff, key):
    """Whether every hash of the diff has the same value for the field *key*."""
    return len({repr(diff.at[key, h]) for h in diff.columns}) <= 1


def diff_nothing(diff, mode):
    """What a layout says where the hashes agree on every field, headers and all: that, and what to look at instead.

    They are hashes of different datablocks, so something sets them apart; it
    is not in *mode*, and the other modes are where to look for it.
    """
    return (f"no difference in {mode} among these {len(diff.columns)}, "
            f"their tag, VERSION and TOPICS included -- "
            f"yet their hashes differ, so try the other modes")


def diff_text(diff, legend, mode):
    """`diff_frame`'s frame -- a column per hash, `DIFF_HEADERS` then a row per difference -- as text: the hashes, then a datablock per row.

    *legend* is `{hash: its label}`. A value is its repr where a string, so
    `'1'` reads apart from `1`, as the diff tells them apart; a hash lacking a
    row's key reads `N/A`. Where the hashes agree on every row, the headers
    among them, it says so last (`diff_nothing`).
    """
    lines = [legend.get(h, h) for h in diff.columns] + [""]
    for key in diff.index:
        lines.append(str(key))
        for h in diff.columns:
            lines.append(f"    {str(h)[:8]}   {diff_value(diff.at[key, h], key, mode)}")
        lines.append("")
    if all(diff_agree(diff, key) for key in diff.index):
        lines.append(diff_nothing(diff, mode))
    return "\n".join(lines)


def diff_value(v, key, mode):
    """One value of a `diff_frame`, as a diff shows it: `N/A` where its hash lacks the key, a string quoted -- so `'1'`
    reads apart from `1` -- but a topic's declaration, which is code, as it reads; `None` as `None`, not as pandas'
    `nan`."""
    if isinstance(v, str) and v == _dbx_().BuildJournalFrame.DIFF_NA:
        return "N/A"
    if isinstance(v, str):
        return v if mode == "topics" and key not in DIFF_HEADERS else repr(v)
    return str(v)


def diff_table(diff, stamps, mode, differing=True):
    """`diff_frame`'s frame as a table: a row per hash, a column per field that differs, each value in its cell.

    *stamps* is `{hash: its row's name}`, the first column -- short hash, when.
    `tag`, `VERSION` and `TOPICS`, which a diff always has, are columns only
    where they differ, unless *differing* is False, which keeps every one:
    two hashes alike in their signature but not in their VERSION or TOPICS
    are different datablocks, and the table says where. Only where nothing at
    all differs does it say so instead (`diff_nothing`). A value longer than
    `DIFF_CELL` is cut short with `…`: the list layout has it whole. Returns
    `(text, width of the first column)`: the column to keep in view as the
    table scrolls across.
    """
    keys = [k for k in diff.index
            if not differing or k not in DIFF_HEADERS or not diff_agree(diff, k)]
    if not keys:
        return diff_nothing(diff, mode), 0

    def cut(text):
        return text if len(text) <= DIFF_CELL else text[: DIFF_CELL - 1] + "…"

    names = {h: stamps.get(h, str(h)[:8]) for h in diff.columns}
    cells = {k: {h: cut(diff_value(diff.at[k, h], k, mode)) for h in diff.columns} for k in keys}
    first = max(len("hash"), *(len(n) for n in names.values()))
    widths = {k: max(len(str(k)), *(len(c) for c in cells[k].values())) for k in keys}
    sep = " │ "
    head = "hash".ljust(first) + sep + sep.join(str(k).ljust(widths[k]) for k in keys)
    rule = "─" * first + "─┼─" + "─┼─".join("─" * widths[k] for k in keys)
    rows = [names[h].ljust(first) + sep + sep.join(cells[k][h].ljust(widths[k]) for k in keys) for h in diff.columns]
    return "\n".join([head, rule, *rows]), first + len(sep)


def diff_branches(keys):
    """The field *keys* of a diff -- `spec.lr`, `spec.up.spec.y`, `spec.evals[1].lr`, `group.rows` -- as a tree.

    `[(depth, name, key)]`, depth first, a branch above the fields under it:
    its *key* is None where no field of its own has that path. A key is split
    on its dots, so the fields of one nested spec stand together under it.
    """
    tree, leaves = {}, {}
    for key in keys:
        node, path = tree, ""
        for name in str(key).split("."):
            path = f"{path}.{name}" if path else name
            node = node.setdefault(name, {})
        leaves[path] = key
    rows = []

    def walk(node, depth, path):
        for name, children in node.items():
            here = f"{path}.{name}" if path else name
            rows.append((depth, name, leaves.get(here)))
            walk(children, depth + 1, here)

    walk(tree, 0, "")
    return rows


def diff_tree(diff, stamps, mode, differing=True):
    """`diff_frame`'s frame as a tree: a row per field, nested under the fields it is inside, a column per hash.

    The table layout transposed, in other words, and the rows of one nested
    spec or topic folded away together: a branch row -- `spec`, `spec.up` --
    carries no value of its own, only the fields indented under it, which the
    viewer folds by that indentation. *stamps* is `{hash: its row's name}`,
    as `diff_table` takes it, and *differing* is taken as it takes it too. A
    value longer than `DIFF_CELL` is cut short with `…`: the list layout has
    it whole. Returns `(text, width of the field column)`: the column to keep
    in view as the tree scrolls across.
    """
    keys = [k for k in diff.index
            if not differing or k not in DIFF_HEADERS or not diff_agree(diff, k)]
    if not keys:
        return diff_nothing(diff, mode), 0

    def cut(text):
        return text if len(text) <= DIFF_CELL else text[: DIFF_CELL - 1] + "…"

    rows = diff_branches(keys)
    cells = {k: {h: cut(diff_value(diff.at[k, h], k, mode)) for h in diff.columns} for k in keys}
    names = {h: stamps.get(h, str(h)[:8]) for h in diff.columns}
    labels = [" " * (DIFF_INDENT * depth) + str(name) for depth, name, _ in rows]
    first = max(len("field"), *(len(label) for label in labels))
    widths = {h: max(len(names[h]), *(len(cells[k][h]) for k in keys)) for h in diff.columns}
    sep = " │ "
    head = "field".ljust(first) + sep + sep.join(names[h].ljust(widths[h]) for h in diff.columns)
    rule = "─" * first + "─┼─" + "─┼─".join("─" * widths[h] for h in diff.columns)
    out = [head, rule]
    for label, (_, _, key) in zip(labels, rows):
        values = [(cells[key][h] if key is not None else "").ljust(widths[h]) for h in diff.columns]
        out.append((label.ljust(first) + sep + sep.join(values)).rstrip())
    return "\n".join(out), first + len(sep)


def diff_links(text, hashes):
    """Where *hashes* are named in a rendered diff: `{line: [(first column, past the last, the hash)]}`.

    A hash is named by its first eight characters -- the table's and the
    list's first column, the tree's heading -- so one line of the text
    answers with every hash it names, wherever the layout puts them, and a
    click there opens that datablock.
    """
    out = {}
    for line in text.split("\n"):
        spans = []
        for h in hashes:
            short = str(h)[:8]
            at = line.find(short)
            while at != -1:
                spans.append((at, at + len(short), h))
                at = line.find(short, at + len(short))
        if spans:
            out[line] = sorted(spans)
    return out


def exec_text(command):
    """A `dbx.exec` command, as an exec journal recorded it, as text: a table of its columns, then its exception and traceback."""

    rest = ("exception", "traceback")
    cols = [c for c in EXEC_SHOWN if c in command] + [c for c in command if c not in EXEC_SHOWN + rest]
    width = max((len(c) for c in cols), default=0)

    def values(v):
        if isinstance(v, str) or not hasattr(v, "__iter__"):
            return str(v).split("\n")
        return [str(x) for x in v] or [""]

    lines = [f"{(c if i == 0 else '').ljust(width)}  {v}" for c in cols for i, v in enumerate(values(command[c]))]
    for c in rest:
        if c in command:
            lines += ["", f"── {c} ──", str(command[c]).rstrip()]
    return "\n".join(lines)


def _entry_(row):
    """*row* -- a datablock's journal row, as a window keeps one -- as a `BuildJournalEntry` whose filesystem is the datalake's, over ssh if it is remote."""

    dbx = _dbx_()
    lake = rebase(recorded_lake(row), row.get("journal_entry_path", ""))
    return dbx.BuildJournalEntry(pd.Series({**row, "datalake": lake}), storage_options=dbx.default_storage_options())


def topics(row):
    """The leaf topics *row*'s datablock recorded, `[(topicpath, stored)]`: *stored* False for a synthetic one, which has no location."""
    from dbx.datablocks import SYNTHETIC, SYNTOPIC, is_topicmarker

    if _is_blank_(row.get("topics") if row else None):
        return []
    out = []

    def walk(node, path):
        if isinstance(node, dict):
            for name, child in node.items():
                walk(child, path + (name,))
        else:
            out.append((path, not (node == SYNTOPIC or is_topicmarker(node, SYNTHETIC))))

    try:
        walk(_entry_(row).pretty.TOPICS, ())
    except Exception:
        return []
    return out


def ls_text(row, topic):
    """What is at the path *row*'s datablock recorded for *topic*: one line per entry, its size and its name.

    The datablock's own `ls`, over its recorded paths -- nothing is instantiated.
    """
    entry = _entry_(row)
    listing = entry.pretty.ls(*topic, detail=True)
    head = [f"ls {'/'.join(topic)} of {row.get('anchorkeypath', '?')}", ""]
    if not listing:
        return "\n".join(head + ["nothing there"])
    lines = []
    for e in sorted(listing, key=lambda e: str(e.get("name"))):
        kind = e.get("type")
        size = "dir" if kind == "directory" else f"{e.get('size') or 0:,}"
        lines.append(f"{size:>16}  {e.get('name')}")
    return "\n".join(head + lines)


# The datablock read_text last instantiated, and what it is of: kept, so that
# reading it again does not start another worker. One at a time: each
# trueinst() connects Ray afresh, which the one before does not survive.
_REMOTE_ = {"key": None, "datablock": None, "quote": None}
_REMOTE_LOCK_ = threading.Lock()


def _where_(row):
    """The host *row*'s entry is on -- as its journal_entry_path names it -- or None for this one."""
    m = re.match(r"^(?:ssh|sftp)://([^/:]+)(?::\d+)?/", str(row.get("journal_entry_path", "")))
    return m[1] if m else None


def remote_python(entry, python=None):
    """The interpreter to run *entry*'s datablock in: *python* if given, else the one its build recorded, else FALLBACK_PYTHON."""
    if python:
        return python
    recorded = _dbx_().BuildJournalEntry.column(entry, "python")
    return FALLBACK_PYTHON if _is_blank_(recorded) else str(recorded)


def _remote_datablock_(row, python):
    """*row*'s datablock, by `trueinst()` where its data are: kept for the next call. Called holding `_REMOTE_LOCK_`."""
    dbx = _dbx_()
    url = str(row.get("journal_entry_path", ""))
    key = (url, str(row.get("id")))
    if _REMOTE_["key"] != key:
        # The row's own entry: a compacted journal's file holds every entry of its anchor.
        entries = dbx.BuildJournal.read_entries([url])
        entry = next((e for e in entries if str(dbx.BuildJournalEntry.column(e, "id")) == str(row.get("id"))), entries[0])
        kwargs = {}
        host = _where_(row)
        if host:
            cluster = dbx.SshRay.session(host, python=remote_python(entry, python))
            kwargs = {"address": cluster.address, "gitrepo": dbx.BuildJournalEntry.column(entry, "gitrepo")}
        _REMOTE_.update(key=None, dblk=None, quote=None)
        _REMOTE_["datablock"] = entry.trueinst(**kwargs)
        _REMOTE_["quote"] = entry.read("quote", raw=True)
        _REMOTE_["key"] = key
    return _REMOTE_["datablock"]


def recorded_slices(row):
    """The slices *row*'s entry records its datablock can be read by -- its `slices` -- by name; none where it records none."""

    text = row.get("slices") if row else None
    if _is_blank_(text):
        return []
    try:
        slices = ast.literal_eval(str(text))
    except (ValueError, SyntaxError):
        return []
    return list(slices) if isinstance(slices, dict) else []


def declared_columns(row):
    """`{slice: {column: type}}`: the columns *row*'s recorded slices declare -- their `DATASLICE(...)` -- by slice.

    What can be viewed of a datablock, and how: a slice that declares none -- a
    bare `DATASLICE` -- says nothing of what its rows hold, and is left out.
    """

    text = row.get("slices") if row else None
    if _is_blank_(text):
        return {}
    try:
        slices = ast.literal_eval(str(text))
    except (ValueError, SyntaxError):
        return {}
    return {s: dict(cols) for s, cols in slices.items() if isinstance(cols, dict) and cols} if isinstance(slices, dict) else {}


def column_choices(row):
    """`[(slice, column, path, type)]`: what can be viewed of *row*'s datablock, a column or -- a dict column -- each key in it.

    A column the journal records by its declared structure, a dict, is
    offered key by key, down to its leaves -- *path* the keys -- and read as
    `data((slice, [(column, *path)]))` reads one; a column recorded by its
    type alone is offered whole, *path* empty.
    """
    out = []

    def leaves(node, path):
        if isinstance(node, dict) and node:
            for k, v in node.items():
                yield from leaves(v, path + (k,))
        else:
            yield path, node

    for s, cols in declared_columns(row).items():
        for c, declared in cols.items():
            for path, kind in leaves(declared, ()):
                out.append((s, c, path, kind if isinstance(kind, str) else type(kind).__name__))
    return out


def _selection_(pick):
    """What `data()` reads for a *pick*, `(slice, column, path)`: the column, or `(column, *path)`."""
    _, c, path = pick
    return (c, *path) if path else c


def _remote_fns_():
    """`(describe, sample)`: what runs in the pinned worker, defined here so that it is sent by value.

    The worker runs the entry's revision of dbx and the project, and no hyp:
    a function of this module's would be sent by reference, and not found
    there. Nested, each is pickled whole. Both rebuild the datablock from its
    quote -- the instance trueinst() made, made again where it is -- and send
    back only plain values: a streaming dataset, or anything else bound to
    the process it was made in, cannot travel.
    """

    def describe(quote, slices):
        """`{"tablets": n, "rows0": {slice: rows}}`: a table's tablets, and each slice's rows in its first -- what a sample is planned by."""
        import dbx

        b = dbx.eval(quote)
        n = getattr(b, "n_tablets", None)
        first = b.tablet(0) if n else b
        rows0 = {}
        for s in slices:
            try:
                rows0[s] = int(first.n_rows(s))
            except Exception:
                rows0[s] = None
        return {"tablets": n or 1, "rows0": rows0}

    def sample(quote, specs, tablets, fraction, per_tablet, seed, workers, data, labels):
        """A *fraction* of the rows of each of *tablets* -- or *per_tablet* of them -- read *workers* at a time: `{"X", "labels", "rows", "errors"}`.

        Each tablet is constructed and read whole -- its rows together, as its
        shards hold them -- in a process forked from this one, which has the
        pinned code already; then its sample is taken, the rows `sample_rows`
        picks with *seed* + its index. *rows* are `(tablet, row)`.
        """
        import multiprocessing
        import queue as queues

        import dbx
        import numpy as np

        b = dbx.eval(quote)
        tabled = bool(getattr(b, "n_tablets", None))
        data = (*data, ()) if len(data) == 2 else tuple(data)
        labels = None if labels is None else ((*labels, ()) if len(labels) == 2 else tuple(labels))

        def picked(n, i):
            if n <= 0:
                return []
            k = min(n, per_tablet) if per_tablet else min(n, max(1, round(n * fraction)))
            if k == n:
                return list(range(n))
            return sorted(np.random.default_rng(seed + i).choice(n, size=k, replace=False).tolist())

        def at(value, path):
            """*value* at *path*, where data() handed back more of it -- a dict pruned to two keys of one column."""
            for k in path:
                if not (isinstance(value, dict) and k in value):
                    break
                value = value[k]
            return value

        def scalar(v):
            return v.item() if hasattr(v, "item") and getattr(v, "ndim", 0) == 0 else v

        def one(i):
            got = (b.tablet(i) if tabled else b).data(*specs)
            values = got[data[0]][data[1]]
            rows = picked(len(values), i)
            X = np.stack([np.asarray(at(values[r], data[2]), dtype=np.float32).reshape(-1) for r in rows]) if rows else None
            L = None
            if labels is not None:
                lv = got[labels[0]][labels[1]]
                L = [str(scalar(at(lv[r], labels[2]))) for r in rows]
            return i, X, L, rows

        results, errors = [], []
        if workers <= 1 or len(tablets) <= 1:
            for i in tablets:
                try:
                    results.append(one(i))
                except Exception as e:
                    errors.append(f"tablet {i}: {type(e).__name__}: {e}"[:400])
        else:
            ctx = multiprocessing.get_context("fork")
            q = ctx.Queue()

            def run(chunk):
                for i in chunk:
                    try:
                        q.put(("ok", one(i)))
                    except Exception as e:
                        q.put(("error", f"tablet {i}: {type(e).__name__}: {e}"[:400]))

            procs = [ctx.Process(target=run, args=(tablets[k::workers],), daemon=True) for k in range(min(workers, len(tablets)))]
            for p in procs:
                p.start()
            while len(results) + len(errors) < len(tablets):
                try:
                    status, payload = q.get(timeout=10)
                except queues.Empty:
                    if not any(p.is_alive() for p in procs):
                        errors.append(f"{len(tablets) - len(results) - len(errors)} tablets never came back: a worker died")
                        break
                    continue
                (results if status == "ok" else errors).append(payload)
            for p in procs:
                p.join(timeout=5)
        results = [r for r in sorted(results, key=lambda r: r[0]) if r[1] is not None]
        if not results:
            raise RuntimeError("no rows read: " + ("; ".join(errors[:3]) or "no tablets"))
        return {
            "X": np.concatenate([r[1] for r in results]),
            "labels": [l for r in results for l in r[2]] if labels is not None else None,
            "rows": [(r[0], row) for r in results for row in r[3]],
            "errors": errors,
        }

    return describe, sample


def _quote_and_handle_(row, python):
    """The quote of *row*'s datablock and the pinned worker its `trueinst()` runs in. Called holding `_REMOTE_LOCK_`."""
    dblk = _remote_datablock_(row, python)
    return _REMOTE_["quote"], dblk._origin


def slice_plan(row, python=REMOTE_PYTHON):
    """What a sample of *row*'s datablock is planned by: `{"tablets": n, "rows0": {slice: rows}}`.

    A table's tablets, and the rows of each declared slice in its first --
    a table has about *tablets* times as many. Read in the worker
    `trueinst()` pins to the entry's revision, where the data are.
    """
    describe, _ = _remote_fns_()
    with _REMOTE_LOCK_:
        quote, handle = _quote_and_handle_(row, python)
        return handle.run(describe, quote, list(declared_columns(row)))


def slice_sample(row,
                 data,
                 labels=None,
                 fraction=1.0,
                 tablets=None,
                 workers=DEFAULT_WORKERS,
                 python=REMOTE_PYTHON,
                 seed=0,
                 per_tablet=None):
    """A sample of *row*'s datablock -- *fraction* of the rows of each of *tablets*, or *per_tablet* of them -- as `(X, labels, rows, errors)`.

    *data* and *labels* are `(slice, column, path)` -- *path* the keys of a
    dict column, empty for all of it -- labels None for none. Read
    in the pinned worker on the datalake's host, *workers* tablets at a time;
    *X* is the data column, a row a vector. *tablets* are indices, all of a
    table's when None.
    """
    _, sample = _remote_fns_()
    data = (*data, ()) if len(data) == 2 else tuple(data)
    labels = None if labels is None else ((*labels, ()) if len(labels) == 2 else tuple(labels))
    specs = {}
    for pick in [data] + ([labels] if labels is not None else []):
        selections = specs.setdefault(pick[0], [])
        if _selection_(pick) not in selections:
            selections.append(_selection_(pick))
    specs = list(specs.items())
    with _REMOTE_LOCK_:
        quote, handle = _quote_and_handle_(row, python)
        got = handle.run(sample, quote, specs, list(tablets) if tablets is not None else [0], fraction, per_tablet, seed, workers,
                         data, labels)
    return got["X"], got["labels"], got["rows"], got["errors"]


def _sample_indices_(n, fraction, seed=0):
    """The rows dbx's `sample_rows` picks of *n*, sorted: as it does, here."""

    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    k = min(n, max(1, round(n * fraction)))
    if k == n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))


def pick_tablets(n, fraction, seed=0):
    """Which of a table's *n* tablets a *fraction* of them is, sorted."""
    return [int(i) for i in _sample_indices_(n, fraction, seed)]


def read_text(row, topic, python=REMOTE_PYTHON, limit=READ_LIMIT):
    """`read(*topic)` of *row*'s datablock, instantiated with `trueinst()` where its data are, as text.

    trueinst() pins a Ray worker to the entry's own revision of dbx and of
    the project, so the datablock comes back with the hash it was built under,
    reading the data that hash names. For a datalake reached over ssh, the
    worker is on its host, in the Ray head `dbx.SshRay` keeps there for the
    session, run by *python*; the datablock, a proxy to it here. The datablock is
    kept for the next read of it. What comes back is the value's repr -- taken
    there, when the value stays there behind a proxy -- cut short past *limit*
    (None: never), at a line that says so; or the traceback.
    """

    where = _where_(row) or "here"
    head = f"read {'/'.join(topic)} of {row.get('anchorkeypath', '?')}  -- trueinst() on {where}"
    try:
        with _REMOTE_LOCK_:
            value = _remote_datablock_(row, python).read(*topic)
            if type(value).__name__ == "Remote":
                # Left there, behind a proxy: it forwards a dunder only when
                # asked for by name -- repr() would describe the proxy.
                text, kind = value.__getattr__("__repr__")(), f"(a proxy to the value on {where})"
            else:
                text, kind = repr(value), f"{type(value).__module__}.{type(value).__qualname__}"
    except Exception:
        return "\n".join([head, "", traceback.format_exc()])
    if limit is None or len(text) <= limit:
        return "\n".join([head, kind, "", text])
    return "\n".join([head, kind, "", text[:limit], f"… cut short at {limit:,} of {len(text):,} characters{ALL_OF_IT}"])


def all_of_it(line):
    """Whether *line* is one saying what an output or a read left out: a link to all of it."""
    return line.startswith("… ") and line.endswith(ALL_OF_IT)


def entrypoint_entries(entrypaths, row, n_workers=16):
    """The newest entry of each datablock at *entrypaths*, as an `Entry`, in their order.

    *row* is a journal row the paths were found through, as for
    `entrypoint_text`. A datablock with no entry, or no journal at all, is left
    out. They are read a few at a time.
    """

    def newest_of(path):
        try:
            return _entrypoint_(path, row, n_workers)[1]
        except FileNotFoundError:
            return None

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(entrypaths)))) as pool:
        return [e for e in pool.map(newest_of, entrypaths) if e is not None]


def entrypoint_rows(entrypaths, row, n_workers=16):
    """The newest entry of each datablock at *entrypaths* -- a pipeline's entry datablocks -- as one frame, newest first (`entrypoint_entries`).

    Its rows as read, with their datetimes and the rest as the journal holds them, for `diff_frame` to read again.
    """
    df = pd.DataFrame([e.extra["read"] for e in entrypoint_entries(entrypaths, row, n_workers)])
    return df.sort_values("datetime", key=_as_times_, ascending=False, kind="stable").reset_index(drop=True) if "datetime" in df.columns else df


def entrypoint_text(entrypath, row, n_workers=16):
    """The journal of the datablock at *entrypath*: its events, then its newest entry as `entry` shows one.

    *row* is a pipeline's journal row: its `datalake` and `journal_entry_path` say
    where *entrypath*, recorded as the host wrote it, is read from. Returns
    `(text, newest)`: *newest* the newest entry's row, as `entry` keeps
    one, or None where there is no entry.
    """
    text, newest = _entrypoint_(entrypath, row, n_workers)
    return text, None if newest is None else newest.extra["row"]


def _entrypoint_(entrypath, row, n_workers=16):
    """`entrypoint_text`, with the newest entry as its `Entry`: what it is embedded from, too."""

    dbx = _dbx_()
    lake = recorded_lake(row)
    if not lake or not entrypath.startswith(lake):
        raise ValueError(f"{entrypath} is not under the datalake {lake!r}")
    # The datablock's directory as an anchor of its own: its journal, and nothing
    # else in the anchor, is read -- as PipeJournal reads .pipelines.
    under = entrypath[len(lake) :].strip("/")
    here = rebase(lake, row.get("journal_entry_path", ""))
    df = pd.DataFrame(dbx.BuildJournal.read(under, datalake=here, n_workers=n_workers, index=None))
    if "datalake" in df.columns:
        df = pd.DataFrame([relocated(r, here) for r in df.to_dict("records")], columns=df.columns)
    if "anchorkeypath" in df.columns:
        df = df[df["anchorkeypath"].astype(str) == entrypath]
    if not len(df):
        # Compacted: the datablock's entries are in its anchor's one file now, not under its own directory.
        df = compacted_entries(entrypath, under.split("/")[0], here)
    if not len(df):
        return f"No journal entries for {entrypath}", None
    events = [f"{when(r.get('datetime'), seconds=True)}  {r.get('event', '')}" for _, r in df.iterrows()]
    newest = entry(df.iloc[0])
    newest.extra["read"] = dict(df.iloc[0])  # as read: `extra["row"]` is the window's, every value a string
    return "\n".join(["── events ──", *events, "", newest.text]), newest


# In an entry's text: a `hash` or `anchor` field, of its table or of a dict; a datablock's directory, in a path; a hash, whole or short.
_FIELD_ = re.compile(r"""^( *)'?(hash|anchor)'?:? +'?([\w.]+)'?,?\s*$""")
_DATABLOCK_PATH_ = re.compile(r"""[^\s'",()]*version=[^\s'",()/]+/([0-9a-f]{8,64})(?![0-9a-zA-Z])""")
_HASH_ = re.compile(r"(?<![0-9a-zA-Z])[0-9a-f]{8,64}(?![0-9a-zA-Z])")


def datablock_hashes(text, row):
    """The datablocks the hashes in *text*, an entry of *row*'s datalake as its window shows it, are of: `{hash: (anchor, path)}`.

    A datablock is named by a `hash` field -- of the entry, or of a nested
    datablock in its manifest -- with its `anchor` beside it, or by its
    directory in a path, whose hash is the short one. What is not known is
    None. A git revision, a `code`, an id of a session or a tree name none.
    """
    lake = re.sub(r"^[a-z0-9+]+://[^/]+", "", recorded_lake(row)).rstrip("/")
    out = {}
    for m in _DATABLOCK_PATH_.finditer(text):
        path = re.sub(r"^[a-z0-9+]+://[^/]+", "", m[0])
        if path.startswith("version="):  # the entry's own `key`
            path = str(row.get("anchorkeypath") or "")
        elif not path.startswith("/"):
            path = f"{lake}/{path}"
        if lake and path.startswith(f"{lake}/"):
            out.setdefault(m[1], (None, path))
    fields = {}  # {indent: {"hash" or "anchor": value}}: those of the dicts open at this line
    for line in text.split("\n"):
        if not line.strip():
            fields = {}
            continue
        indent = len(line) - len(line.lstrip(" "))
        fields = {k: v for k, v in fields.items() if k <= indent}
        if m := _FIELD_.match(line):
            here = fields.setdefault(indent, {})
            here[m[2]] = m[3]
            h = here.get("hash", "")
            if "anchor" in here and re.fullmatch(r"[0-9a-f]{8,64}", h):
                path = out.get(h[:8], (None, None))[1]
                out[h] = (here["anchor"], path if path and f"/{here['anchor']}/" in path else None)
    return out


def hash_datablock(h, anchor, row, n_workers=16):
    """The directory of *anchor*'s datablock of hash *h* in *row*'s datalake, from its newest entry; None where its journal has none."""
    dbx = _dbx_()
    lake = recorded_lake(row)
    here = rebase(lake, row.get("journal_entry_path", ""))
    found = dbx.BuildJournal._read_datablock_({"hash": h, "datalake": here}, anchor, storage_options=dbx.default_storage_options(),
                                              log=dbx.Datalog(), n_workers=n_workers)
    if found is None:
        return None
    newest = (found.sort_values("datetime", key=_as_times_) if "datetime" in found else found).iloc[-1].to_dict()
    return str(relocated(newest, here)["anchorkeypath"])


def compacted_entries(entrypath, anchor, lake):
    """The entries of the datablock at *entrypath* in *anchor*'s compacted journal on *lake* -- a url readable from here --
    newest first; none where the anchor was never compacted (`dbx.BuildJournal.UNSAFE_compact`).

    The compacted journal is the anchor's every datablock's, read whole once per process, as dbx reads it.
    """
    dbx = _dbx_()
    fs, base = fsspec.url_to_fs(f"{lake.rstrip('/')}/{anchor}", **dbx.default_storage_options())
    path = posixpath.join(base, dbx.BuildJournal.COMPACTED.format(anchor=anchor))
    if not fs.exists(path):
        return pd.DataFrame()
    whole = dbx.BuildJournal._compacted_frame_(fs, path)
    if "anchorkeypath" not in whole.columns:
        return pd.DataFrame()
    df = whole[whole["anchorkeypath"].astype(str) == entrypath].copy()
    if "journal_entry_path" not in df.columns:  # what side files and sessions are read through: the compacted file's url
        df["journal_entry_path"] = dbx.fs_full_path(fs, path)  # unstrip_protocol would drop an ssh host
    df = dbx.BuildJournal._normalize_columns_(df.reset_index(drop=True))
    return df.sort_values("datetime", key=_as_times_, ascending=False, kind="stable").reset_index(drop=True) if "datetime" in df.columns else df


class HypDbxJournal(Hyp):
    """A journal of a dbx datalake on the disk: its pipelines, one point each, or an anchor's datablocks.

    Which, the journal menu in the top bar says -- `--journal [ANCHOR]` at
    the start -- and switches, each journal a corpus of its own. Its
    pipelines or datablocks may be filtered, by the filter field beside it --
    `--filter` at the start: `key=value, ...`, each a regex matched anywhere
    in the journal's column *key*.

    A pipeline opens its window, its entry datablocks and session datablocks listed;
    a datablock opens the window an entry datablock does; a `dbx.exec` command --
    `--journal exec` -- opens its record, its session's datablocks listed. A
    right click lists a pipeline's entry datablocks, or a datablock's or a command's
    session's datablocks. Several points selected -- Ctrl+click, Shift+drag --
    are compared, or the entry datablocks of several pipelines, by a right click.
    """

    title = "hyp: dbx pipelines"
    # A journal's rows are read again at every load: the corpus keeps only what its embeddings are of.
    SLIM = True
    HINTS = {
        "pipelines": "click: open · right-click: entry datablocks · Ctrl+click or Shift+drag: select, then right-click: diff, or empty space: none · drag: move · scroll: zoom · Home or double-click outside: reset",
        "anchor": "click: open · right-click: session datablocks · Ctrl+click or Shift+drag: select, then right-click: diff, or empty space: none · drag: move · scroll: zoom · Home or double-click outside: reset",
        "exec": "click: open · right-click: session datablocks · drag: move · scroll: zoom · Home or double-click outside: reset",
    }
    HINT = HINTS["pipelines"]

    @classmethod
    def __default_data__(cls, args):
        return corpus_dir(anchor_of(getattr(args, "journal", None)))

    @classmethod
    def __embedder__(cls, embedder):
        """Pipelines sharing a label cluster: LabelFirstEmbedder, over the embedder --embedder names for the rest."""
        return LabelFirstEmbedder(embedder)

    @classmethod
    def __data_origin__(cls, args):
        """Where the datalake came from, DBX_DATALAKE; and local, if nothing gives it a protocol."""

        said = ["DBX_DATALAKE"]
        if split_protocol(datalake())[0] is None and "protocol" not in cls.__storage_options__(args):
            said.append("read as a local path")
        return "from " + "; ".join(said)

    @classmethod
    def __storage_options__(cls, args):
        return _dbx_().default_storage_options()

    @classmethod
    def __source__(cls, args):
        return journal_source(anchor_of(getattr(args, "journal", None)), parse_filters(getattr(args, "filter", None)), args.n_workers,
                              entrypoints_of(args),
                              tuple(getattr(args, "extra_construction_events", None) or ()))

    def __init__(self, engine, worker, args=None):

        self.anchor = anchor_of(getattr(args, "journal", None))
        self.filters = parse_filters(getattr(args, "filter", None))
        # Which pipelines, by their entry datablocks (ENTRYPOINTS): the pipelines menu, and
        # --pipelines-all, --pipelines-with-journaled-entrypoints-only, or else, by default, --pipelines-with-constructed-entrypoints-only.
        self.entrypoints = entrypoints_of(args)
        super().__init__(engine, worker, args)
        self.anchors = None  # every anchor of the datalake, for the journal menu; None until read
        # A datablock's tag, under its label on a line of its own, and its description below it; a pipeline's VAR.name and
        # version, before the datetime: listed first.
        self.settings = {"tags": True, "descriptions": True, "names": True, "versions": True, **self.settings}
        # A tag in full, `module.qualname:name`, or as `tail` cuts it, `qualname:name`: the button, and the settings menu.
        self.settings.setdefault(QUALIFIED, False)
        self.qualified_button = Button(self._qualified_label_(), lambda: self._toggle_setting_(QUALIFIED))
        # Every doc in a window -- the class's `doc`, its topics' `doc=`, its VAR fields' docs -- and the class's in a
        # tooltip, in the settings menu and each datablock window: off, none of them.
        self.settings.setdefault(DOCS, False)
        self.docs_buttons = weakref.WeakSet()  # every datablock window's toggle of them, relabeled as it is toggled
        self.topic_docs = {}  # {hash: the topics its entry records, documented; None for none read}: nested datablocks'
        self.documented_texts = {}  # {a window's text: it with its nested datablocks' TOPICS documented}
        self.documented_version = 0  # how many of those have been made: every window rendered again as one is
        self.journal_menu = Dropdown(self._journal_label_(), self._journal_items_, self._pick_journal_, empty="no anchors")
        self.filter_field = TextField("filter", self._apply_filter_, placeholder="key=pattern, key~=not this, ...",
                                      text=format_filters(self.filters), history=lambda: filter_history(self._filters_path_()))
        self._keep_filter_()  # --filter's
        # Set before the pipelines are picked from the journal menu, it is what they are read with.
        self.entrypoints_menu = Dropdown(self._entrypoints_label_(), self._entrypoints_items_, self._pick_entrypoints_)
        # Right to left from points: the journal, its filter, which pipelines, then whether tags are shown in full.
        self.controls = [self.journal_menu, self.filter_field, self.entrypoints_menu, self.qualified_button]
        # --dashboard: a job dashboard, its hashes and dbx sessions links into the journals; its button opens it, read anew, and closes it.
        self.dashboard = getattr(args, "dashboard", None)
        self.dashboard_window = None  # its `SideWindow`, made when first opened, and kept: opened again, it is where it was left
        if self.dashboard:
            self.dashboard_button = Button("dashboard", self._toggle_dashboard_)
            self.dashboard_button.while_loading = True
            self.controls.insert(0, self.dashboard_button)  # the rightmost: the leftmost runs under re-embed in a narrow window
        self._titled_()
        self.n_workers = getattr(args, "n_workers", 16)
        # Events that make an entry datablock count as constructed, besides dbx's own: --extra-construction-events.
        self.extra_events = tuple(getattr(args, "extra_construction_events", None) or ())
        self.remote_python = getattr(args, "remote_python", None) or REMOTE_PYTHON
        self.journal = None  # every pipeline journal entry, newest first; None until read
        self.constructed = None  # {anchorkeypath: [entrypath]}; None until read
        self.unread = {}  # {session: why its datablocks could not be read}
        self.created = {}  # {pipeline anchorkeypath: [entrypath journaled]}; None while read
        self.sessions = {}  # {session: [(anchorkeypath, last event)]}; None while read
        self.trees = {}  # {tree: [(depth, anchorkeypath)]}, its datablocks laid out by `tree_order`; None while read
        self.execs = {}  # {datalake: {session: [dbx.exec command]}}; None while read
        self.touched = {}  # {pipeline anchorkeypath: [session that touched it]}; None while read
        self.slice_info = {}  # {(journal_entry_path, id): {slice: (rows, {column: kind})}}; None while read
        self.anchor_journals = {}  # {(datalake, journal_entry_path, anchor): the anchor's build journal}; None while read
        self._read_journals_()
        self.run_async(lambda: _dbx_().anchors(datalake()), lambda a: setattr(self, "anchors", a))

    def __reload__(self):
        """The journal, the constructed entry datablocks, the session indexes, the trees and the anchors, read again with the points."""
        self.journal = self.constructed = None
        self.sessions = {}
        self.unread, self.created = {}, {}
        self.trees = {}
        self.execs = {}
        self.touched = {}
        self.slice_info = {}
        self.anchor_journals = {}
        self._read_journals_()
        self.run_async(lambda: _dbx_().anchors(datalake()), lambda a: setattr(self, "anchors", a))

    # The journal shown, and switching it ------------------------------------------

    def _titled_(self):
        self.title = f"hyp: dbx {self._journal_name_()}"
        self.HINT = self.HINTS["pipelines" if self.anchor is None else "exec" if self.anchor == EXEC else "anchor"]
        try:
            import pygame

            pygame.display.set_caption(self.title)
        except Exception:
            pass

    def _journal_name_(self):
        return "pipelines" if self.anchor is None else "exec" if self.anchor == EXEC else self.anchor

    def _journal_label_(self):
        name = self._journal_name_()
        if len(name) > 44:
            name = "…" + name[-43:]
        return f"journal: {name}"

    def _journal_items_(self):
        """The journal menu: the pipelines, the `dbx.exec` commands, then every anchor of the datalake; None while the anchors are read."""
        if self.anchors is None:
            return None
        return [("pipelines", PIPELINES), ("exec", EXEC)] + [(a, a) for a in self.anchors]

    def _pick_journal_(self, value):
        anchor = anchor_of(value)
        self.switch(anchor, self.filters if anchor == self.anchor else {})

    ENTRYPOINTS_SAID = {"all": "all pipelines",
                        "journaled": "pipelines with journaled entrypoints",
                        "constructed": "pipelines with constructed entrypoints"}

    def _entrypoints_label_(self):
        return self.ENTRYPOINTS_SAID[self.entrypoints]

    def _entrypoints_items_(self):
        return [(f"{'•' if e == self.entrypoints else ' '} {self.ENTRYPOINTS_SAID[e]}", e) for e in ENTRYPOINTS]

    def _pick_entrypoints_(self, value):
        """Which pipelines, by their entry datablocks: read again if they are shown, else when they are picked."""
        if value == self.entrypoints:
            return
        self.entrypoints = value
        self.entrypoints_menu.label = self._entrypoints_label_()
        if self.anchor is None:
            self.switch(None, self.filters)

    def _filters_path_(self):
        return os.path.join(self.HOME, "filters.json")

    def _keep_filter_(self):
        """The filters in force, kept in the history; where they cannot be, the status line says so."""
        try:
            keep_filter(self._filters_path_(), format_filters(self.filters))
        except OSError as e:
            self.error, self.error_at = f"filter history not kept: {e}", time.monotonic()

    def _apply_filter_(self, text):
        try:
            filters = parse_filters(text)
        except ValueError as e:
            self.error, self.error_at = f"filter: {e}", time.monotonic()
            return
        self.switch(self.anchor, filters)

    def switch(self, anchor, filters=None):
        """Show another journal -- the pipelines, for *anchor* None, or *anchor*'s datablocks with *filters* -- read, embedded and laid out in the background.

        The same journal with other filters, or other entrypoints, keeps its corpus open, and what its windows read: the
        corpus holds every point, and a filter only picks those shown. Only the journal is read again, with the filters.
        """

        data = corpus_dir(anchor)
        opened = getattr(self.engine, "store", None)
        same = opened is not None and anchor == self.anchor and str(getattr(opened, "root", "")) == data
        self.anchor, self.filters = anchor, dict(filters or {})
        self.filter_field.text = self.filter_field.committed = format_filters(self.filters)
        self._keep_filter_()
        self.journal_menu.label = self._journal_label_()
        self._titled_()
        self.viewers, self.popup, self.snap, self.tween = [], None, None, None
        if not same:
            self.journal = self.constructed = None
            self.sessions, self.execs, self.touched, self.slice_info = {}, {}, {}, {}
            self.unread, self.created = {}, {}
            self._read_journals_()
        source = journal_source(anchor, self.filters, self.n_workers, self.entrypoints, self.extra_events)
        options = _dbx_().default_storage_options()
        engine, events = self.engine, self.worker.events

        def job(progress):
            if same:
                progress(f"reading the journal, filtered: {format_filters(self.filters) or 'no filter'}")
                engine.switch(opened, source)
            else:
                progress(f"opening the corpus at {data}")
                engine.switch(store.Store(data, options, slim=self.SLIM), source)
            engine.start(progress)
            events.put(("snapshot", (engine.snapshot(), None)))
            progress("ready")

        self.worker.submit(job)

    def _read_journals_(self):
        """What the windows list besides the points, read in the background: every entry of the pipeline journal, and the entry datablocks.

        An anchor's datablocks need neither: they are the points, and a datablock's window reads its own journal.
        """
        if self.anchor is not None:
            self.journal, self.constructed = None, {}
            return
        self.run_async(lambda: journal_entries(self.n_workers), lambda df: setattr(self, "journal", df))
        self.run_async(lambda: constructed_entrypaths(self.n_workers, self.extra_events), lambda d: setattr(self, "constructed", d))

    def __equivalent__(self):
        """The dbx call that reads what is shown, as it is chosen now: `journal_call`."""
        return journal_call(self.anchor, self.filters, self.entrypoints, self.extra_events)

    def __where__(self):
        """`DBX_DATALAKE=...`: the datalake every path shown is in, and every `datalake` and `anchorkeypath` is on."""
        if not hasattr(self, "_lake_"):
            try:
                self._lake_ = datalake()
            except SystemExit:
                self._lake_ = None
        return f"DBX_DATALAKE={self._lake_}" if self._lake_ else "DBX_DATALAKE unset"

    def __point_label__(self, i):
        """A point's label: its tag, in full or cut as `tail` cuts it, as the qualified-names setting says; a command's, its own."""
        tag = self._point_tag_(i)
        if tag is None:
            return self.snap.points[i].get("label") or self.snap.summaries[i]
        return tag if self.settings.get(QUALIFIED) else tail(tag)

    def __point_tag__(self, i):
        """A datablock's tag, in full, under its cut label; none when the label is the full tag, or of a pipeline, whose label is its tag."""
        if self.anchor is None or self.settings.get(QUALIFIED):
            return None
        return self._point_tag_(i)

    def __point_doc__(self, i):
        """A datablock's class's `DOC`, as its entry records it; None for none, or the default `Datablock`, which says nothing of the class."""
        if self.anchor == EXEC:
            return None
        if not self.settings.get(DOCS):
            return None
        doc = self.snap.points[i].get("row", {}).get("doc")
        return None if _is_blank_(doc) or str(doc).strip() in ("", "Datablock") else str(doc).strip()

    def __point_description__(self, i):
        """A pipeline's or a datablock's `description=`, as its entry records it; None for a command, or none."""
        if self.anchor == EXEC:
            return None
        description = self.snap.points[i].get("row", {}).get("description")
        return None if _is_blank_(description) else str(description)

    def __point_name__(self, i):
        """A pipeline's `VAR.name`, unless its label ends with it already -- `module.qualname:name` -- as an `@dbx.pipeline`'s does."""
        name = self.snap.points[i].get("name")
        tag = self._point_tag_(i)
        return None if name and tag and tag.endswith(f":{name}") else name

    def _point_tag_(self, i):
        """Point *i*'s tag, as recorded; None for a `dbx.exec` command, or a point without one."""
        if self.anchor == EXEC:
            return None
        tag = self.snap.points[i].get("row", {}).get("tag")
        return None if _is_blank_(tag) else str(tag)

    def _qualified_label_(self):
        return f"[{'x' if self.settings.get(QUALIFIED) else ' '}] {QUALIFIED}"

    def __text_rendering__(self):
        """A window's text without its docs (`without_docs`), unless the docs setting shows them."""
        docs = bool(self.settings.get(DOCS))
        if docs:
            return (DOCS, docs, self.documented_version), lambda text: self.documented_texts.get(text, text)
        return (DOCS, docs), without_docs

    def __setting_changed__(self, name):
        if name == QUALIFIED:
            self.qualified_button.label = self._qualified_label_()
        if name == DOCS:
            for button in self.docs_buttons:
                button.label = self._docs_label_()
            for window in self.viewers:
                if getattr(window, "row", None) and getattr(window, "menus", None) and any(m in self.docs_buttons for m in window.menus):
                    self._document_nested_(window, window.given)
        super().__setting_changed__(name)

    def __point_version__(self, i):
        version = self.snap.points[i].get("row", {}).get("version")
        return None if _is_blank_(version) else str(version)

    def __point_datetime__(self, i):
        dt = self.snap.points[i].get("row", {}).get("datetime")
        return when(dt) if dt else None

    def __click_point__(self, i, now):
        """Left click on a pipeline, or a datablock: its window."""
        self.__open_point__(i)

    def __context_point__(self, i, pos):
        """Right click on a pipeline: its constructed entry datablocks, at the mouse; picking one opens its window, over the disk.

        On a datablock: the datablocks of its session, likewise.
        """
        row = self.snap.points[i].get("row", {})
        if self.anchor is not None:  # a datablock, or a dbx.exec command: its session's datablocks
            return self._datablock_context_(i, row, pos)
        self.open_popup(lambda: self._entrypoints_(row), lambda p: self._open_entrypoint_(row, p, self.title_color(i)), pos,
                        empty="none constructed", **self._copies_anchorkey_(row))

    def __selection_items__(self, picked):
        """Several pipelines: how they differ, or how their constructed entry datablocks do; several datablocks: how they differ. A command has no hash."""
        if self.anchor == EXEC:
            return None
        rows = [self.snap.points[i].get("row", {}) for i in picked]
        if self.anchor is not None:
            return [(f"diff   {len(rows)} datablocks", lambda: self._diff_selected_(rows))]
        paths = self._selected_entrypoints_(rows)
        said = "reading which are constructed …" if paths is None else f"{len(paths)} constructed, of {len(rows)} pipelines"
        return [(f"diff   {len(rows)} pipelines", lambda: self._diff_selected_(rows)),
                (f"diff entrypoints   {said}", lambda: self._diff_selected_entrypoints_(rows))]

    def __open_point__(self, i):
        row = self.snap.points[i].get("row", {})
        if self.anchor == EXEC:
            return self._open_exec_point_(i, row)
        if self.anchor is not None:
            # A datablock: the window an entry datablock opens in, its title a menu of the anchor's datablocks.
            self.viewers = []
            return self._open_entrypoint_(row, str(row.get("anchorkeypath", "")), self.title_color(i))
        self._open_pipeline_(row, self.snap.points[i].get("name"), self.snap.summaries[i], self.snap.texts[i], self.title_color(i))

    def _open_pipeline_(self, row, name, title, text, title_color=None):
        """A pipeline's window, in place of those open: *text*, of its entry *row*, under its menus."""
        viewer = TextViewer(title, text)
        viewer.row = row
        if title_color is not None:
            viewer.title_color = title_color
        times = Dropdown(
            self._title_(row, name),
            lambda: self._datetimes_(row.get("tag")),
            lambda k: self._show_entry_(viewer, k),
            empty="no entries",
            match=lambda k: self._is_entry_(k, viewer.row),
        )
        roots = Dropdown("constructed entry datablocks", lambda: self._entrypoints_(viewer.row), lambda p: self._open_entrypoint_(viewer.row, p, viewer.title_color),
                         empty="none constructed",
                         enabled=lambda: self._entrypoints_(viewer.row) != [],  # dimmed for none; not while they are read
                         **self._copies_anchorkey_(viewer.row))
        created = Dropdown("created datablocks", lambda: self._created_items_(viewer), lambda p: self._open_entrypoint_(viewer.row, p, viewer.title_color),
                           empty="none created in this datalake",
                           enabled=lambda: self._created_items_(viewer) != [],
                           **self._copies_anchorkey_(viewer.row))
        # The datablocks journaled under the pipeline's session -- as an entry datablock's window lists them -- each opened as one.
        session = Dropdown(
            "session datablocks",
            lambda: self._session_items_(viewer, viewer.row),
            self._session_pick_(viewer, lambda: viewer.row, lambda p: self._open_entrypoint_(viewer.row, p, viewer.title_color)),
            empty=lambda: self._session_empty_(viewer, "none indexed: built outside dbx.exec, before such sessions were"),
            enabled=lambda: self._session_any_(viewer, viewer.row),
            visible=lambda: bool(viewer.row) and not _is_blank_(viewer.row.get("session")),
            **self._copies_anchorkey_(viewer.row),
        )
        viewer.menus = [times, created, roots, self._entry_diff_button_(viewer), session, self._pipeline_exec_menu_(viewer), self._pipeline_diff_menu_(viewer),
                        self._read_menu_(viewer), self._output_button_(viewer),
                        *self._rerun_buttons_(viewer)]
        self.viewers = [viewer]

    def _open_exec_point_(self, i, row):
        """A `dbx.exec` command's window: its record, the datablocks journaled under its session, and its captured output."""
        viewer = TextViewer(self.snap.summaries[i], self.snap.texts[i])
        viewer.row = row
        viewer.title_color = self.title_color(i)
        session = Dropdown(
            "session datablocks",
            lambda: self._session_items_(viewer, row),
            self._session_pick_(viewer, lambda: row, lambda p: self._open_entrypoint_(row, p, viewer.title_color)),
            empty=lambda: self._session_empty_(viewer, "none indexed: the command built nothing, or ran before such sessions were"),
            enabled=lambda: self._session_any_(viewer, row),
            visible=lambda: not _is_blank_(row.get("session")),
            **self._copies_anchorkey_(row),
        )
        viewer.menus = [session, self._output_button_(viewer)]
        self.viewers = [viewer]

    # The dashboard ---------------------------------------------------------------

    DASHBOARD_SIZE = (1400, 900)  # its window's, as first opened

    def _toggle_dashboard_(self):
        """The dashboard button: the dashboard's window closed where it is open; else opened."""
        if self.dashboard_window is not None and self.dashboard_window.window is not None:
            self.dashboard_window.close()
        else:
            self._open_dashboard_()

    def _open_dashboard_(self):
        """Open the --dashboard markdown, rendered, in a window of its own: its tables' hashes and dbx sessions links (`dashboard.markdown`).

        It is read anew each time, what was read last shown until then, scrolled
        as it was left. A row's own comment -- its datalake, its full hash and
        dbx session -- is cut from the text, and shown again by the header's
        toggle.
        """
        path = self.dashboard
        if self.dashboard_window is None:
            self.dashboard_window = SideWindow(f"hyp: dashboard · {path}", self._dashboard_viewer_(path), self.DASHBOARD_SIZE)
            self.side_windows.append(self.dashboard_window)
        window = self.dashboard_window.viewer

        def read():
            try:
                return dashboard.read(path)
            except Exception as e:
                from .app import _ssh_diagnosis_

                url, options = dashboard.split_location(path, _dbx_().default_storage_options())
                if diagnosis := _ssh_diagnosis_(url, options):
                    raise RuntimeError(f"{e} -- {diagnosis}") from e
                raise

        self.dashboard_window.open()
        self.run_async(read, window.show, failed=lambda line: window.set_doc(Message(f"could not read {path}: {line}")))

    def _dashboard_viewer_(self, path):
        """The dashboard's viewer, `show(text)` what shows the dashboard read."""
        state = {"text": None, "comments": False, "links": []}

        def show(text):
            state["text"] = text
            head, shown, state["links"] = dashboard.markdown(text, state["comments"])
            at = window.window.sx, window.window.sy
            window.set_doc(MarkdownDoc(shown, wrap_tables=True))
            window.window.sx, window.window.sy = at
            if head is None:
                self._say_(f"{path}: no `<!-- dbx-dashboard: N` header -- nothing linked")
            elif head["version"] != dashboard.VERSION:
                self._say_(f"{path}: dashboard version {head['version']}, hyp reads {dashboard.VERSION} -- nothing linked")

        def flip():
            state["comments"] = not state["comments"]
            toggle.label = f"[{'x' if state['comments'] else ' '}]  row comments"
            if state["text"] is not None:
                show(state["text"])

        def target(href):
            return state["links"][int(href[len(dashboard.LINK):])] if href and href.startswith(dashboard.LINK) else None

        def follow(href):
            if (link := target(href)) is not None:
                (self._filter_to_ if link[0] == "column" else self._follow_dashboard_)(link)

        def hover(href):
            link = target(href)
            links = [] if link is None else link[2] if link[0] == "column" else [link]
            self.highlighted = self._points_of_(links)
            self.highlighted_said = None
            if len(links) == 1 and len(self.highlighted) == 1 and links[0][0] != "session":
                h = links[0][-2][:8]
                tag = self._point_tag_(self.highlighted[0]) or self.snap.summaries[self.highlighted[0]]
                # What its jobs are and where: its datalake says only where it was submitted from.
                self.highlighted_said = "\n".join([tag, f"{links[0][0]} {h}", *dashboard.jobs(state["text"]).get(h, [])])
            named = {k[:-1] for k in links if k[0] != "session"}
            # Under the title, whose line is always there: one that came and went would move the links from under the mouse.
            window.window.sub = window.said if not named else \
                f"{len(self.highlighted)} on the disk, of {len(named)} named here" if self.highlighted else \
                "not on the disk: filtered out, not created yet, or not of the journal shown"

        toggle = Button("[ ]  row comments", flip)
        window = _DashboardViewer_(f"dashboard · {path}", toggle)
        window.show = show
        window.said = window.window.sub = " "  # what `_say_` said last
        window.window.on_link = follow
        window.window.on_hover = hover
        return window

    def _follow_dashboard_(self, link):
        """A click on a dashboard link: a datablock's window, as its anchor's journal has it, or a dbx session's commands, as the exec journal has them.

        A datalake the dashboard gives as a path is on the dashboard's own host:
        read through its url -- `ssh://host/...` -- when it is one (`rebase`),
        with its options. A datalake's own `|options` go over DBX_STORAGE_OPTIONS
        (`dashboard.split_location`). They reach the journal read here; what the
        windows opened from it read later uses DBX_STORAGE_OPTIONS -- and, over
        sftp, the host's entry in ~/.ssh/config (`dbx.sftp`). What it comes to is
        said in the dashboard's window, under its title, as in the status line.
        """
        defaults = _dbx_().default_storage_options()
        home, home_options = dashboard.split_location(self.dashboard, defaults)
        lake, options = dashboard.split_location(link[-1], defaults)
        if lake != rebase(lake, home) and "|" not in str(link[-1]):
            lake, options = rebase(lake, home), home_options
        link = (*link[:-1], lake)
        mine = [v for v in self.viewers if getattr(v, "dashboard_link", None) == link]
        if mine:  # open already: brought to the front, not opened again
            self.viewers = [v for v in self.viewers if v not in mine]
            for v in mine:
                self.push_viewer(v)
            self._say_("ready")
            return self.raise_window()

        def failed(line):
            self._say_(f"{lake}: {line}", failed=True)

        if link[0] == "pipeline":
            return self._follow_pipeline_(link, options, failed)
        if link[0] == "datablock":
            _, anchor, h, lake = link
            self._say_(f"reading {anchor}'s journal for {h[:8]} …" if anchor else
                       f"reading the pipeline journal for the anchor of {h[:8]}, then its journal …")

            def read():
                nonlocal anchor
                dbx = _dbx_()
                if anchor is None:  # a job's entry datablock: its anchor, by the pipeline journal's entrypaths
                    anchor = entry_anchor(h, lake, options, self.n_workers)
                    if anchor is None:
                        return pd.DataFrame()
                # Its own directory first, wherever the lake is: the whole anchor's journal -- an eval's, say, thousands
                # of entries over ssh -- only for one filed by its tag alone, or compacted away.
                if (got := hash_entries(anchor, h, lake, options, self.n_workers)) is not None:
                    return got
                df = pd.DataFrame(dbx.BuildJournal.read(anchor, datalake=lake, storage_options=options, n_workers=self.n_workers,
                                                        index=None))
                return df[df["hash"].astype(str).str.startswith(h)] if len(df) else df

            def then(rows):
                found = sorted(set(rows["hash"].astype(str))) if len(rows) else []
                if anchor is None:
                    self._say_(f"{h[:8]}: no pipeline in the pipeline journal of {lake} has an entry datablock so")
                elif not found:
                    self._say_(f"{anchor}:{h[:8]}: not in its journal in {lake}")
                elif len(found) > 1:
                    self._say_(f"{anchor}:{h[:8]}: {len(found)} hashes begin so -- {', '.join(f[:16] for f in found)}")
                else:
                    row = rows.sort_values("datetime", key=_as_times_).iloc[-1].to_dict() if "datetime" in rows else rows.iloc[-1].to_dict()
                    self._say_("ready")
                    self.raise_window()
                    row = relocated(row, lake)
                    self._open_entrypoint_(row, str(row.get("anchorkeypath", "")))
                    self.viewers[-1].dashboard_link = link

            return self.run_async(read, then, failed=failed)
        _, session, lake = link
        self._say_(f"reading the exec journal of {lake} for {session[:8]} …")

        def then(execs):
            self.execs[lake] = execs
            found = [s for s in execs if s.startswith(session)]
            if len(found) != 1:
                self._say_(f"dbx session {session[:8]}: " + (f"not in the exec journal of {lake}" if not found else
                                                             f"{len(found)} begin so -- {', '.join(found)}"))
                return
            self._say_("ready")
            self.raise_window()
            for i in reversed(range(len(execs[found[0]]))):  # oldest first, the newest on top
                self._open_exec_((lake, found[0], i))
                self.viewers[-1].dashboard_link = link

        execs = self.execs.get(lake)
        if execs:
            return then(execs)
        self.run_async(lambda: session_execs(lake, lake, self.n_workers, storage_options=options), then, failed=failed)

    def _follow_pipeline_(self, link, options, failed):
        """A click on a pipeline's hash: its window, as its point opens -- or, where it has none, from its newest `create` entry in the journal.

        The disk's datalake's journal is read first, whatever cluster its job is
        on: a pipeline is journaled where it was submitted from. One not in it
        is looked for in the link's own datalake, read with *options*. That one,
        and any while an anchor's journal is shown, opens as its entries alone
        (`_open_pipeline_entries_`).
        """
        _, h, lake = link

        def opened():
            self.viewers[-1].dashboard_link = link
            self._say_("ready")
            self.raise_window()

        if points := self._points_of_([link]):
            self.__open_point__(points[0])
            return opened()

        def read():
            """Its entries, newest first, and whether they are the disk's datalake's."""
            dbx, shown = _dbx_(), self.journal if self.anchor is None else None
            rows = _hash_rows_(shown if shown is not None else journal_entries(self.n_workers), h)
            if len(rows) or lake == datalake():
                return rows, True
            try:
                df = pd.DataFrame(dbx.PipeJournal.read(dbx.PipeJournal.ANCHOR, datalake=lake, storage_options=options,
                                                       n_workers=self.n_workers, index=None))
            except FileNotFoundError:  # no pipeline was ever journaled there
                return rows, False
            return _hash_rows_(df, h), False

        def then(got):
            rows, here = got
            found = sorted(set(rows["hash"].astype(str))) if len(rows) else []
            if not found:
                return self._say_(f"pipeline {h[:8]}: not in the pipeline journal, nor in that of {lake} -- not created yet?")
            if len(found) > 1:
                return self._say_(f"pipeline {h[:8]}: {len(found)} hashes begin so -- {', '.join(f[:16] for f in found)}")
            if here and self.anchor is None:
                created = rows[rows["event"] == "create"]
                e = entry((created if len(created) else rows).iloc[0])
                row = e.extra["row"]
                self._open_pipeline_(row, e.extra.get("name"), str(row.get("tag", "")), e.text)
            else:
                self._open_pipeline_entries_([entry(r) for _, r in rows.iterrows()], here)
            opened()

        self._say_(f"reading the pipeline journal for {h[:8]} …")
        self.run_async(read, then, failed=failed)

    def _open_pipeline_entries_(self, entries, here):
        """A window of one pipeline's *entries*, the newest shown, each picked from the title; *here*, a button shows it among the pipelines."""
        viewer = TextViewer(entries[0].summary, entries[0].text)
        viewer.row = entries[0].extra["row"]

        def show(i):
            viewer.set_text(entries[i].text)
            viewer.row = entries[i].extra["row"]

        viewer.menus = [
            Dropdown(entries[0].summary, [(f"{e.summary}   {e.extra['row'].get('event', '')}", i) for i, e in enumerate(entries)], show),
            Button("among the pipelines", lambda: self.switch(None, {"hash": f"^{viewer.row['hash']}"}), visible=lambda: here),
            self._output_button_(viewer),
        ]
        self.push_viewer(viewer)

    def _points_of_(self, links):
        """The points of what *links* -- dashboard links -- name: a pipeline or a datablock by its hash, a pipeline by an entry datablock's too."""
        pipelines = {k[1][:8] for k in links if k[0] == "pipeline"}
        if pipelines:
            if self.snap is None or self.anchor is not None:
                return ()
            return tuple(i for i, p in enumerate(self.snap.points) if str(p.get("row", {}).get("hash", ""))[:8] in pipelines)
        hashes = {k[2][:8] for k in links if k[0] == "datablock"}
        if not hashes or self.snap is None:
            return ()
        named = re.compile(rf"(?:^|[/\s'\"])(?:{'|'.join(map(re.escape, hashes))})")
        return tuple(i for i, p in enumerate(self.snap.points)
                     if any(named.search(str(p.get("row", {}).get(c, ""))) for c in ("hash", "anchorkeypath", "entrypaths", "entrypath")))

    def _filter_to_(self, link):
        """A click on a column's title: the disk filtered to its pipelines, or its datablocks -- their pipelines, or an anchor's journal's own.

        Its pipelines are shown whether or not their entry datablocks were constructed: those of queued jobs were not.
        """
        pipelines = sorted({k[1][:8] for k in link[2] if k[0] == "pipeline"})
        if pipelines:
            if self.anchor is not None:
                return self._say_("these are pipelines: pick pipelines in the journal menu to filter to them")
            self.highlighted = ()
            self.entrypoints = "all"
            self.entrypoints_menu.label = self._entrypoints_label_()
            self.switch(None, {**self.filters, "hash": f"^({'|'.join(pipelines)})"})
            return self.raise_window()
        hashes = sorted({k[2][:8] for k in link[2] if k[0] == "datablock"})
        if self.anchor == EXEC:
            return self._say_("the exec journal has no datablocks to filter to: pick pipelines or an anchor")
        pattern = "(" + "|".join(hashes) + ")"
        self.highlighted = ()
        self.switch(self.anchor, {**self.filters, **({"entrypath": f"/{pattern}"} if self.anchor is None else {"hash": f"^{pattern}"})})
        self.raise_window()

    def _say_(self, text, failed=False):
        """*text* in the status line, and under the dashboard's title, whose window may be the one in view; *failed*, the first says it already."""
        if not failed:
            self.status = text
        if self.dashboard_window is not None:
            viewer = self.dashboard_window.viewer
            viewer.said = viewer.window.sub = " " if text == "ready" else text

    # Helpers -----------------------------------------------------------------

    @staticmethod
    def _title_(row, name=None):
        """A pipeline window's title: its tag's last component, its `VAR.name` where it has one, and its datetime."""
        parts = [tail(row.get("tag", row.get("anchor", "?"))), name, when(row.get("datetime", ""), seconds=True)]
        return " · ".join(p for p in parts if p)

    def _datetimes_(self, tag):
        """The journal's entries with *tag*, newest first, as dropdown items; None until read."""
        if self.journal is None:
            return None
        df = self.journal
        if "tag" not in df.columns:
            return []
        same = df[df["tag"].astype(str) == str(tag)]

        def text(r):
            name = r.get("name")
            named = f"{name}   " if isinstance(name, str) and name else ""
            return f"{when(r.get('datetime'), seconds=True)}   {named}{str(r.get('hash', ''))[:8]}   {r.get('event', '')}"

        return [(text(r), k) for k, r in same.iterrows()]

    def _is_entry_(self, k, row):
        """Whether the journal's entry *k* is the one *row* -- a stored, stringified row -- records."""
        e = self.journal.loc[k]
        return str(e.get("id")) == str(row.get("id")) and when(e.get("datetime"), True) == when(row.get("datetime"), True)

    def _show_entry_(self, viewer, k):
        """Show the journal's entry *k* in *viewer*, its side files read off the UI thread."""
        row = self.journal.loc[k]
        self.status = f"reading the entry of {when(row.get('datetime'), seconds=True)}"

        def shown(e):
            if viewer.menus[0].value != k:
                return  # stepped on past it meanwhile
            viewer.set_text(e.text)
            viewer.row = e.extra["row"]
            viewer.menus[0].label = self._title_(e.extra["row"], e.extra.get("name"))
            self.status = "ready"

        self.run_async(lambda: entry(row), shown)

    def _entrypoints_(self, row):
        """The title menu of an entry datablock's window: its pipeline's constructed entry datablocks -- or, of an anchor's datablock, the anchor's
        datablocks; of a datablock a `dbx.exec` command's session journaled, that session's datablocks."""
        if self.anchor == EXEC:
            return self._session_datablocks_(SimpleNamespace(row=row), row)
        if self.anchor is not None:
            return self._anchor_datablocks_(row)
        if self.constructed is None:
            return None
        lake = recorded_lake(row)
        paths = self.constructed.get(str(row.get("anchorkeypath")), [])
        return [(p[len(lake) :].lstrip("/") if lake and p.startswith(lake) else p, p) for p in paths]

    def _open_entrypoint_(self, row, entrypath, title_color=None):
        """Open a window over the pipeline's, its title a menu of the pipeline's constructed datablocks -- in *title_color*, the pipeline's."""
        window = TextViewer(None, "")
        if title_color is not None:
            window.title_color = title_color
        window.row = None  # the newest entry of the datablock shown, once read
        window.menus = [
            Dropdown(
                self._relative_(row, entrypath),
                lambda: self._entrypoints_(row),
                lambda p: self._show_entrypoint_(window, row, p),
                empty="none constructed",
                value=entrypath,
                **self._copies_anchorkey_(row),
            ),
            Dropdown(
                "session datablocks",
                lambda: self._session_items_(window, row),
                self._session_pick_(window, lambda: row, lambda p: self._show_session_datablock_(window, row, p)),
                empty=lambda: self._session_empty_(window, "none indexed: built outside dbx.exec, before such sessions were"),
                enabled=lambda: self._session_any_(window, row),
                visible=lambda: bool(window.row) and not _is_blank_(window.row.get("session")),
                **self._copies_anchorkey_(row),
            ),
            Dropdown(
                "tree datablocks",
                lambda: self._tree_items_(window, row),
                self._session_pick_(window, lambda: row, lambda p: self._show_session_datablock_(window, row, p)),
                empty="none indexed but this one: the tree's datablocks are found through its session's index",
                visible=lambda: bool(window.row) and not _is_blank_(window.row.get("session")) and not _is_blank_(window.row.get("tree")),
                **self._copies_anchorkey_(row),
            ),
            self._exec_menu_(window),
            self._datablock_diff_menu_(window),
            self._read_menu_(window),
            Dropdown(
                "view",
                lambda: self._view_items_(window),
                lambda picked: self._view_(window.row, picked),
                empty="no DATADICTs, pictures or videos",
                visible=lambda: bool(window.row) and not _is_blank_(window.row.get("topics")),
            ),
            Dropdown(
                "ls",
                lambda: self._topic_items_(window, stored_only=True),
                lambda t: self._open_topic_(window.row, t, "ls"),
                empty="no stored topics",
                visible=lambda: bool(window.row) and not _is_blank_(window.row.get("topics")),
            ),
            *self._slice_menus_(window),
            self._output_button_(window),
            *self._rerun_buttons_(window),
            self._docs_button_(window),
        ]
        self.push_viewer(window)
        self._show_entrypoint_(window, row, entrypath)

    def _docs_button_(self, window):
        """A datablock window's toggle of the docs: every window's, as the settings menu's is."""
        button = Button(self._docs_label_(), lambda: self._toggle_setting_(DOCS), visible=lambda: bool(window.row))
        self.docs_buttons.add(button)
        return button

    def _docs_label_(self):
        return f"[{'x' if self.settings.get(DOCS) else ' '}] {DOCS}"

    def _document_nested_(self, window, text):
        """Read, off the UI thread, the documented TOPICS of each datablock nested in the entry *window* shows -- from its
        own entry, as a parent's records none -- and show them in its text: only while the docs are shown."""
        shown = window.row
        if not shown or not self.settings.get(DOCS) or "'TOPICS': {" not in text:
            return
        nested = {h: anchor for h, (anchor, _) in datablock_hashes(text, shown).items() if anchor is not None}
        own = str(shown.get("hash", ""))
        if not _is_blank_(shown.get("topics")):
            self.topic_docs[own] = shown["topics"]
        wanted = {h: a for h, a in nested.items() if h not in self.topic_docs}

        def read():
            def one(item):
                h, anchor = item
                try:
                    return h, datablock_topics(h, anchor, shown, self.n_workers)
                except Exception:
                    return h, None  # not read: its TOPICS shown as recorded, undocumented
            with ThreadPoolExecutor(max_workers=min(8, max(1, len(wanted)))) as pool:
                return dict(pool.map(one, wanted.items()))

        def got(found):
            self.topic_docs.update(found)
            if window.row is not shown:
                return  # another datablock shown in it meanwhile
            docs = {}
            for h, topics_text in self.topic_docs.items():
                if h in nested or h == own:
                    try:
                        docs[h] = topic_docs(topics_text) if topics_text else {}
                    except Exception:
                        pass
            documented = documented_topics(window.given, docs)
            if documented != window.given:
                # Kept beside the text as recorded, and shown in its place while the docs are: see __text_rendering__.
                self.documented_texts[window.given] = documented
                self.documented_version += 1
                self.status = "ready"

        if wanted:
            self.status = f"reading the topic docs of {len(wanted)} nested datablocks …"
        self.run_async(read, got)

    def _show_entrypoint_(self, window, row, entrypath):
        """Show the journal of the datablock at *entrypath* in *window*, read off the UI thread."""
        menu = window.menus[0]
        menu.label = self._relative_(row, entrypath)
        window.row = None
        window.link_spans = lambda line: ()  # until its entry is shown
        window.set_text(f"reading the journal of {menu.label} …")
        self._reset_slice_menus_(window)

        def shown(result):
            if menu.value == entrypath:  # not stepped on past it meanwhile
                text, window.row = result
                window.set_text(text)
                window.link_spans = self._hash_links_(window, row, text)
                window.pipeline_row = row
                self._document_nested_(window, text)
                if declared_columns(window.row):
                    self._slice_info_(window)  # start planning a sample: tablets and workers wait on it

        self.run_async(lambda: entrypoint_text(entrypath, row, self.n_workers), shown)

    def _hash_links_(self, window, row, text):
        """The `link_spans` of *window*, showing the entry *text*: each hash in it that is a datablock's (`datablock_hashes`) opens that datablock over it."""
        datablocks = datablock_hashes(text, window.row) if window.row else {}

        @functools.lru_cache(maxsize=None)  # asked of every row at every drawing, and a quote's line is long
        def spans(line):
            return tuple((m.start(), m.end(), functools.partial(self._open_hash_, window, row, m[0], *datablocks[m[0]]))
                         for m in _HASH_.finditer(line) if m[0] in datablocks)

        return spans

    def _open_hash_(self, window, row, h, anchor, path):
        """Open the datablock of hash *h* over *window*: at *path*, else where *anchor*'s journal has it."""
        if path is not None:
            return self._open_entrypoint_(row, path, window.title_color)

        def found(path):
            if path is None:
                self.status = f"{anchor}:{h[:8]}: not in its journal -- never built under this hash, or in another datalake"
                window.note = (self.status, time.monotonic())
                return
            self.status = "ready"
            if self.viewers and self.viewers[-1] is window:  # not closed, nor another opened over it, meanwhile
                self._open_entrypoint_(row, path, window.title_color)

        self.status = f"reading {anchor}'s journal for {h[:8]} …"
        window.note = (self.status, time.monotonic())
        self.run_async(lambda: hash_datablock(h, anchor, window.row, self.n_workers), found)

    def _session_datablocks_(self, window, row):
        """The datablocks of the session of the entry *window* shows, as dropdown items; None while read, the first time asked."""
        shown = window.row
        session = str(shown.get("session"))
        if session not in self.sessions:
            self.sessions[session] = None

            def read():
                try:
                    return session_datablocks(shown, self.n_workers)
                except Exception:
                    self.sessions[session] = []  # not read: none to list, the error in the status line, and in the list's place
                    self.unread[session] = traceback.format_exc().strip().splitlines()[-1]
                    raise

            def then(dblks):
                self.sessions[session] = dblks
                self.status = f"session {session[:8]}: {len(dblks)} datablocks"

            self.status = f"reading the datablocks of session {session[:8]} -- its index, then their entries …"
            self.run_async(read, then)
        dblks = self.sessions[session]
        return None if dblks is None else [(f"{self._relative_(row, p)}   {event}", p) for p, event, *_ in dblks]

    def _session_group_(self, window, group):
        """The session datablocks of *group* -- `session`, `pipeline` or `tree` -- of the entry *window* shows, as
        `(paths, id)`: all of the session's; those of its pipeline (a pipeline's `create` entry: the pipeline it is);
        those of its build tree. No paths where the entry has no such id."""
        shown = window.row or {}
        dblks = self.sessions.get(str(shown.get("session"))) or []
        if group == "session":
            return [b[0] for b in dblks], str(shown.get("session"))
        own = shown.get(group)
        if group == "pipeline" and _is_blank_(own) and shown.get("event") == "create":
            own = shown.get("id")
        if _is_blank_(own):
            return [], None
        at = 2 if group == "tree" else 3
        return [b[0] for b in dblks if len(b) > at and str(own) in b[at]], str(own)

    def _session_items_(self, window, row):
        """`_session_datablocks_`, then for each group of two or more -- the session's, the entry's pipeline's, its tree's -- an item
        opening them on a disk of their own (`_open_session_disk_`)."""
        items = self._session_datablocks_(window, row)
        if not items:
            return items
        disks = []
        for group, item in SESSION_DISKS.items():
            paths, _ = self._session_group_(window, group)
            if len(paths) > 1:
                whose = "the session's" if group == "session" else f"this {group}'s"
                disks.append((f"── on a disk: {whose} {len(paths)} …", item))
        return items + disks

    def _tree_items_(self, window, row):
        """The datablocks of the build tree of the entry *window* shows -- those of its session's whose entries there
        record its `tree` -- as dropdown items, then, for two or more, an item opening them on a disk of their own;
        None while the session is read."""
        if self._session_datablocks_(window, row) is None:
            return None
        paths, tree = self._session_group_(window, "tree")
        events = {p: event for p, event, *_ in self.sessions.get(str(window.row.get("session"))) or []}
        order = self._tree_order_(window, row, paths, tree) if len(paths) > 1 else [(0, p) for p in paths]
        if order is None:
            return None
        items = [(f"{'    ' * (depth - 1)}{'└─ ' if depth else ''}{self._relative_(row, p)}   {events.get(p, '')}", p)
                 for depth, p in order]
        return items + ([(f"── on a disk: this tree's {len(paths)} …", SESSION_DISKS["tree"])] if len(paths) > 1 else [])

    def _tree_order_(self, window, row, paths, tree):
        """The datablocks *paths* of the build tree *tree* as `tree_order` lays them out -- each under the one nesting
        it -- from their newest entries, read the first time asked; None while they are read."""
        if tree not in self.trees:
            self.trees[tree] = None

            def read():
                try:
                    reads = [e.extra["read"] for e in entrypoint_entries(paths, row, self.n_workers)]
                    return tree_order(paths, tree_children(reads))
                except Exception:
                    self.trees[tree] = [(0, p) for p in paths]  # not read: listed flat, the error in the status line
                    raise

            def then(order):
                self.trees[tree] = order
                self.status = f"tree {tree[:8]}: {len(paths)} datablocks"

            self.status = f"reading the newest entries of tree {tree[:8]}'s {len(paths)} datablocks, to lay them out …"
            self.run_async(read, then)
        return self.trees[tree]

    def _session_any_(self, window, row):
        """Whether the session of the entry *window* shows has datablocks to list: its menu is dimmed once it is known to have none.

        Asked as the window is first drawn, it has the session read then. While
        it is read, and where it could not be -- which the list says -- it is not dimmed.
        """
        if not window.row or _is_blank_(window.row.get("session")):
            return True
        session = str(window.row.get("session"))
        if session not in self.sessions:
            self._session_datablocks_(window, row)
        return self.sessions.get(session) != [] or session in self.unread

    def _session_empty_(self, window, none):
        """What a session's menu lists for no datablocks: *none*, or why they could not be read."""
        why = self.unread.get(str((window.row or {}).get("session")))
        return f"not read: {why}" if why else none

    def _created_items_(self, viewer):
        """The entry datablocks the pipeline *viewer* shows created -- those with any journal entry, built or not -- as
        dropdown items, each constructed one said to be; None while read, the first time asked."""
        key = str((viewer.row or {}).get("anchorkeypath", ""))
        if self.journal is None or self.constructed is None:
            return None
        if key not in self.created:
            self.created[key] = None
            df = self.journal
            paths = [str(p) for p in dict.fromkeys(df[df["anchorkeypath"].astype(str) == key]["entrypath"].dropna())] \
                if {"anchorkeypath", "entrypath"} <= set(df.columns) else []

            def read():
                try:
                    return journaled_entrypaths(paths, self.n_workers)
                except Exception:
                    self.created[key] = paths  # not read: all it names, the error in the status line
                    raise

            self.run_async(read, lambda got: self.created.__setitem__(key, got))
        paths = self.created[key]
        if paths is None:
            return None
        built = set(self.constructed.get(key, []))
        return [(self._relative_(viewer.row, p) + ("   constructed" if p in built else ""), p) for p in paths]

    def _session_pick_(self, window, row, open_one):
        """What picking from `_session_items_` does: *open_one* a datablock's path, or a disk of a group. *row* is a callable."""
        groups = {item: group for group, item in SESSION_DISKS.items()}
        return lambda p: self._open_session_disk_(window, row(), groups[p]) if p in groups else open_one(p)

    def _open_session_disk_(self, window, row, group="session"):
        """A group of the session datablocks of the entry *window* shows -- `_session_group_` -- on a disk of their own over
        it: each its newest entry, embedded as a point of the main disk is and laid out as one, colored by its class.
        A click on one opens its window.
        """
        paths, own = self._session_group_(window, group)
        color = getattr(window, "title_color", None)
        disk = DiskViewer(f"{group} {str(own)[:8]} · {len(paths)} datablocks",
                          note=f"reading the newest entries of {len(paths)} datablocks …")
        self.push_viewer(disk)

        def work():
            entries = entrypoint_entries(paths, row, self.n_workers)
            disk.set_note(f"embedding {len(entries)} entries …")
            X = np.asarray(self.engine.embedder([e.embed for e in entries]))
            disk.set_note(f"laying out {len(entries)} points with hyperbolic UMAP …")
            positions = layout.compute(X, seed=0)
            rows = [e.extra["row"] for e in entries]
            labels = [str(r.get("anchor", "?")).rsplit(".", 1)[-1] for r in rows]
            tips = [f"{self._relative_(row, str(r.get('anchorkeypath', '')))}   {r.get('event', '')}   {when(r.get('datetime', ''), seconds=True)}"
                    for r in rows]
            return positions, labels, tips, [str(r.get("anchorkeypath", "")) for r in rows]

        def then(result):
            positions, labels, tips, keys = result
            disk.on_open = lambda i: self._open_entrypoint_(row, keys[i], color)
            disk.set_points(positions, labels, tips)

        def failed(line):
            disk.set_note(f"could not: {line}")

        self.run_async(work, then, failed=failed)

    def _exec_menu_(self, window):
        """The `exec` menu of a window showing an entry: the `dbx.exec` commands run under its session -- found by its id in the exec journal -- each opened over it."""
        return Dropdown(
            "exec",
            lambda: self._session_execs_(window),
            self._open_exec_,
            empty="no dbx.exec command ran under the session",
            visible=lambda: bool(window.row) and not _is_blank_(window.row.get("session")),
        )

    def _pipeline_exec_menu_(self, viewer):
        """A pipeline window's `exec` menu: every `dbx.exec` command that touched the pipeline -- created it, or built or read its entry datablocks -- newest first."""
        return Dropdown(
            "exec",
            lambda: self._pipeline_execs_(viewer),
            self._open_exec_,
            empty="no dbx.exec command touched the pipeline",
            visible=lambda: bool(viewer.row),
        )

    def _session_execs_(self, window):
        """The `dbx.exec` commands run under the session of the entry *window* shows, as dropdown items; None while the exec journal is read, the first time asked."""
        shown = window.row
        lake = recorded_lake(shown)
        return self._exec_items_(lake, self._execs_(lake, shown.get("journal_entry_path", "")), [str(shown.get("session"))])

    def _pipeline_execs_(self, viewer):
        """The `dbx.exec` commands of every session that touched the pipeline *viewer* shows, as dropdown items; None while any of it is read."""
        row = viewer.row
        lake, key = recorded_lake(row), str(row.get("anchorkeypath", ""))
        execs = self._execs_(lake, row.get("journal_entry_path", ""))
        if key not in self.touched:
            self.touched[key] = None

            def read():
                try:
                    return pipeline_sessions(row, self.journal, self.n_workers)
                except Exception:
                    self.touched[key] = []  # not read: shown as none, the error in the status line
                    raise

            self.run_async(read, lambda sessions: self.touched.__setitem__(key, sessions))
        sessions = self.touched[key]
        return None if sessions is None else self._exec_items_(lake, execs, sessions)

    def _execs_(self, lake, url):
        """The exec journal of *lake*, `{session: [command]}`, read through *url* the first time asked; None while read."""
        if lake not in self.execs:
            self.execs[lake] = None

            def read():
                try:
                    return session_execs(lake, url, self.n_workers)
                except Exception:
                    self.execs[lake] = {}  # not read: shown as none, the error in the status line
                    raise

            self.run_async(read, lambda execs: self.execs.__setitem__(lake, execs))
        return self.execs[lake]

    @staticmethod
    def _exec_items_(lake, execs, sessions):
        """The commands of *sessions* in *execs*, newest first, as dropdown items; None while *execs* is read."""
        if execs is None:
            return None
        # Each named by where it is kept, not itself: a command's columns may be arrays, which `==` answers elementwise.
        found = [(str(c.get("datetime", "")), (lake, session, i)) for session in dict.fromkeys(sessions)
                 for i, c in enumerate(execs.get(session, []))]
        return [(exec_label(execs[s][i]), (lake, s, i)) for _, (lake, s, i) in sorted(found, reverse=True)]

    def _open_exec_(self, where):
        """Open the `dbx.exec` command *where* -- `(datalake, session, index)` -- names, as the exec journal recorded it, over the window it was asked from."""
        lake, session, i = where
        command = self.execs[lake][session][i]
        self.push_viewer(TextViewer(f"exec · {when(command.get('datetime', ''), seconds=True)}", exec_text(command)))

    def _show_session_datablock_(self, window, row, path):
        """Show the journal of the session's datablock at *path* in *window*, as picking a constructed entrypoint does."""
        window.menus[0].value = path
        self._show_entrypoint_(window, row, path)

    @staticmethod
    def _topic_items_(window, stored_only):
        """The topics of the datablock *window* shows, as dropdown items: only those with a location, for ls."""
        return [("/".join(t), t) for t, stored in topics(window.row) if stored or not stored_only]

    def _datadict_items_(self, window):
        """The DATADICTs of the datablock *window* shows, as dropdown items -- each alone, then all of them -- for `view`."""
        try:
            names = [name for name, _, _ in topicview.datadicts(_entry_(window.row))]
        except Exception:
            return []
        return [(name, (name,)) for name in names] + ([("all of them", tuple(names))] if len(names) > 1 else [])

    def _view_items_(self, window):
        """The `view` menu's items: the DATADICTs of the datablock *window* shows, then its topics that are one picture,
        video or data file, then each DATADIR of them, to pick a file from."""
        dicts = self._datadict_items_(window)
        try:
            found = mediaview.topics(_entry_(window.row))
        except Exception:
            found = []
        files = [(f"{name}   {posixpath.basename(path)}", (FILE, path)) for name, path in found if mediaview.kind(path) is not None]
        dirs = [(f"{name}/ …   pictures, videos and data", (MEDIA, name)) for name, path in found if mediaview.kind(path) is None]
        galleries = [(f"{name}/ …   gallery", (GALLERY, name)) for name, path in found if mediaview.kind(path) is None]
        try:
            tables = [(f"{name}   table", (TABLE, name)) for name, _, _ in topicview.dataframes(_entry_(window.row))]
        except Exception:
            tables = []
        return dicts + tables + files + dirs + galleries

    def _view_(self, row, picked):
        """A `view` item picked: its DATADICTs laid out, its file opened, or a DATADIR's files listed to pick one from, at the mouse.

        The list of files stays up until its x is clicked -- pinned -- so that
        one file after another can be looked at without opening it again.
        """
        if isinstance(picked, tuple) and picked and picked[0] == FILE:
            return self._open_media_(row, picked[1])
        if isinstance(picked, tuple) and picked and picked[0] == TABLE:
            return self._pick_table_(row, picked[1])
        if isinstance(picked, tuple) and picked and picked[0] == GALLERY:
            return self._open_gallery_(row, picked[1])
        if not (isinstance(picked, tuple) and picked and picked[0] == MEDIA):
            return self._open_datadicts_(row, picked)
        name = picked[1]
        pos = mouse_pos()
        self.run_loading(lambda progress: mediaview.files(_entry_(row), [name]).get(name, []),
                       lambda found: self.open_popup([(f, p) for f, p in found], lambda p: self._open_media_(row, p), pos,
                                                     empty=f"{name} holds no picture, video or data file", pinned=True),
                       # said at the mouse, where the list was asked for: the status line is under the windows
                       failed=lambda line: self.open_popup([], lambda p: None, pos, empty=f"{name} not listed: {line}",
                                                           pinned=True),
                       title=f"listing the pictures, videos and data files of {name} …")

    def _open_media_(self, row, path):
        """Open the picture, video or data file at *path* -- a file of *row*'s datablock -- in a window over the one it
        was asked from: a json or yaml laid out as a DATADICT is, keys as tables and arrays as plots.

        One picked while another is open takes its place, rather than piling
        up: the list it was picked from stays open, to look at one after
        another.
        """
        if self.viewers and isinstance(self.viewers[-1], (mediaview.MediaViewer, _DataViewer_)):
            self.viewers.pop().close()  # its decoder and the file it read from go with it
        if mediaview.kind(path) == "data":
            window = _DataViewer_(f"{posixpath.basename(path)} · {self._relative_(row, str(row.get('anchorkeypath', '')))}",
                                  "keys as tables; arrays plotted against their <prefix>_step")
            self.push_viewer(window)
            self.run_async(lambda: topicview.file_document(_entry_(row), path),
                           lambda got: window.set_doc(MarkdownDoc(got[0], images=got[1])),
                           failed=lambda line: window.set_doc(Message(line)))
            return
        window = mediaview.MediaViewer(f"{posixpath.basename(path)} · {self._relative_(row, str(row.get('anchorkeypath', '')))}",
                                       sub=f"reading {posixpath.basename(path)} …")
        self.push_viewer(window)

        def shown(got):
            how, data = got
            window.set_picture(data) if how == "picture" else window.set_video(data)

        self.run_async(lambda: mediaview.read(_entry_(row), path), shown,
                       failed=lambda line: window.set_message(line))

    def _pick_table_(self, row, name):
        """The DATAFRAME *name* of *row*'s datablock opened as a table: its one file, or -- a pattern's, `{recording}.jsonl`
        -- the file picked from those there, at the mouse, a list that stays up to open one after another."""
        pos = mouse_pos()
        entry = _entry_(row)

        def found():
            matcher = topicview.pattern_re(name)
            return [(n, p, m) for n, p, m in topicview.dataframes(entry, entry.pretty._fs_(entry))
                    if n == name or (matcher is not None and matcher.fullmatch(n))]

        def then(files):
            if len(files) == 1:
                return self._open_table_(row, *files[0])
            self.open_popup([(n, (n, p, m)) for n, p, m in files], lambda f: self._open_table_(row, *f), pos,
                            empty=f"no file of {name} is there", pinned=True)

        self.run_loading(lambda progress: found(), then, title=f"listing the files of {name} …",
                         failed=lambda line: self.open_popup([], lambda f: None, pos, empty=f"{name}: {line}", pinned=True))

    def _open_table_(self, row, name, path, marker):
        """The DATAFRAME file *path* -- *name*, its marker *marker* -- as a table, a page at a time (`topicview.table_document`)."""
        entry = _entry_(row)
        window = _PagedViewer_(f"{name} · {self._relative_(row, str(row.get('anchorkeypath', '')))}",
                               "a column per declared column, a struct's keys dotted")
        window.render = lambda page, progress: (lambda got: (MarkdownDoc(got[0], wrap_tables=False), got[1]))(
            topicview.table_document(entry, name, path, marker, page))
        self._show_page_(window, 0, row)

    def _open_gallery_(self, row, topic):
        """The pictures of the DATADIR *topic* of *row*'s datablock as a gallery, a page of thumbnails at a time, each one a
        link that opens it whole (`mediaview.gallery_document`). Listed once; a page reads only its own pictures."""
        entry = _entry_(row)
        window = _PagedViewer_(f"{topic}/ gallery · {self._relative_(row, str(row.get('anchorkeypath', '')))}",
                               "a page of thumbnails; a picture's link opens it whole")
        found = []

        def render(page, progress):
            if not found:
                progress(f"listing {topic}'s pictures …")
                found.extend(mediaview.pictures(mediaview.files(entry, [topic]).get(topic, [])))
            md, images, pages = mediaview.gallery_document(entry, topic, found, page, progress)
            return MarkdownDoc(md, images=images), pages

        window.render = render
        window.open = lambda i: self._open_media_(row, found[int(i)][1])
        self._show_page_(window, 0, row)

    def _show_page_(self, window, page, row):
        """Show page *page* of the paged *window*, rendered off the UI thread; its links turn its pages and open its files."""
        if window not in self.viewers:
            self.push_viewer(window)

        def follow(href):
            if href.startswith("page:"):
                self._show_page_(window, int(href[len("page:"):]), row)
            elif href.startswith("open:") and getattr(window, "open", None):
                window.open(href[len("open:"):])

        window.window.on_link = follow
        window.window.sub = f"reading page {page + 1} …"
        def shown(got):
            window.set_doc(got[0])
            window.window.sub = f"page {page + 1} of {got[1]}"

        self.run_loading(lambda progress: window.render(page, progress), shown, title=f"reading page {page + 1} …",
                         failed=lambda line: window.set_doc(Message(line)))

    def _open_datadicts_(self, row, names):
        """Open the DATADICTs *names* of *row*'s datablock, laid out -- keys as tables, arrays as plots -- in a window over the one it was asked from."""
        window = DocViewer(f"view {', '.join(names)} · {self._relative_(row, str(row.get('anchorkeypath', '')))}",
                           "keys as tables; arrays plotted against their <prefix>_step")
        self.push_viewer(window)
        self.run_async(lambda: topicview.document(_entry_(row), names),
                       lambda got: window.set_doc(MarkdownDoc(got[0], images=got[1])),
                       failed=lambda line: window.set_doc(Message(line)))

    def _read_menu_(self, window):
        """*window*'s `read` menu: each topic of its datablock, read through trueinst(), and each text it shows cut short, in full.

        The line a text is cut short at is a link to it in full as well.
        """
        window.link = lambda line: (lambda: self._open_cut_(window, c)) if (c := cut_column(line)) and window.row else None
        return Dropdown(
            "read",
            lambda: self._read_items_(window),
            lambda t: self._open_cut_(window, t[1]) if t[0] == CUT else self._open_topic_(window.row, t, "read"),
            empty="no topics",
            visible=lambda: bool(window.row) and (not _is_blank_(window.row.get("topics")) or bool(self._cut_(window))),
        )

    def _read_items_(self, window):
        """The `read` menu's items: the texts *window* shows cut short, each in full, then its datablock's topics."""
        cut = [(f"{c}: in full -- cut short here", (CUT, c)) for c in self._cut_(window)]
        topics = self._topic_items_(window, stored_only=False) if not _is_blank_(window.row.get("topics")) else []
        return cut + topics

    @staticmethod
    def _cut_(window):
        """The side files *window* shows cut short."""
        return cut_columns(getattr(window, "given", "") or "")

    def _open_cut_(self, window, column):
        """Open the side file *column* of *window*'s entry, in full, in a window of its own over it."""
        row = window.row
        full = TextViewer(f"{column} · {self._relative_(row, str(row.get('anchorkeypath', '')))}", f"reading {column} …")
        self.push_viewer(full)
        self.run_async(lambda: side_text(row, column) or f"{column}: could not be read", full.set_text)

    def _open_topic_(self, row, topic, how, cut=True):
        """Open `ls` or `read` of *row*'s datablock's *topic* in a window over the one it was asked from, run off the UI thread.

        A read is cut short at READ_LIMIT, at a line that opens it again, all of it -- without *cut*.
        """
        name = "/".join(topic)
        if how == "ls":
            said = f"listing {name} …"
            window = TextViewer(f"ls {name} · {self._relative_(row, str(row.get('anchorkeypath', '')))}", said)
            fn = lambda: ls_text(row, topic)  # noqa: E731
        else:
            said = f"reading {name} through trueinst(): the first read of a datablock starts a Ray worker pinned to its revision, which takes a while …"
            window = TextViewer(f"read {name} · {self._relative_(row, str(row.get('anchorkeypath', '')))}", said)
            fn = lambda: read_text(row, topic, self.remote_python, limit=READ_LIMIT if cut else None)  # noqa: E731
            if cut:
                window.link = lambda line: (lambda: self._open_topic_(row, topic, how, cut=False)) if all_of_it(line) else None
        self.push_viewer(window)
        self.run_loading(lambda progress: fn(), window.set_text, title=said,
                         failed=lambda line: window.set_text(f"{name}: {line}"))

    # -- a datablock's slices, on a disk of their own -------------------------------

    MENU_LABELS = {"data": "data", "labels": "labels: none", "rows": "rows: auto", "tablets": "tablets: auto",
                   "workers": f"workers: {DEFAULT_WORKERS}"}

    def _slice_menus_(self, window):
        """A datablock window's `data`, `labels`, `rows`, `tablets` and `workers` menus, and its `hyp` button: where the datablock records slices."""
        shown = lambda: bool(recorded_slices(window.row))  # noqa: E731
        declared = lambda: bool(declared_columns(window.row))  # noqa: E731
        empty = "no declared columns: its DATASLICEs declare none, so nothing of it can be viewed"
        # Only a plan already read: asking for one here would read it at every
        # draw of every datablock with slices. Until it is, they are shown dimmed;
        # once it is, only a table of more than one tablet has them.
        tabled = lambda: declared() and (self._known_plan_(window) or {"tablets": 2}).get("tablets", 1) > 1  # noqa: E731
        planned = lambda: self._known_plan_(window) is not None  # noqa: E731
        menu = lambda which, items, **kw: Dropdown(self.MENU_LABELS[which], items, lambda v: self._pick_slice_(window, which, v), **kw)  # noqa: E731
        window.slice_menus = {
            "data": menu("data", lambda: self._slice_items_(window), empty=empty, visible=shown),
            "labels": menu("labels", lambda: self._slice_items_(window, none=True), empty=empty, visible=shown),
            "rows": menu("rows", lambda: self._fraction_items_(window, "rows"), visible=declared),
            "tablets": menu("tablets", lambda: self._fraction_items_(window, "tablets"), visible=tabled, enabled=planned),
            "workers": menu("workers", [(str(n), n) for n in WORKERS], visible=tabled, enabled=planned),
        }
        self._reset_slice_menus_(window)
        button = Button("hyp", lambda: self._open_slice_disk_(window), visible=lambda: declared() and window.slice_pick.get("data") is not None)
        return [*window.slice_menus.values(), button]

    def _reset_slice_menus_(self, window):
        window.slice_pick = {"data": None, "labels": None, "rows": None, "tablets": None, "workers": DEFAULT_WORKERS}
        for name, m in getattr(window, "slice_menus", {}).items():
            m.label = self.MENU_LABELS[name]

    def _known_plan_(self, window):
        """The plan of the datablock *window* shows, if read -- reading none."""
        row = window.row or {}
        return self.slice_info.get((str(row.get("journal_entry_path")), str(row.get("id"))))

    def _slice_info_(self, window):
        """What a sample of the datablock *window* shows is planned by -- `slice_plan` -- or None while read, the first time asked."""
        row = window.row
        key = (str(row.get("journal_entry_path")), str(row.get("id")))
        if key not in self.slice_info:
            self.slice_info[key] = None

            def read():
                try:
                    return slice_plan(row, self.remote_python)
                except Exception:
                    self.slice_info[key] = {"tablets": 1, "rows0": {}}  # not read: planned without, the error in the status line
                    raise

            self.run_async(read, lambda info: self.slice_info.__setitem__(key, info))
        return self.slice_info[key]

    def _slice_items_(self, window, none=False):
        """The columns -- and dict columns' keys -- the datablock *window* shows declares, as dropdown items: from its journal row, at once."""
        items = [(f"{'/'.join((s, c, *path))}   {kind}", (s, c, path)) for s, c, path, kind in column_choices(window.row)]
        if items:
            self._slice_info_(window)  # start planning the sample: the tablets, and their rows
        return ([("none", None)] if none and items else []) + items

    def _plan_(self, window):
        """`(tablets, fraction, per tablet, expected rows)` the picks come to.

        Auto: AUTO_TABLETS of the tablets, and AUTO_ROWS rows split among
        them -- a number per tablet, since tablets differ in size. *expected*
        is by the first tablet's rows, so a guess; None before they are read.
        """
        info = self._slice_info_(window) or {}
        n = info.get("tablets", 1)
        data = window.slice_pick.get("data")
        rows0 = info.get("rows0", {}).get(data[0]) if data else None
        tf = window.slice_pick.get("tablets")
        count = max(1, round(n * tf)) if tf is not None else min(n, AUTO_TABLETS)
        rf = window.slice_pick.get("rows")
        per = None if rf is not None else max(1, -(-AUTO_ROWS // count))
        expect = (round(rows0 * count * rf) if rf is not None else min(rows0, per) * count) if rows0 else None
        return count, rf if rf is not None else 1.0, per, expect

    def _fraction_items_(self, window, which):
        info = self._slice_info_(window) or {}
        n = info.get("tablets", 1)
        items = []
        for f in (ROW_FRACTIONS if which == "rows" else TABLET_FRACTIONS):
            name = "auto" if f is None else f"{f:.0%}" if f >= 0.01 else f"{f:.1%}"
            if which == "tablets":
                count = min(n, AUTO_TABLETS) if f is None else max(1, round(n * f))
                name += f"   {count:,} of {n:,}"
            items.append((name, f))
        return items

    def _pick_slice_(self, window, which, value):
        window.slice_pick[which] = value
        m = window.slice_menus[which]
        if which in ("data", "labels"):
            m.label = f"{which}: {'/'.join((value[0], value[1], *value[2]))}" if value is not None else self.MENU_LABELS[which]
        elif which == "workers":
            m.label = f"workers: {value}"
        else:
            m.label = f"{which}: auto" if value is None else f"{which}: {value:.0%}" if value >= 0.01 else f"{which}: {value:.1%}"

    def _open_slice_disk_(self, window):
        """Sample the slice columns picked in the pinned worker, lay the sample out with hyperbolic UMAP, and show it on a disk over *window*."""

        row, pick = window.row, dict(window.slice_pick)
        data, labels, workers = pick["data"], pick["labels"], pick["workers"]
        info = self._slice_info_(window) or {}
        n = info.get("tablets", 1)
        count, fraction, per, expect = self._plan_(window)
        tablets = pick_tablets(n, count / n) if n > 1 else None
        named = lambda pick: "/".join((pick[0], pick[1], *pick[2]))  # noqa: E731
        title = f"{self._relative_(row, str(row.get('anchorkeypath', '')))} · {named(data)}" + (f" by {named(labels)}" if labels else "")
        each = f"{per:,} rows of each" if per else f"{fraction:.1%} of each"
        where = f"{count:,} of {n:,} tablets, {each}" if n > 1 else (f"{per:,} rows" if per else f"{fraction:.1%} of the rows")
        about = f"≈ {expect:,} rows -- " if expect else ""
        disk = DiskViewer(title, note=f"reading {about}{where} -- on {workers} workers …")
        self.push_viewer(disk)

        def work():
            try:
                X, L, rows, errors = slice_sample(row, data, labels, fraction, tablets=tablets, workers=workers,
                                                  python=self.remote_python, per_tablet=per)
                disk.set_note(f"laying out {len(X):,} points with hyperbolic UMAP …")
                positions = layout.compute(X, seed=0)
            except Exception as e:
                disk.set_note(f"could not: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
                raise
            tips = [" · ".join(p for p in ((L[i] if L else None), f"tablet {t:,} row {r:,}" if n > 1 else f"row {r:,}") if p)
                    for i, (t, r) in enumerate(rows)]
            if errors:
                self.status = f"{len(errors)} tablets could not be read: {errors[0]}"
            return positions, L, tips

        self.run_async(work, lambda result: disk.set_points(*result))

    def _output_button_(self, viewer):
        """The `output` button of a journal entry's window: shown while the entry it shows -- `viewer.row` -- had its output captured."""
        return Button("output", lambda: self._open_output_(viewer.row), visible=lambda: has_output(getattr(viewer, "row", None)))

    def _rerun_buttons_(self, viewer):
        """The `quote` and `cite` buttons of a journal entry's window: shown while the entry it shows recorded its quote."""
        shown = lambda: has_quote(getattr(viewer, "row", None))
        return [Button(how, lambda how=how: self._open_rerun_(viewer.row, how), visible=shown) for how in ("quote", "cite")]

    def _open_rerun_(self, row, how):
        """Open the bash line that runs the entry *row*'s quote again -- *how*, "quote" or "cite", it prints -- over the window it was asked from, to copy.

        Its title is a menu switching between the two; beside it, a checkbox
        pins the line to the entry's revision, `--revision=`: off at first.
        """
        revision = None if _is_blank_(row.get("revision")) else str(row["revision"])
        state = {"how": how, "pinned": False, "quote": None}

        def show():
            title.label = f"{state['how']} · {when(row.get('datetime', ''), seconds=True)} · Cmd+C: copy the line"
            pin.label = f"[{'x' if state['pinned'] else ' '}]  --revision={':'.join(s[:8] for s in revision.split(':'))}" if revision else ""
            if state["quote"] is not None:
                window.set_text(rerun_line(state["quote"], cite=state["how"] == "cite", revision=revision if state["pinned"] else None))

        def pick(value):
            state["how"] = value
            show()

        def toggle():
            state["pinned"] = not state["pinned"]
            show()

        def read(quote):
            state["quote"] = quote
            show()

        title = Dropdown(how, [("quote: makes the datablock again, and prints it", "quote"), ("cite: prints its cite", "cite")], pick,
                         value=how)
        pin = Button("", toggle, visible=lambda: revision is not None)
        window = TextViewer(how, "reading the quote …", menus=[title, pin])
        show()
        self.push_viewer(window)
        self.run_async(lambda: quote_text(row), read, failed=lambda line: window.set_text(f"could not read the quote:\n\n{line}"))

    def _open_output_(self, row, cut=True):
        """Open the captured output of the entry *row* in a window over the one it was asked from, read off the UI thread.

        Its end only, OUTPUT_LIMIT, under a line that opens it again, all of it -- without *cut*.
        """
        window = TextViewer(f"output · {when(row.get('datetime', ''), seconds=True)} · {str(row.get('log')).rsplit('/', 1)[-1]}", "reading the captured output …")
        if cut:
            window.link = lambda line: (lambda: self._open_output_(row, cut=False)) if all_of_it(line) else None
        self.push_viewer(window)
        self.run_async(lambda: output_text(row, OUTPUT_LIMIT if cut else None), window.set_text,
                       failed=lambda line: window.set_text(f"could not read the captured output:\n\n{line}"))

    def _entry_diff_button_(self, viewer):
        """A pipeline window's `diff entry datablocks`: how its constructed entry datablocks differ, each picked in or out; shown for two or more."""

        def open_():
            row = viewer.row
            paths = [p for _, p in self._entrypoints_(row) or []]
            self.status = f"reading the newest entries of {len(paths)} entry datablocks …"
            self.run_async(lambda: entrypoint_rows(paths, row, self.n_workers),
                           lambda df: self._open_diff_(row, df, among=f"{len(df)} entry datablocks of {tail(row.get('tag', ''))}"))

        return Button("diff entry datablocks", open_, visible=lambda: bool(getattr(viewer, "row", None)) and len(self._entrypoints_(viewer.row) or []) >= 2)

    def _diff_selected_(self, rows):
        """How the points of *rows*, selected, differ: pipelines by the pipeline journal, an anchor's datablocks by their newest entries."""
        paths = [str(r.get("anchorkeypath", "")) for r in rows]
        if self.anchor is None:
            if self.journal is None:
                self.status = "the pipeline journal is still being read: ask again in a moment"
                return
            found = self.journal[self.journal["anchorkeypath"].astype(str).isin(paths)]
            self._open_diff_(rows[0], found, among=f"{len(rows)} pipelines")
            return
        self.status = f"reading the newest entries of {len(paths)} datablocks …"
        self.run_async(lambda: entrypoint_rows(paths, rows[0], self.n_workers),
                       lambda df: self._open_diff_(rows[0], df, among=f"{len(df)} datablocks"))

    def _selected_entrypoints_(self, rows):
        """The constructed entry datablocks of the pipelines *rows*, `{path: the row of the first pipeline it is of}`; None while they are read."""
        if self.constructed is None:
            return None
        return {p: row for row in reversed(rows) for _, p in self._entrypoints_(row)}

    def _diff_selected_entrypoints_(self, rows):
        """How the constructed entry datablocks of the pipelines *rows*, selected, differ, all together: as `_entry_diff_button_` compares one pipeline's."""
        paths = self._selected_entrypoints_(rows)
        if paths is None:
            self.status = "which entry datablocks are constructed is still being read: ask again in a moment"
            return
        if len(paths) < 2:
            self.status = f"nothing to compare: these {len(rows)} pipelines have {len(paths)} constructed entry datablock{'' if len(paths) == 1 else 's'}"
            return
        lakes = {}  # {(datalake, host): (a row read from there, the paths in it)}
        for p, row in paths.items():
            lakes.setdefault((recorded_lake(row), _where_(row)), (row, []))[1].append(p)
        self.status = f"reading the newest entries of {len(paths)} entry datablocks …"
        self.run_async(lambda: pd.concat([entrypoint_rows(ps, row, self.n_workers) for row, ps in lakes.values()], ignore_index=True),
                       lambda df: self._open_diff_(rows[0], df, among=f"{len(df)} entry datablocks of {len(rows)} pipelines"))

    def _pipeline_diff_menu_(self, viewer):
        """A pipeline window's `diff` menu: its pipeline against another hash of its anchor, or several at once."""
        return Dropdown(
            "diff",
            lambda: self._diff_items_(self.journal, viewer.row),
            lambda h: self._open_diff_(viewer.row, self.journal, None if h == DIFF_SEVERAL else h),
            empty="no other hash of the pipeline in the journal",
            visible=lambda: bool(getattr(viewer, "row", None)) and self.journal is not None,
        )

    def _datablock_diff_menu_(self, window):
        """A datablock window's `diff` menu: its datablock against another hash of its anchor, read from the anchor's build journal."""
        return Dropdown(
            "diff",
            lambda: self._diff_items_(self._anchor_journal_(window.row), window.row),
            lambda h: self._open_diff_(window.row, self._anchor_journal_(window.row), None if h == DIFF_SEVERAL else h),
            empty="no other hash of the anchor in its journal",
            visible=lambda: bool(window.row) and not _is_blank_(window.row.get("anchor")),
        )

    def _diff_items_(self, journal, row):
        """The second hashes *row*'s can be compared with, as dropdown items: its tag's first, then its anchor's, newest first; then several at once. None while *journal* is read."""
        if journal is None:
            return None
        own = str(row.get("hash", ""))
        tagged = diff_hashes(journal, row, tag_only=True)
        every = diff_hashes(journal, row, tag_only=False)
        others = [h for h in tagged if h != own] + [h for h in every if h != own and h not in tagged]
        if not others:
            return []
        return [(diff_label(h, every[h]), h) for h in others] + [("several, picked from the anchor's hashes …", DIFF_SEVERAL)]

    def _anchor_journal_(self, row):
        """The build journal of the datablock *row*'s anchor, every entry, newest first; None while read, the first time asked."""
        lake, home, anchor = recorded_lake(row), str(row.get("journal_entry_path", "")), str(row.get("anchor", ""))
        key = (lake, home, anchor)
        if key not in self.anchor_journals:
            self.anchor_journals[key] = None

            def read():
                try:
                    dbx = _dbx_()
                    df = dbx.BuildJournal.read(anchor, datalake=rebase(lake, home), n_workers=self.n_workers, index=None)
                    return pd.DataFrame(df).reset_index(drop=True)
                except Exception:
                    self.anchor_journals[key] = pd.DataFrame()  # not read: no hashes, the error in the status line
                    raise

            self.run_async(read, lambda df: self.anchor_journals.__setitem__(key, df))
        return self.anchor_journals[key]

    def _open_diff_(self, row, journal, against=None, among=None):
        """Open how *row*'s hash differs from others of *journal* -- `diff_frame` over its rows -- over the window it was asked from.

        *against*, a second hash, starts it with those two picked, across the
        anchor; without one, every hash of *row*'s tag is. *among*, a name
        for them, compares every hash *journal* has instead, whatever its
        anchor -- a pipeline's entry datablocks -- all picked. Its header: the
        mode, as its title; a selector keeping to *row*'s tag or taking its
        whole anchor (not with *among*); a toggle for every field, not only
        those that differ; and the hashes, each toggled in or out. The diff is
        worked out off the UI thread, and again on every change; a result
        overtaken by a later change is dropped. A hash where the diff names
        it -- a row's first column, the tree's heading, the list's legend --
        is a link to that datablock's own window (`diff_links`).
        """
        shown = str(row.get("hash", "")) if among is None else None
        state = {"mode": "signature", "layout": "table", "tag_only": against is None and among is None, "off": set(),
                 "differing": True, "asked": 0}

        def candidates(tag_only):
            return diff_hashes(journal, row if among is None else None, tag_only)

        if against is not None:
            state["off"] = set(candidates(False)) - {shown, str(against)}

        def chosen():
            return {h: r for h, r in candidates(state["tag_only"]).items() if h not in state["off"]}

        def hash_items():
            hashes = candidates(state["tag_only"])
            return [("all", "all"), ("none", "none")] + [
                (f"[{' ' if h in state['off'] else 'x'}] {diff_label(h, r, shown)}", h) for h, r in hashes.items()]

        def show():
            hashes = chosen()
            every = candidates(state["tag_only"])
            mode.label = f"diff · {state['mode']}"
            layout.label = f"layout · {state['layout']}"
            scope.label = f"[{'x' if state['tag_only'] else ' '}]  tag {tail(row.get('tag', ''))} only"
            fields.label = f"[{'x' if state['differing'] else ' '}]  only the fields that differ"
            picks.label = f"hashes · {len(hashes)} of {len(every)}"
            state["asked"] += 1
            asked = state["asked"]
            window.link_spans = lambda line: ()  # until the diff it is over is shown
            if len(hashes) < 2:
                window.set_text(f"pick at least two hashes to compare: {len(hashes)} picked of {len(every)}")
                return
            window.set_text(f"comparing {len(hashes)} hashes …")
            legend = {h: diff_label(h, r, shown) for h, r in hashes.items()}
            stamps = {h: f"{h[:8]}{' *' if h == shown else '  '} {when(r.get('datetime', ''), seconds=True)}"
                      for h, r in hashes.items()}

            def open_hash(h):
                """A click on a hash of the diff: its datablock's window, over the diff."""
                entry = hashes.get(h) or {}
                path = str(entry.get("anchorkeypath", ""))
                if not path:
                    self.status = f"{str(h)[:8]}: its entry records no path to the datablock"
                    return
                self._open_entrypoint_(entry, path)

            rows = journal[journal["hash"].astype(str).isin(list(hashes))]
            diff = lambda: diff_frame(rows, list(hashes), state["mode"], differing=state["differing"])

            def then(frame):
                if asked == state["asked"]:
                    if state["layout"] in ("table", "tree"):
                        lay = diff_table if state["layout"] == "table" else diff_tree
                        text, window.freeze = lay(frame, stamps, state["mode"], differing=state["differing"])
                        window.wrap = False
                    else:
                        text, window.wrap = diff_text(frame, legend, state["mode"]), True
                    window.set_text(text)
                    spans = diff_links(text, hashes)
                    window.link_spans = lambda line: [(a, b, (lambda h=h: open_hash(h))) for a, b, h in spans.get(line, ())]

            def failed(line):
                if asked == state["asked"]:
                    window.set_text(f"could not compare them:\n\n{line}")

            self.run_async(diff, then, failed=failed)

        def pick_mode(value):
            state["mode"] = value
            show()

        def pick_layout(value):
            state["layout"] = value
            show()

        def toggle_tag():
            state["tag_only"] = not state["tag_only"]
            show()

        def toggle_fields():
            state["differing"] = not state["differing"]
            show()

        def toggle(h):
            every = set(candidates(state["tag_only"]))
            state["off"] = (set() if h == "all" else every if h == "none"
                            else state["off"] ^ {h})
            show()

        mode = Dropdown("diff", [(said, m) for m, said in DIFF_MODES], pick_mode, value="signature")
        layout = Dropdown("layout", [(f"{name}: {DIFF_LAYOUTS[name]}", name) for name in DIFF_LAYOUTS], pick_layout,
                          value="table")
        scope = Button("", toggle_tag, visible=lambda: among is None)
        fields = Button("", toggle_fields)
        picks = Dropdown("hashes", hash_items, toggle, keep_open=True)
        window = TextViewer("diff" if among is None else f"diff · {among}", "",
                            menus=[mode, layout, scope, fields, picks])
        self.push_viewer(window)
        show()

    def _anchor_datablocks_(self, row):
        """The anchor's datablocks -- the points -- as dropdown items, newest first."""
        if self.snap is None:
            return []
        lake = recorded_lake(row)
        out = []
        for p in self.snap.points:
            r = p.get("row", {})
            path = str(r.get("anchorkeypath", ""))
            if path:
                shown = path[len(lake) :].lstrip("/") if lake and path.startswith(lake) else path
                out.append((f"{shown}   {when(r.get('datetime', ''), seconds=True)}", path))
        return out

    def _datablock_context_(self, i, row, pos):
        """Right click on a datablock: the datablocks journaled under its session, at the mouse; picking one opens its window."""

        if _is_blank_(row.get("session")):
            # Every entry has recorded its session since then, with dbx.exec or without: the process's own.
            self.status = "no session: the entry was written before dbx recorded sessions, on 2026-09-29"
            return
        held = SimpleNamespace(row=row)

        def opened(path):
            self.viewers = []
            self._open_entrypoint_(row, path, self.title_color(i))

        self.open_popup(lambda: self._session_datablocks_(held, row), opened, pos, empty="none indexed: built outside dbx.exec, before such sessions were",
                        **self._copies_anchorkey_(row))

    def _copies_anchorkey_(self, row):
        """A datablock menu's Dropdown kwargs: right-click copies an item's anchorkey -- its path less *row*'s lake -- for a journal filter."""
        return dict(copy=lambda path: self._relative_(row, path), copy_hint="right-click: copy anchorkey")

    @staticmethod
    def _relative_(row, path):
        lake = recorded_lake(row)
        return path[len(lake) :].lstrip("/") if lake and path.startswith(lake) else path

