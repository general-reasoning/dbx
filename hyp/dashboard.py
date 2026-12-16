"""A job dashboard -- `hyp --journal --dashboard [PATH]` -- its hashes and dbx sessions links into the journals.

The dashboard is a markdown a project keeps of its cluster jobs (sctx's
`dbx/DASHBOARD.md`). Its top is an HTML comment, YAML inside:

    <!-- dbx-dashboard: 2
    datalake: <the datalake every hash lives in>
    datalakes:
      lambda: <a cluster's own datalake, a job there builds in>
    anchor_prefix: <the package of Shipments' bare datablock classes>
    -->

A location -- the dashboard's own, `DBX_DASHBOARD`, or a datalake of its
header -- may carry its storage options after a `|`: `ssh://host/path|key=val;key=val`
(`split_location`); quote it in a shell.

Its tables are found by their header rows, their columns by name, any others
ignored. A job table -- `| cluster | job | agent | entrypoint | dbx hash |
dbx session | ... |` -- has its pipeline's hash's first eight characters in
backticks (the pipeline journal holds every pipeline: the hash finds it) and those of the dbx session the job was
submitted in, two of them, ` / ` between, for twin jobs; `--` for none. The
Shipments table -- `| direction | datablocks | dbx hash | what | size | dbx
session | ... |` -- has its datablocks' bare classes, comma-separated, and
their hashes in backticks, in the same order. A row's last cell may end in a
comment per job -- twins two -- `<!-- dbx: lake=<home|a datalakes key> hash=<full hash>
session=<full DBX_SESSION> -->`: where it lives, and the full values its
cells cut. It is hidden from the text shown, unless asked for.
"""

import re

import yaml

VERSION = 2
HEADER = re.compile(r"\A\s*<!--\s*dbx-dashboard:\s*(\d+)\s*\n(.*?)-->", re.S)
ROW_COMMENT = re.compile(r"\s*<!--\s*dbx:(.*?)-->")
HOME = "home"
BACKTICKED = re.compile(r"`([^`]*)`")
HEX = re.compile(r"^[0-9a-f]{8,}$")


def split_location(location, defaults=None):
    """*location*, `url|key=val;key=val`, as `(url, options)`: its own options over *defaults*, key by key (`dbx.location_options`)."""
    from dbx.databits import location_options

    return location_options(str(location), dict(defaults or {}))


def read(location):
    """The dashboard at *location* -- a path, or an fsspec url, `|options` and all -- as text."""
    import fsspec
    from dbx.databits import parse_storage_options
    from dbx import env

    url, options = split_location(location, parse_storage_options(env.DBX_STORAGE_OPTIONS))
    with fsspec.open(url, "r", **options) as f:
        return f.read()


def home_datalake(location, text):
    """The header's `datalake` of the dashboard *text* at *location*, as a `DBX_DATALAKE` readable here; None without one.

    A path is on the dashboard's own host: put under its url's `protocol://host`,
    with its `|options` where it has none of its own.
    """
    head = header(text)
    if not head or not head["datalake"]:
        return None
    lake, own = str(head["datalake"]), "|" in str(head["datalake"])
    url, _ = split_location(str(location))
    m = re.match(r"^([a-z0-9+]+://[^/]+)/", url)
    if m and lake.startswith("/"):
        lake = m[1] + lake
        if not own and (rest := str(location)[len(url):]):
            lake += rest
    return lake


def header(text):
    """The dashboard's header, `{version, datalake, datalakes, anchor_prefix}`, or None for a markdown that is no dashboard."""
    m = HEADER.match(text)
    if not m:
        return None
    said = yaml.safe_load(m[2]) or {}
    return {"version": int(m[1]), "datalake": said.get("datalake"), "datalakes": dict(said.get("datalakes") or {}),
            "anchor_prefix": said.get("anchor_prefix") or ""}


def row_comments(line):
    """The `<!-- dbx: key=value ... -->` comments of a table row, one per job -- twins two -- each a dict; `--` values left out."""
    return [{k: v for k, v in (kv.split("=", 1) for kv in m[1].split() if "=" in kv) if v != "--"}
            for m in ROW_COMMENT.finditer(line)]


def cells(line):
    """A table row's cells, each `(first column of its text stripped, past the cell, that text)`, in the line's own columns."""
    bars = [i for i, c in enumerate(line) if c == "|" and (i == 0 or line[i - 1] != "\\")]
    out = []
    for a, b in zip(bars, bars[1:]):
        raw = line[a + 1:b]
        out.append((a + 1 + len(raw) - len(raw.lstrip()), b, raw.strip()))
    return out


def _full_(prefix, full):
    """*full*, where it is what *prefix* cuts; else *prefix*."""
    return full if full and full.startswith(prefix) else prefix


def lake_of(head, name):
    """The datalake *name* -- `home`, or a key of the header's `datalakes`, any case -- names; None for one it does not."""
    if not name or name.lower() == HOME:
        return head["datalake"]
    return {k.lower(): v for k, v in head["datalakes"].items()}.get(name.lower())


def _ticked_(text, start):
    """The backticked words of a cell's *text*, each `(first column, past the last, word)`, its columns from *start*."""
    return [(start + m.start(1), start + m.end(1), m[1].strip()) for m in BACKTICKED.finditer(text)]


def links(text):
    """What the dashboard *text* links, line by line: `(header, shown, {line shown: [(first, past, link)]})`.

    *shown* is the text as shown: every row's comment cut out. A link is
    `("pipeline", hash, lake)`, `("datablock", anchor, hash, lake)` or `("session", session, lake)`, its
    hash or session the comment's full one where that is what the cell cuts.
    None for *header* -- and no links -- for a markdown that is no dashboard,
    or of a version this reads not.
    """
    head = header(text)
    shown_lines, out = [], {}
    columns = None  # the table's header: {name: index}, while in a table hyp reads
    for line in text.split("\n"):
        said = row_comments(line)
        line = ROW_COMMENT.sub("", line)
        shown_lines.append(line)
        if head is None or head["version"] != VERSION:
            continue
        if not line.lstrip().startswith("|"):
            columns = None
            continue
        row = cells(line)
        names = [c[2] for c in row]
        if columns is None:
            if "dbx hash" in names and ("entrypoint" in names or "datablocks" in names):
                columns = {n: i for i, n in enumerate(names)}
            continue
        if all(set(n) <= set(":- ") for n in names):  # the |---|---| under the header
            continue
        spans = _row_links_(head, columns, row, said)
        if spans:
            out.setdefault(line, []).extend(spans)
    return head, "\n".join(shown_lines), out


def _row_links_(head, columns, row, said):
    """The links of one row of a table hyp reads: its datablocks, and its dbx sessions.

    *said* is the row's comments, one per job: twins -- `Crusoe + Lambda`,
    their sessions `a` / `b` -- the n-th session's the n-th, each its own lake.
    """

    def cell(name):
        i = columns.get(name)
        return row[i] if i is not None and i < len(row) else None

    clusters = [c.strip() for c in re.split(r"[/+]", (cell("cluster") or (0, 0, ""))[2])]

    def lake(n):
        """The datalake of the row's *n*-th job: its comment's, else its cluster's, else home."""
        mine = said[n] if n < len(said) else {}
        if mine.get("lake"):
            return lake_of(head, mine["lake"]) or head["datalake"]
        cluster = clusters[n] if n < len(clusters) else clusters[0] if len(clusters) == 1 else HOME
        return lake_of(head, cluster) or head["datalake"]

    def full(prefix, key):
        return next((c[key] for c in said if c.get(key, "").startswith(prefix)), prefix)

    out = []
    # A job table's dbx hash is its pipeline's; Shipments' are its datablocks', the n-th of the n-th class in `datablocks`.
    shipped = "entrypoint" not in columns and (got := cell("datablocks")) is not None
    classes = [c.strip() for c in got[2].split(",")] if shipped else []
    if got := cell("dbx hash"):
        hashes = [t for t in _ticked_(got[2], got[0]) if HEX.match(t[2])]
        for n, (a, b, h) in enumerate(hashes):
            if not shipped:
                out.append((a, b, ("pipeline", full(h, "hash"), lake(0))))
            elif n < len(classes) and classes[n] not in ("", "--"):
                out.append((a, b, ("datablock", head["anchor_prefix"] + classes[n], full(h, "hash"), lake(0))))
    if got := cell("dbx session"):
        ticked = [t for t in _ticked_(got[2], got[0]) if HEX.match(t[2])]
        for n, (a, b, s) in enumerate(ticked):
            out.append((a, b, ("session", full(s, "session"), lake(n))))
    return sorted(out, key=lambda s: s[0])
