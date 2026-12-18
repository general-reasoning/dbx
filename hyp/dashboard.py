"""A job dashboard -- `hyp --journal --dashboard [PATH]` -- its hashes and dbx sessions links into the journals.

The dashboard is a markdown a project keeps of its cluster jobs (sctx's
`dbx/DASHBOARD.md`). Its top is an HTML comment, YAML inside:

    <!-- dbx-dashboard: 4
    datalake: <the datalake every hash lives in>
    datalakes:
      lambda: <a cluster's own datalake, a job there builds in>
    anchor_prefix: <the package of Shipments' bare datablock classes>
    -->

A location -- the dashboard's own, `DBX_DASHBOARD`, or a datalake of its
header -- may carry its storage options after a `|`: `ssh://host/path|key=val;key=val`
(`split_location`); quote it in a shell.

Its tables are found by their header rows, their columns by name, any others
ignored. A job table -- `| cluster | job | agent | entrypoint | pipeline hash |
entrypoint hash | dbx session | ... |` -- has, in backticks, the first eight characters of its pipeline's hash (the
pipeline journal holds every pipeline: the hash finds it), of its pipeline's entry datablock's (found by the
pipeline journal's entrypaths, then in its anchor's build journal), and of the dbx session the job was submitted
in, two of them, ` / ` between, for twin jobs; `--` for none. The Shipments table -- `| direction | datablocks |
datablock hash | what | size | dbx session | ... |` -- has its datablocks' bare classes, comma-separated, and
their hashes in backticks, in the same order. A row's last cell may end in a comment per job -- twins two --
`<!-- dbx: lake=<home|a datalakes key> hash=<full pipeline hash> entrypoint=<full entry datablock hash>
session=<full DBX_SESSION> -->` -- a Shipments row's `datablock=<full datablock hash>` -- where it lives, and the full
values its cells cut. It is hidden from the text shown, unless asked for. Format 4, since 2026-12-18: format 2's one
`dbx hash` column is `pipeline hash` in a job table and `datablock hash` in Shipments; a job table's entry datablock
is its `entrypoint hash` (format 3 called it `datablock hash`, its comment's `datablock=`).
"""

import re

import yaml

VERSION = 4
HEADER = re.compile(r"\A\s*<!--\s*dbx-dashboard:\s*(\d+)\s*\n(.*?)-->", re.S)
ROW_COMMENT = re.compile(r"\s*<!--\s*dbx:(.*?)-->")
HOME = "home"
BACKTICKED = re.compile(r"`([^`]*)`")
HEX = re.compile(r"^[0-9a-f]{8,}$")
COMMENT = re.compile(r"^[ \t]*<!--.*?-->", re.S | re.M)  # one that begins its line: not one quoted in the text
PIPELINE_HASH, ENTRYPOINT_HASH, DATABLOCK_HASH = "pipeline hash", "entrypoint hash", "datablock hash"
COLUMNS = {PIPELINE_HASH, ENTRYPOINT_HASH, DATABLOCK_HASH, "datablocks"}  # the titles of a table's columns of hashes: links to them all
LINK = "hyp:"  # what a link's href in `markdown` begins with, its index after it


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
            if ("entrypoint" in names and (PIPELINE_HASH in names or ENTRYPOINT_HASH in names)) or (DATABLOCK_HASH in names and "datablocks" in names):
                columns = {n: i for i, n in enumerate(names)}
            continue
        if all(set(n) <= set(":- ") for n in names):  # the |---|---| under the header
            continue
        spans = _row_links_(head, columns, row, said)
        if spans:
            out.setdefault(line, []).extend(spans)
    return head, "\n".join(shown_lines), out


def jobs(text):
    """Where each hash of the dashboard's job tables is in them: `{its first eight characters: ["Running: Crusoe 8717f", ...]}`, a row each."""
    head = header(text)
    out, section, columns = {}, "", None
    if head is None or head["version"] != VERSION:
        return out
    for line in text.split("\n"):
        if line.startswith("#"):
            section = line.lstrip("#").strip()
        if not line.lstrip().startswith("|"):
            columns = None
            continue
        row = [c[2] for c in cells(ROW_COMMENT.sub("", line))]
        if columns is None:
            columns = {n: i for i, n in enumerate(row)}
            continue
        hashed = [c for c in (PIPELINE_HASH, ENTRYPOINT_HASH) if c in columns]
        if not hashed or not {"entrypoint", "cluster"} <= set(columns) or len(row) <= max(columns["cluster"], *(columns[c] for c in hashed)):
            continue
        job = row[columns["job"]].replace("`", "") if "job" in columns else ""
        for h in (h for c in hashed for h in BACKTICKED.findall(row[columns[c]])):
            if HEX.match(h):
                out.setdefault(h[:8], []).append(f"{section}: {row[columns['cluster']]} {'' if job == '--' else job}".rstrip())
    return out


def markdown(text, comments=False):
    """The dashboard *text* as a markdown to render, `(header, markdown, [link])`: a link of `links` is one there, its href `hyp:<index>`.

    A table's `pipeline hash`, `entrypoint hash`, `datablock hash` and `datablocks` titles link too, each to `("column", name, [its table's datablock or pipeline links])`.
    Its HTML comments are cut, the header among them; with *comments* they stay, each row's in its last cell.
    """
    head, _, spans = links(text)
    body, targets, out = text if comments else HEADER.sub("", text), [], []
    table = None  # (the line of a table's titles, in out, [its datablock or pipeline links]) while in a table hyp reads

    def titled():
        at, found = table
        line = out[at]
        for a, b, name in reversed(cells(line)):
            if name in COLUMNS and found:
                targets.append(("column", name, found))
                line = f"{line[:a]}[{name}]({LINK}{len(targets) - 1}){line[a + len(name):]}"
        out[at] = line

    for line in body.split("\n"):
        # A row's comments end its last cell, past every link: the columns of the line without them are the line's own.
        found = spans.get(ROW_COMMENT.sub("", line), ())
        if not line.lstrip().startswith("|"):
            if table is not None:
                titled()
            table = None
        elif table is None and head is not None and COLUMNS & {c[2] for c in cells(line)}:
            table = (len(out), [])
        elif table is not None:
            table[1].extend(k for _, _, k in found if k[0] != "session")
        if not comments and line.lstrip().startswith("|"):
            line = ROW_COMMENT.sub("", line)
        out.append(_linked_(line, found, targets) if found else line)
    if table is not None:
        titled()
    body = "\n".join(out)
    return head, body if comments else COMMENT.sub("", body), targets


def _linked_(line, spans, targets):
    """*line* with each of *spans* -- what is within a pair of backticks, all of it -- a markdown link, its target appended to *targets*."""
    out, at = [], 0
    for (a, b), link in sorted({(a, b): k for a, b, k in spans}.items()):  # rows alike word for word have their links found once each
        out += [line[at:a - 1], f"[`{line[a:b].strip()}`]({LINK}{len(targets)})"]
        targets.append(link)
        at = b + 1
    return "".join([*out, line[at:]])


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
    # A job table's pipeline hash is its pipeline's, and its entrypoint hash that pipeline's entry datablock's -- its anchor
    # None, found by the pipeline journal; Shipments' datablock hashes are its datablocks', the n-th of the n-th class.
    shipped = "entrypoint" not in columns and (got := cell("datablocks")) is not None
    classes = [c.strip() for c in got[2].split(",")] if shipped else []
    if got := cell(PIPELINE_HASH):
        for a, b, h in (t for t in _ticked_(got[2], got[0]) if HEX.match(t[2])):
            out.append((a, b, ("pipeline", full(h, "hash"), lake(0))))
    if not shipped and (got := cell(ENTRYPOINT_HASH)):
        for a, b, h in (t for t in _ticked_(got[2], got[0]) if HEX.match(t[2])):
            out.append((a, b, ("datablock", None, full(h, "entrypoint"), lake(0))))
    if shipped and (got := cell(DATABLOCK_HASH)):
        hashes = [t for t in _ticked_(got[2], got[0]) if HEX.match(t[2])]
        for n, (a, b, h) in enumerate(hashes):
            if n < len(classes) and classes[n] not in ("", "--"):
                out.append((a, b, ("datablock", head["anchor_prefix"] + classes[n], full(h, "datablock"), lake(0))))
    if got := cell("dbx session"):
        ticked = [t for t in _ticked_(got[2], got[0]) if HEX.match(t[2])]
        for n, (a, b, s) in enumerate(ticked):
            out.append((a, b, ("session", full(s, "session"), lake(n))))
    return sorted(out, key=lambda s: s[0])
