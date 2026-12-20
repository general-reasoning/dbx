"""A datablock's topics viewed by their declared schemas, as a document -- so far its DATADICTs: their keys laid out as tables, their arrays as plots.

`datadicts` finds every `DATADICT` a journal entry's TOPICS declares -- a topic of its own, or a file in a
`DATADIR` -- at the path the entry recorded. A file or subdir named by a pattern (`'{recording}.npz'`) is every
file there that matches it, once the directory is listed: `document` lists it, the dropdown keeps the pattern. `document` reads each file (`.yaml`, `.yml`, `.json` or `.npz`) and
lays it out by what it holds, its keys in the order the schema declares them:

- scalars, short lists of them, and dicts of them, however nested, as a table of `key` and `value`, a nested key
  dotted (`val.first.loss`); a dict too large for that, as its yaml;
- a list of dicts as a table, a column per key, in the order they first appear;
- a 1-D numeric array -- or a list of more than `PLOT_MIN` numbers -- as a line plot, against `<prefix>_step` when the
  file has one of its length (`train_loss` against `train_step`), else against its index;
- a 2-D numeric array as a line per column against its prefix's step, each labelled by the 1-D string array of as
  many entries (`val_accuracy_by_question` by `questions`); past `LINES_MAX` columns, as a heatmap.

Inferred from the names and shapes, never declared: a hint in a DATADICT's schema would be in its datablock's hash.
The plots are rendered by matplotlib, off the UI thread, at twice the size they are drawn.
"""
import io
import json
import posixpath
import re
import string

import numpy as np
import yaml

# A list of more numbers than this is plotted, not tabled.
PLOT_MIN = 16
# A dict of more leaves than this is shown as its yaml, not tabled.
LEAVES_MAX = 80
# A 2-D array of more columns than this is a heatmap, not lines.
LINES_MAX = 24
# A pattern's files laid out at most; past them, how many more is said.
FILES_MAX = 50
# A DATAFRAME's rows laid out a page at a time, and a cell cut past this many characters.
ROWS_PER_PAGE = 50
CELL_MAX = 80
# The plots' colors: the document window's.
_BG_, _FG_, _GRID_ = "#181c24", "#cdd4e1", "#3c4454"


def datadicts(entry, fs=None):
    """`[(name, path, marker)]`: every DATADICT *entry*'s TOPICS declare, named `topic` or `topic/file`, at its recorded path.

    A file or subdir named by a pattern is, with *fs*, each one in its directory that matches it, named by its own
    name; without, the pattern itself, its path the pattern's.
    """
    from dbx.datablocks import DATADICT  # dbx, as hyp imports it: when a datablock is read

    return _declared_(entry, DATADICT, fs)


def dataframes(entry, fs=None):
    """`[(name, path, marker)]`: every DATAFRAME *entry*'s TOPICS declare, as `datadicts` finds the DATADICTs."""
    from dbx.datablocks import DATAFRAME

    return _declared_(entry, DATAFRAME, fs)


def _declared_(entry, kind, fs=None):
    """`[(name, path, marker)]`: every marker of *kind* *entry*'s TOPICS declare -- see `datadicts`."""
    from dbx.datablocks import DATADIR, is_topicmarker

    pretty = entry.pretty
    found = []

    def walk(node, recorded, name):
        if is_topicmarker(node, kind):
            found.append((name, recorded, node))
        elif is_topicmarker(node, DATADIR) and isinstance(recorded, str):
            children(node.__dict__.get('subdirs') or (), recorded, name)
        elif isinstance(node, dict) and isinstance(recorded, dict):
            for key, child in node.items():
                walk(child, recorded.get(key), f"{name}/{key}" if name else key)

    def named(dirpath, pattern):
        """The names in *dirpath* *pattern* names: itself, a literal; else those on *fs* matching it."""
        if fs is None or not (matcher := pattern_re(pattern)):
            return [pattern]
        try:
            listed = fs.ls(dirpath, detail=False)
        except FileNotFoundError:
            return []
        return sorted(n for n in (posixpath.basename(p.rstrip("/")) for p in listed) if matcher.fullmatch(n))

    def children(subdirs, dirpath, name):
        for child in subdirs:
            if is_topicmarker(child, kind):
                for file in named(dirpath, child.filename):
                    found.append((f"{name}/{file}", posixpath.join(dirpath, file), child))
            elif isinstance(child, (dict, tuple)):
                pairs = child.items() if isinstance(child, dict) else [child] if len(child) == 2 and isinstance(child[0], str) else []
                for key, grandchildren in pairs:  # a subdirectory, as declared -- a dict -- or as DATADIR keeps it: (name, children)
                    for sub in named(dirpath, key):
                        children(grandchildren if isinstance(grandchildren, (list, tuple)) else (grandchildren,),
                                 posixpath.join(dirpath, sub), f"{name}/{sub}")

    walk(pretty.TOPICS, pretty.paths(), "")
    return found


def pattern_re(name):
    """The regex of the names a pattern -- `'{recording}.npz'` -- names, a placeholder any name without a `/`; None for a literal name."""
    parts = list(string.Formatter().parse(name))
    if all(field is None for _, field, _, _ in parts):
        return None
    return re.compile("".join(re.escape(text) + ("[^/]+" if field is not None else "") for text, field, _, _ in parts))


def read(fs, path):
    """The dict at *path* on *fs*: a yaml's or json's, or an npz's arrays."""
    if path.endswith(".npz"):
        with fs.open(path, "rb") as f:
            with np.load(io.BytesIO(f.read()), allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
    with fs.open(path, "r") as f:
        text = f.read()
    value = json.loads(text) if path.endswith(".json") else yaml.safe_load(text)
    return value if isinstance(value, dict) else {"value": value}


def document(entry, names=None):
    """`(markdown, images)`: *entry*'s DATADICTs -- those *names* names, or all -- laid out, for a `thinkview.MarkdownDoc`;
    `images` the plots, `{name: png}`."""
    fs = entry.pretty._fs_(entry)
    parts, images = [], {}
    # A name the dropdown gave is a pattern's, its files those the listing names under it.
    by_pattern = {f: p for (f, _, _), (p, _, _) in _patterned_(datadicts(entry, fs), datadicts(entry))}
    found = [d for d in datadicts(entry, fs) if names is None or d[0] in names or by_pattern.get(d[0]) in names]
    if not found:
        return "No DATADICT is declared in this datablock's TOPICS, or none of a pattern's files is there.", {}
    if len(found) > FILES_MAX:
        parts.append(f"*{len(found) - FILES_MAX} more files match; the first {FILES_MAX} are laid out.*")
        found = found[:FILES_MAX]
    for name, path, marker in found:
        parts.append(f"## {name}")
        if marker.__dict__.get('doc'):
            parts.append(f"*{_cell_(marker.doc)}*")
        try:
            data = read(fs, path)
        except Exception as e:  # missing, unreadable: said where it would be shown
            parts.append(f"Not read: `{type(e).__name__}: {e}`")
            continue
        parts += lay_out(data, list(marker.__dict__.get('schema') or {}), name, images)
    return "\n\n".join(parts), images


def read_rows(fs, path, offset, limit):
    """`(rows, total)`: rows *offset* to *offset* + *limit* of the table at *path* on *fs* -- a `.jsonl` a json object a line,
    a `.parquet`, a `.csv` -- as dicts, and how many it holds; the file is read no further than it must be, but for
    counting a jsonl's lines."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        with fs.open(path, "rb") as f:
            pf = pq.ParquetFile(f)
            total, rows, seen = pf.metadata.num_rows, [], 0
            for batch in pf.iter_batches(batch_size=max(limit, 1)):
                if seen + batch.num_rows > offset:
                    rows += batch.slice(max(0, offset - seen)).to_pylist()
                seen += batch.num_rows
                if len(rows) >= limit:
                    break
            return rows[:limit], total
    if path.endswith(".csv"):
        import pandas as pd

        with fs.open(path, "r") as f:
            frame = pd.read_csv(f)
        return frame.iloc[offset:offset + limit].to_dict("records"), len(frame)
    rows, total = [], 0
    with fs.open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            if offset <= total < offset + limit:
                rows.append(json.loads(line))
            total += 1
    return rows, total


def columns(schema, docs, prefix=()):
    """`[(dotted column, its key path)]` of a DATAFRAME's *schema*, in its order: a struct's keys flattened, `a.b`; a list,
    a map or a nullable of anything but a struct, one column. *docs* is the marker's `keydocs`, read for nothing here."""
    from dbx.datablocks import _Nullable_

    out = []
    for key, dtype in schema.items():
        path = (*prefix, key)
        inner = dtype.value if isinstance(dtype, _Nullable_) else dtype
        if isinstance(inner, dict) and inner:
            out += columns(inner, docs, path)
        else:
            out.append((".".join(path), path))
    return out


def table_document(entry, name, path, marker, page=0):
    """`(markdown, pages)`: page *page* of the DATAFRAME file at *path* -- *name*, as `dataframes` names it -- a column per
    declared column, in the schema's order, a struct's keys flattened (`scores.mean`), a list or map as its json, cut
    at `CELL_MAX`; a column the rows hold that is not declared, after them. Each documented column's doc above the
    table, and links to the pages before and after it, `page:<n>`."""
    fs = entry.pretty._fs_(entry)
    rows, total = read_rows(fs, path, page * ROWS_PER_PAGE, ROWS_PER_PAGE)
    pages = max(1, -(-total // ROWS_PER_PAGE))
    schema, docs = marker.__dict__.get('schema') or {}, marker.__dict__.get('keydocs') or {}
    cols = columns(schema, docs)
    cols += [(k, (k,)) for k in dict.fromkeys(k for r in rows for k in r) if k not in schema]
    parts = [f"## {name}"]
    if marker.__dict__.get('doc'):
        parts.append(f"*{_cell_(marker.doc)}*")
    a, b = page * ROWS_PER_PAGE + 1, min(total, (page + 1) * ROWS_PER_PAGE)
    nav = [f"rows {a:,}–{b:,} of {total:,}" if total else "no rows", f"page {page + 1} of {pages}"]
    nav += [f"[previous](page:{page - 1})"] * (page > 0) + [f"[next](page:{page + 1})"] * (page + 1 < pages)
    parts.append(" · ".join(nav))
    documented = [(c, docs[p]) for c, p in cols if p in docs]
    if documented:
        parts.append("\n".join(f"- `{c}`: {_cell_(d)}" for c, d in documented))
    if rows:
        head = "| " + " | ".join(_cell_(c) for c, _ in cols) + " |"
        lines = [head, "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(_cell_(_short_(_at_(r, p))) for _, p in cols) + " |" for r in rows]
        parts.append("\n".join(lines))
    return "\n\n".join(parts), pages


def _at_(row, path):
    """The value at the key path *path* of *row*, a struct's keys followed; None where it holds none -- a null struct."""
    for key in path:
        if not isinstance(row, dict):
            return None
        row = row.get(key)
    return row


def _short_(v):
    """A cell's value as text: a list or a dict as its compact json, anything cut at `CELL_MAX`."""
    if v is None or (isinstance(v, float) and v != v):
        return ""
    text = json.dumps(_plain_(v), separators=(",", ":"), default=str) if isinstance(v, (list, dict, tuple, np.ndarray)) else _format_(v)
    return text if len(text) <= CELL_MAX else text[:CELL_MAX - 1] + "…"


def _patterned_(listed, declared):
    """Each of *listed*, `datadicts` with a filesystem, paired with the one of *declared*, without, it came of, by name."""
    return [(f, next(p for p in declared if f[0] == p[0] or (m := pattern_re(p[0])) and m.fullmatch(f[0]))) for f in listed]


def file_document(entry, path):
    """`(markdown, images)`: the json or yaml file at *path* of *entry*'s datablock, laid out as a DATADICT is, its
    keys in its own order -- whatever it holds, with no schema to read it by."""
    images = {}
    name = posixpath.basename(path)
    data = read(entry.pretty._fs_(entry), path)
    return "\n\n".join([f"## {name}"] + lay_out(data, [], name, images)), images


def lay_out(data, order, name, images):
    """Markdown blocks laying out the dict *data*, its keys in *order* first; *images* gets the plots, keyed under *name*."""
    keys = [k for k in order if k in data] + [k for k in data if k not in order]
    steps = {k[: -len("_step")]: np.asarray(data[k]) for k in keys if k.endswith("_step") and _numeric_(data[k], 1)}
    prefix_of = {k: max((p for p in steps if k.startswith(f"{p}_")), key=len, default=None) for k in keys}
    plotted = {prefix_of[k] for k in keys if not k.endswith("_step")}
    labels = {len(v): [str(x) for x in v] for k, v in data.items() if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.kind in "US"}
    rows, plots, tables, dumps = [], [], [], []

    def plot(key, fig):
        images[f"{name}:{key}"] = _png_(fig)
        plots.append(f"![{key}]({name}:{key})")

    for key in keys:
        v = data[key]
        if isinstance(v, np.ndarray) and v.ndim == 0:
            v = v.item()
        if isinstance(v, np.ndarray):
            if v.dtype.kind in "US":
                continue  # labels, shown with what they label
            if key.endswith("_step") and key[: -len("_step")] in plotted:
                continue  # an x, shown with its ys
            x = steps.get(prefix_of[key])
            if _numeric_(v, 1):
                plot(key, _lines_(key, x if x is not None and len(x) == len(v) else None, v[:, None], None))
            elif _numeric_(v, 2):
                x = x if x is not None and len(x) == v.shape[0] else None
                plot(key, _lines_(key, x, v, labels.get(v.shape[1])) if v.shape[1] <= LINES_MAX
                     else _heatmap_(key, x, v, labels.get(v.shape[1])))
            else:
                rows.append((key, f"array of shape {v.shape}, {v.dtype}"))
        elif isinstance(v, list) and v and all(isinstance(r, dict) for r in v):
            tables += [f"### {key}", _table_(v)]
        elif isinstance(v, list) and len(v) > PLOT_MIN and _numeric_(np.asarray(v, dtype=object), 1, lists=True):
            plot(key, _lines_(key, None, np.asarray(v, dtype=float)[:, None], None))
        elif isinstance(v, dict):
            leaves = list(_leaves_(v, key))
            if len(leaves) <= LEAVES_MAX:
                rows += leaves
            else:
                dumps += [f"### {key}", "```yaml\n" + yaml.safe_dump(_plain_(v), sort_keys=False).rstrip() + "\n```"]
        else:
            rows.append((key, v))
    head = ["| key | value |", "|---|---|", *(f"| {_cell_(k)} | {_cell_(_format_(v))} |" for k, v in rows)] if rows else []
    # The scalars, then the plots and tables; a dict too large to table, last, as it may run long.
    return (["\n".join(head)] if head else []) + plots + tables + dumps


def _leaves_(d, prefix):
    """`(dotted key, value)` of every leaf of the dict *d*, under *prefix*."""
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _leaves_(v, f"{prefix}.{k}")
        else:
            yield f"{prefix}.{k}", v


def _table_(rows):
    """A markdown table of the dicts *rows*: a column per key, in the order they first appear -- but the first that names
    each row, every value a distinct string (`question`), which comes first."""
    columns = list(dict.fromkeys(k for r in rows for k in r))
    values = lambda c: [r.get(c) for r in rows]  # noqa: E731
    naming = next((c for c in columns if all(isinstance(v, str) for v in values(c)) and len(set(values(c))) == len(rows)), None)
    if naming is not None:
        columns = [naming] + [c for c in columns if c != naming]
    lines = ["| " + " | ".join(_cell_(c) for c in columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_cell_(_format_(r.get(c, ""))) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def _format_(v):
    """*v* as a cell shows it: a float to 4 significant digits, a list of scalars joined."""
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)) and all(not isinstance(x, (dict, list)) for x in v):
        return ", ".join(_format_(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(_plain_(v))
    return str(v)


def _cell_(text):
    """*text* safe in a markdown table cell, on one line."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def _plain_(v):
    """*v* with numpy scalars as python's, for yaml and json."""
    if isinstance(v, dict):
        return {k: _plain_(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain_(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def _numeric_(v, ndim, lists=False):
    """Whether *v* is an array of *ndim* dimensions holding numbers -- or, *lists*, an object array of them."""
    if not isinstance(v, np.ndarray) or v.ndim != ndim:
        return False
    if lists:
        return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
    return v.dtype.kind in "iuf" and v.size > 0


def _figure_(title, height=2.6):
    from matplotlib.figure import Figure  # heavy: only when a datablock's arrays are viewed

    fig = Figure(figsize=(8, height), dpi=200, facecolor=_BG_)
    ax = fig.add_subplot()
    ax.set_facecolor(_BG_)
    ax.set_title(title, color=_FG_, fontsize=10)
    ax.tick_params(colors=_FG_, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(_GRID_)
    return fig, ax


def _lines_(key, x, ys, labels):
    """A plot of each column of *ys* against *x* (or the index), labelled by *labels* when there are any."""
    fig, ax = _figure_(key, height=2.6 if ys.shape[1] == 1 else 3.6)
    from matplotlib.ticker import MaxNLocator

    xs = np.arange(ys.shape[0]) if x is None else x
    colors = _colors_(ys.shape[1])
    for j in range(ys.shape[1]):
        ax.plot(xs, ys[:, j], marker="o" if len(xs) <= 12 else None, markersize=3, linewidth=1.2, color=colors[j],
                label=labels[j] if labels else None)
    if xs.dtype.kind in "iu":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, color=_GRID_, linewidth=0.5)
    ax.set_xlabel("step" if x is not None else "index", color=_FG_, fontsize=8)
    if labels:
        ax.legend(fontsize=6, ncol=2, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, labelcolor=_FG_)
    fig.tight_layout()
    return fig


def _colors_(n):
    """*n* colors told apart: matplotlib's ten, then tab20's twenty."""
    from matplotlib import colormaps

    return [f"C{j}" for j in range(n)] if n <= 10 else [colormaps["tab20"](j % 20) for j in range(n)]


def _heatmap_(key, x, v, labels):
    """*v* as a heatmap: its rows down, against *x*, its columns across, labelled by *labels* when there are any."""
    fig, ax = _figure_(key, height=4.0)
    im = ax.imshow(v.T, aspect="auto", interpolation="nearest", cmap="viridis")
    if labels:
        ax.set_yticks(range(len(labels)), labels, fontsize=5)
    if x is not None:
        ticks = np.linspace(0, len(x) - 1, min(len(x), 8)).astype(int)
        ax.set_xticks(ticks, [str(x[t]) for t in ticks])
    fig.colorbar(im, ax=ax).ax.tick_params(colors=_FG_, labelsize=7)
    fig.tight_layout()
    return fig


def _png_(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    buf = io.BytesIO()
    FigureCanvasAgg(fig).print_png(buf)
    return buf.getvalue()
