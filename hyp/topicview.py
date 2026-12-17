"""A datablock's topics viewed by their declared schemas, as a document -- so far its DATADICTs: their keys laid out as tables, their arrays as plots.

`datadicts` finds every `DATADICT` a journal entry's TOPICS declares -- a topic of its own, or a file in a
`DATADIR` -- at the path the entry recorded; one whose name is a pattern -- `{recording}.npz`, a file each -- is a
file at a time, those that match listed by `matching` and laid out by `file_document`. `document` reads each file (`.yaml`, `.yml`, `.json` or `.npz`) and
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

import numpy as np
import yaml

# A list of more numbers than this is plotted, not tabled.
PLOT_MIN = 16
# A dict of more leaves than this is shown as its yaml, not tabled.
LEAVES_MAX = 80
# A 2-D array of more columns than this is a heatmap, not lines.
LINES_MAX = 24
# A field of a file's name declared as a pattern: `{recording}` of `{recording}.npz`.
_FIELD_ = re.compile(r"\{[^{}]*\}")
# The plots' colors: the document window's.
_BG_, _FG_, _GRID_ = "#181c24", "#cdd4e1", "#3c4454"


def datadicts(entry):
    """`[(name, path, marker)]`: every DATADICT *entry*'s TOPICS declare, named `topic` or `topic/file`, at its recorded path."""
    from dbx.datablocks import DATADICT, DATADIR, is_topicmarker  # dbx, as hyp imports it: when a datablock is read

    pretty = entry.pretty
    found = []

    def walk(node, recorded, name):
        if is_topicmarker(node, DATADICT):
            found.append((name, recorded, node))
        elif is_topicmarker(node, DATADIR) and isinstance(recorded, str):
            children(node.__dict__.get('subdirs') or (), recorded, name)
        elif isinstance(node, dict) and isinstance(recorded, dict):
            for key, child in node.items():
                walk(child, recorded.get(key), f"{name}/{key}" if name else key)

    def children(subdirs, dirpath, name):
        for child in subdirs:
            if is_topicmarker(child, DATADICT):
                found.append((f"{name}/{child.filename}", posixpath.join(dirpath, child.filename), child))
            elif isinstance(child, (dict, tuple)):
                pairs = child.items() if isinstance(child, dict) else [child] if len(child) == 2 and isinstance(child[0], str) else []
                for key, grandchildren in pairs:  # a subdirectory, as declared -- a dict -- or as DATADIR keeps it: (name, children)
                    children(grandchildren if isinstance(grandchildren, (list, tuple)) else (grandchildren,),
                             posixpath.join(dirpath, key), f"{name}/{key}")

    walk(pretty.TOPICS, pretty.paths(), "")
    return found


def is_pattern(path):
    """Whether *path* names a file each -- `{recording}.npz` -- not one file."""
    return bool(_FIELD_.search(str(path)))


def matching(entry, name):
    """`[(name, path)]`: the files of *entry*'s DATADICT *name* -- a pattern -- each named by its path under the
    directory the pattern begins in, sorted. What keeps them from being listed is raised."""
    pattern = next(path for found, path, _ in datadicts(entry) if found == name)
    fs = entry.pretty._fs_(entry)
    root = posixpath.dirname(pattern[: _FIELD_.search(pattern).start()] + "x")
    parts = _FIELD_.split(pattern)
    exact = re.compile("[^/]+".join(re.escape(p) for p in parts) + "$")
    found = [str(p) for p in fs.glob(_FIELD_.sub("*", pattern))]
    # a field holds no `/`, as a glob's `*` does not; the root as fs gives it back, protocol and all
    return sorted((p.split(posixpath.basename(root) + "/", 1)[-1] if root else p, p) for p in found
                  if exact.search(p) or exact.search("/" + p.lstrip("/")))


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
    found = [d for d in datadicts(entry) if names is None or d[0] in names]
    if not found:
        return "No DATADICT is declared in this datablock's TOPICS.", {}
    for name, path, marker in found:
        parts.append(f"## {name}")
        if marker.__dict__.get('doc'):
            parts.append(f"*{_cell_(marker.doc)}*")
        if is_pattern(path):
            parts.append(f"A file each `{posixpath.basename(path)}`: pick one under `{name} …` in `view`.")
            continue
        try:
            data = read(fs, path)
        except Exception as e:  # missing, unreadable: said where it would be shown
            parts.append(f"Not read: `{type(e).__name__}: {e}`")
            continue
        parts += lay_out(data, list(marker.__dict__.get('schema') or {}), name, images)
    return "\n\n".join(parts), images


def file_document(entry, path, datadict=None):
    """`(markdown, images)`: the json, yaml or npz file at *path* of *entry*'s datablock, laid out as a DATADICT is:
    one of the files of its DATADICT *datadict*, a pattern, by that one's schema; else its keys in its own order --
    whatever it holds, with no schema to read it by."""
    images = {}
    name = posixpath.basename(path)
    marker = next((m for found, _, m in datadicts(entry) if found == datadict), None) if datadict else None
    order = list(marker.__dict__.get('schema') or {}) if marker is not None else []
    head = [f"## {name}"] + ([f"*{_cell_(marker.doc)}*"] if marker is not None and marker.__dict__.get('doc') else [])
    data = read(entry.pretty._fs_(entry), path)
    return "\n\n".join(head + lay_out(data, order, name, images)), images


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
