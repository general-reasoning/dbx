"""hyp --think: the documents of a directory -- markdowns and pdfs -- on the disk.

`hyp --think` scans the current directory, `hyp --think --dir URL` another,
local or any fsspec url (`ssh://host/path`, `gs://bucket/path`, ...): every
`.md`, `.markdown` and `.pdf` under it, but for hidden directories and
the usual heaps (`SKIP_DIRS`). Each is embedded by its name and the start of
its text, and labeled by its name, its modification time beneath.

Left click opens a document in the center, filling the window; right click
places it in a quarter or a half instead, in place of what is there. The
disk, the placed windows ("tiles") and the center window are three layers,
in an order the layers menu -- or Tab, which brings the back one to the front
-- changes: what is under the mouse in the front one gets the clicks.

A right click on empty disk opens a Claude session in a window of its own
(`hyp.claude`); each turn saves the session as a markdown in the directory
scanned, or one under it (`--claude-dir`). That is all hyp writes there:
the corpus is kept under ~/.hyp/think/, one directory per scanned directory.
A markdown's front matter is no part of what is embedded of it.

A conversation is shown turn by turn: every turn is a point of its own,
embedded by what was asked and answered in it, labeled by a few words
Claude names its question by, and joined by a line to the turn before it --
a branch's first turn to the turn it goes on from -- so a conversation is
drawn as the tree it is, and laid out by its links (`layout.LINK_PULL`). A
click on a turn opens the conversation up to it, the box beneath: what is
sent from there goes on after it, a new branch unless it is its branch's
last (`claude.Session.branch`).
"""

import hashlib
import json
import os
import posixpath
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime

import fsspec
import pygame

from . import claude, notes
from .app import Button, Hyp, PathBar, TextBox
from .thinkview import BAR, DIM, EDGE, TEXT, DocWindow, MarkdownDoc, Message, PdfDoc, front_matter, pdf_text

KINDS = {".md": "markdown", ".markdown": "markdown", ".pdf": "pdf"}
DIR = "dir"  # a point's kind: a directory under --dir, embedded by its path and the names of what is under it
DIR_FILES = 200  # of the files under a directory, the most named in its text, and embedded
CODE = "text"  # a point's kind: any other file of text -- solver.py, kernel.cpp, a Makefile -- shown as code
TEXT_FILE_BYTES = 1 << 20  # a larger file of any other kind is no point: a data file, most likely
# Kinds of file never read as text: a point's text is what a file says, and these say nothing readable.
BINARY = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".ico", ".heic", ".svgz", ".mp3", ".mp4",
          ".mov", ".wav", ".flac", ".ogg", ".avi", ".mkv", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".zst", ".7z", ".tar",
          ".rar", ".jar", ".whl", ".egg", ".so", ".dylib", ".dll", ".a", ".o", ".obj", ".exe", ".bin", ".class", ".pyc",
          ".pyo", ".npy", ".npz", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".h5", ".hdf5", ".parquet", ".arrow",
          ".feather", ".pkl", ".pickle", ".db", ".sqlite", ".sqlite3", ".lock", ".doc", ".docx", ".xls", ".xlsx", ".ppt",
          ".pptx", ".key", ".pages", ".numbers", ".ttf", ".otf", ".woff", ".woff2", ".dmg", ".iso", ".DS_Store"}
# A code fence's language, by a file's extension, where it is not the extension itself.
FENCE = {".py": "python", ".js": "javascript", ".ts": "typescript", ".rs": "rust", ".rb": "ruby", ".sh": "bash",
         ".h": "c", ".hpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".yml": "yaml", ".tex": "latex", ".jl": "julia"}
# Directories never scanned, besides hidden ones.
SKIP_DIRS = {"node_modules", "__pycache__", "site-packages", "venv", "env", "build", "dist"}
MAX_DOCS = 5_000
MAX_DEPTH = 16
TEXT_CHARS = 8_000  # of a document's text, kept with its point
EMBED_CHARS = 4_000  # of it, embedded
SESSION_CHARS = 256_000  # of a Claude session's transcript, kept and embedded: all of it, but for the longest
CHUNK_CHARS = 4_000  # a longer text is embedded a piece this long at a time (`ChunkedEmbedder`)
PDF_TEXT_BYTES = 64 << 20  # a larger pdf is embedded by its name alone
TURN = "claude-turn"  # a point's kind: a turn of a Claude conversation, a point of its own
QUESTION_CHARS = 500  # of a turn's question, given Claude to name the turn by
ANSWER_CHARS = 700  # of its answer, likewise: what the turn is about is as much what was answered as what was asked
WORDS_CHARS = 40  # of the words Claude names a turn by: longer, they are cut short
FIRST_WORDS = 5  # of a question, standing in for the words Claude has not named its turn by
WORDS_BATCH = 40  # turns Claude is asked to name at once: every conversation's, at a first start, may be hundreds
ASKED_CHARS = 160  # of a turn's question, in its point's tooltip
PREFIX_CHARS = 22  # of a conversation's title, before each of its turns' names in their labels: a longer one cut at a word
# What Claude is asked, to name turns: every one not named before, WORDS_BATCH at a time.
WORDS = """Each numbered item below is one turn of a conversation between a user and Claude: what the user said, then the start of what Claude answered. Name what each turn is about in two to six words -- its subject, as a table of contents would have it: not a sentence, not "Question about ...", and not the conversation's subject, which all its turns share.

Reply with exactly {n} lines, the k-th naming the k-th turn: no numbers, no quotes, nothing else.

{turns}"""

# Where a right click can put a document: (x, y, width, height), as fractions of the window.
SLOTS = {
    "top left": (0, 0, 0.5, 0.5), "top right": (0.5, 0, 0.5, 0.5),
    "bottom left": (0, 0.5, 0.5, 0.5), "bottom right": (0.5, 0.5, 0.5, 0.5),
    "left half": (0, 0, 0.5, 1), "right half": (0.5, 0, 0.5, 1),
    "top half": (0, 0, 1, 0.5), "bottom half": (0, 0.5, 1, 0.5),
}
GAP = 6
# The placement picker's icons, as the screen has them: quarters in its corners, halves at its edges, the center in its middle.
PICKER = (("top left", "top half", "top right"),
          ("left half", "center", "right half"),
          ("bottom left", "bottom half", "bottom right"))


class TilePicker:
    """Where to place a document, as a grid of little windows -- each showing, filled, the part of the window it takes.

    A popup as `Hyp.open_popup` opens one: *open* until a click picks an icon
    or lands elsewhere, or Esc. The slot under the mouse is named beneath.
    Beneath the icons, a row for each of *on_edit* (edit its text, in a
    window of its own), *on_claude* (ask Claude about it) and *on_delete*
    (delete it, in red: which asks again) given: a click on one calls it.
    """

    ICON = (36, 26)
    PAD = 6
    EDIT = "edit it"
    CLAUDE = "ask Claude about it"
    DELETE = "delete …"
    DANGER = (240, 120, 110)
    ROW = 20  # each row's height

    def __init__(self, on_select, pos, on_claude=None, on_delete=None, on_edit=None):
        self.on_select = on_select
        self.on_claude, self.on_delete, self.on_edit = on_claude, on_delete, on_edit
        # The rows beneath the icons, in order: (what it says, what a click on it calls, its color).
        self.rows = [(text, fn, color) for text, fn, color in ((self.EDIT, on_edit, TEXT), (self.CLAUDE, on_claude, TEXT),
                                                               (self.DELETE, on_delete, self.DANGER)) if fn is not None]
        self.open = True
        iw, ih = self.ICON
        self.rect = pygame.Rect(pos[0], pos[1], 3 * iw + 4 * self.PAD, 3 * ih + 4 * self.PAD + 18 + self.ROW * len(self.rows))
        self.icons = {}  # slot -> its rect, as last drawn

    def _icons_(self):
        iw, ih = self.ICON
        return {slot: pygame.Rect(self.rect.x + self.PAD + c * (iw + self.PAD), self.rect.y + self.PAD + r * (ih + self.PAD), iw, ih)
                for r, row in enumerate(PICKER) for c, slot in enumerate(row)}

    def slot_at(self, pos):
        return next((slot for slot, r in self._icons_().items() if r.collidepoint(pos)), None)

    def row(self, k):
        """Row *k*'s rect, of the rows beneath the icons and their label."""
        top = self.rect.bottom - 2 - self.ROW * (len(self.rows) - k)
        return pygame.Rect(self.rect.x + 2, top, self.rect.width - 4, self.ROW)

    def _row_of_(self, text):
        k = next((k for k, (t, _, _) in enumerate(self.rows) if t == text), None)
        return self.row(k) if k is not None else pygame.Rect(0, 0, 0, 0)

    def edit_row(self):
        """The edit row's rect; empty without *on_edit*."""
        return self._row_of_(self.EDIT)

    def claude_row(self):
        """The Claude row's rect; empty without *on_claude*."""
        return self._row_of_(self.CLAUDE)

    def delete_row(self):
        """The delete row's rect; empty without *on_delete*."""
        return self._row_of_(self.DELETE)

    def handle(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN:
            slot = self.slot_at(ev.pos) if ev.button == 1 else None
            hit = next((fn for k, (_, fn, _) in enumerate(self.rows) if ev.button == 1 and self.row(k).collidepoint(ev.pos)), None)
            self.open = False
            if slot is not None:
                self.on_select(slot)
            elif hit is not None:
                hit()
        elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            self.open = False
        return True

    def draw_list(self, surf, font):
        self.rect.clamp_ip(surf.get_rect())
        pygame.draw.rect(surf, (30, 35, 45), self.rect, border_radius=6)
        pygame.draw.rect(surf, EDGE, self.rect, 1, border_radius=6)
        hover = self.slot_at(pygame.mouse.get_pos())
        for slot, r in self._icons_().items():
            hot = slot == hover
            pygame.draw.rect(surf, (52, 60, 76) if hot else (24, 28, 36), r, border_radius=3)
            if slot == "center":
                part = r.inflate(-8, -8)
            else:
                fx, fy, fw, fh = SLOTS[slot]
                inner = r.inflate(-4, -4)
                part = pygame.Rect(inner.x + round(fx * inner.width), inner.y + round(fy * inner.height),
                                   round(fw * inner.width), round(fh * inner.height)).inflate(-2, -2)
            pygame.draw.rect(surf, EDGE if hot else TEXT, part, border_radius=2)
            pygame.draw.rect(surf, EDGE if hot else BAR, r, 1, border_radius=3)
        label = font.render(hover or "place it …", True, TEXT if hover else DIM)
        below = self.rect.bottom - 4 - self.ROW * len(self.rows)
        surf.blit(label, label.get_rect(midbottom=(self.rect.centerx, below)))
        for k, (text, _, color) in enumerate(self.rows):
            row = self.row(k)
            hot = row.collidepoint(pygame.mouse.get_pos())
            danger = color == self.DANGER
            pygame.draw.rect(surf, ((70, 36, 40) if danger else (52, 60, 76)) if hot else (24, 28, 36), row, border_radius=3)
            img = font.render(text, True, color if danger else (EDGE if hot else color))
            surf.blit(img, img.get_rect(center=row.center))


@dataclass(frozen=True)
class Doc:
    key: str  # its url: what a re-sync matches by
    text: str  # the start of its text
    embed: str  # its name, then the start of its text
    summary: str  # its name: the label
    extra: dict = field(default_factory=dict)  # path, kind, mtime, size: stored with the point


def _mtime_(info):
    """*info*'s modification time, as epoch seconds, from whichever field its filesystem names it by; None for none."""
    for k in ("mtime", "LastModified", "last_modified", "updated", "modified", "created"):
        v = info.get(k)
        if v is None:
            continue
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, datetime):
            return v.timestamp()
        try:
            return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
        except ValueError:
            continue
    return None


def _is_local_(fs):
    protocol = fs.protocol if isinstance(fs.protocol, (tuple, list)) else (fs.protocol,)
    return bool({"file", "local"} & set(protocol))


def canonical(root):
    """*root* as one name for it: a local path made absolute, a url as it is."""
    return root if "://" in str(root) else os.path.abspath(os.path.expanduser(str(root)))


def find_docs(root, storage_options=None, limit=MAX_DOCS):
    """`(fs, [info], cut)`: the documents under *root*, their fsspec infos, in path order; *cut* if past *limit*.

    *fs* knows the urls of what it found: `fs.url_of(name)` -- see `url_of`.
    """
    fs, top = fsspec.url_to_fs(canonical(root), **(storage_options or {}))
    fs.hyp_prefix = _prefix_(canonical(root), top)
    fs.hyp_dirs = []  # every directory walked, but the top: an empty one is a point too
    found, seen, stack = [], set(), [(top, 0)]
    while stack:
        d, depth = stack.pop()
        if d in seen or depth > MAX_DEPTH:
            continue
        seen.add(d if not _is_local_(fs) else os.path.realpath(d))
        try:
            entries = fs.ls(d, detail=True)
        except (OSError, PermissionError):
            continue
        subdirs = []
        for e in sorted(entries, key=lambda e: e["name"]):
            name = e["name"].rstrip("/")
            base = posixpath.basename(name)
            if base.startswith("."):
                continue
            if e.get("type") == "directory":
                if base not in SKIP_DIRS:
                    subdirs.append((name, depth + 1))
                    fs.hyp_dirs.append(name)
            elif kind_of(base, e.get("size")) is not None:
                found.append(e)
                if len(found) >= limit:
                    return fs, sorted(found, key=lambda e: e["name"]), True
        stack.extend(reversed(subdirs))
    return fs, sorted(found, key=lambda e: e["name"]), False


def kind_of(name, size=None):
    """What a file named *name*, of *size* bytes, is as a point: a markdown, a pdf, any other file of text, or None -- none."""
    ext = posixpath.splitext(name)[1].lower()
    if ext in KINDS:
        return KINDS[ext]
    if ext in BINARY or (size or 0) > TEXT_FILE_BYTES:
        return None
    return CODE


def _prefix_(url, top):
    """What precedes *top*, the path fsspec made of *url*, in *url*: `ssh://host` of `ssh://host/a/b`, `gs://` of `gs://b/a`.

    fsspec's own `unstrip_protocol` drops an ssh url's host, which a file's
    url must keep to be opened again.
    """
    if "://" not in url:
        return ""
    url, tail = url.rstrip("/"), top.strip("/")
    if not tail or not url.endswith(tail):
        return ""  # not a plain suffix: fsspec's own urls, then
    head = url[: -len(tail)]
    return head if head.endswith("://") else head.rstrip("/")


def url_of(fs, name):
    """A file's name as a path here, or as a url for any other filesystem -- its host kept."""
    if _is_local_(fs):
        return name
    prefix = getattr(fs, "hyp_prefix", None)
    if not prefix:
        return fs.unstrip_protocol(name)
    return prefix + name if prefix.endswith("://") or name.startswith("/") else f"{prefix}/{name}"


def read_text(fs, info, kind):
    """The text of the document *info* names: a markdown's, or a pdf's first pages', or any other file's of text -- None
    for one that turns out to be no text."""
    if kind == "markdown":
        return fs.cat_file(info["name"]).decode("utf-8", "replace")
    if kind == CODE:
        data = fs.cat_file(info["name"])
        return None if b"\0" in data[:8192] else data.decode("utf-8", "replace")
    if (info.get("size") or 0) > PDF_TEXT_BYTES:
        return ""
    return pdf_text(fs.cat_file(info["name"]))


def documents(root, progress=print, n_workers=16, cache=None, storage_options=None, names=None):
    """The documents under *root*, as the engine takes them, read on *n_workers* threads: a Claude conversation's, a turn each.

    *cache* -- `{url: {"mtime", "size", "text"}}` -- holds what was read
    before: a document whose time and size are unchanged is not read again.
    It is updated in place. *names* -- `{digest: words}`, `HypThink._words_`'s
    -- are the words Claude named questions by: a turn not named yet is
    labeled by its question's first words.
    """
    progress(f"scanning {root}")
    fs, infos, cut = find_docs(root, storage_options)
    if cut:
        progress(f"more than {MAX_DOCS:,} documents under {root}: the first {MAX_DOCS:,}, by path")
    cache = {} if cache is None else cache
    progress(f"reading {len(infos):,} documents")

    top = fsspec.url_to_fs(canonical(root), **(storage_options or {}))[1].rstrip("/")

    def one(info):
        url, base = url_of(fs, info["name"]), posixpath.basename(info["name"].rstrip("/"))
        rel = posixpath.relpath(info["name"].rstrip("/"), top)
        kind = kind_of(base)
        mtime, size = _mtime_(info), info.get("size")
        known = cache.get(url)
        if known and known.get("mtime") == mtime and known.get("size") == size:
            text = known.get("text", "")
            if text is None:
                return []
        else:
            try:
                text = read_text(fs, info, kind)
            except Exception as e:  # unreadable: placed by its name, saying why
                text = f"({type(e).__name__}: {e})"
            if text is None:  # no text after all: no point, and not read again till it changes
                cache[url] = {"mtime": mtime, "size": size, "text": None}
                return []
            fields = front_matter(text)[0] if kind == "markdown" and text.startswith("---") else None
            text = text[: SESSION_CHARS if claude.is_session(fields) else TEXT_CHARS]
            cache[url] = {"mtime": mtime, "size": size, "text": text}
        extra, summary = {"path": url, "kind": kind, "mtime": mtime, "size": size, "rel": rel}, rel
        fields, body = front_matter(text) if kind == "markdown" and text.startswith("---") else (None, text)
        body = body.strip() if fields is not None else text  # the front matter is no part of what a document says
        embed = f"{base}\n\n{body[:EMBED_CHARS]}"
        if claude.is_session(fields):
            return _turn_docs_(url, fields, body, names or {})
        return [Doc(key=url, text=text[:TEXT_CHARS], embed=embed, summary=summary, extra=extra)]

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        found = [doc for docs in ex.map(one, infos) for doc in docs]
    return _relate_turns_(found) + _dir_docs_(fs, top, [posixpath.relpath(i["name"].rstrip("/"), top) for i in infos],
                                              [posixpath.relpath(d, top) for d in getattr(fs, "hyp_dirs", [])])


def _dir_docs_(fs, top, rels, dirs=()):
    """A point for each directory -- of *dirs*, every one walked, and each with a document under it, at any depth: its
    path, relative to --dir, and the files under it."""
    under = {d: [] for d in dirs}
    for rel in rels:
        parts = rel.split("/")[:-1]
        for n in range(1, len(parts) + 1):
            under.setdefault("/".join(parts[:n]), []).append(rel)
    out = []
    for d, files in sorted(under.items()):
        named = [posixpath.relpath(f, d) for f in files[:DIR_FILES]]
        more = f"\n… and {len(files) - DIR_FILES:,} more" if len(files) > DIR_FILES else ""
        listing = "\n".join(f"- {f}" for f in named) + more or "(empty)"
        url = url_of(fs, posixpath.join(top, d))
        extra = {"path": url, "kind": DIR, "rel": d, "files": len(files)}
        out.append(Doc(key=url.rstrip("/") + "/", text=f"# {d}/\n\n{listing}"[:TEXT_CHARS],
                       embed=f"{d}/\n\n{listing}"[:EMBED_CHARS], summary=f"{d}/", extra=extra))
    return out


BEGUN_IN_CLOUD = "begun in the cloud: open it to bring it here"  # a conversation begun there, as its point says


def _turn_docs_(url, fields, body, names):
    """A saved Claude conversation's own turns -- a branch's, after those it goes on from -- as the engine takes them, a point each.

    Each is keyed `<url>#<n>`, its own turns counted from 0; embedded by what
    was asked and answered in it, alone -- the transcript's markup and the
    title are every turn's, and would pull them all together; named by the
    words Claude named the turn by, or its question's first words till then.
    A turn's "link" is the turn before it; a branch's first turn's, the turn
    it goes on from; and its label its conversation's title, then its name:
    both found once every file is read (`_relate_turns_`).
    """
    said, title = claude.turns(body), fields.get("title") or posixpath.basename(url)
    above = claude.parent_url(url, fields)
    out = []
    for n, (asked, answered) in enumerate(said):
        digest = turn_digest(asked, answered)
        words = names.get(digest)
        extra = {"path": url, "kind": TURN, "turn": n, "session": fields.get("session"), "title": title,
                 "words": words or _first_words_(asked), "named": words is not None, "digest": digest,
                 "asked": asked[:QUESTION_CHARS], "answered": answered[:ANSWER_CHARS]}
        if n:
            extra["link"] = f"{url}#{n - 1}"
        elif above is not None:
            extra.update(above=above, fork=int(fields.get("fork") or 0))
        if n == len(said) - 1:
            extra["updated"] = fields.get("updated")  # its branch's last turn: dated by its last write
        if fields.get("cloud"):  # its branch's cloud session, as its file says: away there, or kept to go on in
            extra.update(cloud=fields["cloud"], away=bool(fields.get("away", True)))
        out.append(Doc(key=f"{url}#{n}", text=f"## You\n\n{asked}\n\n## Claude\n\n{answered}"[:TEXT_CHARS],
                       embed=f"{asked}\n\n{answered}"[:SESSION_CHARS], summary=extra["words"], extra=extra))
    if not said and fields.get("cloud") and fields.get("away", True):
        # Begun in the cloud, nothing of it here yet (`claude.cloud_begun`): one point, to open -- and so bring it home.
        extra = {"path": url, "kind": TURN, "turn": 0, "session": fields.get("session"), "title": title,
                 "words": BEGUN_IN_CLOUD, "named": True, "digest": None, "asked": "", "answered": "",
                 "updated": fields.get("updated"), "cloud": fields["cloud"], "away": True}
        out.append(Doc(key=f"{url}#0", text=f"# {title}\n\n{BEGUN_IN_CLOUD}", embed=title, summary=BEGUN_IN_CLOUD,
                       extra=extra))
    return out


def _relate_turns_(docs):
    """*docs*, every turn related to the rest: linked, and labeled by its conversation's title and its own name.

    A branch's first turn is linked to the turn it goes on from: its
    parent's turn `fork`, counted in the parent's whole path -- a parent's
    own turns follow the `fork` it keeps of its own parent's, so the turn is
    the parent's own turn `fork - its fork - 1`. A parent not found, or
    without that turn, leaves the branch unlinked. A turn's label is its
    conversation's root title -- its first branch's, whichever branch it is
    of -- cut to PREFIX_CHARS at a word, then ` › ` and its name: so the
    phone's list of cloud sessions, named as the points are, says what each is.
    """
    turns, forks, aboves, titles = {}, {}, {}, {}
    for doc in docs:
        if doc.extra.get("kind") == TURN:
            url = doc.extra["path"]
            turns[url] = turns.get(url, 0) + 1
            titles[url] = doc.extra.get("title") or ""
            if doc.extra["turn"] == 0:
                forks[url] = doc.extra.get("fork", 0) if doc.extra.get("above") else 0
                if doc.extra.get("above"):
                    aboves[url] = doc.extra["above"]
    for doc in docs:
        above = doc.extra.get("above")
        if above and above in turns:
            n = doc.extra["fork"] - forks[above] - 1
            if 0 <= n < turns[above]:
                doc.extra["link"] = f"{above}#{n}"

    def root(url):
        seen = set()
        while url in aboves and aboves[url] in titles and url not in seen:
            seen.add(url)
            url = aboves[url]
        return titles.get(url, "")

    out = []
    for doc in docs:
        if doc.extra.get("kind") != TURN:
            out.append(doc)
            continue
        doc.extra["root"] = root(doc.extra["path"])
        out.append(replace(doc, summary=f"{_short_title_(doc.extra['root'])} › {doc.extra['words']}"))
    return out


def turn_digest(asked, answered):
    """A turn's key in words.json: the words Claude named it by are kept by it -- by what was asked and answered, both."""
    return hashlib.sha1(f"{asked}\0{answered}".encode()).hexdigest()[:20]


def read_names(data):
    """The words Claude named questions by, as the corpus at *data* keeps them in its words.json: {} without one."""
    if not data:
        return {}
    fs, path = fsspec.url_to_fs(posixpath.join(str(data), "words.json"))
    try:
        names = json.loads(fs.cat_file(path))
    except (FileNotFoundError, ValueError):
        return {}
    return names if isinstance(names, dict) else {}


class ChunkedEmbedder:
    """An embedder for texts longer than a model reads well: each embedded a piece at a time, the pieces' unit vectors averaged.

    A text is its first line -- a document's name -- and the rest. A rest
    of `CHUNK_CHARS` or less is embedded as it is, by *base*, exactly as
    without this wrapper; that is every document but a Claude session's
    transcript, embedded whole. A longer one is cut into pieces of about
    that length, at paragraph breaks where it can be, each embedded with the
    name before it. Their unit vectors are averaged, and scaled to their mean
    length: the text lies where all of it points, not where its start does.

    Its name is *base*'s: for a text in one piece the vector is *base*'s
    own, so a corpus embedded before it is not embedded again.
    """

    def __init__(self, base, chunk=CHUNK_CHARS):
        self.base, self.chunk = base, chunk
        self.name = base.name

    def prepare(self, progress=print):
        self.base.prepare(progress)

    def __call__(self, texts):
        import numpy as np

        pieces = [self.pieces(t) for t in texts]
        flat = [p for ps in pieces for p in ps]
        if len(flat) == len(texts):
            return self.base(texts)
        vecs = np.asarray(self.base(flat), dtype=np.float32)
        out, k = [], 0
        for ps in pieces:
            v = vecs[k : k + len(ps)]
            k += len(ps)
            norms = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            mean = (v / norms).mean(axis=0)
            out.append(mean / max(float(np.linalg.norm(mean)), 1e-12) * float(norms.mean()))
        return np.stack(out).astype(np.float32)

    def pieces(self, text):
        """*text* as embedded: itself, or its name before each piece of the rest."""
        head, _, rest = text.partition("\n")
        rest = rest.strip()
        if len(rest) <= self.chunk:
            return [text]
        out = []
        while rest:
            cut = len(rest) if len(rest) <= self.chunk else (rest.rfind("\n\n", self.chunk // 2, self.chunk) + 1 or self.chunk)
            out.append(f"{head}\n\n{rest[:cut].strip()}")
            rest = rest[cut:].strip()
        return out


def load(url, kind, storage_options=None):
    """The document at *url*, to show: a `MarkdownDoc` or a `PdfDoc`; a `Message` saying why, where it cannot be read."""
    try:
        with fsspec.open(url, "rb", **(storage_options or {})) as f:
            data = f.read()
        if kind == "pdf":
            return PdfDoc(data)
        text = data.decode("utf-8", "replace")
        return MarkdownDoc(code_fence(url, text) if kind == CODE else text)
    except Exception as e:
        traceback.print_exc()
        return Message(f"could not read {url}: {type(e).__name__}: {e}")


def code_fence(url, text):
    """*text*, the file at *url*'s, as a markdown code block: its language by its extension, a fence longer than any in it."""
    ext = posixpath.splitext(str(url))[1].lower()
    lang = FENCE.get(ext, ext.lstrip("."))
    ticks = "`" * max(3, 1 + max((len(m) for m in re.findall(r"`+", text)), default=0))
    return f"{ticks}{lang}\n{text.rstrip(chr(10))}\n{ticks}\n"


def _named_lines_(reply, n):
    """Claude's *reply*, as the *n* names it was asked for: a line each, numbering, bullets and quotes taken off; None if it is not *n* lines."""
    lines = [re.sub(r"^(\d+[.)]|[-*•])\s*", "", ln.strip()).strip().strip("\"'`*").strip() for ln in reply.splitlines() if ln.strip()]
    if len(lines) != n or not all(lines):
        return None
    return [ln if len(ln) <= WORDS_CHARS else ln[: WORDS_CHARS - 1] + "…" for ln in lines]


def _short_title_(title, n=PREFIX_CHARS):
    """A conversation's *title*, before its turns' names: as it is, or cut to *n* characters at a word, an ellipsis after."""
    title = " ".join(str(title).split())
    if len(title) <= n:
        return title
    cut = title[: n + 1].rsplit(" ", 1)[0] if " " in title[: n + 1] else title[:n]
    return cut[:n].rstrip(" :·-,;") + "…"


def _first_words_(text):
    """*text*'s first FIRST_WORDS words, what a question is named by where Claude has not named it."""
    words = text.split()
    if not words:
        return "(nothing asked)"
    return " ".join(words[:FIRST_WORDS]) + (" …" if len(words) > FIRST_WORDS else "")


def _overlap_(a, b):
    ax, ay, aw, ah = SLOTS[a]
    bx, by, bw, bh = SLOTS[b]
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


class HypThink(Hyp):
    """One point per document of a directory; a document opens in the center, or in a quarter or half of the window."""

    title = "hyp: think"
    POLL_S = 60  # how often GitHub is asked what another computer did
    BOX_HINT = "Enter: ask Claude, in a new session   Shift+Enter: newline   Esc: cancel"
    # What a right click on empty disk offers, and what its box then says it does on Enter.
    NEW = {"claude": ("Claude: ask it, in a new session", BOX_HINT),
           "file": ("File: a new one, of any kind -- solver.py, notes.md, or a markdown's first line",
                    "Enter: a file so named -- solver.py, kernel.cpp -- or a new markdown, begun with what is typed"
                    "   Shift+Enter: newline   Esc: cancel"),
           "commit": ("", "Enter: commit everything under --dir with this message -- edit it, or write your own; push sends it"
                          "   Esc: cancel"),
           "dir": ("Directory: a new one, empty, in the directory open -- then opened",
                   "Enter: a directory so named -- results, or ml/vae, its parents made   Esc: cancel")}
    HINT = ("click: open, or go on from a turn · right-click: place · drag: move · scroll: zoom · Tab: next layer"
            " · double-click outside: reset")
    LAYERS = ("disk", "tiles", "center")
    LABEL_CHARS = 48  # a turn's label: its conversation's title, then its name
    # The settings kept with the corpus, in its settings.json, as they are turned on and off: and what each is till then.
    KEPT = {"web access": False, "hand off to the cloud": True}
    CLAUDE_AREA = 1 / 3  # of the window's, a Claude session's window takes, in its middle -- and a markdown being written
    TYPED = (claude.ClaudeWindow, notes.NoteWindow)  # windows typed into: text input on while one is open

    # 1. Hooks ------------------------------------------------------------------

    @classmethod
    def root(cls, args):
        return canonical(getattr(args, "dir", None) or os.getcwd())

    @classmethod
    def claude_dir(cls, args):
        """Where Claude sessions are saved, under `root`: --claude-dir, or "" for the root itself."""
        rel = posixpath.normpath(getattr(args, "claude_dir", None) or ".")
        return "" if rel == "." else rel

    @classmethod
    def __default_data__(cls, args):
        old, new = os.path.join(cls.HOME, "docs"), os.path.join(cls.HOME, "think")
        if os.path.isdir(old) and not os.path.exists(new):  # the corpora kept before --docs became --think
            os.rename(old, new)
        return os.path.join(cls.HOME, "think", hashlib.sha1(cls.root(args).encode()).hexdigest()[:12])

    @classmethod
    def __embedder__(cls, embedder):
        """A Claude session is embedded whole: `ChunkedEmbedder`, over the embedder --embedder names."""
        return ChunkedEmbedder(embedder)

    @classmethod
    def __source__(cls, args):
        root, n_workers = cls.root(args), getattr(args, "n_workers", 16)
        index = posixpath.join(str(args.data), "docs.json")

        def source(progress):
            fs, path = fsspec.url_to_fs(index)
            try:
                cache = json.loads(fs.cat_file(path))
            except (FileNotFoundError, ValueError):
                cache = {}
            docs = documents(root, progress, n_workers=n_workers, cache=cache, names=read_names(args.data))
            with fs.open(path, "w") as f:
                json.dump(cache, f)
            return docs

        return source

    def __init__(self, engine, worker, args=None):
        super().__init__(engine, worker, args)
        self.layers = list(self.LAYERS)
        self.tiles = {}  # slot -> DocWindow
        self.center = None
        self.expanded = False  # the center's Claude or markdown window fills the area, as a document's does, rather than a third
        self.box_kind = "claude"  # what the box a right click on empty disk opened makes, on Enter: of NEW
        self.focus = None  # the window keys go to, when the mouse is over none: the one last clicked
        self.capture = None  # the window a drag began in
        # A Claude session is opened by a right click: on empty disk, or on a document. Every turn sent to the cloud, by a button.
        self.cwd = ""  # the directory open, relative to --dir: "" for --dir itself
        self.sessions_shown = True  # Claude conversations' turns shown, wherever the directory open is
        self.sessions_button = Button("hide Claude", self.toggle_sessions)
        # Where in --dir's tree the disk is, each part of the path a click back up to it.
        self.path_bar = PathBar(self.path_parts, lambda n: self.open_dir("/".join(self.cwd.split("/")[:n]) if n else ""))
        self.left_controls = [self.path_bar]
        # Drawn right to left, from the points menu: the directory's buttons nearest the disk's own.
        committing = claude.github_repo(self.root(args)) is not None if args is not None else False
        self.commit_button = Button("commit", self.ask_commit, visible=lambda: committing)
        self.push_button = Button("push", self.push, visible=lambda: committing)
        self.controls = [Button("all to the cloud", self.all_to_cloud), self.push_button, self.commit_button,
                         self.sessions_button]
        self.claude_account = None  # who Claude Code runs as, as last read: when a session's window opens, and after each turn
        self.handoffs = {}  # session id -> its Handoff, while a session closed here goes on on the phone
        # Every session not open here is on remote -- handed off as hyp starts, and as its window closes -- and one
        # opened here is taken back.
        self.settings = {**self.settings, "sessions on remote": True}
        # Whether Claude may search the web and fetch pages, besides reading the documents; whether a session handed off goes
        # to the cloud -- the Mac free to sleep -- or to the phone by Remote Control, the Mac running it: kept (KEPT).
        kept = self._kept_settings_()
        self.settings.update({name: bool(kept.get(name, default)) for name, default in self.KEPT.items()})
        self._remoted_ = False  # the sessions put on remote as hyp started: once
        self.names = None  # a question's digest -> the words Claude named it by, as words.json keeps them: read once
        self._naming_ = False  # Claude is naming turns: one naming at a time (`_name_turns_`)
        self._unnamed_ = set()  # questions Claude could not name: not asked again till hyp starts again
        # What another computer did, as GitHub says: polled every POLL_S, while --dir is a repository hyp hands off from.
        self.owners = {}  # a conversation's path from --dir -> who has it: a computer, or claude.CLOUD
        self.behind = 0  # commits GitHub has that --dir has not: push brings them in
        self._polled_ = None  # when GitHub was last polled; None, never
        self._cloud_seen_ = None  # each cloud session's branch, claude/*, as last looked at for conversations begun there
        self._quit_anyway_ = False  # handing off before quitting failed, and said so: closed again, hyp goes as it is

    def __click_point__(self, i, now):
        """Left click on a document: open it in the center; on a turn of a Claude conversation, the conversation up to it, to go on from it.

        Its branch's last turn: the branch, to go on with. Any other: a new
        branch going on after it (`claude.Session.branch`), kept once
        something is sent from it.
        """
        point = self.snap.points[i] if self.snap.points else {}
        if point.get("kind") == DIR:
            self.open_dir(point["rel"])
            return
        if point.get("kind") != TURN:
            self.place(i, "center")
            return
        args, n = self.args, point.get("turn", 0)

        def at_turn():
            session = claude.Session.load(point["path"], self.root(args), self.claude_dir(args))
            return session.branch(len(session.upstream()) + n + 1)

        self.run_async(at_turn, self.open_claude)

    def __context_point__(self, i, pos):
        """Right click on a document -- on the disk, or in the points menu: where to place it, or ask Claude about it, as a
        `TilePicker` at the mouse. On a directory: open it, as a click does."""
        if (self.snap.points[i] if self.snap.points else {}).get("kind") == DIR:
            self.open_dir(self.snap.points[i]["rel"])
            return
        point = self.snap.points[i] if self.snap.points else {}
        deletable = point.get("path") and point.get("kind") in (*KINDS.values(), CODE, TURN)
        editable = point.get("path") and point.get("kind") in ("markdown", CODE)
        self.popup = TilePicker(lambda slot: self.place(i, slot), pos, on_claude=lambda: self.ask_about(i),
                                on_delete=(lambda: self.ask_delete(i, pos)) if deletable else None,
                                on_edit=(lambda: self.edit(i)) if editable else None)

    def __setting_changed__(self, name):
        """A setting of KEPT toggled: kept with the corpus. Web access reaches the sessions open, from their next turn on."""
        if name not in self.KEPT:
            return
        on = self.settings[name]
        data = getattr(self.args, "data", None)
        if data:
            fs, path = fsspec.url_to_fs(posixpath.join(str(data), "settings.json"))
            with fs.open(path, "w") as f:
                json.dump({**self._kept_settings_(), name: on}, f)
        if name == "web access":
            for window in self.windows():
                if isinstance(window, claude.ClaudeWindow):
                    window.session.web = on
            self.status = ("web access on: Claude may search the web and fetch pages, from the next turn" if on
                           else "web access off: Claude reads the documents only, from the next turn")
        else:
            self.status = ("a session handed off goes to the cloud: it goes on there, the Mac free to sleep" if on
                           else "a session handed off goes to the phone by Remote Control: the Mac runs it, and must stay awake")

    def __wants_text__(self):
        """Typed into: a Claude session's window, whenever one is open -- its box, or its title -- besides what the disk's are."""
        return super().__wants_text__() or any(isinstance(w, self.TYPED) or getattr(w, "finding", None) is not None
                                               for w in self.windows())

    def __context_empty__(self, pos):
        """A right click on empty disk: Claude or Markdown, at *pos*; either then a box to type in, at the same place."""
        self.open_popup([(label, kind) for kind, (label, _) in self.NEW.items() if label],  # the commit box is the button's
                        lambda kind: self._type_new_(kind, pos), pos)

    def __submit_text__(self, text):
        """A text typed on empty disk: asked of Claude, as the first turn of a new session; a new file's name, or a new
        markdown's beginning; or a new directory's name."""
        if self.box_kind == "file":
            if notes.FILE_NAME.match(text.strip()):
                self.open_file(text.strip())
            else:
                self.open_note(text.strip() + "\n")
            return
        if self.box_kind == "commit":
            self.commit(text.strip())
            return
        if self.box_kind == "dir":
            self.make_dir(text.strip())
            return
        window = self._new_claude_()
        self._send_claude_(window, text.strip())

    def __drop_file__(self, path):
        """A file dragged onto the window and dropped: uploaded, as Upload's box would."""
        self.upload(path)

    def __point_shown__(self, i):
        """A Claude conversation's turn: while Claude is shown. A file or a directory: in the directory open, itself -- not
        deeper."""
        point = self.snap.points[i] if self.snap.points else {}
        kind, rel = point.get("kind"), point.get("rel")
        if kind == TURN:
            return self.sessions_shown
        if rel is None:  # a text typed in as a point of its own: no place in the tree
            return True
        return posixpath.dirname(rel) == self.cwd

    def __point_shape__(self, i):
        """A file, a circle; a directory, a square; a Claude conversation's turn, a diamond."""
        kind = (self.snap.points[i] if self.snap.points else {}).get("kind")
        return "diamond" if kind == TURN else "square" if kind == DIR else "circle"

    def __points_emphasis__(self):
        """A Claude conversation's turns, as where it is: away -- in the cloud, as its file says, or on the phone -- faint;
        open here, in a window, bright; here and closed, as ever."""
        if self.snap is None or not self.snap.points:
            return {}
        remote = {h.session.id for h in self.handoffs.values()}
        open_ = {w.session.md_url for w in self.windows() if isinstance(w, claude.ClaudeWindow) and w.handoff is None}
        away = {w.session.md_url for w in self.windows() if isinstance(w, claude.ClaudeWindow) and w.handoff is not None}
        out = {}
        for i, p in enumerate(self.snap.points):
            if p.get("kind") != TURN:
                continue
            path = p.get("path")
            if path in away or (path not in open_ and (p.get("away") or p.get("session") in remote)):
                out[i] = "faint"
            elif path in open_:
                out[i] = "bright"
        return out

    def __points_styles__(self):
        """The points menu's marks: every Claude conversation's turn -- faint where it is away, bright where it is open
        here, as on the disk -- and "here" for the rest of them, here and closed; files and directories, none."""
        emphasis = self.__points_emphasis__()
        return {i: emphasis.get(i, "here") for i, p in enumerate(self.snap.points if self.snap is not None else ())
                if p.get("kind") == TURN}

    def __point_label__(self, i):
        """A file's or a directory's name, in the directory open -- a directory's with a / -- any other point's, as ever."""
        point = self.snap.points[i] if self.snap.points else {}
        rel = point.get("rel")
        if rel is None or point.get("kind") == TURN:
            return super().__point_label__(i)
        return posixpath.basename(rel) + ("/" if point.get("kind") == DIR else "")

    def path_parts(self):
        """The directory open, as the path bar shows it: --dir's name, then each directory down to it."""
        name = posixpath.basename(self.root(self.args).rstrip("/")) or self.root(self.args)
        return [name, *(self.cwd.split("/") if self.cwd else [])]

    def open_dir(self, rel):
        """The directory *rel*, relative to --dir -- "" for --dir itself -- open: its own files and directories shown, no others."""
        self.cwd = rel.strip("/")
        self.reshow()

    def up(self):
        """The directory open's parent, open."""
        self.open_dir(posixpath.dirname(self.cwd))

    def toggle_sessions(self):
        """Claude conversations' turns hidden, or shown again."""
        self.sessions_shown = not self.sessions_shown
        self.sessions_button.label = "hide Claude" if self.sessions_shown else "show Claude"
        self.reshow()

    def __point_datetime__(self, i):
        """When a document was last changed; a branch's last turn, when it was saved: its front matter's `updated`; any other turn, none."""
        point = self.snap.points[i] if self.snap.points else {}
        if point.get("kind") == TURN and not point.get("updated"):
            return None
        updated = point.get("updated")
        if updated:
            return str(updated).replace("T", " ")[:16]
        mtime = point.get("mtime")
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)) if mtime else None

    def __point_tooltip__(self, i):
        """A turn's: its label, its conversation's title and which turn of it, and the beginning of its question; any other point's, as every point's."""
        point = self.snap.points[i] if self.snap.points else {}
        if point.get("kind") != TURN:
            return super().__point_tooltip__(i)
        asked = " ".join(point.get("asked", "").split())
        asked = asked if len(asked) <= ASKED_CHARS else asked[: ASKED_CHARS - 1] + "…"
        which = f"Claude · {point.get('title')} · its turn {point.get('turn', 0) + 1}" + (" -- a branch" if point.get("above") else "")
        cloud = ("its branch is in the cloud: open its last turn here to take it back" if point.get("away") else
                 "its branch has a cloud session: opened, what was said there comes here; handed off, it goes on there"
                 if point.get("cloud") else None)
        return "\n".join(t for t in (self.snap.summaries[i], which, cloud, self.sublabel(i, full=True), asked) if t)

    def __animating__(self):
        return self.windows()

    def __idle__(self, now):
        """Now and then -- every POLL_S -- GitHub polled, in the background, for what another computer did (`_poll_`)."""
        if self.args is None or claude.github_repo(self.root(self.args)) is None:
            return
        if self._polled_ is None or now - self._polled_ >= self.POLL_S:
            self._polled_ = now
            self._poll_()

    def _poll_(self):
        """Who has each conversation, and how far GitHub is ahead, fetched: a status saying so, where commits came."""
        root = self.root(self.args)

        subdir, first, engine, put = self.claude_dir(self.args), self._cloud_seen_ is None, self.engine, self.worker.events.put

        def job():
            if first:  # once a run: CLAUDE.md says what a session begun in the cloud does (`claude.install_cloud_instructions`)
                written = claude.install_cloud_instructions(root, subdir)
                if written:
                    claude.commit_files(root, written, "hyp: CLAUDE.md, for conversations begun in the cloud")
            found = claude.owners(root)
            claude.fetch(root)
            begun, seen = claude.cloud_begun(root, subdir, self._cloud_seen_)
            if begun:
                top = claude.repository(root)[0]
                claude.commit_files(root, [os.path.relpath(u, top) for u in begun], "hyp: conversations begun in the cloud")
                for url in begun:
                    try:
                        claude.claim(root, url, claude.CLOUD, force=True)  # where it is: in the cloud
                    except claude.Failed:
                        pass
                if engine is not None:
                    engine.refresh(self.worker.status)
                    put(("snapshot", (engine.snapshot(), None)))
            return found, claude.behind(root) or 0, begun, seen

        def done(said):
            self.owners, behind, begun, self._cloud_seen_ = said
            if behind and behind != self.behind:
                self.status = (f"GitHub has {behind} commit{'s' * (behind != 1)} from another computer: "
                               "push brings them in")
            self.behind = behind
            if begun:
                n = len(begun)
                self.status = f"{n} conversation{'s' * (n != 1)} begun in the cloud: on the disk, to open"

        self.run_async(job, done, lambda e: None)  # offline, say: polled again later

    # 2. Placing ----------------------------------------------------------------

    def windows(self):
        return [*self.tiles.values(), *([self.center] if self.center else [])]

    def open_claude(self, session=None):
        """A Claude session's window, in the middle: *session*, to go on with, or a new one; in place of the center's window.

        One at a time: without *session*, the one open, wherever it is; with
        one, any other open is closed -- saved -- first.
        """
        open_ = self._claude_window_()
        if session is None and open_ is not None:
            window = open_
            self.bring_to_front("center" if window is self.center else "tiles")
        else:
            args = self.args
            session = session or claude.Session(self.root(args), self.claude_dir(args))
            session.web = self.settings.get("web access", False)
            window = claude.ClaudeWindow(session, self._send_claude_, self._rename_claude_, self._hand_off_, self._take_back_)
            window.hands_off_on_close = lambda: self._hands_off_on_close_(window)
            self._reclaim_(window)
            window.account = self.claude_account  # as last read, until read again: an account switched to since is shown
            self.run_async(claude.account, lambda said: self._account_(window, said))
            for other in {id(w): w for w in (open_, self.center) if w is not None}.values():
                self._close_(other)
            self.center, self.expanded = window, False
            self.bring_to_front("center")
        window._render_(follow=True)  # at the end: the box goes on from there
        self.focus = window

    def open_note(self, text):
        """A new markdown, begun with *text*: saved at once, in the directory scanned, and opened in the middle to go on writing."""
        self._open_written_(notes.Note(posixpath.join(self.root(self.args), self.cwd).rstrip("/"), text))

    def open_file(self, name):
        """A new file named *name* -- `solver.py`, or `path/to/solver.py`, its directories made -- empty, in the directory
        open (or, *name* beginning `/`, in --dir): saved at once, and opened in the middle to write."""
        rel = name.lstrip("/") if name.startswith("/") else posixpath.join(self.cwd, name)
        where = posixpath.join(self.root(self.args), posixpath.dirname(rel)).rstrip("/")
        self._open_written_(notes.Note.named(where, posixpath.basename(rel)))

    def edit(self, i):
        """Point *i*'s file, opened to edit in the middle, as a new file is: saved at Cmd+S and as it closes, checked in then."""
        url = self.snap.points[i]["path"]
        try:
            note = notes.Note.existing(url)
        except OSError as e:
            self.status = f"edit: could not read {url}: {e}"
            return
        self._open_written_(note)

    def ask_commit(self):
        """What changed under --dir, as a commit message to commit it all with: in a box, beneath the button, to edit."""
        try:
            found = claude.changes(self.root(self.args))
        except claude.Failed as e:
            self.status = f"commit: {e}"
            return
        if not found:
            self.status = "commit: nothing changed under --dir since the last commit"
            return
        self._type_new_("commit", (self.commit_button.button.x - 200, self.commit_button.button.bottom + 8))
        self.box.text = claude.change_message(found)

    def commit(self, message):
        """Everything under --dir committed, as it is, with *message* -- what changed, said, where it is blank: not pushed."""
        root = self.root(self.args)

        def job():
            found = claude.changes(root) or []
            if not found:
                return "commit: nothing changed under --dir since the last commit"
            try:
                commit = claude.commit_all(root, message or claude.change_message(found))
            except claude.Failed as e:
                return f"commit: {e}"
            return f"committed {commit}: {len(found)} file{'s' * (len(found) != 1)} -- push sends it to GitHub"

        self.run_async(job, lambda said: setattr(self, "status", said))

    def push(self):
        """--dir's commits pushed to GitHub: what the cloud sessions see."""
        root = self.root(self.args)

        def job():
            try:
                return claude.push(root)
            except claude.Failed as e:
                return f"push: {e}"

        self.run_async(job, lambda said: setattr(self, "status", said))

    def _to_cloud_(self, go, what, pos=None):
        """*go*, a hand-off of *what* to the cloud -- once everything under --dir is committed and pushed, as a cloud session
        sees only what GitHub has. Where that pushes more than the conversations -- other changes, or commits not pushed --
        a menu asks first, saying what; otherwise it goes on at once."""
        root = self.root(self.args)
        try:
            found = claude.changes(root) or []
            behind = claude.unpushed(root) or 0
        except claude.Failed as e:
            self.status = f"to the cloud: {e}"
            return
        ours = {p.get("path") for p in (self.snap.points if self.snap is not None else ()) if p.get("kind") == TURN}
        others = [(how, path) for how, path in found if posixpath.join(root, path) not in ours]
        if not others and not behind:
            go()
            return
        items = [(f"Hand off {what} to the cloud?", None),
                 (f"  !! first, everything under --dir is committed and pushed to {claude.github_repo(root)}:", None)]
        if others:
            items.append((f"  {claude.change_message(others)[len('hyp: '):]}", None))
        if behind:
            items.append((f"  and {behind} commit{'s' * (behind != 1)} not pushed yet", None))
        items += [("Commit, push and hand off", "go"), ("Cancel: nothing committed or pushed", None)]

        def picked(pick):
            if pick != "go":
                return

            def job():
                if found:
                    claude.commit_all(root, claude.change_message(found))
                return claude.push(root)

            def then(said):
                self.status = said
                go()

            self.run_async(job, then, lambda e: setattr(self, "status", f"to the cloud: not handed off -- {e}"))

        self.open_popup(items, picked, pos or pygame.mouse.get_pos())

    def ask_delete(self, i, pos):
        """Point *i*'s file -- or, a turn, its whole conversation and every branch going on from it -- to delete, asked
        again first, at *pos*: what goes, and whether git can bring it back. Refused, a conversation in the cloud or open."""
        point = self.snap.points[i]
        urls = self._conversation_urls_(point["path"]) if point.get("kind") == TURN else [point["path"]]
        root = self.root(self.args)
        names = [posixpath.relpath(u, root) if str(u).startswith(root.rstrip("/") + "/") else u for u in urls]
        if point.get("kind") == TURN:
            away = [p for p in self.snap.points if p.get("kind") == TURN and p.get("path") in urls and p.get("away")]
            if away:
                self.status = "delete: not while it is in the cloud -- open it here to take it back first"
                return
            if any(isinstance(w, claude.ClaudeWindow) and w.session.md_url in urls for w in self.windows()):
                self.status = "delete: its window is open -- close it first"
                return
        kept = claude.tracked(root, urls)
        what = (f"the conversation {names[0]}" if point.get("kind") == TURN else names[0])
        items = [(f"Delete {what}?", None)]
        if len(urls) > 1:
            items.append((f"  and {len(urls) - 1} branch{'es' * (len(urls) > 2)} going on from it: {', '.join(names[1:4])}"
                          + (" …" if len(urls) > 4 else ""), None))
        if kept is None:
            items.append(("  !! --dir is no repository hyp checks in to: it CANNOT be brought back", None))
        elif set(urls) - kept:
            items.append(("  !! not committed to git: it CANNOT be brought back", None))
        else:
            items.append(("  its deletion is committed; git can bring it back", None))
        items += [("Delete it", "delete"), ("Cancel: keep it", None)]
        self.open_popup(items, lambda pick: self.delete(urls, names) if pick == "delete" else None, pos)

    def delete(self, urls, names):
        """The files at *urls* -- *names*, as said -- deleted, the deletion checked in where git keeps them, and the disk
        brought up to date; the status saying how to bring them back."""
        root, engine, put = self.root(self.args), self.engine, self.worker.events.put

        def job():
            for url in urls:
                fs, path = fsspec.url_to_fs(url)
                if fs.exists(path):
                    fs.rm(path)
            try:
                commit, rels = claude.remove_files(root, urls, f"hyp: deleted {', '.join(names)}")
            except claude.Failed as e:
                commit, rels, said = None, [], f"not checked in: {e}"
            else:
                said = None
            if engine is not None:
                engine.refresh(self.worker.status)
                put(("snapshot", (engine.snapshot(), None)))
            back = f"to bring it back: git -C {root} checkout {commit}~1 -- {' '.join(rels)}" if commit else \
                "not under git: gone for good"
            return " · ".join(p for p in (f"deleted {', '.join(names)}", said or back) if p)

        self.run_async(job, lambda said: setattr(self, "status", said))

    def _conversation_urls_(self, url):
        """The conversation at *url*'s file, and every branch going on from it, at any depth: their files."""
        out, todo = [], [url]
        while todo:
            u = todo.pop(0)
            if u in out:
                continue
            out.append(u)
            todo += sorted({p["path"] for p in self.snap.points
                            if p.get("kind") == TURN and p.get("above") and p.get("above").split("#")[0] == u})
        return out

    def make_dir(self, name):
        """A new directory *name* -- `results`, or `ml/vae`, its parents made -- empty, in the directory open (or, *name*
        beginning `/`, in --dir), opened. Where --dir is a repository hyp hands off from, an empty `.gitkeep` in it, checked
        in: git keeps no empty directory. One there already is refused."""
        rel = posixpath.normpath(name.lstrip("/") if name.startswith("/") else posixpath.join(self.cwd, name)).strip("/")
        if not name.strip("/ ") or rel.startswith("..") or any(p.startswith(".") for p in rel.split("/")):
            self.status = f"directory: {name!r} is no name for one under --dir"
            return
        root = self.root(self.args)
        fs, top = fsspec.url_to_fs(root)
        where = posixpath.join(top, rel)
        if fs.exists(where):
            self.status = f"directory: {rel} is there already"
            return
        fs.makedirs(where, exist_ok=True)
        self.open_dir(rel)
        engine, put = self.engine, self.worker.events.put

        def job():
            said = None
            if claude.github_repo(root) is not None and "://" not in root:
                keep = posixpath.join(where, ".gitkeep")
                fs.touch(keep)
                said = self._check_in_(posixpath.join(root, rel, ".gitkeep"), f"hyp: {rel}/, a new directory")
            if engine is not None:
                engine.refresh(self.worker.status)
                put(("snapshot", (engine.snapshot(), None)))
            return " · ".join(p for p in (f"made {rel}/", said) if p)

        self.run_async(job, lambda said: setattr(self, "status", said))

    def upload(self, path):
        """The file at *path*, on this computer, copied into the directory scanned under its own name -- refused, a file
        of that name there already -- checked in where the directory is a repository hyp hands off from, and the disk brought up to date."""
        local = os.path.abspath(os.path.expanduser(path.strip().strip("'\"")))
        if not os.path.isfile(local):
            self.status = f"upload: no file at {local}"
            return
        root, engine, put = posixpath.join(self.root(self.args), self.cwd).rstrip("/"), self.engine, self.worker.events.put
        name = os.path.basename(local)
        fs, top = fsspec.url_to_fs(root)
        if fs.exists(posixpath.join(top, name)):
            self.status = f"upload: {name} is in {root} already -- not copied: rename one of them first"
            return

        def job():
            fs.makedirs(top, exist_ok=True)
            fs.put_file(local, posixpath.join(top, name))
            url = posixpath.join(root, name)
            said = self._check_in_(url, f"hyp: {posixpath.join(self.cwd, name)}, uploaded")
            if engine is not None:
                engine.refresh(self.worker.status)
                put(("snapshot", (engine.snapshot(), None)))
            return " · ".join(p for p in (f"uploaded {name}", said) if p)

        self.run_async(job, lambda said: setattr(self, "status", said))

    def _open_written_(self, note):
        """*note*, a file to write, saved at once and opened in the middle -- in place of the center's window."""
        # As sessions are, with fsspec's own options; a name kept, the file renamed and the disk brought up to date.
        window = notes.NoteWindow(note, self._save_note_, lambda w: self._file_(w.note))
        if self.center is not None:
            self._close_(self.center)
        self.center, self.expanded = window, False
        self.bring_to_front("center")
        self.focus = window
        if note.url is None:  # a new one: saved at once; one opened to edit is as it was
            self._file_(window.note)

    def _check_in_(self, url, message):
        """The file at *url* committed and pushed, where the directory is a repository hyp hands off from: what to say of it."""
        try:
            return claude.check_in(self.root(self.args), url, message)
        except claude.Failed as e:
            return f"not checked in: {e}"

    def move(self, window, slot):
        """Put the open *window* at *slot* -- "center", filling the area, or one of SLOTS -- in place of the windows it would overlap there."""
        self.tiles = {s: w for s, w in self.tiles.items() if w is not window}
        if window is self.center:
            self.center = None
        if slot == "center":
            if self.center is not None:
                self._close_(self.center)
            self.center, self.expanded = window, True
            self.bring_to_front("center")
        else:
            for other in [s for s in self.tiles if _overlap_(s, slot)]:
                self._close_(self.tiles[other])
            self.tiles[slot] = window
            self.bring_to_front("tiles")
        self.focus = window

    def ask_about(self, i):
        """A new Claude session about document *i*: its path, relative to the directory scanned, typed in the box, for the question to follow."""
        path = self.snap.points[i].get("path") or self.snap.summaries[i]
        root = self.root(self.args)
        rel = posixpath.relpath(path, root) if str(path).startswith(root.rstrip("/") + "/") else path
        self._new_claude_().text = f"About {rel}: "

    def place(self, i, slot):
        """Open document *i* at *slot* -- "center", or one of SLOTS -- in place of any window there, its layer brought to the front."""
        point = self.snap.points[i]
        url, kind = point.get("path"), point.get("kind", "markdown")
        when = self.__point_datetime__(i)
        window = DocWindow(self.snap.summaries[i], " · ".join(p for p in (when, url) if p))
        window.title_color = self.title_color(i)
        if slot == "center":
            if self.center is not None:
                self._close_(self.center)  # a Claude session is saved, not dropped
            self.center, self.expanded = window, False
            self.bring_to_front("center")
        else:
            for other in [s for s in self.tiles if _overlap_(s, slot)]:
                self._close_(self.tiles[other])  # a Claude session there is saved, not dropped
            self.tiles[slot] = window
            self.bring_to_front("tiles")
        self.focus = window
        if url is None:  # no file: a text added to the store as a point of its own, as hyp did with a typed one
            window.set_doc(MarkdownDoc(self.snap.texts[i]))
            return
        turn = point.get("turn") if kind == TURN else None

        def show(doc):
            window.set_doc(doc)
            if turn is not None:
                window.pin_heading("You", turn)  # a turn's session, shown at the turn

        self.run_async(lambda: load(url, kind), show)

    def all_to_cloud(self):
        """Every branch on the disk handed off to the cloud, a cloud session each, so that any of them can be gone on with there.

        A branch -- a conversation's file -- goes whole: its cloud session told
        to read it, and its parents up to where it goes on from, and named by
        its first turn's label and its last turn's name (`_branch_name_`), so
        that the phone's list says which it is. One with a cloud session of its
        own already goes on in it (`claude.CloudHandoff.begin`). Its files are
        pushed once, first; the sessions are begun one at a time, as an engine
        job -- its bar in the middle of the window, Esc to stop it. Branches in
        the cloud already, or open here, are left as they are; what stops one
        is said, and the rest go on.
        """
        if not self.settings.get("hand off to the cloud"):
            self.status = "turn on hand off to the cloud, in settings, to send branches there"
            return
        open_here = {w.session.md_url for w in self.windows() if isinstance(w, claude.ClaudeWindow)}
        todo = list(dict.fromkeys(p["path"] for p in (self.snap.points if self.snap is not None else ())
                                  if p.get("kind") == TURN and not p.get("away") and p.get("path") not in open_here))
        if not todo:
            self.status = "every branch is in the cloud already"
            return
        self._to_cloud_(lambda: self._all_to_cloud_(todo, open_here), f"{len(todo)} branch{'es' * (len(todo) != 1)}")

    def _all_to_cloud_(self, todo, open_here):
        """`all_to_cloud`, once asked: *todo*, the branches' files, handed off."""
        args, put = self.args, self.worker.events.put
        root, subdir = self.root(args), self.claude_dir(args)
        names = {url: self._branch_name_(url) for url in todo}  # each cloud session's, on the phone

        def job(progress):
            progress(f"to the cloud: pushing {len(todo)} branch{'es' * (len(todo) != 1)}")
            top = claude.repository(root)[0]
            claude.push_files(root, sorted(os.path.relpath(url, top) for url in todo), "hyp: every branch, to the cloud")
            sent, problems = 0, []
            for n, url in enumerate(todo):
                progress(f"to the cloud: {names[url]}", n, len(todo))
                handoff = claude.CloudHandoff(claude.Session.load(url, root, subdir), names[url])
                handoff.begin(push=False)
                if handoff.problem is not None:
                    problems.append(handoff.problem)
                else:
                    sent += 1
            progress(f"{sent} branch{'es' * (sent != 1)} sent to the cloud" + (f"; not {len(problems)}: {problems[0]}" if problems else ""),
                     len(todo), len(todo))
            if self.engine is not None:
                self.engine.refresh(progress)  # the branches gone, as their files now say
                put(("snapshot", (self.engine.snapshot(), None)))

        self.worker.submit(job)

    def __before_quit__(self):
        """As hyp is closed, with sessions on remote and to the cloud: every conversation here -- open, or closed and not away
        -- handed off to the cloud, so that none is left behind on a Mac that may sleep. The open windows' first saved; one
        Claude is answering in is left. One job, its bar in the middle -- "handing off before quitting", a conversation at a
        time -- Esc to stop it; what stops it said, hyp left open, and closing it again quits as it is."""
        if self._quit_anyway_ or self.args is None or not (self.settings.get("sessions on remote")
                                                          and self.settings.get("hand off to the cloud")):
            return False
        root, subdir = self.root(self.args), self.claude_dir(self.args)
        if claude.github_repo(root) is None:
            return False
        windows = [w for w in self.windows() if isinstance(w, claude.ClaudeWindow)]
        for w in windows:
            w.close_input()
            if w.session.dirty():
                w.session.save()
        busy = {w.session.md_url for w in windows if w.busy()}
        away = {w.session.md_url for w in windows if w.handoff is not None}
        phone = {h.session.id for h in self.handoffs.values()}
        todo = [w.session.md_url for w in windows if w.handoff is None and w.session.resumable and not w.busy()]
        todo += [p["path"] for p in (self.snap.points if self.snap is not None else ())
                 if p.get("kind") == TURN and p.get("path") and not p.get("away") and p.get("session") not in phone]
        todo = [u for u in dict.fromkeys(todo) if u not in busy and u not in away and os.path.exists(u)]
        if not todo:
            return False
        names = {url: self._branch_name_(url) for url in todo}

        def job(progress):
            n = len(todo)
            progress(f"handing off before quitting: pushing {n} conversation{'s' * (n != 1)}", 0, n)
            top = claude.repository(root)[0]
            claude.push_files(root, sorted(os.path.relpath(url, top) for url in todo), "hyp: every conversation, to the cloud")
            problems = []
            for k, url in enumerate(todo):
                progress(f"handing off before quitting: {names[url]}", k, n)
                handoff = claude.CloudHandoff(claude.Session.load(url, root, subdir), names[url])
                handoff.begin(push=False)
                if handoff.problem is not None:
                    problems.append(f"{names[url]}: {handoff.problem}")
            progress("handed off: quitting", n, n)
            return problems

        def stay(said):
            self.quitting, self._quit_anyway_ = False, True
            self.status = f"{said} -- close hyp again to quit as it is"

        def then(problems):
            if problems:
                k = len(problems)
                stay(f"{k} conversation{'s' * (k != 1)} not handed off -- {problems[0]}")

        self.run_loading(job, then, lambda line: stay(f"not handed off: {line}"), title="handing off before quitting …")
        return True

    def area(self):
        """Where windows go: between the top bar and the status line."""
        w, h = self.screen.get_size()
        return pygame.Rect(8, 36, w - 16, h - 36 - 28)

    def slot_rect(self, slot):
        a = self.area()
        if slot == "center":
            if isinstance(self.center, self.TYPED) and not self.expanded:
                f = self.CLAUDE_AREA ** 0.5  # each side: the area, a third
                return pygame.Rect(0, 0, round(a.width * f), round(a.height * f)).move_to(center=a.center)
            return a
        fx, fy, fw, fh = SLOTS[slot]
        r = pygame.Rect(a.x + round(fx * a.width), a.y + round(fy * a.height), round(fw * a.width), round(fh * a.height))
        return r.inflate(-GAP, -GAP)

    def _send_claude_(self, window, text):
        """Send *text* in *window*'s session, on a thread, the reply shown as it comes."""
        window.begin(text)
        window.session.web = self.settings.get("web access", False)
        put = self.worker.events.put

        def turn():
            """None once the reply is in; what went wrong, where the turn failed -- the text then put back to send again."""
            try:
                window.session.send(text, lambda t: put(("call", lambda: window.delta(t))), lambda: window.cancelled)
            except claude.Failed as e:
                return str(e)
            except Exception as e:  # unforeseen: in the window, and in the status line with its traceback
                said = f"{type(e).__name__}: {e}"  # now: *e* is gone once the except is left, before the call is made
                put(("call", lambda: window.finish(said)))
                raise
            return None

        def then(note):
            window.finish(note)
            # Read again after every turn: what Claude Code ran as then is whose the quota the turn said is.
            self.run_async(claude.account, lambda said: self._account_(window, said, turn=True))
            if note is None:
                self._file_(window.session)

        self.run_async(turn, then)

    def _new_claude_(self):
        """A new session's window, in the middle -- in place of any open, which is saved -- and the window."""
        args = self.args
        self.open_claude(claude.Session(self.root(args), self.claude_dir(args)))
        return self._claude_window_()

    def _claude_window_(self):
        """The Claude session's window open, wherever it is -- the center or a tile -- or None."""
        return next((w for w in self.windows() if isinstance(w, claude.ClaudeWindow)), None)

    def _hand_off_(self, window, ask=True):
        """Hand *window*'s session off: to the cloud (`claude.CloudHandoff`), or, the setting off, to the phone by Remote Control
        (`claude.Handoff`), its QR code in the window either way. With *ask* -- a hand-off by hand -- one to the cloud asks
        first where it would push more than the conversation (`_to_cloud_`); without -- the window closing -- it hands off
        the conversation alone, at once."""
        if not window.session.resumable:
            window.note = "nothing to hand off yet: send a first message, then hand it off"
            return
        # Saved before it goes: the file holds everything said here, written now, not once a job gets to it.
        window.session.save()
        self._file_(window.session)  # embedded, in the background
        window.note = None
        window.session.web = self.settings.get("web access", False)
        if self.settings.get("hand off to the cloud"):
            def go():
                window.handoff = claude.CloudHandoff(window.session, self._branch_name_(window.session.md_url))
                window.handoff.start()  # pushed, and begun, on a thread of its own

            if ask:
                self._unless_elsewhere_(window, lambda: self._to_cloud_(go, f"“{window.session.title()}”"))
            else:
                go()
            return
        window.handoff = claude.Handoff(window.session, self._branch_name_(window.session.md_url))
        before = window.session.id
        window.handoff.start()
        if window.session.id != before:
            window.session.save()  # a fresh copy of it handed off: its id, the copy's, in the markdown
        # Read again as it goes: whose claude.ai it goes to, said on its panel, is who Claude Code is logged in as now.
        self.run_async(claude.account, lambda said: self._account_(window, said))

    def _take_back_(self, window, then=None):
        """Bring *window*'s session back: from the cloud (`CloudHandoff.take_back`), or from the phone, Claude Code there ended;
        the turns made there added, and filed. What stops it is said in the window, the session left where it is."""
        handoff = window.handoff
        cloud = getattr(handoff, "cloud", False)

        def back():
            try:
                if cloud:
                    return (*handoff.take_back(), None)
                handoff.stop()
                return window.session.take_back(handoff.started), None, None
            except claude.Failed as e:
                return None, None, str(e)

        def done(result):
            n, branch, problem = result
            if problem is not None:
                window.note = f"not taken back: {problem}"
                return
            window.handoff = None
            window.note = f"{n} turn{'s' * (n != 1)} from the {'cloud' if cloud else 'phone'}" if n else None
            if branch is not None:  # both went on: the cloud's turns, a branch of their own
                window.note = (f"{n} turn{'s' * (n != 1)} from the cloud, which went on from turn {branch.fork} as this did: "
                               f"they are a branch of their own, {branch.title()}")
            window._render_(follow=True)
            if window.session.resumable:
                self._file_(window.session)  # its turns, or that it is back: in its file -- a new branch's, made there
            if then is not None:
                then()

        if cloud:
            window.note = "taking it back from the cloud …" if window.session.away else "what was said in its cloud session, coming …"
        self.run_async(back, done)

    def __snapshot_arrived__(self):
        """As the points come in: the turns Claude has not named yet, named (`_name_turns_`); and the first time, every
        Claude conversation among them put on remote, but one open here."""
        self._name_turns_()
        if self._remoted_ or not self.settings.get("sessions on remote") or self.snap is None:
            return
        if self.settings.get("hand off to the cloud"):
            return  # a cloud session each, at every start: handed off as their windows close, or by **remote**
        self._remoted_ = True
        urls = list(dict.fromkeys(p["path"] for p in self.snap.points if p.get("kind") == TURN and p.get("path")))
        labels = {url: self._branch_name_(url) for url in urls}  # each session's name on the phone
        root, subdir, web = self.root(self.args), self.claude_dir(self.args), self.settings.get("web access", False)

        def open_here(session):
            return any(isinstance(w, claude.ClaudeWindow) and w.session.md_url == session.md_url for w in self.windows())

        def job():
            handed = []
            for url in urls:  # one at a time: each is a Claude Code started, and its conversation copied where it must be
                try:
                    session = claude.Session.load(url, root, subdir)
                except (OSError, ValueError):
                    continue
                if open_here(session) or session.id in self.handoffs:
                    continue
                claude.carry_over(session.id)
                if claude.conversation_path(session.id) is None:
                    continue  # no record of it to resume: it stays here
                before = session.id
                session.web = web
                handoff = claude.Handoff(session, labels.get(url))
                handoff.start()
                if session.id != before:
                    session.save()  # a fresh copy of it gone: its id in the markdown, for when it is taken back
                handed.append(handoff)
            return handed

        def done(handed):
            for handoff in handed:
                if open_here(handoff.session):  # opened here meanwhile: it stays here
                    handoff.stop()
                else:
                    self.handoffs[handoff.session.id] = handoff
            n = len(self.handoffs)
            self.status = f"on remote: {n} Claude session{'s' * (n != 1)} -- open one here to take it back"

        self.run_async(job, done)

    def _claim_(self, window):
        """*window*'s conversation, opened here, claimed on GitHub for this computer, in the background: where another has
        it, the window says who -- it goes on there, and two going on at once fork it."""
        url, root = window.session.md_url, self.root(self.args)
        if claude.github_repo(root) is None or not os.path.exists(url):
            return

        def done(who):
            if who is not None:
                window.note = f"open on {who} too: what is said in both forks it -- close it there, or here"
                self._take_anyway_(window, who, None, f"“{window.session.title()}” is open on {who} too")

        self.run_async(lambda: claude.claim(root, url), done, lambda e: None)

    def _unless_elsewhere_(self, window, then):
        """*then*, unless another computer has *window*'s conversation, as GitHub says now: if one does, a menu offers to
        take it anyway (`_take_anyway_`), and *then* once taken. GitHub not to be asked: *then* at once."""
        url, root = window.session.md_url, self.root(self.args)
        if claude.github_repo(root) is None or not os.path.exists(url):
            then()
            return

        def done(who):
            if who in (None, claude.machine(), claude.CLOUD):
                then()
            else:
                self._take_anyway_(window, who, then, f"“{window.session.title()}” is {who}'s: open there, or left claimed "
                                                       "by a hyp that stopped")

        self.run_async(lambda: claude.owner(root, url), done, lambda e: then())

    def _take_anyway_(self, window, who, then, said):
        """A menu, at the mouse, saying *said*: **Take it anyway** claims *window*'s conversation from *who* -- a claim left
        behind, or a computer to fork from -- then *then*, if any; **Leave it** leaves it theirs."""
        url, root = window.session.md_url, self.root(self.args)
        items = [(said, None), (f"  taken, what is said here and on {who} forks it", None),
                 ("Take it anyway", "take"), (f"Leave it {who}'s", None)]

        def picked(pick):
            if pick != "take":
                return

            def done(_):
                window.note = f"taken from {who}"
                if then is not None:
                    then()

            self.run_async(lambda: claude.claim(root, url, force=True), done,
                           lambda e: setattr(window, "note", f"not taken: {e}"))

        self.open_popup(items, picked, pygame.mouse.get_pos())

    def _reclaim_(self, window):
        """A session reopened here: taken back from the phone or the cloud, if it is there; else what was said elsewhere since it
        was saved, added.

        A conversation here, its cloud session only kept -- to go on in again
        -- is not teleported: a teleport is slow, and every reopen would pay
        it. What was said in that cloud session meanwhile comes home as it is
        next handed off (`CloudHandoff._resume_`).
        """
        handoff = self.handoffs.pop(window.session.id, None)
        if handoff is None and window.session.cloud and window.session.away:
            handoff = claude.CloudHandoff(window.session, self._branch_name_(window.session.md_url))  # since hyp last ran: as its file says
        if handoff is not None:
            window.handoff = handoff
            self._take_back_(window)
            return
        self._claim_(window)
        since = window.session.saved_at()
        if since is None:
            return

        def done(n):
            if n:
                window.note = f"{n} turn{'s' * (n != 1)} from elsewhere, since it was saved"
                window._render_(follow=True)
                self._file_(window.session)

        self.run_async(lambda: window.session.take_back(since), done)

    def _type_new_(self, kind, pos):
        """The box of a right click on empty disk, for *kind* -- "claude" or "markdown" -- at *pos*."""
        self.box_kind = kind
        self.box = TextBox(pos, self.NEW[kind][1])

    def _save_note_(self, window):
        if window.note.dirty():
            self._file_(window.note)

    def _rename_claude_(self, window):
        """A session's title kept: filed at once -- its point relabeled -- unless a turn is in flight, which files it as it ends."""
        if not window.busy() and window.session.dirty():
            self._file_(window.session)

    def _account_(self, window, said, turn=False):
        """*said*, `claude.account`'s answer, as *window*'s account -- and, read just after a turn, as whose its quota is."""
        self.claude_account = window.account = said or "account: unknown (claude auth status said nothing)"
        if turn and window.session.plan:
            window.session.plan_account = window.account

    def _file_(self, session, check_in=False):
        """Save *session* and bring the disk up to date with it -- its new turn embedded, the layout nudged -- in the background,
        the window usable meanwhile. With *check_in*, a file written here (`notes.Note`) is also committed and pushed, where
        the directory is a repository hyp hands off from -- and only once it has changed since it last was."""
        engine, put = self.engine, self.worker.events.put
        changed = session.dirty() if check_in else True  # filed as asked, but for a closing file's, saved only if changed
        checking = check_in and session.text != getattr(session, "checked_in", None)
        if not changed and not checking:
            return

        def job():
            if isinstance(session, notes.Note) and check_in and changed and session.changed_on_disk():
                # Closing, and the file changed on disk since: neither written over nor lost -- set aside, not checked in.
                aside = session.save_aside()
                return f"{posixpath.basename(session.url)} changed on disk since it was opened: yours is beside it, " \
                       f"{posixpath.basename(aside)} -- not checked in"
            try:
                url = session.save() if changed or session.url is None else session.url
            except notes.Changed as e:
                return f"not saved: {e}"
            said = None
            if checking:
                said = self._check_in_(url, f"hyp: {posixpath.basename(url)}")
                if not (said or "").startswith("not "):
                    session.checked_in = session.saved
            if engine is not None and changed:
                engine.refresh(self.worker.status)  # a turn added moves points; a title given only relabels: shown anew either way
                put(("snapshot", (engine.snapshot(), None)))
            return " · ".join(p for p in (f"saved and embedded {posixpath.basename(url)}" if changed else None, said) if p) \
                or f"{posixpath.basename(url)}: as it was"

        self.run_async(job, lambda said: setattr(self, "status", said))

    def _name_turns_(self):
        """The turns on the disk Claude has not named yet, named -- WORDS_BATCH at a time, in the background -- and the disk relabeled.

        One naming at a time; questions it could not name are not asked again
        till hyp starts again, and why is said in the status line.
        """
        if self._naming_ or self.snap is None:
            return
        todo = list({p["digest"]: (p["digest"], p.get("asked", ""), p.get("answered", "")) for p in self.snap.points
                     if p.get("kind") == TURN and not p.get("named") and p.get("digest") and p["digest"] not in self._unnamed_}.values())
        if not todo:
            return
        self._naming_ = True
        engine, put, status = self.engine, self.worker.events.put, self.worker.status

        def job():
            status(f"Claude is naming {len(todo)} turn{'s' * (len(todo) != 1)}")
            try:
                self._words_(todo, ask=True)
            except claude.Failed as e:
                self._unnamed_.update(d for d, _, _ in todo)
                return f"turns named by their first words: Claude could not name them: {e}"
            if engine is not None:
                engine.refresh(status)  # relabeled: nothing moves, but the disk is shown anew
                put(("snapshot", (engine.snapshot(), None)))
            return f"{len(todo)} turn{'s' * (len(todo) != 1)} named"

        def done(said):
            self._naming_ = False
            self.status = said

        self.run_async(job, done)

    def _words_(self, turns, ask):
        """The few words naming each of *turns* -- `(digest, asked, answered)`, as `turn_digest` keys them -- and how many are not Claude's.

        Claude's are kept, by each turn's digest, in the corpus's words.json.
        With *ask*, those it has not named are asked of it, WORDS_BATCH at a
        time -- each by its question and the start of its answer -- and kept
        as each batch is named; a turn it has not named is named by its
        question's first words. Raises `claude.Failed` where Claude cannot say.
        """
        names = self._names_()
        todo = list(dict.fromkeys(n for n, (d, _, _) in enumerate(turns) if d not in names))
        if todo and ask:
            for b in range(0, len(todo), WORDS_BATCH):
                batch = todo[b : b + WORDS_BATCH]
                listed = "\n".join(f"{m + 1}. User: {' '.join(turns[n][1].split())[:QUESTION_CHARS]} || "
                                   f"Claude: {' '.join(turns[n][2].split())[:ANSWER_CHARS]}" for m, n in enumerate(batch))
                reply = claude.ask(WORDS.format(n=len(batch), turns=listed))
                said = _named_lines_(reply, len(batch))
                if said is None:
                    raise claude.Failed(f"its answer was not {len(batch)} lines: {reply[:200]}")
                names.update({turns[n][0]: w for n, w in zip(batch, said)})
                self._keep_names_()
            todo = []
        return [names.get(d) or _first_words_(q) for d, q, _ in turns], len(todo)

    def _names_(self):
        """`names`, read from the corpus's words.json the first time: {} without one."""
        if self.names is None:
            self.names = read_names(getattr(self.args, "data", None))
        return self.names

    def _keep_names_(self):
        data = getattr(self.args, "data", None)
        if data:
            fs, path = fsspec.url_to_fs(posixpath.join(str(data), "words.json"))
            with fs.open(path, "w") as f:
                json.dump(self.names, f)

    def _branch_name_(self, url):
        """The name a handoff of the branch saved at *url* goes by: its first turn's label, then `→` and its last turn's name.

        So the phone's list says which branch of which conversation each is:
        `QM: MEAS › Wigner's friend → GRW collapse`. A branch of one turn is
        named by its label; one not on the disk, None.
        """
        if self.snap is None:
            return None
        turns = sorted((p.get("turn", 0), self.snap.summaries[i], p.get("words", "")) for i, p in enumerate(self.snap.points)
                       if p.get("kind") == TURN and p.get("path") == url)
        if not turns:
            return None
        first, last = turns[0], turns[-1]
        return first[1] if len(turns) == 1 else f"{first[1]} → {last[2]}"

    def _kept_settings_(self):
        """The settings kept with the corpus, in its settings.json: {} without one."""
        data = getattr(self.args, "data", None)
        if not data:
            return {}
        fs, path = fsspec.url_to_fs(posixpath.join(str(data), "settings.json"))
        try:
            kept = json.loads(fs.cat_file(path))
        except (FileNotFoundError, ValueError):
            return {}
        return kept if isinstance(kept, dict) else {}

    def _hands_off_on_close_(self, window):
        """Whether closing *window* by its right × -- or Esc -- hands its session off, as `_close_` would."""
        return bool(window.handoff is None and self.settings.get("sessions on remote") and window.session.resumable
                    and not window.busy())

    def _close_(self, window, hand_off=True):
        """Close *window*, saving what it holds. A Claude session's, with *hand_off* -- its right ×, or Esc -- is handed off
        too, where the settings say so (`_hands_off_on_close_`); without -- its left × -- it stays here, unclaimed."""
        if isinstance(window, notes.NoteWindow):
            window.sync()
            self._file_(window.note, check_in=True)  # saved as it closes, and checked in: for a cloud session to see
        if isinstance(window, claude.ClaudeWindow):
            handing = hand_off and self._hands_off_on_close_(window)
            window.close_input()
            if handing:
                self._hand_off_(window, ask=False)  # saved first, there and then: the conversation alone, nothing asked
            elif window.session.dirty():  # a turn not yet filed: one cancelled as it was closed has none
                self._file_(window.session)
            if window.handoff is None:
                self._release_(window)
            if window.handoff is not None and window.handoff.problem is None:
                self.handoffs[window.session.id] = window.handoff  # goes on there, the window gone
                where = "in the cloud" if getattr(window.handoff, "cloud", False) else "on the phone"
                self.status = f"{where}: {window.session.title()} -- reopen it here to take it back"
        if window is self.center:
            self.center = None
        self.tiles = {s: w for s, w in self.tiles.items() if w is not window}
        if self.focus is window:
            self.focus = None
        if self.capture is window:
            self.capture = None

    def _release_(self, window):
        """*window*'s conversation, closed here and handed off nowhere, given up on GitHub in the background: no one's."""
        url, root = window.session.md_url, self.root(self.args)
        if claude.github_repo(root) is not None and os.path.exists(url):
            self.run_async(lambda: claude.release(root, url), lambda _: None, lambda e: None)

    def _window_at_(self, layer, pos):
        if layer == "center":
            return self.center if self.center and self.center.rect.collidepoint(pos) else None
        return next((w for w in self.tiles.values() if w.rect.collidepoint(pos)), None)

    # 3. Layers -------------------------------------------------------------------

    def __draw_layer__(self, layer, now):
        if layer == "center":
            if self.center:
                self.center.draw(self.screen, self.slot_rect("center"), self.font, self.small)
        else:
            for slot, window in self.tiles.items():
                window.draw(self.screen, self.slot_rect(slot), self.font, self.small)

    def __layer_covers__(self, layer, pos):
        return self._window_at_(layer, pos) is not None

    def __layer_event__(self, layer, ev, now):
        if ev.type == pygame.MOUSEBUTTONDOWN:
            for editing in [w for w in self.windows() if getattr(w, "naming", None) is not None]:
                if not editing.rect.collidepoint(ev.pos):
                    editing.keep_title()  # a click off its window -- on the disk, or another window -- keeps the title too
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            self.capture = None  # a press before this one has ended, whether or not its release came
        if layer is None:
            # Not over a window of the front layer at the mouse: a drag one began, or the keys of the last one clicked.
            if self.capture is not None and ev.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP):
                window = self.capture
                if ev.type == pygame.MOUSEBUTTONUP:
                    self.capture = None
                window.handle(ev)
                return True
            if ev.type == pygame.MOUSEBUTTONDOWN:
                self.focus = None  # a click on the disk: its keys are the disk's again
                return False
            typed = ev.type == pygame.TEXTINPUT and isinstance(self.focus, self.TYPED)  # typed with the mouse away
            if self.focus is not None and (typed or ev.type == pygame.KEYDOWN and ev.key not in (pygame.K_HOME,)):
                said = self.focus.handle(ev)
                if said in ("close", "close here"):
                    self._close_(self.focus, hand_off=said == "close")
                return True
            return False
        window = self._window_at_(layer, getattr(ev, "pos", None) or pygame.mouse.get_pos())
        if window is None:
            return False
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3 and window.header().collidepoint(ev.pos):
            # A right click on its title bar: where to put it, as a document's right click places one.
            self.popup = TilePicker(lambda slot: self.move(window, slot), ev.pos)
            self.focus = window
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN:
            self.focus = window
            if ev.button == 1:
                self.capture = window
        if ev.type == pygame.MOUSEMOTION and self.capture is None:
            return True
        if ev.type == pygame.MOUSEBUTTONUP:
            self.capture = None  # released over a window: its drag is over too, not only one released off them
        said = window.handle(ev)
        if said in ("close", "close here"):
            self._close_(window, hand_off=said == "close")
        return True
