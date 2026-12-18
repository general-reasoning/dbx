"""A datablock's pictures and videos viewed: one file of a DATADIR, drawn in a window of its own.

`files` finds what a journal entry's DATADIRs hold -- a `{case}.jpg` per case, a `{case}.mp4` -- at the paths the
entry recorded, so a window can offer them to pick from. `MediaViewer` shows the one picked, among a `Hyp`'s
viewers as a `TextViewer` is: a picture scaled to the window, a video played in it.

A video is decoded by ffmpeg, through `imageio-ffmpeg` (in the `hyp` extra), the only decoder here; without
it the window says what to install. It plays at the file's own frame rate. The buttons under it -- its start, a frame back, play or pause, a frame on
-- work it, and so do Space, Left, Right and Home; the bar beside them is dragged to scrub. There is no
sound: ffmpeg's frames are pictures, and hyp has no mixer.
"""
import io
import os
import posixpath
import time

import numpy as np
import pygame

from . import app
from .thinkview import DIM, EDGE, TEXT, WINDOW_BG

# The suffixes a file of a DATADIR is offered under, each as what shows it.
PICTURES = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp")
VIDEOS = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi")
# Files of data -- whatever they hold, declared or not -- laid out as `topicview` lays out a DATADICT.
DATA = (".json", ".yaml", ".yml")
# A gallery's page: its pictures as thumbnails, `GALLERY_COLUMNS` a row, each fit in `THUMB` pixels square.
GALLERY_PAGE = 24
GALLERY_COLUMNS = 6
THUMB = 220
# How many frames back or forward a scrub may seek by stepping, rather than by seeking the decoder anew.
SEEK_STEPS = 24
# A video's controls, left to right under it: `MediaViewer.control` works one, by its button or its key.
CONTROLS = ("start", "back", "play", "on")
# How wide and tall a control's button is drawn.
BUTTON = 18


def kind(path):
    """What *path* is viewed as -- 'picture', 'video', 'data' -- or None where it is none of them."""
    suffix = posixpath.splitext(str(path))[1].lower()
    return "picture" if suffix in PICTURES else "video" if suffix in VIDEOS else "data" if suffix in DATA else None


def topics(entry):
    """`[(name, path)]`: the DATADIRs of *entry*'s TOPICS that hold pictures, videos or data files, and its DATAFILEs
    that are one, by what they declare -- nothing is listed.

    A DATADIR declares the files under it -- `DATAFILE('{case}.jpg')` -- so
    which topics are worth offering is read from the TOPICS, off no
    filesystem; `files` lists one of them when it is picked. A DATADIR
    declaring no file of its own is offered too: only a listing can say what
    it holds.
    """
    from dbx.datablocks import DATADICT, DATADIR, DATAFILE, is_topicmarker

    pretty = entry.pretty
    out = []

    def declared(node):
        """Whether the DATADIR *node* declares a picture or a video, or declares no file at all."""
        kinds = []

        def walk(children):
            for child in children:
                if is_topicmarker(child, DATAFILE):
                    kinds.append(kind(child.filename))
                elif is_topicmarker(child, DATADIR):
                    walk(child.__dict__.get('subdirs') or ())
                elif isinstance(child, dict):
                    for grandchildren in child.values():
                        walk(grandchildren if isinstance(grandchildren, (list, tuple)) else (grandchildren,))

        walk(node.__dict__.get('subdirs') or ())
        return not kinds or any(k is not None for k in kinds)

    def find(node, recorded, name):
        if is_topicmarker(node, DATADIR):
            if isinstance(recorded, str) and declared(node):
                out.append((name, recorded))
        elif is_topicmarker(node, DATAFILE) and not is_topicmarker(node, DATADICT):  # a DATADICT `view` lays out itself
            if isinstance(recorded, str) and kind(node.filename) is not None:
                out.append((name, recorded))
        elif isinstance(node, dict) and isinstance(recorded, dict):
            for key, child in node.items():
                find(child, recorded.get(key), f"{name}/{key}" if name else key)

    find(pretty.TOPICS, pretty.paths(), "")
    return out


def files(entry, names=None):
    """`{topic: [(name, path)]}`: the pictures, videos and data files of each DATADIR *entry*'s TOPICS declare, at its
    recorded paths, and each DATAFILE that is one.

    A topic is named as `topicview.datadicts` names one -- `viz`, `group/viz`
    -- and a file by its path under that topic's directory, so a DATADIR of
    directories reads as `front/0001.jpg`. Only the topics *names* names,
    where it is given. A directory that cannot be listed -- not built,
    gone, its lake unreachable -- raises: what stopped it is said, not
    taken for an empty topic.
    """
    from dbx.datablocks import DATADICT, DATADIR, DATAFILE, is_topicmarker  # dbx, as hyp imports it: when a datablock is read

    pretty = entry.pretty
    fs = pretty._fs_(entry)
    out = {}

    def walk(node, recorded, name):
        if is_topicmarker(node, DATADIR) and isinstance(recorded, str):
            if names is None or name in names:
                found = _listed_(fs, recorded)
                if found:
                    out[name] = found
        elif is_topicmarker(node, DATAFILE) and not is_topicmarker(node, DATADICT) and isinstance(recorded, str):
            if (names is None or name in names) and kind(recorded) is not None:
                out[name] = [(posixpath.basename(recorded), recorded)]
        elif isinstance(node, dict) and isinstance(recorded, dict):
            for key, child in node.items():
                walk(child, recorded.get(key), f"{name}/{key}" if name else key)

    walk(pretty.TOPICS, pretty.paths(), "")
    return out


def _listed_(fs, dirpath):
    """The pictures, videos and data files under *dirpath*, `[(name under it, path)]`, by name; what keeps it from being listed is raised."""
    found = fs.find(dirpath)
    out = []
    for path in found:
        if kind(path) is not None:
            name = str(path)[len(str(dirpath)) :].lstrip("/") or posixpath.basename(str(path))
            out.append((name, str(path)))
    return sorted(out)


def pictures(found):
    """The pictures of *found*, `files`' `[(name, path)]` of a topic."""
    return [(n, p) for n, p in found if kind(p) == "picture"]


def placeholders(entry, topic, name):
    """`{placeholder: value}` of the file *name* -- `front/0001.jpg`, under the DATADIR *topic* of *entry*'s TOPICS -- each
    part of it matched against the names the DATADIR declares, `{camera}/{frame}.jpg`; empty where none matches."""
    from dbx.datablocks import DATADIR, DATAFILE, is_topicmarker

    node = entry.pretty.TOPICS
    for key in topic.split("/"):
        node = node.get(key) if isinstance(node, dict) else None
    declared = []

    def walk(children):
        for child in children:
            if is_topicmarker(child, DATAFILE) and child.filename:
                declared.append(child.filename)
            elif is_topicmarker(child, DATADIR):
                walk(child.__dict__.get('subdirs') or ())
            elif isinstance(child, dict):
                for key, grandchildren in child.items():
                    declared.append(key)
                    walk(grandchildren if isinstance(grandchildren, (list, tuple)) else (grandchildren,))
            elif isinstance(child, tuple) and len(child) == 2 and isinstance(child[0], str):
                declared.append(child[0])
                walk(child[1] if isinstance(child[1], (list, tuple)) else (child[1],))

    if is_topicmarker(node, DATADIR):
        walk(node.__dict__.get('subdirs') or ())
    patterns = [r for r in (_named_re_(d) for d in dict.fromkeys(declared)) if r is not None]
    values = {}
    for part in name.split("/"):
        for r in patterns:
            if m := r.fullmatch(part):
                values.update(m.groupdict())
                break
    return values


def _named_re_(name):
    """The regex of the names the pattern *name* -- `'{recording}_{t}.png'` -- names, each placeholder a named group; None
    for a literal name, or a placeholder named twice."""
    import re
    import string

    parts = list(string.Formatter().parse(name))
    fields = [f for _, f, _, _ in parts if f]
    if not fields or len(set(fields)) != len(fields) or not all(f.isidentifier() for f in fields):
        return None
    return re.compile("".join(re.escape(text) + (f"(?P<{field}>[^/]+?)" if field else "") for text, field, _, _ in parts))


def gallery_document(entry, topic, found, page=0, progress=None):
    """`(markdown, images, pages)`: page *page* of the pictures *found* -- `pictures` of the DATADIR *topic* -- as a
    contact sheet: `GALLERY_PAGE` thumbnails, numbered, in one picture, and under it each picture's number, name and
    placeholder values as a link, `open:<its index in found>`, that opens it whole. Only this page's pictures are read,
    each told *progress*, `(msg, done, total)`, where given."""
    from PIL import Image, ImageDraw

    fs = entry.pretty._fs_(entry)
    pages = max(1, -(-len(found) // GALLERY_PAGE))
    shown = found[page * GALLERY_PAGE:(page + 1) * GALLERY_PAGE]
    rows = max(1, -(-len(shown) // GALLERY_COLUMNS))
    sheet = Image.new("RGB", (GALLERY_COLUMNS * (THUMB + 8) + 8, rows * (THUMB + 8) + 8), (24, 28, 36))
    draw = ImageDraw.Draw(sheet)
    for i, (_, path) in enumerate(shown):
        if progress is not None:
            progress(f"reading page {page + 1} of {topic}'s pictures", i, len(shown))
        x, y = 8 + (i % GALLERY_COLUMNS) * (THUMB + 8), 8 + (i // GALLERY_COLUMNS) * (THUMB + 8)
        try:
            with fs.open(path, "rb") as f:
                picture = Image.open(io.BytesIO(f.read())).convert("RGB")
            picture.thumbnail((THUMB, THUMB))
            sheet.paste(picture, (x + (THUMB - picture.width) // 2, y + (THUMB - picture.height) // 2))
        except Exception as e:  # unreadable: said in its place
            draw.text((x + 6, y + THUMB // 2), type(e).__name__, fill=(220, 120, 120))
        number = str(page * GALLERY_PAGE + i + 1)
        draw.rectangle((x, y, x + 8 + 8 * len(number), y + 16), fill=(0, 0, 0))
        draw.text((x + 4, y + 2), number, fill=(255, 255, 255))
    out = io.BytesIO()
    sheet.save(out, "PNG")
    a, b = page * GALLERY_PAGE + 1, page * GALLERY_PAGE + len(shown)
    nav = [f"pictures {a:,}–{b:,} of {len(found):,}" if found else "no pictures", f"page {page + 1} of {pages}"]
    nav += ["[previous](page:%d)" % (page - 1)] * (page > 0) + ["[next](page:%d)" % (page + 1)] * (page + 1 < pages)

    def caption(name):
        values = placeholders(entry, topic, name)
        return name + (" — " + ", ".join(f"{k}={v}" for k, v in values.items()) if values else "")

    links = [f"{page * GALLERY_PAGE + i + 1}. [{caption(n)}](open:{page * GALLERY_PAGE + i})" for i, (n, _) in enumerate(shown)]
    md = "\n\n".join([f"## {topic}", " · ".join(nav), f"![{topic}, page {page + 1}](sheet)", "\n".join(links)])
    return md, {"sheet": out.getvalue()}, pages


def read(entry, path):
    """What a `MediaViewer` is given for *path*: `('picture', its bytes)`, or `('video', a local copy's path)`.

    ffmpeg reads a file, not a stream of bytes, and a datalake's may be
    remote, so a video is copied to a temporary file first; the viewer
    deletes it when it closes.
    """
    import tempfile

    fs = entry.pretty._fs_(entry)
    with fs.open(path, "rb") as f:
        data = f.read()
    if kind(path) == "picture":
        return "picture", data
    handle, local = tempfile.mkstemp(suffix=posixpath.splitext(str(path))[1])
    with os.fdopen(handle, "wb") as f:
        f.write(data)
    return "video", local


class Video:
    """One video file, decoded frame by frame: `frame(i)` is a pygame surface, `n` its frames, `fps` its rate.

    `imageio_ffmpeg.read_frames`, a generator of raw frames out of ffmpeg,
    which reads forward cheaply and cannot go back: a step forward reads the
    next frames, and a jump -- or any step back -- opens the file again at
    that second (`-ss`). The last frame read is kept, since a paused window
    draws it over and over.
    """

    def __init__(self, path):
        import imageio_ffmpeg  # the hyp extra's: only a video needs it, and only this of it

        self.read_frames = imageio_ffmpeg.read_frames
        self.path = path
        self.frames = None  # the generator open on it, at `at`
        self.at = -1  # the frame `held` is of
        self.held = None
        self.fps = 24.0
        meta = self._open_(0)
        self.fps = float(meta.get("fps") or 24) or 24
        self.size = tuple(meta.get("size") or (0, 0))
        self.n = max(0, int(float(meta.get("duration") or 0) * self.fps))

    def frame(self, i):
        """Frame *i* as a surface, the last one read where it cannot be read; None where none has been."""
        i = max(0, min(i, self.n - 1) if self.n else max(0, i))
        if i == self.at and self.held is not None:
            return self.held
        if not self.at < i <= self.at + SEEK_STEPS:
            self._open_(i)
        try:
            for _ in range(i - self.at):
                data = next(self.frames)
        except (StopIteration, RuntimeError, OSError):
            return self.held
        self.at = i
        width, height = self.size
        self.held = pygame.surfarray.make_surface(np.frombuffer(data, np.uint8).reshape(height, width, 3).swapaxes(0, 1))
        return self.held

    def close(self):
        if self.frames is not None:
            try:
                self.frames.close()
            except Exception:
                pass
            self.frames = None

    def _open_(self, frame):
        """Open the file at *frame*, by the second it is at, and return ffmpeg's metadata: the first thing the generator yields."""
        self.close()
        params = ["-ss", f"{frame / self.fps:.6f}"] if frame else []
        self.frames = self.read_frames(self.path, input_params=params)
        self.at = frame - 1
        return next(self.frames)


class MediaViewer:
    """A picture or a video among a `Hyp`'s viewers, placed as a `TextViewer` is: below the header of the one it was opened over.

    Opened empty, saying what is being read, and given what was read with
    `set_picture`, `set_video` or `set_message`. A picture is scaled to the
    window, never past its own size; a video plays at its own rate, with
    Space, Left, Right, Home and the bar under it, as this module says.
    """

    def __init__(self, title, sub=""):
        self.title = title
        self.sub = sub
        self.inset = 0
        self.over = None
        self.header_bottom = 0
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.closer = pygame.Rect(0, 0, 0, 0)  # the x in its corner, as last drawn
        self.title_color = lambda: None
        self.picture = None  # the picture shown, as a surface
        self.video = None
        self.local = None  # the video's temporary file, deleted when the window closes
        self.message = sub or "reading …"
        self.playing = False
        self.at = 0.0  # the frame played to, which may be between two
        self.since = None  # when the frame it is playing from was drawn
        self.bar = pygame.Rect(0, 0, 0, 0)  # a video's scrub bar, as last drawn
        self.buttons = []  # a video's controls, [(name, rect)], as last drawn: see CONTROLS
        self.scrubbing = False
        self._scaled_ = (None, None)  # (what it was scaled from, the scaled surface): scaled once a size

    # -- what it shows ---------------------------------------------------------

    def set_picture(self, data):
        """Show the picture *data*, the bytes of a jpg, png or the like."""
        try:
            picture = pygame.image.load(io.BytesIO(data))
        except Exception as e:
            return self.set_message(f"not shown: {type(e).__name__}: {e}")
        try:
            picture = picture.convert_alpha()  # drawn faster; not with no display set, as in the suite
        except pygame.error:
            pass
        self.picture = picture
        self.message = None
        self._scaled_ = (None, None)

    def set_video(self, local):
        """Play the video at *local*, a file of this machine, deleted when the window closes."""
        self.local = local
        try:
            self.video = Video(local)
        except ImportError:
            return self.set_message("no decoder: pip install imageio-ffmpeg -- the hyp extra's -- to play videos")
        except Exception as e:
            return self.set_message(f"not played: {type(e).__name__}: {e}")
        self.message = None
        self.at, self.playing, self.since = 0.0, True, time.monotonic()

    def set_message(self, line):
        """Say *line* instead: it could not be read, or there is nothing to show."""
        self.message = line
        self.picture = self.video = None

    def animating(self):
        return self.playing and self.video is not None

    # -- the window ------------------------------------------------------------

    def close(self):
        """Let go of what it holds: its decoder, and the temporary file it read a video from."""
        if self.video is not None:
            self.video.close()
        if self.local:
            try:
                os.unlink(self.local)
            except OSError:
                pass
        self.local = None

    def handle(self, ev):
        """Returns "close" or None."""
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                self.close()
                return "close"
            name = {pygame.K_SPACE: "play", pygame.K_LEFT: "back", pygame.K_RIGHT: "on", pygame.K_HOME: "start"}.get(ev.key)
            if name is not None:
                self.control(name)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.closer.collidepoint(ev.pos):
                self.close()
                return "close"
            for name, box in self.buttons:
                if box.collidepoint(ev.pos):
                    self.control(name)
                    return None
            if self.video is not None and self.bar.inflate(0, 12).collidepoint(ev.pos):
                self.playing, self.scrubbing = False, True
                self._scrub_(ev.pos)
        elif ev.type == pygame.MOUSEMOTION and self.scrubbing:
            self._scrub_(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            self.scrubbing = False
        return None

    def control(self, name):
        """Work one of the controls -- 'start', 'back', 'play', 'on' -- as its button or its key asks.

        'play' plays it or pauses it; the others pause it, since a step or a
        jump is made to look at where it lands.
        """
        if self.video is None:
            return
        if name == "play":
            self.playing = not self.playing
            self.since = time.monotonic()
            return
        self.playing = False
        self._seek_(0 if name == "start" else self.at + (1 if name == "on" else -1))

    def draw(self, surf, font, mono, numbers=False):
        w, h = surf.get_size()
        self.rect = pygame.Rect(0, 0, int(w * 0.8) - 2 * self.inset, int(h * 0.82) - 2 * self.inset)
        self.rect.center = (w // 2, (h - 24) // 2)
        if self.over is not None:
            bottom = self.rect.bottom
            self.rect.top = self.over.header_bottom + 6
            self.rect.height = max(160, bottom - self.rect.top)
        x, y, rw, rh = self.rect
        pad = 14
        pygame.draw.rect(surf, WINDOW_BG, self.rect, border_radius=8)
        pygame.draw.rect(surf, EDGE, self.rect, 1, border_radius=8)
        self.closer = pygame.Rect(x + rw - 34, y + 8, 24, 24)
        hot = self.closer.collidepoint(app.mouse_pos())
        if hot:
            pygame.draw.rect(surf, (52, 60, 76), self.closer, border_radius=4)
        c = self.closer.inflate(-12, -12)
        for a, b in ((c.topleft, c.bottomright), (c.topright, c.bottomleft)):
            pygame.draw.line(surf, EDGE if hot else TEXT, a, b, 2)
        title = _fit_(font, self.title, self.closer.x - 12 - (x + pad))
        surf.blit(font.render(title, True, self.title_color() or EDGE), (x + pad, y + pad))
        self.header_bottom = y + pad + font.get_linesize() + 4

        lh = font.get_linesize()
        body = pygame.Rect(x + pad, self.header_bottom + 6, rw - 2 * pad, rh - (self.header_bottom - y) - pad - lh - 10)
        self.bar = pygame.Rect(0, 0, 0, 0)
        if self.video is not None:
            body.height -= lh  # a row for the scrub bar
            self._play_(body, surf)
        elif self.picture is not None:
            _blit_fit_(surf, self.picture, body, self._scaled_, self._keep_)
        if self.message is not None:
            surf.blit(font.render(_fit_(font, self.message, body.width), True, DIM), (body.x, body.y))
        surf.blit(font.render(_fit_(font, self._hint_(), rw - 2 * pad), True, DIM), (x + pad, y + rh - pad - lh + 2))

    # -- helpers ---------------------------------------------------------------

    def _keep_(self, key, scaled):
        self._scaled_ = (key, scaled)

    def _hint_(self):
        if self.video is None:
            return "Esc: close"
        at = int(self.at)
        where = f"frame {at + 1} of {self.video.n}" if self.video.n else f"frame {at + 1}"
        return f"{where}   {'playing' if self.playing else 'paused'}   Space: play / pause   ←/→: a frame   Home: start   Esc: close"

    def _seek_(self, frame):
        self.at = max(0.0, min(float(frame), float(self.video.n - 1) if self.video.n else float(frame)))
        self.since = time.monotonic()

    def _scrub_(self, pos):
        """Seek to where *pos* is along the scrub bar."""
        if self.bar.width and self.video is not None and self.video.n:
            self._seek_(round((pos[0] - self.bar.x) / self.bar.width * (self.video.n - 1)))

    def _play_(self, body, surf):
        """Draw the frame it has played to, and the controls and bar under it; advance it where it is playing."""
        now = time.monotonic()
        if self.playing and self.since is not None:
            # By the time gone by, not a frame a draw: a slow draw drops frames rather than playing it slowly.
            self.at += (now - self.since) * self.video.fps
            self.since = now
            if self.video.n and self.at >= self.video.n - 1:
                self.at, self.playing = float(self.video.n - 1), False
        frame = self.video.frame(int(self.at))
        if frame is not None:
            _blit_fit_(surf, frame, body, self._scaled_, self._keep_)
        # The controls, then the scrub bar along the rest of the row.
        row = pygame.Rect(body.x, body.bottom + 6, body.width, BUTTON)
        self.buttons = [(name, pygame.Rect(row.x + i * (BUTTON + 6), row.y, BUTTON, BUTTON))
                        for i, name in enumerate(CONTROLS)]
        mouse = app.mouse_pos()
        for name, box in self.buttons:
            hot = box.collidepoint(mouse)
            if hot:
                pygame.draw.rect(surf, (52, 60, 76), box, border_radius=4)
            _glyph_(surf, "pause" if name == "play" and self.playing else name, box, EDGE if hot else TEXT)
        left = self.buttons[-1][1].right + 12
        self.bar = pygame.Rect(left, row.centery - 3, max(8, row.right - left), 6)
        pygame.draw.rect(surf, (40, 46, 58), self.bar, border_radius=3)
        if self.video.n:
            done = self.bar.copy()
            done.width = max(4, round(self.bar.width * min(1.0, self.at / max(1, self.video.n - 1))))
            pygame.draw.rect(surf, EDGE if self.scrubbing else DIM, done, border_radius=3)


def _glyph_(surf, name, box, color):
    """Draw a control's mark in *box*: ▸ play, ❚❚ pause, ❘◂ a frame back, ▸❘ a frame on, ❘◂◂ its start."""
    c = box.inflate(-box.width // 3, -box.height // 3)
    bar = max(2, c.width // 5)
    if name == "play":
        pygame.draw.polygon(surf, color, [c.topleft, c.bottomleft, (c.right, c.centery)])
    elif name == "pause":
        pygame.draw.rect(surf, color, (c.x, c.y, bar, c.height))
        pygame.draw.rect(surf, color, (c.right - bar, c.y, bar, c.height))
    elif name in ("start", "back"):
        pygame.draw.rect(surf, color, (c.x, c.y, bar, c.height))  # the mark it goes back to
        half = (c.right - c.x - bar) // 2
        heads = [(c.x + bar, c.right)] if name == "back" else [(c.x + bar, c.x + bar + half), (c.x + bar + half, c.right)]
        for x0, x1 in heads:
            pygame.draw.polygon(surf, color, [(x1, c.y), (x1, c.bottom), (x0, c.centery)])
    elif name == "on":
        pygame.draw.polygon(surf, color, [(c.x, c.y), (c.x, c.bottom), (c.right - bar, c.centery)])
        pygame.draw.rect(surf, color, (c.right - bar, c.y, bar, c.height))


def _blit_fit_(surf, picture, body, scaled, keep):
    """Draw *picture* in the middle of *body*, scaled to fit it -- up as well as down -- with its shape kept.

    *scaled* is what was scaled last, `(key, surface)`, and *keep* is given
    what this draw scales: one scaling a size, not one a frame.
    """
    pw, ph = picture.get_size()
    if not (pw and ph and body.width > 0 and body.height > 0):
        return
    factor = min(body.width / pw, body.height / ph)
    size = (max(1, int(pw * factor)), max(1, int(ph * factor)))
    key = (id(picture), size)
    if scaled[0] == key:
        shown = scaled[1]
    else:
        shown = pygame.transform.smoothscale(picture, size) if size != (pw, ph) else picture
        keep(key, shown)
    surf.blit(shown, shown.get_rect(center=body.center))


def _fit_(font, text, width):
    """*text*, shortened with … until *font* renders it within *width*."""
    if font.size(text)[0] <= width:
        return text
    while len(text) > 1 and font.size(text + "…")[0] > width:
        text = text[:-1]
    return text + "…"
