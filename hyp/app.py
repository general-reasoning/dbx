"""The pygame UI: a navigable Poincare disk of embedded texts.

    left click     slide the clicked point (or the nearest datum) to the center
    left drag      move the plane rigidly, keeping the grabbed point under the cursor
    scroll         hyperbolic zoom about the center
    right click    on a datum: show its stored text; elsewhere: type a text to
                   embed, store and place
    hover          one-line summary, and geodesics to embedding-space neighbors
    Ctrl+click     where points can be selected: select the point, or no longer (Cmd+click too)
    Shift+drag     likewise: add every point in the rectangle to those selected; a right
                   click then lists what can be done with them, and Esc selects none
    Home           slide back to the corpus center and reset the zoom
"""

import argparse
import math
import os
import queue
import re
import shlex
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import urllib.parse

import fsspec
import numpy as np
import pygame

from .fonts import Font

from . import poincare as P
from .engine import Engine
from .models import EMBED_MODEL, SUMMARY_MODEL, DeepSeekEmbedder, Ollama, OllamaEmbedder, Summarizer
from .store import Store

# Animation time per unit of hyperbolic distance travelled.
SECONDS_PER_UNIT = 0.35
# A click this close to the rim is clamped to it: anything further out is
# many units away, and the slide would take seconds.
MAX_CLICK_RADIUS = 0.995
# The longest slide to a point picked from the points menu, however far it is.
GOTO_SECONDS = 1.5
# The most points the points menu lists, and the longest item it shows.
POINTS_MENU_LIMIT = 2000
POINTS_MENU_CHARS = 140
RELAYOUT_SECONDS = 0.8
ZOOM_STEP = 1.12
ZOOM_RANGE = (0.25, 8.0)
HOVER_PX = 9
# A press that moves further than this before release is a drag, not a click.
DRAG_PX = 4
# Two left clicks off the disk this close, in time and place, reset the view.
DOUBLE_CLICK_S = 0.4
DOUBLE_CLICK_PX = 6
# Seconds an error stays on the status line -- its traceback stays in the terminal.
ERROR_S = 15
# Dragging is clamped inside this radius: near the rim one pixel spans a huge
# hyperbolic distance, and the plane would lurch.
DRAG_RADIUS = 0.97
LABEL_RADIUS = 0.72
MAX_LABELS = 48
LABEL_CHARS = 32  # of a point's label, as drawn beside it: a longer one is cut short
SUBLABEL_CHARS = 48  # of each line under a point's label: a longer one is cut short
KEY_REPEAT_DELAY_MS, KEY_REPEAT_MS = 400, 35  # a key held: repeats after this long, then this often
# Keys whose repeat is dropped: held, Esc would close one window after another, and Enter send twice.
NO_REPEAT = {pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB}

BG = (17, 20, 24)
DISK = (26, 31, 39)
RIM = (90, 100, 120)
GRID = (44, 51, 63)
LABEL = (205, 212, 225)
TIP_BG = (245, 240, 225)
TIP_FG = (30, 30, 30)
TIP_WIDTH = 560  # a tooltip's widest line, in pixels: longer ones wrap
EDGE = (250, 200, 90)
LINK = (95, 110, 135)  # a point's link to the one it grew from: a branch's to its parent's
STATUS = (150, 160, 175)
LINK = (120, 175, 255)  # a line of a text window that opens something when clicked
SELECTED = (90, 225, 170)  # the ring of a selected point, and the rectangle being dragged over more
BRIGHT_RING = (255, 236, 170)  # a point in hand -- a conversation open here -- ringed: `__points_emphasis__`
DIMMED = (85, 92, 105)  # a menu shown but not yet usable
DISK_SEE_THROUGH = 150  # the disk's alpha, out of 255, over layers behind it
LOADING_VEIL = 170  # the alpha, out of 255, of the veil over the window while a job loads
BAR = (120, 170, 235)  # a loading job's bar
ARROW_AWAY = (170, 60, 50)  # an arrow whose reading failed, saying why, on TIP_BG
ARROW_NOTE_PX = 240  # how wide an arrow's line is wrapped
ARROW_RETRY_S = 30  # a reading that failed is tried again after this long
ARROW_AT = 0.6  # where along its arc an arrow's line is shown: 0 at the hovered point, 1 at its neighbor
ARROW_HEAD_AT = 0.65  # where along a link its arrowhead is: from the point it grew from, 0, to it, 1 -- off both points
ARROW_HEAD_PX = 6  # a link's arrowhead's length


def make_embedder(kind, model, ollama):
    if kind == "deepseek":
        return DeepSeekEmbedder(model) if model else DeepSeekEmbedder()
    return OllamaEmbedder(ollama, model or EMBED_MODEL)


def mouse_pos():
    """Where the mouse is in the window being drawn or handled; far off it, while it is in another of hyp's."""
    side = SideWindow.drawing
    if side is not SideWindow.pointed:
        return -100_000, -100_000
    return side.mouse if side is not None and side.mouse is not None else pygame.mouse.get_pos()


def ease(s):
    return 0.5 - 0.5 * math.cos(math.pi * s)


def _double_click_(last, pos, now):
    """`(whether, last')`: whether a click at *pos* is the second of a double click after *last* -- `(pos, time)` or None -- and what to keep for the next."""
    if last is not None:
        (x, y), t = last
        if now - t <= DOUBLE_CLICK_S and (pos[0] - x) ** 2 + (pos[1] - y) ** 2 <= DOUBLE_CLICK_PX**2:
            return True, None  # a third click starts another
    return False, (pos, now)


def _duration_(seconds) -> str:
    """*seconds* as `m:ss`, or `h:mm:ss` from an hour."""
    m, sec = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _failed_(e) -> str:
    """*e*, raised on a background thread: its traceback to the terminal, whole; a line for the status line, returned.

    An ssh connection lost is let go of, so that the next read makes another.
    """
    traceback.print_exception(e, file=sys.stderr)
    sys.stderr.flush()
    line = f"{type(e).__name__}: {e}"
    if _connection_lost_(e):
        for protocol in ("ssh", "sftp"):
            try:
                fsspec.get_filesystem_class(protocol).clear_instance_cache()
            except (ImportError, ValueError):  # not installed: none of its connections either
                pass
        line += " -- the ssh connection was lost: the next read makes a new one"
    return line


def _connection_lost_(e) -> bool:
    """Whether *e*, or what it was raised from, is an ssh connection gone: asyncssh's and paramiko's errors, by name, neither being required."""
    names = {"SFTPNoConnection", "SFTPConnectionLost", "ConnectionLost", "DisconnectError", "ChannelException"}
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, (ConnectionError, EOFError)) or names & {c.__name__ for c in type(e).__mro__} \
                or isinstance(e, OSError) and str(e) == "Socket is closed":
            return True
        e = e.__cause__ or e.__context__
    return False


class Interrupted(Exception):
    """Raised by a job's progress callback once the user has interrupted it: Esc."""


class Worker:
    """One background thread running engine jobs in order, reporting through a queue.

    A job is called with a progress callback, `progress(msg, done=None,
    total=None)`: *msg* for the status line and, with counts, a bar -- *done*
    of *total*, or *done* so far where *total* is None, not yet known. Once
    `cancel` is called the callback of every job submitted before it raises
    `Interrupted`, so a job stops at its next report: it is interruptible
    exactly where it reports.
    """

    def __init__(self):
        self.events = queue.Queue()
        self.jobs = queue.Queue()
        self.pending = 0
        self.cancels = 0  # how many times cancel was called: a job submitted before the last is interrupted
        threading.Thread(target=self._loop_, daemon=True).start()

    def submit(self, fn):
        self.pending += 1
        self.jobs.put((fn, self.cancels))

    def status(self, msg, done=None, total=None):
        self.events.put(("status", (msg, done, total)))

    def cancel(self):
        """Interrupt the job under way, at its next report, and drop the ones queued behind it."""
        self.cancels += 1
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
            self.events.put(("finished", None))

    def _loop_(self):
        while True:
            fn, cancels = self.jobs.get()

            def progress(msg, done=None, total=None, cancels=cancels):
                if self.cancels != cancels:
                    raise Interrupted(msg)
                self.status(msg, done, total)

            try:
                if self.cancels != cancels:  # taken off the queue as it was dropped: not begun
                    raise Interrupted(None)
                fn(progress)
            except Interrupted:
                self.events.put(("interrupted", None))
            except Exception as e:  # shown in the status line; the UI keeps running
                line = _failed_(e)
                self.events.put(("error", line))
                self.events.put(("failed", line))
            finally:
                self.events.put(("finished", None))


class View:
    """Data coordinates -> display coordinates: a disk isometry, then a hyperbolic zoom."""

    def __init__(self):
        self.M = P.Mobius()
        self.k = 1.0
        self.anim = None  # (start isometry, target point, start time, duration)

    def isometry(self, now):
        if self.anim is None:
            return self.M
        M0, p, t0, dur = self.anim
        s = 1.0 if dur <= 0 else min(1.0, (now - t0) / dur)
        # Translating by successive points of the geodesic from 0 to p slides
        # p along it to the center; the rest of the plane moves rigidly along.
        M = M0.then(P.Mobius.translation(P.toward(p, ease(s))))
        if s >= 1.0:
            self.M, self.anim = M, None
        return M

    def center_on(self, p, now, exact=False):
        """Slide p (in view coordinates, before the zoom) to the center.

        A click near the rim goes only so far toward it; *exact* goes all the
        way, however far, in at most GOTO_SECONDS.
        """
        self.M = self.isometry(now)  # start from wherever a running slide got to
        r = abs(p)
        self.anim = None
        if r < 1e-9:
            return
        if r > MAX_CLICK_RADIUS and not exact:
            p = p / r * MAX_CLICK_RADIUS
        seconds = SECONDS_PER_UNIT * float(P.distance0(p))
        self.anim = (self.M, p, now, min(seconds, GOTO_SECONDS) if exact else seconds)

    def drag(self, a, b):
        """Move the plane rigidly so that a (view coordinates) lands on b."""
        self.M = self.M.then(P.Mobius.transvection(a, b))

    def zoom_by(self, factor):
        self.k = float(np.clip(self.k * factor, *ZOOM_RANGE))


def wrap(font, text, width):
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            trial = word if not line else line + " " + word
            if font.size(trial)[0] <= width or not line:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


class TextBox:
    """A box to type a text in, at *pos*: Enter submits it, Shift+Enter starts a new line, Esc cancels; *hint* says so beneath."""

    WIDTH = 440

    def __init__(self, pos, hint="Enter: embed   Shift+Enter: newline   Esc: cancel"):
        self.pos = pos
        self.hint = hint
        self.text = ""

    def handle(self, ev):
        """Returns "submit", "cancel" or None."""
        if ev.type == pygame.TEXTINPUT:
            self.text += ev.text
        elif ev.type == pygame.KEYDOWN:
            mods = pygame.key.get_mods()
            if ev.key == pygame.K_ESCAPE:
                return "cancel"
            if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if mods & pygame.KMOD_SHIFT:
                    self.text += "\n"
                else:
                    return "submit"
            elif ev.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]
            elif ev.key == pygame.K_v and mods & (pygame.KMOD_META | pygame.KMOD_CTRL):
                try:
                    self.text += pygame.scrap.get_text() or ""
                except Exception:
                    pass
        return None

    def draw(self, surf, font):
        pad = 10
        lines = wrap(font, self.text + ("|" if time.time() % 1 < 0.5 else " "), self.WIDTH - 2 * pad)
        lh = font.get_linesize()
        hints = wrap(font, self.hint, self.WIDTH - 2 * pad)  # inside the box, however long, as the text is
        h = 2 * pad + lh * max(1, len(lines)) + lh * len(hints) + 4
        x = min(self.pos[0], surf.get_width() - self.WIDTH - 8)
        y = min(self.pos[1], surf.get_height() - h - 8)
        rect = pygame.Rect(x, y, self.WIDTH, h)
        pygame.draw.rect(surf, (32, 38, 48), rect, border_radius=6)
        pygame.draw.rect(surf, EDGE, rect, 1, border_radius=6)
        for i, ln in enumerate(lines):
            surf.blit(font.render(ln, True, LABEL), (x + pad, y + pad + i * lh))
        for i, ln in enumerate(hints):
            surf.blit(font.render(ln, True, STATUS), (x + pad, y + h - pad - lh * (len(hints) - i) + 2))
        self.rect = rect  # as last drawn
        pygame.key.set_text_input_rect(rect)


class Dropdown:
    """A button in a viewer's header that opens a list to pick one item from.

    *items* is a list of `(text, value)`, or a function returning one, asked
    each time the list opens -- None from it while the items are still being
    read. *empty*, what is listed for none, may be a function too. Picking an item calls `on_select(value)`. Shown only while
    *visible()*, and usable only while *enabled()*: shown dimmed, and opening
    on no click, until then.

    With *copy*, a function from an item's value to text, right-clicking an
    item puts that text on the clipboard instead of picking it -- a datablock's
    anchorkey, say, to paste into a journal filter -- and leaves the list open,
    saying what it copied, in a footer that otherwise says *copy_hint*. With
    *on_context* instead, right-clicking an item closes the list and calls
    `on_context(value, pos)` -- the points menu's, a point's own right click.
    With *keep_open*, picking an item leaves the list open, for picking
    several in turn -- items that toggle, say -- and a click off it closes it.
    With *pinned* as well, a click off it neither closes it nor is taken from
    what it is over: it stays up, for picking one after another and looking
    at each, until the x in its corner closes it: Esc is left to the window
    it is over, which it outlives.

    With *search*, a function from what is typed to the items found, the open
    list has a field to type in above it, a `TextField`: while anything is
    typed there, the list is of what is found. Up/Down go through the list,
    Enter picks the one they are at -- the first found, till they are used --
    and Esc clears what is typed, then closes the list.

    With *styles*, a function giving `{value: "faint" | "here" | "bright"}`,
    asked once as the list is drawn, an item in it is marked as the disk's
    points stand out (`Hyp.__points_emphasis__`): "faint", dim and marked
    hollow; "here", marked solid; "bright", bright and marked solid. One not
    in it is unmarked.
    """

    ROWS = 16
    NOTE_S = 2.5

    def __init__(self,
                 label,
                 items,
                 on_select,
                 empty="none",
                 value=None,
                 match=None,
                 visible=lambda: True,
                 enabled=lambda: True,
                 on_context=None,
                 copy=None,
                 copy_hint="right-click: copy",
                 keep_open=False,
                 pinned=False,
                 search=None,
                 styles=None):
        self.label = label
        self.styles = styles  # {value: "faint" | "here" | "bright"}, asked as the list is drawn: see the class
        self.keep_open = keep_open
        self.pinned = pinned  # it stays open until closed: see the class
        # Right click on an item: `on_context(value, pos)`; None, and a right click only closes the list.
        self.on_context = on_context
        self.visible = visible
        self.enabled = enabled
        self.items = items
        self.on_select = on_select
        self.empty = empty
        self.value = value  # the item shown now
        # Finds the item shown now among the items, while value is not set:
        # they may be read after the window opened on it.
        self.match = match
        self.open = False
        self.top = 0
        self.button = pygame.Rect(0, 0, 0, 0)
        self.list = pygame.Rect(0, 0, 0, 0)
        self.closer = pygame.Rect(0, 0, 0, 0)  # pinned: the x in its corner, as last drawn
        self.row_h = 18
        self.copy = copy
        self.copy_hint = copy_hint
        self.note = None  # (text, time): what the last right-click copied, shown in the footer for NOTE_S
        self._widest_ = (None, 0)  # (what the items were, as told apart, the widest's width): measured once, not each frame
        self._vbar = None  # longer than it shows: (track, thumb, how far it scrolls), as last drawn
        self.vdrag = None  # the scrollbar's thumb dragged: (y pressed at, top then)
        self.search = search
        self.field = None if search is None else TextField("search", lambda text: None, placeholder="type to search")
        self.at = None  # with *search*: the index of the item Enter picks; None for none
        self._width_ = 0  # with *search*: the widest the list has been since it opened, kept as what is found narrows

    @property
    def editing(self):
        """Whether it is being typed into: open, with a field to search by."""
        return self.open and self.field is not None

    def current(self):
        if self.editing and self.field.text.strip():
            return self.search(self.field.text)
        return self.items() if callable(self.items) else self.items

    def select(self, value):
        self.value = value
        self.on_select(value)

    def step(self, d):
        """Select the item *d* places from the one shown, wrapping around."""
        values = [v for _, v in self.current() or []]
        if not values:
            return
        if self.value in values:
            i = values.index(self.value)
        else:
            i = next((j for j, v in enumerate(values) if self.match and self.match(v)), -1 if d > 0 else 0)
        self.select(values[(i + d) % len(values)])

    def _reset_search_(self):
        """Nothing typed, and the field ready to be: as the list opens."""
        self.field.text = self.field.committed = ""
        self.field.cursor, self.field.anchor, self.field.pressed, self.field.dragging = 0, None, None, False
        self.field.button = pygame.Rect(0, 0, 0, 0)  # till drawn
        self.field.editing, self.at, self._width_ = True, None, 0

    def _search_event_(self, ev):
        """Whether *ev*, the list open, was for its search: typed, a key, or the mouse in the field."""
        field = self.field
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            if not field.text:
                return False  # closes the list
            self._reset_search_()
            self.top = 0
            return True
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            items = self.current() or []
            if self.at is not None and self.at < len(items) and items[self.at][1] is not None:
                self.open = self.keep_open
                self.select(items[self.at][1])
            return True
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_UP, pygame.K_DOWN):
            if n := len(self.current() or []):
                self.at = 0 if self.at is None else max(0, min(n - 1, self.at + (1 if ev.key == pygame.K_DOWN else -1)))
                self.top = max(self.at - self.ROWS + 1, min(self.top, self.at))  # in view
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN and not (ev.button == 1 and field.button.collidepoint(ev.pos)):
            return False  # the list's: the field would stop being typed into
        before = field.text
        taken = field.handle(ev)
        if field.text != before:
            self.top, self.at = 0, 0 if field.text.strip() else None
            self._vbar = self.vdrag = None  # drawn anew, for another list
        return taken

    def handle(self, ev):
        """Whether *ev* was this dropdown's to handle."""
        if not self.visible():
            self.open = False
            return False
        if self.editing and self._search_event_(ev):
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.button.collidepoint(ev.pos):
                self.open, self.top = (not self.open and self.enabled()), 0
                if self.editing:
                    self._reset_search_()
                self._vbar = self.vdrag = None  # drawn anew, for what the list holds when it opens
                return True
            if not self.open:
                return False
            if self._on_vbar_(ev.pos):
                track, _, most = self._vbar
                thumb = self._thumb_()
                if not thumb.collidepoint(ev.pos):  # the track: the thumb jumps there, and is dragged on from it
                    self.top = round(most * min(max(0, ev.pos[1] - track.y - thumb.h / 2), track.h - thumb.h) / max(1, track.h - thumb.h))
                self.vdrag = (ev.pos[1], self.top)
                return True
            items = self.current() or []
            i = self._row_at_(ev.pos)
            picked = i is not None and i < len(items)
            if self.pinned:
                if self.closer.collidepoint(ev.pos):
                    self.open = False
                    return True
                if not self.list.collidepoint(ev.pos):
                    return False  # it stays open, and the click is whatever it is over's
                if picked:
                    self.select(items[i][1])
                return True
            self.open = picked and self.keep_open
            if picked:
                self.select(items[i][1])
            return True
        if ev.type == pygame.MOUSEMOTION and self.vdrag is not None:
            if not self.open or self._vbar is None:
                self.vdrag = None
                return False
            track, thumb, most = self._vbar
            y0, top0 = self.vdrag
            self.top = min(max(0, round(top0 + (ev.pos[1] - y0) * most / max(1, track.h - thumb.h))), most)
            return True
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.vdrag is not None:
            self.vdrag = None
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3 and self.open and self.copy is not None:
            items = self.current() or []
            i = self._row_at_(ev.pos)
            if i is None or i >= len(items):
                return False
            text = str(self.copy(items[i][1]))
            self.note = (f"copied {text}" if _copy_(text) else "could not copy: no clipboard", time.monotonic())
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3 and self.open and self.on_context is not None:
            self.open = False
            items = self.current() or []
            i = self._row_at_(ev.pos)
            if i is not None and i < len(items) and items[i][1] is not None:
                self.on_context(items[i][1], ev.pos)
            return True
        if ev.type == pygame.MOUSEWHEEL and self.open:
            dy = getattr(ev, "precise_y", ev.y)
            n = len(self.current() or [])
            self.top = max(0, min(max(0, n - self.ROWS), self.top - (round(dy) or (1 if dy > 0 else -1))))
            return True
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE and self.open and not self.pinned:
            self.open = False
            return True
        return False

    def _row_at_(self, pos):
        """The index of the item at *pos* in the open list, or None off its rows."""
        if not self.list.collidepoint(pos):
            return None
        i = (pos[1] - self.list.y - 4) // self.row_h
        return self.top + i if 0 <= i < min(self.ROWS, len(self.current() or []) - self.top) else None

    def _thumb_(self):
        """The scrollbar's thumb where the list is scrolled to now, not where it was last drawn."""
        track, thumb, most = self._vbar
        return thumb.move(0, track.y + round((track.h - thumb.h) * min(self.top, most) / max(1, most)) - thumb.y)

    def _on_vbar_(self, pos):
        """Whether *pos* is on the open list's scrollbar, as last drawn: its track, or near it."""
        return self._vbar is not None and self._vbar[0].inflate(8, 0).collidepoint(pos)

    def width(self, font):
        """The button's width, as drawn with *font*."""
        return font.size(self.label)[0] + 22

    def draw_button(self, surf, font, x, y, color, max_width=None):
        """Draw the button at (*x*, *y*), its label shortened with … to fit *max_width*; returns its width."""
        label = self.label
        if not self.enabled():
            color = DIMMED
        if max_width is not None:
            while len(label) > 1 and font.size(label)[0] + 26 > max_width:
                label = label[:-2] + "…"
        img = font.render(label, True, color)
        h = img.get_height()
        self.button = pygame.Rect(x - 4, y - 2, img.get_width() + 22, h + 4)
        pygame.draw.rect(surf, (36, 42, 54), self.button, border_radius=4)
        surf.blit(img, (x, y))
        # The font has no ▾: draw one.
        tx, ty = x + img.get_width() + 6, y + h // 2 - 2
        pygame.draw.polygon(surf, color, [(tx, ty), (tx + 8, ty), (tx + 4, ty + 5)])
        return self.button.width

    def draw_list(self, surf, font):
        if not self.open or not self.visible() or not self.enabled():
            return
        items = self.current()
        searching = self.editing and self.field.text.strip()
        texts = [t for t, _ in items] if items else ["loading…" if items is None else "none found" if searching
                                                     else self.empty() if callable(self.empty) else self.empty]
        self.row_h = font.get_linesize() + 2
        shown = texts[self.top : self.top + self.ROWS]
        footer = None
        if items and self.copy is not None:
            recent = self.note is not None and time.monotonic() - self.note[1] < self.NOTE_S
            footer = self.note[0] if recent else self.copy_hint
        # As wide as its widest item, not the widest shown, so that it keeps its width as it scrolls; a note is fitted to it.
        key = (len(texts), texts[0], texts[-1], footer is not None)
        if self._widest_[0] != key:
            self._widest_ = (key, max(font.size(t)[0] for t in texts + ([self.copy_hint] if footer else [])))
        width = max(self.button.width, self._widest_[1] + 24 + (18 if self.pinned else 0))
        if self.field is not None:
            width = self._width_ = max(width, self._width_, TextField.WIDTH)
        width = min(width, surf.get_width() - 8)
        self.list = pygame.Rect(self.button.x, self.button.bottom + 2, width, self.row_h * (len(shown) + bool(footer)) + 8)
        if self.field is not None:
            # The field, between the button and the list, as wide as the list.
            self.field.WIDTH = width
            x = min(self.list.x, surf.get_width() - 4 - width)
            self.field.draw_button(surf, font, x + 4, self.list.y + 2, STATUS)
            self.list.y = self.field.button.bottom + 2
        self.list.right = min(self.list.right, surf.get_width() - 4)
        if self.list.bottom > surf.get_height() - 4:
            self.list.bottom = self.button.top - 2  # no room below: open upwards
        pygame.draw.rect(surf, (30, 35, 45), self.list, border_radius=4)
        pygame.draw.rect(surf, EDGE, self.list, 1, border_radius=4)
        mx, my = mouse_pos()
        self.closer = pygame.Rect(0, 0, 0, 0)
        if self.pinned:
            # It stays open until this is clicked: the x in its top right corner.
            self.closer = pygame.Rect(self.list.right - 20, self.list.y + 3, 16, 16)
            hot = self.closer.collidepoint(mx, my)
            if hot:
                pygame.draw.rect(surf, (52, 60, 76), self.closer, border_radius=3)
            c = self.closer.inflate(-8, -8)
            for a, b in ((c.topleft, c.bottomright), (c.topright, c.bottomleft)):
                pygame.draw.line(surf, EDGE if hot else LABEL, a, b, 1)
        styles = self.styles() if self.styles is not None and items else None
        for i, t in enumerate(shown):
            row = pygame.Rect(self.list.x + 1, self.list.y + 4 + i * self.row_h, self.list.width - 2, self.row_h)
            if items and (row.collidepoint(mx, my) or self.at == self.top + i):
                pygame.draw.rect(surf, (52, 60, 76), row)
            color, x = LABEL if items else STATUS, row.x + 10
            if styles:  # every row given room for a mark; a styled one marked, hollow where faint
                style = styles.get(items[self.top + i][1])
                if style is not None:
                    color = STATUS if style == "faint" else BRIGHT_RING if style == "bright" else LABEL
                    c, d = (x + 4, row.centery), 4
                    pygame.draw.polygon(surf, color, [(c[0], c[1] - d), (c[0] + d, c[1]), (c[0], c[1] + d), (c[0] - d, c[1])],
                                        1 if style == "faint" else 0)
                x += 14
            surf.blit(font.render(t, True, color), (x, row.y + 1))
        if footer:
            y = self.list.y + 4 + len(shown) * self.row_h
            pygame.draw.line(surf, EDGE, (self.list.x + 6, y), (self.list.right - 6, y))
            surf.blit(font.render(_fit_(font, footer, self.list.width - 20), True, STATUS), (self.list.x + 10, y + 1))
        self._vbar = None
        if items and len(items) > self.ROWS:
            most = len(items) - self.ROWS
            track = pygame.Rect(self.list.right - 9, self.list.y + 4, 6, self.row_h * len(shown))
            th = max(16, track.h * self.ROWS // len(items))
            thumb = pygame.Rect(track.x, track.y + round((track.h - th) * min(self.top, most) / most), track.w, th)
            self._vbar = (track, thumb, most)
            pygame.draw.rect(surf, (40, 46, 58), track, border_radius=3)
            hot = self.vdrag is not None or thumb.inflate(8, 0).collidepoint(mx, my)
            pygame.draw.rect(surf, EDGE if hot else STATUS, thumb, border_radius=3)
            more = font.render(f"{self.top + 1}–{self.top + len(shown)} of {len(items)}", True, STATUS)
            surf.blit(more, (self.list.right - more.get_width() - 14, self.list.bottom - self.row_h * (1 + bool(footer))))


class SideWindow:
    """A viewer in a window of the desktop's own, beside hyp's: moved, resized and closed as any is, the disk left clear.

    `Hyp.run` gives it the events that are its, and draws it as it draws the
    disk's. pygame says where the mouse is, not in which window: *pointed* is
    the one it was last seen in, and *drawing* the one drawn or handled now,
    None for hyp's main window.
    """

    pointed = None
    drawing = None

    def __init__(self, title, viewer, size):
        self.viewer = viewer
        self.size, self.position = size, None  # as last left: where it opens again
        self.title = title
        self.window = None  # the desktop's, while open
        self.mouse = None  # where the mouse was last seen in it

    def under(self, pos, main):
        """Whether the desktop's *pos* is in this window, and not where hyp's main window, *main*, in front, covers it."""
        if self.window is None or not pygame.Rect(self.window.position, self.window.size).collidepoint(pos):
            return False
        return self.window.focused or not pygame.Rect(main.position, main.size).collidepoint(pos)

    def open(self):
        if self.window is None:
            where = {} if self.position is None else {"position": self.position}
            self.window = pygame.Window(self.title, self.size, resizable=True, **where)
        self.window.focus()

    def close(self):
        if self.window is not None:
            self.size, self.position = self.window.size, self.window.position
            self.window.destroy()
            self.window = None
            pygame.event.clear(pygame.WINDOWCLOSE)  # a second, of a window that is no more, would read as the main one's
        if SideWindow.pointed is self:
            SideWindow.pointed = None

    def handle(self, ev):
        """Handle *ev*, one of this window's; its viewer, or the desktop's own button, may close it."""
        if ev.type == pygame.WINDOWCLOSE:
            return self.close()
        self.mouse = getattr(ev, "pos", self.mouse)
        if ev.type in (pygame.KEYDOWN, pygame.MOUSEWHEEL, pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP):
            SideWindow.drawing = self
            try:
                if self.viewer.handle(ev) == "close":
                    self.close()
            finally:
                SideWindow.drawing = None

    def draw(self, font, mono):
        if self.window is None:
            return
        SideWindow.drawing = self
        try:
            surf = self.window.get_surface()
            surf.fill(BG)
            self.viewer.draw(surf, font, mono)
            self.window.flip()
        finally:
            SideWindow.drawing = None


class Button:
    """A button in a viewer's header, beside its menus: clicking it calls *on_click*.

    Shown only while *visible()* -- when what it opens is there to open.
    """

    def __init__(self, label, on_click, visible=lambda: True):
        self.label = label
        self.on_click = on_click
        self.visible = visible
        self.button = pygame.Rect(0, 0, 0, 0)

    def handle(self, ev):
        """Whether *ev* was this button's to handle."""
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.visible() and self.button.collidepoint(ev.pos):
            self.on_click()
            return True
        return False

    def width(self, font):
        return font.size(self.label)[0] + 8

    def draw_button(self, surf, font, x, y, color, max_width=None):
        img = font.render(self.label, True, color)
        self.button = pygame.Rect(x - 4, y - 2, img.get_width() + 8, img.get_height() + 4)
        hot = self.button.collidepoint(mouse_pos())
        pygame.draw.rect(surf, (52, 60, 76) if hot else (36, 42, 54), self.button, border_radius=4)
        surf.blit(img, (x, y))
        return self.button.width

    def draw_list(self, surf, font):
        pass


class PathBar:
    """Where in a tree the view is, in the top bar -- `THINK / qm / meas` -- each part a button: a click on one calls
    *on_pick(n)*, *n* the number of parts after the first that it keeps (0 for the first, the top).

    *parts()* gives the parts, asked as it is drawn.
    """

    SEP = " / "

    def __init__(self, parts, on_pick):
        self.parts, self.on_pick = parts, on_pick
        self.rects = []  # each part's, as last drawn
        self.visible = lambda: True

    def handle(self, ev):
        """Whether *ev* was a click on one of its parts: that part picked."""
        if ev.type != pygame.MOUSEBUTTONDOWN or ev.button != 1:
            return False
        for n, rect in enumerate(self.rects):
            if rect.collidepoint(ev.pos):
                self.on_pick(n)
                return True
        return False

    def width(self, font):
        parts = self.parts()
        return sum(font.size(p)[0] + 8 for p in parts) + font.size(self.SEP)[0] * (len(parts) - 1)

    def draw_button(self, surf, font, x, y, color, max_width=None):
        parts, start, self.rects = self.parts(), x, []
        mouse = pygame.mouse.get_pos()
        for n, part in enumerate(parts):
            if n:
                sep = font.render(self.SEP, True, color)
                surf.blit(sep, (x, y))
                x += sep.get_width()
            img = font.render(part, True, LABEL if n == len(parts) - 1 else color)
            rect = pygame.Rect(x, y - 2, img.get_width() + 8, img.get_height() + 4)
            if n < len(parts) - 1 or rect.collidepoint(mouse):  # where it is, plain; above it, buttons to go back to
                pygame.draw.rect(surf, (52, 60, 76) if rect.collidepoint(mouse) else (36, 42, 54), rect, border_radius=4)
            surf.blit(img, (x + 4, y))
            self.rects.append(rect)
            x += rect.width
        return x - start

    def draw_list(self, surf, font):
        pass


class TextField:
    """A one-line text field in the top bar: *label*, then its text; a click edits it, Enter calls *on_submit(text)*, Esc puts it back.

    Shown only while *visible()*. A click elsewhere while editing puts it back too. The text is edited at a
    cursor: a click places it; Left/Right move it a character, Alt+Left/Right a word, Home/End and Cmd+Left/Right
    to either end; typing, a paste, Backspace and Delete act there.

    The mouse dragged takes the cursor along and selects what it passes, scrolling on past either end; Shift with a
    click or a key that moves the cursor selects up to it, a double click a word, Cmd+A all. Cmd+C and Cmd+X copy and
    cut what is selected -- Cmd+C all of it, when nothing is -- and what is typed or pasted replaces it. The text scrolls to keep the cursor in view as it
    moves; and, edited or not, under the mouse: held at either end of the field, or by the wheel over it. A key leaves
    the mouse's scrolling off till the mouse moves again, so that it does not pull the text from under the typing.

    *history()*, the texts submitted before, newest first, are listed under it while it is edited: all of them till
    it is typed in, then those holding what is typed. A click on one submits it, as Up/Down to it and Enter do;
    Tab puts the one picked -- or the first -- in the field, to edit.
    """

    WIDTH = 300
    SELECTION = (60, 90, 140)  # beneath the text selected
    # How near either end of the text the mouse scrolls it, in pixels, and how fast, in characters a second.
    EDGE_PX = 16
    DRAG_PX = 3  # how far the mouse held down moves before it selects
    SCROLL_CHARS_S = 25

    def __init__(self, label, on_submit, placeholder="", visible=lambda: True, text="", history=lambda: ()):
        self.label = label
        self.on_submit = on_submit
        self.placeholder = placeholder
        self.visible = visible
        self.text = self.committed = text
        self.cursor = len(text)  # where an edit goes: an index into the text
        self.anchor = None  # where the selection began, the cursor its other end; None for none
        self.pressed = None  # where the mouse went down in the text, while it is held
        self.dragging = False  # whether it has moved since, far enough to be a drag
        self._clicked = None  # the last click, for a double one: `_double_click_`
        self.first = 0  # the first character in view
        self.scrolling = False  # whether the mouse is scrolling it now: it is to be drawn again
        self._room = 0  # how wide the text in view may be, as last drawn
        self._shown_for = None  # (text, cursor, room) the cursor was last brought into view for
        self._scrolled = False  # whether the mouse has moved the text in view since
        self._scroll_at = None  # when the mouse last scrolled it
        self._owed = 0.0  # the part of a character still to scroll
        self._typed_at = None  # where the mouse was at the last key
        self.editing = False
        self.history = history
        self.earlier = []  # what *history* said when the editing began
        self.picked = None  # the one of `offered` that Up/Down are at
        self.button = pygame.Rect(0, 0, 0, 0)
        self.list = pygame.Rect(0, 0, 0, 0)  # the list's, as last drawn; empty while there is none
        self._row_h = 1
        self._text_x = 0  # where the text was last drawn from, and with what font: what a click is placed by
        self._font = None

    def width(self, font):
        return self.WIDTH

    def offered(self):
        """The earlier texts listed now: not the one in force, and once the text is edited, only those that hold it."""
        typed = self.text.strip().lower() if self.text != self.committed else ""
        return [t for t in self.earlier if t != self.committed and typed in t.lower()]

    def selection(self):
        """`(first, past)` of the text selected, or None."""
        if self.anchor is None:
            return None
        a, b = sorted((min(self.anchor, len(self.text)), min(self.cursor, len(self.text))))
        return (a, b) if a < b else None

    def _submit_(self, text):
        self.text = self.committed = text
        self._stop_(keep=True)
        self.on_submit(text)

    def _stop_(self, keep):
        if not keep:
            self.text = self.committed
        self.cursor = min(self.cursor, len(self.text))
        self.editing, self.picked = False, None
        self.anchor, self.pressed, self.dragging = None, None, False
        self.list = pygame.Rect(0, 0, 0, 0)

    def _insert_(self, text):
        """Put *text* at the cursor, in place of what is selected."""
        a, b = self.selection() or (self.cursor, self.cursor)
        self.text = self.text[:a] + text + self.text[b:]
        self.cursor, self.anchor = a + len(text), None

    def _move_(self, to, select):
        """Take the cursor to *to*: selecting up to it, with *select*; else with nothing selected."""
        if not select:
            self.anchor = None
        elif self.anchor is None:
            self.anchor = self.cursor
        self.cursor = to

    def _select_word_(self, i):
        """Select the word at *i*: a key, or a value, of the filter."""
        for m in re.finditer(r"[^\s,=~]+", self.text):
            if m.start() <= i <= m.end():
                self.anchor, self.cursor = m.span()
                return

    def _drag_to_(self, x):
        """Take the cursor to the mouse at *x*, no further than the text in view: past its ends it is scrolled to."""
        self.cursor = self._at_(max(self._text_x, min(x, self._text_x + self._room)))

    def _word_(self, step):
        """Where the cursor goes a word to the left (*step* -1) or right (+1): past spaces, then past the word."""
        i, n = self.cursor, len(self.text)
        if step < 0:
            while i > 0 and self.text[i - 1] == " ":
                i -= 1
            while i > 0 and self.text[i - 1] != " ":
                i -= 1
        else:
            while i < n and self.text[i] == " ":
                i += 1
            while i < n and self.text[i] != " ":
                i += 1
        return i

    def _last_first_(self):
        """The furthest the text scrolls: the first character in view with its end in view."""
        first = len(self.text)
        while first > 0 and self._font.size(self.text[first - 1 :])[0] <= self._room:
            first -= 1
        return first

    def _scroll_(self, chars):
        """Scroll the text by *chars*, a fraction of one kept for the next time; whether it moved."""
        if self._font is None:
            return False
        self._owed += chars
        step, before = int(self._owed), self.first
        self._owed -= step
        self.first = max(0, min(self._last_first_(), self.first + step))
        self._scrolled = self._scrolled or self.first != before
        return self.first != before

    def _scroll_under_mouse_(self):
        """Scroll on while the mouse is at an end of the field with more of the text past it; `scrolling` says whether it is."""
        mouse, now = mouse_pos(), time.monotonic()
        if mouse != self._typed_at:
            self._typed_at = None
        way = 0
        if self._typed_at is None and (self.dragging or self.button.collidepoint(mouse)):
            if mouse[0] < self._text_x + self.EDGE_PX and self.first > 0:
                way = -1
            elif mouse[0] >= self.button.right - self.EDGE_PX and self.first < self._last_first_():
                way = 1
        if not way:
            self.scrolling, self._scroll_at, self._owed = False, None, 0.0
            return
        if self._scroll_at is not None:
            self._scroll_(way * self.SCROLL_CHARS_S * min(now - self._scroll_at, 0.2))
            if self.dragging:
                self._drag_to_(mouse[0])
        self.scrolling, self._scroll_at = True, now

    def _at_(self, x):
        """The cursor position nearest the screen *x*, in the text as last drawn."""
        if self._font is None:
            return len(self.text)
        best, best_d = self.first, abs(x - self._text_x)
        for i in range(self.first + 1, len(self.text) + 1):
            d = abs(x - (self._text_x + self._font.size(self.text[self.first : i])[0]))
            if d < best_d:
                best, best_d = i, d
        return best

    def handle(self, ev):
        """Whether *ev* was this field's to handle."""
        if not self.visible():
            if self.editing:
                self._stop_(keep=False)
            return False
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.button.collidepoint(ev.pos):
                shift = self.editing and pygame.key.get_mods() & pygame.KMOD_SHIFT
                if not self.editing:
                    self.earlier, self.picked = list(self.history()), None
                self.editing = True
                self._move_(self._at_(ev.pos[0]), shift)
                double, self._clicked = _double_click_(self._clicked, ev.pos, time.monotonic())
                if double and not shift:
                    self._select_word_(self.cursor)
                else:
                    self.pressed, self.dragging = ev.pos, False
                self._typed_at = mouse_pos()  # a click at an end is no hold there: the text stays till the mouse moves
                return True
            if self.editing and self.list.collidepoint(ev.pos):
                offered, i = self.offered(), (ev.pos[1] - self.list.y) // self._row_h
                if i < len(offered):
                    self._submit_(offered[i])
                return True
            if self.editing:
                self._stop_(keep=False)
            return False
        if self.pressed is not None and ev.type == pygame.MOUSEMOTION:
            if not getattr(ev, "buttons", (1,))[0]:  # let go where no event of it came
                self.pressed, self.dragging = None, False
                return False
            if not self.dragging and abs(ev.pos[0] - self.pressed[0]) >= self.DRAG_PX:
                self.dragging = True
                if self.anchor is None:
                    self.anchor = self.cursor
            if self.dragging:
                self._drag_to_(ev.pos[0])
            return True
        if self.pressed is not None and ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            self.pressed, self.dragging, self._typed_at = None, False, mouse_pos()
            return True
        if ev.type == pygame.MOUSEWHEEL and self.button.collidepoint(mouse_pos()):
            dx, dy = _wheel_(ev)
            self._scroll_(3 * (dx - dy))
            return True
        if not self.editing:
            return False
        if ev.type in (pygame.TEXTINPUT, pygame.KEYDOWN):
            self._typed_at, self._shown_for = mouse_pos(), None  # the cursor is brought back into view
        before = self.text
        if ev.type == pygame.TEXTINPUT:
            self._insert_(ev.text)
        elif ev.type == pygame.KEYDOWN:
            mods = pygame.key.get_mods() | getattr(ev, "mod", 0)
            cmd, shift = mods & (pygame.KMOD_META | pygame.KMOD_CTRL), mods & pygame.KMOD_SHIFT
            selected = self.selection()
            if ev.key == pygame.K_ESCAPE:
                self._stop_(keep=False)
            elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._submit_(self.text if self.picked is None else self.offered()[self.picked])
                return True
            elif ev.key in (pygame.K_DOWN, pygame.K_UP):
                n, at = len(self.offered()), -1 if self.picked is None else self.picked
                at = min(n - 1, at + 1) if ev.key == pygame.K_DOWN else at - 1
                self.picked = at if at >= 0 else None  # above the first: the text itself again
            elif ev.key == pygame.K_TAB:
                if offered := self.offered():
                    self.text = offered[self.picked or 0]
                    self.cursor, self.anchor = len(self.text), None
            elif ev.key in (pygame.K_BACKSPACE, pygame.K_DELETE) and selected:
                self._insert_("")
            elif ev.key == pygame.K_BACKSPACE:
                if self.cursor:
                    start = self._word_(-1) if mods & pygame.KMOD_ALT else self.cursor - 1
                    self.text = self.text[:start] + self.text[self.cursor :]
                    self.cursor, self.anchor = start, None
            elif ev.key == pygame.K_DELETE:
                self.text = self.text[: self.cursor] + self.text[self.cursor + 1 :]
                self.anchor = None
            elif ev.key == pygame.K_LEFT:
                if selected and not (shift or mods & pygame.KMOD_ALT or cmd):
                    self._move_(selected[0], False)
                else:
                    self._move_(0 if cmd else self._word_(-1) if mods & pygame.KMOD_ALT else max(0, self.cursor - 1), shift)
            elif ev.key == pygame.K_RIGHT:
                n = len(self.text)
                if selected and not (shift or mods & pygame.KMOD_ALT or cmd):
                    self._move_(selected[1], False)
                else:
                    self._move_(n if cmd else self._word_(1) if mods & pygame.KMOD_ALT else min(n, self.cursor + 1), shift)
            elif ev.key == pygame.K_HOME:
                self._move_(0, shift)
            elif ev.key == pygame.K_END:
                self._move_(len(self.text), shift)
            elif ev.key == pygame.K_a and cmd:
                self.anchor, self.cursor = 0, len(self.text)
            elif ev.key in (pygame.K_c, pygame.K_x) and cmd:
                a, b = selected or (0, len(self.text))
                if a < b and (selected or ev.key == pygame.K_c) and _copy_(self.text[a:b]) and ev.key == pygame.K_x:
                    self._insert_("")  # cut only once it is on the clipboard
            elif ev.key == pygame.K_v and cmd:
                try:
                    self._insert_((pygame.scrap.get_text() or "").replace("\n", " "))
                except Exception:
                    pass
        elif ev.type not in (pygame.KEYUP, pygame.TEXTEDITING):
            return False
        if self.text != before:
            self.picked = None  # another list now
        return True

    def draw_button(self, surf, font, x, y, color, max_width=None):
        self.button = pygame.Rect(x - 4, y - 2, self.WIDTH, font.get_linesize() + 4)
        self.list = pygame.Rect(0, 0, 0, 0)  # till `draw_list` draws it: not while windows are open
        pygame.draw.rect(surf, (20, 24, 31) if self.editing else (36, 42, 54), self.button, border_radius=4)
        pygame.draw.rect(surf, EDGE if self.editing else (36, 42, 54), self.button, 1, border_radius=4)
        label = font.render(f"{self.label}: ", True, color)
        surf.blit(label, (x, y))
        room = self.WIDTH - label.get_width() - 12
        self._text_x, self._font = x + label.get_width(), font
        if not self.text and not self.editing:
            surf.blit(font.render(_fit_(font, self.placeholder, room), True, DIMMED), (self._text_x, y))
            return self.WIDTH
        # The text in view: from `first`, moved by the mouse, or only as far as keeps the cursor in it when that moves.
        self.cursor, self._room = min(self.cursor, len(self.text)), room
        if self._shown_for != (self.text, self.cursor, room):
            self._shown_for, self._scrolled = (self.text, self.cursor, room), False
            self.first = min(self.first, self.cursor)
            while self.first < self.cursor and font.size(self.text[self.first : self.cursor])[0] > room:
                self.first += 1
        self._scroll_under_mouse_()
        self.first = min(self.first, self._last_first_())  # room to spare at the end: show more of the start
        shown = self.text[self.first :]
        while shown and font.size(shown)[0] > room:
            shown = shown[:-1]
        if selected := self.selection():
            a, b = (max(self.first, min(i, self.first + len(shown))) for i in selected)
            xa, xb = (self._text_x + font.size(self.text[self.first : i])[0] for i in (a, b))
            pygame.draw.rect(surf, self.SELECTION, (xa, y, xb - xa, font.get_linesize()))
        surf.blit(font.render(shown, True, LABEL), (self._text_x, y))
        if self.editing and self.first <= self.cursor <= self.first + len(shown) and time.time() % 1 < 0.5:
            cx = self._text_x + font.size(self.text[self.first : self.cursor])[0]
            pygame.draw.line(surf, LABEL, (cx, y + 1), (cx, y + font.get_linesize() - 1))
        return self.WIDTH

    def draw_list(self, surf, font):
        offered = self.offered() if self.editing else []
        if not offered:
            return
        self._row_h = font.get_linesize() + 6
        most = surf.get_width() - 20
        w = min(most, max(self.button.w, max(font.size(t)[0] for t in offered) + 16))
        self.list = pygame.Rect(max(10, min(self.button.x, surf.get_width() - 10 - w)), self.button.bottom + 2, w, self._row_h * len(offered))
        pygame.draw.rect(surf, (30, 35, 45), self.list, border_radius=4)
        mouse = mouse_pos()
        for i, t in enumerate(offered):
            row = pygame.Rect(self.list.x, self.list.y + i * self._row_h, w, self._row_h)
            if i == self.picked or row.collidepoint(mouse):
                pygame.draw.rect(surf, (52, 60, 76), row, border_radius=4)
            surf.blit(font.render(_fit_(font, t, w - 16), True, LABEL), (row.x + 8, row.y + 3))
        pygame.draw.rect(surf, EDGE, self.list, 1, border_radius=4)


class TextViewer:
    """A read-only, scrollable view of one stored text, with optional header menus.

    Without *menus* the header is *title*; with them, it is their buttons --
    the first usually standing in for the title. *inset* shrinks the window,
    so that one opened over another shows the one beneath around its edges.

    A line whose next line is indented deeper has a triangle in the gutter:
    clicking it folds the lines indented deeper that follow -- into `… N
    lines` -- and unfolds them. The `fold` menu at the right of the title
    row (and the keys 0-9) folds every such line at a level at once. With
    *numbers*, the gutter numbers the text's own lines. Text is selected by
    dragging over it, every line by Cmd+A, and copied by Cmd+C -- the
    selection, or all of it when there is none. A line `link(line)` answers
    with a callable for is drawn as a link, and a click on it -- not a drag
    -- calls that. `link_spans(line)` marks parts of a line that way instead,
    `[(first column, past the last, what a click on it calls)]`: the hashes in
    a diff's heading, say, each opening its own datablock.

    With *wrap* False a line is never wrapped: a table, say. The text scrolls
    across -- by a sideways swipe, Shift and the wheel, Shift+Left/Right, or
    the scrollbar under it, dragged -- and its first *freeze* columns stay
    put, so a table's row names stay in view.
    """

    # Spaces per level of nesting, for the fold menu: as `dbxpipelines.dict_lines` lays a dict out.
    INDENT = 4
    # The levels the fold menu offers; the keys reach 1-9.
    FOLD_LEVELS = 6
    # Seconds a note -- "copied ..." -- stays in the hint line.
    NOTE_S = 2.5

    def __init__(self, title, text, menus=(), inset=0, wrap=True, freeze=0):
        self.title = title
        self.wrap = wrap
        self.freeze = freeze  # unwrapped: the columns that stay put when the text scrolls across
        self.menus = list(menus)
        self.inset = inset
        # The title's color, as a function returning one -- or None for the usual.
        self.title_color = lambda: None
        self.over = None  # the viewer this one was opened over: it opens below that one's header
        self.fold_menu = Dropdown("fold", [("unfold all", None)] + [(f"fold past level {n}", n) for n in range(1, self.FOLD_LEVELS + 1)],
                                  self.set_fold)
        self.header_bottom = 0  # where the header ends, as last drawn
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.close = pygame.Rect(0, 0, 0, 0)
        self.note = None  # (text, time): shown in the hint line for NOTE_S
        self._body = None  # (text x, top, line height, char width, rows, gutter x): where the text was last drawn
        self.link = lambda line: None  # what a click on a line of the text calls: None for a line that is no link
        # What a click on part of a line calls: `[(first column, past the last, what it calls)]`, in the line's own columns.
        self.link_spans = lambda line: ()
        self._hbar = None  # unwrapped and wider than the window: (track, thumb, how far it scrolls), as last drawn
        self.hdrag = None  # the scrollbar's thumb dragged: (x pressed at, left then)
        self._vbar = None  # taller than the window: (track, thumb, how far it scrolls), as last drawn
        self.vdrag = None  # the scrollbar's thumb dragged: (y pressed at, top then)
        self._narrow = False  # wrapped a strip narrower, to leave the right to the scrollbar
        self.set_text(text)

    def set_text(self, text):
        self.given = text.replace("\t", "    ")  # the text as given; `text`, as rendered (`render`)
        self._rendering_ = None
        self._show_(self.given)

    def render(self, key, fn):
        """Show the text given as *fn* renders it -- again only when *key*, what the rendering depends on, has changed.

        The app's settings render a window's text (`Hyp.__text_rendering__`); the text given is kept, so a setting
        turned back shows it as it was.
        """
        if key == self._rendering_:
            return
        self._rendering_ = key
        top, collapsed, n = self.top, self.collapsed, len(self.paras)
        self._show_(self.given if fn is None else fn(self.given))
        if len(self.paras) == n:
            self.collapsed = collapsed  # the same lines, folded as they were
        self.top = min(top, max(0, len(self.paras) - 1))

    def _show_(self, text):
        self.text = text
        self.paras = self.text.split("\n")  # the text's own lines
        self.collapsed = set()  # indices of the lines folded
        self.top = 0  # first visible row
        self.left = 0  # unwrapped: the first column shown past the frozen ones
        self._wrapped = (None, None, [], [])
        self._pieces = []  # each row's pieces of its line: [(first column in the line, past the last, its column in the row)]
        self.clear_selection()

    # -- folding --------------------------------------------------------------

    @staticmethod
    def _indent_(line):
        return len(line) - len(line.lstrip(" "))

    def foldable(self, i):
        """Whether line *i* has a fold: its next line is indented deeper."""
        nxt = self.paras[i + 1] if i + 1 < len(self.paras) else ""
        return bool(nxt.strip()) and self._indent_(nxt) > self._indent_(self.paras[i])

    def toggle(self, i):
        """Fold line *i*'s deeper lines, or unfold them."""
        self.collapsed ^= {i}
        self.clear_selection()

    def set_fold(self, level):
        """Fold every line at *level* levels of indentation or deeper that has a fold; None unfolds them all."""
        self.collapsed = set() if level is None else {
            i for i in range(len(self.paras)) if self.foldable(i) and self._indent_(self.paras[i]) >= self.INDENT * level}
        self.top = 0
        self.clear_selection()

    def shown(self):
        """`[(line, hidden)]`: the lines shown, by index, each with how many deeper lines its fold hides."""
        out, i, n = [], 0, len(self.paras)
        while i < n:
            if i in self.collapsed and self.foldable(i):
                depth, j = self._indent_(self.paras[i]), i + 1
                while j < n and self.paras[j].strip() and self._indent_(self.paras[j]) > depth:
                    j += 1
                out.append((i, j - i - 1))
                i = j
            else:
                out.append((i, 0))
                i += 1
        return out

    def folded(self):
        """The lines shown, as text: a folded one ends with `… N lines`."""
        return [self.paras[i] + (f"  … {k} line{'s' if k > 1 else ''}" if k else "") for i, k in self.shown()]

    def lines(self, cols):
        """The rows shown, wrapped to *cols*; `_rows_` says which line each is of."""
        key = (cols if self.wrap else None, frozenset(self.collapsed))
        if self._wrapped[:2] != key:
            if self._wrapped[0] is not None:
                self.clear_selection()  # its rows and columns are of the old layout
            out, meta, pieces = [], [], []
            for i, hidden in self.shown():
                if not self.wrap:
                    out.append(self.paras[i])
                    pieces.append([(0, len(self.paras[i]), 0)])
                    meta.append((i, True, hidden))
                    continue
                para = self.paras[i]
                # Continuation lines hang under the value of a "column  value"
                # row, or under the indentation of a yaml line. The value is
                # wrapped in the width beside its column, so that a long
                # path or hash fills that space rather than leaving the
                # column's name alone on a line.
                m = re.match(r"^\S+ {2,}|^ *", para)
                head = m[0][: cols // 2]
                body = para[len(m[0]) :]
                wrapped = textwrap.wrap(body, cols - len(head), replace_whitespace=False, drop_whitespace=False, break_on_hyphens=False) or [""]
                at = len(m[0])  # where in the line the row's part of the body begins
                for k, w in enumerate(wrapped):
                    pieces.append(([(0, len(head), 0)] if k == 0 else []) + [(at, at + len(w), len(head))])
                    at += len(w)
                    out.append((head if k == 0 else " " * len(head)) + w)
                    # (line, first row of it, lines its fold hides -- on its last row)
                    meta.append((i, k == 0, hidden if k == len(wrapped) - 1 else 0))
            self._wrapped, self._pieces = (key[0], frozenset(self.collapsed), out, meta), pieces
        return self._wrapped[2]

    def scroll(self, n):
        self.top = max(0, self.top + n)

    def scroll_across(self, n):
        """Unwrapped, scroll the text *n* columns across: right for n > 0."""
        if not self.wrap:
            most = self._hbar[2] if self._hbar is not None else 0
            self.left = min(max(0, self.left + n), most)

    # -- selection ------------------------------------------------------------

    def clear_selection(self):
        self.anchor = self.head = None  # (row, column) in the rows shown
        self.selecting = False

    def selection(self):
        """The selected span, `((row, col), (row, col))` start first; None when nothing is selected."""
        if self.anchor is None or self.head is None or self.anchor == self.head:
            return None
        return tuple(sorted((self.anchor, self.head)))

    def selected_text(self):
        """The text selected, as shown -- folded and wrapped -- or None."""
        span = self.selection()
        if span is None:
            return None
        (r0, c0), (r1, c1) = span
        lines = self._wrapped[2]
        if r0 == r1:
            return lines[r0][c0:c1]
        return "\n".join([lines[r0][c0:]] + lines[r0 + 1 : r1] + [lines[r1][:c1]])

    def copy(self, now=None):
        """Put the selection -- or, with none, the whole text -- on the clipboard, and say so."""
        text = self.selected_text()
        what = f"copied {len(text):,} characters" if text is not None else f"copied all {len(self.text):,} characters"
        if text is None:
            text = self.text
        self.note = (what if _copy_(text) else "could not copy: no clipboard", now if now is not None else time.monotonic())

    # -- events and drawing ---------------------------------------------------

    def handle(self, ev):
        """Returns "close" or None."""
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.close.collidepoint(ev.pos):
            return "close"
        if self.fold_menu.handle(ev) or any(m.handle(ev) for m in self.menus):
            return None
        mods = pygame.key.get_mods() & (pygame.KMOD_META | pygame.KMOD_CTRL)
        if ev.type == pygame.MOUSEWHEEL:
            dx, dy = _wheel_(ev)
            if dx and not self.wrap:
                self.scroll_across(round(4 * dx) or (1 if dx > 0 else -1))
            if dy:
                self.scroll(-round(3 * dy) or (-1 if dy > 0 else 1))
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self._on_hbar_(ev.pos):
            track, thumb, most = self._hbar
            thumb = self._thumb_()
            if not thumb.collidepoint(ev.pos):  # the track: the thumb jumps there, and is dragged on from it
                self.left = round(most * min(max(0, ev.pos[0] - track.x - thumb.w / 2), track.w - thumb.w) / max(1, track.w - thumb.w))
            self.hdrag = (ev.pos[0], self.left)
        elif ev.type == pygame.MOUSEMOTION and self.hdrag is not None:
            track, thumb, most = self._hbar
            x0, left0 = self.hdrag
            self.left = min(max(0, round(left0 + (ev.pos[0] - x0) * most / max(1, track.w - thumb.w))), most)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.hdrag is not None:
            self.hdrag = None
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self._on_vbar_(ev.pos):
            track, thumb, most = self._vbar
            thumb = self._vthumb_()
            if not thumb.collidepoint(ev.pos):  # the track: the thumb jumps there, and is dragged on from it
                self.top = round(most * min(max(0, ev.pos[1] - track.y - thumb.h / 2), track.h - thumb.h) / max(1, track.h - thumb.h))
            self.vdrag = (ev.pos[1], self.top)
        elif ev.type == pygame.MOUSEMOTION and self.vdrag is not None:
            track, thumb, most = self._vbar
            y0, top0 = self.vdrag
            self.top = min(max(0, round(top0 + (ev.pos[1] - y0) * most / max(1, track.h - thumb.h))), most)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.vdrag is not None:
            self.vdrag = None
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self._in_gutter_(ev.pos):
            line = self._fold_at_(ev.pos)
            if line is not None:
                self.toggle(line)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self._in_body_(ev.pos):
            self.anchor = self.head = self._at_(ev.pos)
            self.selecting = True
        elif ev.type == pygame.MOUSEMOTION and self.selecting:
            self.head = self._at_(ev.pos, scroll=True)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.selecting:
            self.selecting = False
            if self.anchor is not None and self.anchor == self.head:
                clicked = self._link_at_(*self.anchor)
                self.clear_selection()  # a click, not a drag
                if clicked is not None:
                    clicked()
        elif ev.type == pygame.KEYDOWN:
            page = max(1, self.rect.height // 18 - 4)
            step = {pygame.K_UP: -1, pygame.K_DOWN: 1, pygame.K_PAGEUP: -page, pygame.K_PAGEDOWN: page, pygame.K_SPACE: page}
            if ev.key == pygame.K_ESCAPE:
                if self.selection() is not None:
                    self.clear_selection()
                    return None
                return "close"
            if ev.key == pygame.K_c and mods:
                self.copy()
            elif ev.key == pygame.K_a and mods:
                lines = self._wrapped[2]
                if lines:
                    self.anchor, self.head = (0, 0), (len(lines) - 1, len(lines[-1]))
            elif ev.key in (pygame.K_LEFT, pygame.K_RIGHT) and not self.wrap and (ev.mod & pygame.KMOD_SHIFT or not self.menus):
                self.scroll_across(8 if ev.key == pygame.K_RIGHT else -8)
            elif ev.key in (pygame.K_LEFT, pygame.K_RIGHT) and self.menus:
                self.menus[0].step(1 if ev.key == pygame.K_RIGHT else -1)
            elif ev.key in step:
                self.scroll(step[ev.key])
            elif ev.key == pygame.K_HOME:
                self.top = self.left = 0
            elif pygame.K_0 <= ev.key <= pygame.K_9 and not mods:
                self.set_fold((ev.key - pygame.K_0) or None)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3) and not self.rect.collidepoint(ev.pos):
            return "close"
        return None

    def draw(self, surf, font, mono, numbers=False):
        """Draw the window; with *numbers*, the text's lines are numbered in the gutter."""
        w, h = surf.get_size()
        self.rect = pygame.Rect(0, 0, int(w * 0.8) - 2 * self.inset, int(h * 0.82) - 2 * self.inset)
        self.rect.center = (w // 2, (h - 24) // 2)
        if self.over is not None:
            # Below the header of the one it was opened over, which stays in view.
            bottom = self.rect.bottom
            self.rect.top = self.over.header_bottom + 6
            self.rect.height = max(160, bottom - self.rect.top)
        x, y, rw, rh = self.rect
        pad = 14
        pygame.draw.rect(surf, (24, 28, 36), self.rect, border_radius=8)
        pygame.draw.rect(surf, EDGE, self.rect, 1, border_radius=8)
        self.close = pygame.Rect(x + rw - 34, y + 8, 24, 24)
        hot = self.close.collidepoint(mouse_pos())
        if hot:
            pygame.draw.rect(surf, (52, 60, 76), self.close, border_radius=4)
        c = self.close.inflate(-12, -12)
        for a, b in ((c.topleft, c.bottomright), (c.topright, c.bottomleft)):
            pygame.draw.line(surf, EDGE if hot else LABEL, a, b, 2)
        # The header: the title -- the first menu, if any -- has the top row to
        # itself, as wide as it needs up to the fold menu by the close button;
        # the other menus and buttons sit in a row underneath.
        fold_x = self.close.x - 12 - (font.size(self.fold_menu.label)[0] + 22)
        self.fold_menu.draw_button(surf, font, fold_x, y + pad, STATUS)
        title_w = fold_x - 12 - (x + pad)
        row_h = font.get_linesize() + 10
        bottom = y + pad + font.get_linesize()
        title_color = self.title_color() or EDGE
        if self.menus:
            self.menus[0].draw_button(surf, font, x + pad, y + pad, title_color, max_width=title_w)
            rest = [m for m in self.menus[1:] if getattr(m, "visible", lambda: True)()]
            bx, by = x + pad, y + pad + row_h
            for m in rest:
                if bx > x + pad and bx + m.width(font) > x + rw - pad:
                    bx, by = x + pad, by + row_h  # a row full: the next one
                bx += m.draw_button(surf, font, bx, by, EDGE) + 12
            if rest:
                bottom = by + font.get_linesize()
        else:
            surf.blit(font.render(_fit_(font, self.title, title_w), True, title_color), (x + pad, y + pad))
        self.header_bottom = bottom + 4

        # The gutter: line numbers, if asked for, then the fold triangles.
        lh, cw = mono.get_linesize(), mono.size("M")[0]
        digits = len(str(len(self.paras))) if numbers else 0
        gutter_x = x + pad
        tri_x = gutter_x + (digits + 1) * cw if numbers else gutter_x
        text_x = tri_x + 2 * cw
        body_top = bottom + 10
        rows = max(1, (y + rh - pad - lh - 6 - body_top) // lh)
        # A strip down the right for the scrollbar, where the text is taller than the window: it is wrapped
        # narrower, and stays so while it is. Wrapped to one width a frame, and only to another when that
        # changes: re-wrapping drops the selection, so wrapping twice a frame would leave nothing selectable.
        full = max(20, (x + rw - pad - text_x) // cw)
        cols = max(20, full - 2) if self._narrow else full
        lines = self.lines(cols)
        if (len(lines) > rows) != self._narrow:
            self._narrow = not self._narrow
            cols = max(20, full - 2) if self._narrow else full
            lines = self.lines(cols)
        meta = self._wrapped[3]
        freeze = 0 if self.wrap else min(self.freeze, cols // 2)
        widest = max((len(ln) for ln in lines), default=0)
        self._hbar = None
        if not self.wrap and widest > cols:
            rows = max(1, rows - 1)  # a row for the scrollbar
            most = widest - cols
            self.left = min(self.left, most)
            track = pygame.Rect(text_x, body_top + rows * lh + lh // 2 - 3, cols * cw, 6)
            tw = max(24, track.w * cols // widest)
            thumb = pygame.Rect(track.x + round((track.w - tw) * self.left / most), track.y, tw, track.h)
            self._hbar = (track, thumb, most)
            pygame.draw.rect(surf, (40, 46, 58), track, border_radius=3)
            pygame.draw.rect(surf, EDGE if self.hdrag is not None or thumb.inflate(0, 8).collidepoint(mouse_pos()) else STATUS,
                             thumb, border_radius=3)
        else:
            self.left = 0
        left = self.left

        def shown_col(c):
            """Where column *c* of a line is drawn, in columns from the text's left: scrolled past, at the frozen edge."""
            return c if self.wrap or c < freeze else max(freeze, c - left)

        def piece(ln):
            return ln if self.wrap else ln[:freeze] + ln[freeze + left :]

        self.top = min(self.top, max(0, len(lines) - rows))
        self._vbar = None
        if len(lines) > rows:
            most = len(lines) - rows
            track = pygame.Rect(text_x + cols * cw + cw // 2, body_top, 6, rows * lh)
            th = max(24, track.h * rows // len(lines))
            thumb = pygame.Rect(track.x, track.y + round((track.h - th) * self.top / most), track.w, th)
            self._vbar = (track, thumb, most)
            pygame.draw.rect(surf, (40, 46, 58), track, border_radius=3)
            pygame.draw.rect(surf, EDGE if self.vdrag is not None or thumb.inflate(8, 0).collidepoint(mouse_pos()) else STATUS,
                             thumb, border_radius=3)
        self._body = (text_x, body_top, lh, cw, rows, gutter_x)
        span = self.selection()
        mouse = mouse_pos()
        clip = surf.get_clip()
        surf.set_clip(pygame.Rect(text_x - cw // 2, body_top, cols * cw + cw, rows * lh).clip(clip))
        for k, ln in enumerate(lines[self.top : self.top + rows]):
            r, ty = self.top + k, body_top + k * lh
            i, first, hidden = meta[r]
            if first and numbers:
                surf.set_clip(clip)
                surf.blit(mono.render(str(i + 1).rjust(digits), True, GRID if not hidden else STATUS), (gutter_x, ty))
            if first and self.foldable(i):
                surf.set_clip(clip)
                cx, cy, t = tri_x + cw // 2, ty + lh // 2, max(3, cw // 2)
                color = EDGE if pygame.Rect(tri_x - 2, ty, 2 * cw, lh).collidepoint(mouse) else STATUS
                if i in self.collapsed:
                    pygame.draw.polygon(surf, color, [(cx - t // 2, cy - t), (cx - t // 2, cy + t), (cx + t, cy)])  # ▸
                else:
                    pygame.draw.polygon(surf, color, [(cx - t, cy - t // 2), (cx + t, cy - t // 2), (cx, cy + t)])  # ▾
            surf.set_clip(pygame.Rect(text_x - cw // 2, body_top, cols * cw + cw, rows * lh).clip(clip))
            if span is not None and span[0][0] <= r <= span[1][0]:
                c0 = shown_col(span[0][1] if r == span[0][0] else 0)
                c1 = shown_col(span[1][1] if r == span[1][0] else len(ln) + 1)  # a line break selected shows as a cell
                pygame.draw.rect(surf, (60, 74, 104), (text_x + c0 * cw, ty, max(cw // 2, (c1 - c0) * cw), lh))
            drawn = piece(ln)
            if self._link_at_(r) is not None:
                surf.blit(mono.render(drawn, True, LINK), (text_x, ty))
                if pygame.Rect(text_x, ty, len(drawn) * cw, lh).collidepoint(mouse):
                    pygame.draw.line(surf, LINK, (text_x, ty + lh - 2), (text_x + len(drawn.rstrip()) * cw, ty + lh - 2))
            else:
                surf.blit(mono.render(drawn, True, LABEL), (text_x, ty))
                for c0, c1 in ((shown_col(a), shown_col(b)) for a, b, _ in self._spans_(r)):
                    if c1 <= c0:
                        continue  # scrolled behind the frozen columns
                    surf.blit(mono.render(drawn[c0:c1], True, LINK), (text_x + c0 * cw, ty))
                    if pygame.Rect(text_x + c0 * cw, ty, (c1 - c0) * cw, lh).collidepoint(mouse):
                        pygame.draw.line(surf, LINK, (text_x + c0 * cw, ty + lh - 2), (text_x + c1 * cw, ty + lh - 2))
            if hidden:
                surf.blit(mono.render(f"  … {hidden} line{'s' if hidden > 1 else ''}", True, STATUS), (text_x + len(drawn) * cw, ty))
        surf.set_clip(clip)
        where = f"lines {self.top + 1}–{min(len(lines), self.top + rows)} of {len(lines)}"
        cycle = "   Left / Right: previous / next" if self.menus else ""
        if self._hbar is not None:
            cycle += "   Shift+Left / Right, Shift+wheel: across" if self.menus else "   Left / Right, Shift+wheel: across"
        copy = "Cmd+C: copy selection" if span is not None else "drag: select   Cmd+A: all   Cmd+C: copy"
        note = self.note[0] if self.note and time.monotonic() - self.note[1] < self.NOTE_S else None
        hint = f"{where}   {note}" if note else f"{where}   {copy}{cycle}   Esc: close"
        surf.blit(font.render(_fit_(font, hint, rw - 2 * pad), True, EDGE if note else STATUS), (x + pad, y + rh - pad - lh + 2))
        for m in self.menus:
            m.draw_list(surf, font)
        self.fold_menu.draw_list(surf, font)

    # 4. Helpers -------------------------------------------------------------

    def _in_body_(self, pos):
        if self._body is None:
            return False
        tx, top, lh, _, rows, _ = self._body
        return self.rect.collidepoint(pos) and pos[0] >= tx - 4 and top <= pos[1] < top + rows * lh

    def _thumb_(self):
        """The scrollbar's thumb where the text is scrolled to now, not where it was last drawn."""
        track, thumb, most = self._hbar
        return thumb.move(track.x + round((track.w - thumb.w) * self.left / max(1, most)) - thumb.x, 0)

    def _on_hbar_(self, pos):
        """Whether *pos* is on the scrollbar under unwrapped text, as last drawn: its track, or near it."""
        return self._hbar is not None and self._hbar[0].inflate(0, 10).collidepoint(pos)

    def _vthumb_(self):
        """The scrollbar down the right where the text is scrolled to now, not where it was last drawn."""
        track, thumb, most = self._vbar
        return thumb.move(0, track.y + round((track.h - thumb.h) * self.top / max(1, most)) - thumb.y)

    def _on_vbar_(self, pos):
        """Whether *pos* is on the scrollbar down the right of the text, as last drawn: its track, or near it."""
        return self._vbar is not None and self._vbar[0].inflate(10, 0).collidepoint(pos)

    def _in_gutter_(self, pos):
        if self._body is None:
            return False
        tx, top, lh, _, rows, gx = self._body
        return gx <= pos[0] < tx - 4 and top <= pos[1] < top + rows * lh

    def _link_at_(self, row, col=None):
        """What a click on *row* of the rows shown calls -- `link` of the line it is of -- or None.

        With *col*, the column clicked, a `link_spans` span holding it answers where the line itself is no link.
        """
        meta = self._wrapped[3]
        if not 0 <= row < len(meta):
            return None
        whole = self.link(self.paras[meta[row][0]])
        if whole is not None or col is None:
            return whole
        for first, past, fn in self._spans_(row):
            if first <= col < past:
                return fn
        return None

    def _spans_(self, row):
        """The link spans of the row shown *row*, in its own columns: `link_spans` of the line it is of.

        A span the wrap cuts across is a link on each of its rows, for the part there.
        """
        meta = self._wrapped[3]
        if not 0 <= row < len(meta):
            return ()
        out = []
        for first, past, fn in self.link_spans(self.paras[meta[row][0]]):
            cut = [(max(first, a) - a + at, min(past, b) - a + at) for a, b, at in self._pieces[row] if max(first, a) < min(past, b)]
            if cut:
                out.append((cut[0][0], cut[-1][1], fn))
        return tuple(out)

    def _fold_at_(self, pos):
        """The line whose fold triangle is in the gutter at *pos*, or None."""
        _, top, lh, _, _, _ = self._body
        r = self.top + (pos[1] - top) // lh
        meta = self._wrapped[3]
        if 0 <= r < len(meta):
            i, first, _ = meta[r]
            if first and self.foldable(i):
                return i
        return None

    def _at_(self, pos, scroll=False):
        """The (row, column) of the text at screen *pos*; past the top or bottom, with *scroll*, the text scrolls a row."""
        tx, top, lh, cw, rows, _ = self._body
        lines = self._wrapped[2]
        if not lines:
            return (0, 0)
        if scroll and pos[1] < top:
            self.scroll(-1)
        elif scroll and pos[1] >= top + rows * lh:
            self.top = min(self.top + 1, max(0, len(lines) - rows))
        r = min(len(lines) - 1, max(0, self.top + (pos[1] - top) // lh))
        c = max(0, round((pos[0] - tx) / cw))
        if not self.wrap and c >= min(self.freeze, self._hbar[0].w // cw // 2 if self._hbar else self.freeze):
            c += self.left  # past the frozen columns, the text is scrolled across
        return (r, min(len(lines[r]), c))


def _wheel_(ev):
    """A wheel event's `(dx, dy)`: Shift turns a wheel's turn sideways -- unless the system already has (macOS does)."""
    dx, dy = getattr(ev, "precise_x", ev.x), getattr(ev, "precise_y", ev.y)
    if pygame.key.get_mods() & pygame.KMOD_SHIFT and dy and not dx:
        dx, dy = dy, 0
    return dx, dy


def _fit_(font, text, width):
    """*text*, shortened with … until *font* renders it within *width*."""
    if font.size(text)[0] <= width:
        return text
    while len(text) > 1 and font.size(text + "…")[0] > width:
        text = text[:-1]
    return text + "…"


def _wrap_(font, text, width):
    """*text* broken at spaces into lines *font* renders within *width*; a word wider than that alone -- a long tag --
    is broken too, after the last `_ - : . /` that fits, else at the width: shown whole, never cut short."""
    lines = []
    for word in text.split(" "):
        if lines and font.size(f"{lines[-1]} {word}")[0] <= width:
            lines[-1] = f"{lines[-1]} {word}"
            continue
        while font.size(word)[0] > width and len(word) > 1:
            n = 1
            while n < len(word) and font.size(word[: n + 1])[0] <= width:
                n += 1
            cut = max((i + 1 for i in range(n) if word[i] in "_-:./"), default=n)
            cut = cut if cut > n // 2 else n  # not so early that the line is mostly empty
            lines.append(word[:cut])
            word = word[cut:]
        lines.append(word)
    return lines or [""]


def _copy_(text) -> bool:
    """Put *text* on the clipboard: SDL's, through pygame, else macOS's pbcopy. Whether it got there."""
    try:
        pygame.scrap.put_text(text)
        return True
    except Exception:
        pass
    if sys.platform == "darwin":
        import subprocess

        try:
            subprocess.run(["pbcopy"], input=text, text=True, check=True, timeout=5)
            return True
        except Exception:
            pass
    return False


class DiskViewer:
    """A window with a Poincaré disk of its own: points laid out from some data, colored by label.

    Navigated as the main disk is -- click to center, drag to move, scroll to
    zoom, Home or a double click off the disk to go back -- and closed as a text window is. Until
    `set_points` gives it points it shows *note*: what it is waiting on.
    Labels are colored by how many points have them, the most first; past
    `PALETTE`, the rest share one gray, as "other".
    """

    PALETTE = [(230, 120, 100), (110, 175, 235), (140, 205, 120), (235, 190, 90), (190, 140, 230),
               (90, 205, 195), (235, 140, 190), (175, 175, 110), (120, 140, 230), (220, 160, 120)]
    OTHER = (120, 125, 135)

    def __init__(self, title, note="laying out …", on_open=None):
        self.title = title
        self.note = note
        # A click on a point: *on_open* its index -- opens what it stands for -- or, without one, centers it.
        self.on_open = on_open
        self.menus = []
        self.inset = 0
        self.over = None
        self.header_bottom = 0
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.close = pygame.Rect(0, 0, 0, 0)
        self.view = View()
        self.positions = np.zeros(0, dtype=complex)
        self.labels = None
        self.tips = []
        self.colors = []
        self.legend = []  # [(color, label, count)]
        self.press = None
        self.dragging = False
        self.last = None
        self.hover = None
        self.last_off_disk = None  # (pos, time) of the last left click off the disk: half a double click
        self._frame = (0, 0, 1)
        self.grid = _grid_()

    def set_note(self, note):
        self.note = note

    def set_points(self, positions, labels=None, tips=None):
        """Show *positions* -- complex, inside the unit disk -- each colored by its label, *tips* shown on hover."""
        from collections import Counter

        self.positions = np.asarray(positions, dtype=complex)
        self.labels = None if labels is None else [str(l) for l in labels]
        self.tips = list(tips) if tips is not None else [l or "" for l in (self.labels or [""] * len(self.positions))]
        self.note = None
        if self.labels is None:
            self.colors, self.legend = [], []
            return
        counts = Counter(self.labels).most_common()
        named = {label: self.PALETTE[i] for i, (label, _) in enumerate(counts[: len(self.PALETTE)])}
        self.colors = [named.get(l, self.OTHER) for l in self.labels]
        self.legend = [(named[l], l, n) for l, n in counts[: len(self.PALETTE)]]
        rest = sum(n for _, n in counts[len(self.PALETTE) :])
        if rest:
            self.legend.append((self.OTHER, f"other ({len(counts) - len(self.PALETTE)} labels)", rest))

    def animating(self):
        return self.view.anim is not None

    # -- geometry -------------------------------------------------------------

    def to_screen(self, z):
        cx, cy, R = self._frame
        return cx + R * z.real, cy - R * z.imag

    def to_disk(self, pos):
        cx, cy, R = self._frame
        return complex((pos[0] - cx) / R, -(pos[1] - cy) / R)

    def display(self, data, M):
        return P.zoom(M(data), self.view.k)

    def view_point(self, pos, limit):
        z = self.to_disk(pos)
        if abs(z) > limit:
            z = z / abs(z) * limit
        return complex(P.unzoom(np.array(z), self.view.k))

    # -- events and drawing ---------------------------------------------------

    def handle(self, ev):
        """Returns "close" or None."""
        now = time.monotonic()
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.close.collidepoint(ev.pos):
            return "close"
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            return "close"
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3) and not self.rect.collidepoint(ev.pos):
            return "close"
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_HOME:
            self.reset_view(now)
        elif ev.type == pygame.MOUSEWHEEL:
            self.view.zoom_by(ZOOM_STEP ** getattr(ev, "precise_y", ev.y))
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and abs(self.to_disk(ev.pos)) < 1:
            self.press, self.dragging = ev.pos, False
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            double, self.last_off_disk = _double_click_(self.last_off_disk, ev.pos, now)
            if double:
                self.reset_view(now)
        elif ev.type == pygame.MOUSEMOTION and self.press is not None:
            if not self.dragging:
                dx, dy = ev.pos[0] - self.press[0], ev.pos[1] - self.press[1]
                if dx * dx + dy * dy < DRAG_PX**2:
                    return None
                self.dragging, self.last = True, self.press
                self.view.M, self.view.anim = self.view.isometry(now), None
            self.view.drag(self.view_point(self.last, DRAG_RADIUS), self.view_point(ev.pos, DRAG_RADIUS))
            self.last = ev.pos
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.press is not None:
            if not self.dragging and self.hover is not None and self.on_open is not None:
                self.on_open(self.hover)
            elif not self.dragging:
                if self.hover is not None:
                    z = self.display(self.positions[self.hover], self.view.isometry(now))
                else:
                    z = self.to_disk(self.press)
                self.view.center_on(complex(P.unzoom(np.array(z), self.view.k)), now)
            self.press, self.dragging = None, False
        return None

    def reset_view(self, now):
        """Back to the original view: zoom 1, the center sliding back to the middle."""
        self.view.k = 1.0
        self.view.center_on(self.view.isometry(now)(0j), now)

    def draw(self, surf, font, mono, numbers=False):
        now = time.monotonic()
        w, h = surf.get_size()
        self.rect = pygame.Rect(0, 0, int(w * 0.8) - 2 * self.inset, int(h * 0.82) - 2 * self.inset)
        self.rect.center = (w // 2, (h - 24) // 2)
        if self.over is not None:
            bottom = self.rect.bottom
            self.rect.top = self.over.header_bottom + 6
            self.rect.height = max(200, bottom - self.rect.top)
        x, y, rw, rh = self.rect
        pad = 14
        pygame.draw.rect(surf, (24, 28, 36), self.rect, border_radius=8)
        pygame.draw.rect(surf, EDGE, self.rect, 1, border_radius=8)
        self.close = pygame.Rect(x + rw - 34, y + 8, 24, 24)
        hot = self.close.collidepoint(mouse_pos())
        if hot:
            pygame.draw.rect(surf, (52, 60, 76), self.close, border_radius=4)
        c = self.close.inflate(-12, -12)
        for a, b in ((c.topleft, c.bottomright), (c.topright, c.bottomleft)):
            pygame.draw.line(surf, EDGE if hot else LABEL, a, b, 2)
        surf.blit(font.render(_fit_(font, self.title, self.close.x - 12 - (x + pad)), True, EDGE), (x + pad, y + pad))
        self.header_bottom = y + pad + font.get_linesize() + 4

        # The disk on the left of the body, the legend on the right.
        top, bottom = self.header_bottom + 6, y + rh - pad - font.get_linesize() - 4
        legend_w = min(260, rw // 3) if self.legend else 0
        body_w = rw - 2 * pad - legend_w
        R = max(10, 0.47 * min(body_w, bottom - top))
        cx, cy = x + pad + body_w / 2, (top + bottom) / 2
        self._frame = (cx, cy, R)
        pygame.draw.circle(surf, DISK, (cx, cy), R)
        M = self.view.isometry(now)
        for line in self.grid:
            pts = np.asarray(self.to_screen(self.display(line, M))).T
            if len(pts) > 1:
                pygame.draw.aalines(surf, GRID, False, pts)
        pygame.draw.circle(surf, RIM, (cx, cy), R, 2)

        self.hover = None
        if self.note:
            img = font.render(self.note, True, STATUS)
            surf.blit(img, img.get_rect(center=(cx, cy)))
        elif len(self.positions):
            z = self.display(self.positions, M)
            sx, sy = self.to_screen(z)
            r2 = np.abs(z) ** 2
            mx, my = mouse_pos()
            if self.rect.collidepoint(mx, my):
                d2 = np.where(self.shown(), (sx - mx) ** 2 + (sy - my) ** 2, np.inf)
                i = int(np.argmin(d2))
                if d2[i] <= HOVER_PX**2:
                    self.hover = i
            for i in np.argsort(-r2):
                if self.colors:
                    col = self.colors[i]
                else:
                    ang = math.degrees(math.atan2(self.positions[i].imag, self.positions[i].real)) % 360
                    col = pygame.Color(0)
                    col.hsva = (ang, 60, 95, 100)
                rad = 1.2 + 4.0 * (1.0 - r2[i])
                pygame.draw.circle(surf, col, (sx[i], sy[i]), rad)
                if i == self.hover:
                    pygame.draw.circle(surf, EDGE, (sx[i], sy[i]), rad + 3, 2)
        ly = top
        for color, label, count in self.legend:
            lx = x + rw - pad - legend_w + 8
            pygame.draw.circle(surf, color, (lx + 5, ly + font.get_linesize() // 2), 5)
            text = _fit_(font, f"{label}  {count:,}", legend_w - 24)
            surf.blit(font.render(text, True, LABEL), (lx + 16, ly))
            ly += font.get_linesize() + 2
        n = len(self.positions)
        hint = f"{n:,} points   click: center · drag: move · scroll: zoom · double-click outside or Home: reset · Esc: close"
        surf.blit(font.render(_fit_(font, hint, rw - 2 * pad), True, STATUS), (x + pad, y + rh - pad - font.get_linesize() + 2))
        if self.hover is not None and self.tips:
            tip = font.render(_fit_(font, self.tips[self.hover], 500), True, TIP_FG)
            r = tip.get_rect(topleft=(mouse_pos()[0] + 14, mouse_pos()[1] + 14)).inflate(16, 10)
            r.clamp_ip(surf.get_rect())
            pygame.draw.rect(surf, TIP_BG, r, border_radius=4)
            surf.blit(tip, tip.get_rect(center=r.center))


def _grid_():
    """Polylines in data coordinates: diameters, and circles of hyperbolic radius 1..6."""
    d = np.linspace(-9, 9, 240)
    lines = [np.tanh(d / 2) * np.exp(1j * a) for a in np.linspace(0, np.pi, 12, endpoint=False)]
    ring = np.exp(1j * np.linspace(0, 2 * np.pi, 181))
    lines += [math.tanh(r / 2) * ring for r in range(1, 7)]
    return lines


class Hyp:
    """The disk, its navigation, and the hooks a specialization overrides.

    A specialization -- `dbxpipelines.HypDbxJournal` -- changes where the
    corpus comes from and how it is embedded (`__source__`, `__embedder__`, `__default_data__`,
    `__data_origin__`, `__storage_options__`), what opening a point
    does (`__open_point__`), what clicking one does (`__click_point__`,
    `__context_point__`), what a right click on empty disk does
    (`__context_empty__`, `__submit_text__`, `BOX_HINT`), what a setting toggled does
    (`__setting_changed__`), and how a point is labeled (`__point_label__`,
    `__point_tag__`, `__point_name__`, `__point_version__`, `__point_datetime__`,
    `__point_tooltip__`), what it is joined to (`__point_link__`), and what can be done with several
    selected (`__selection_items__`). The hooks are the only methods
    a specialization is meant to override; everything else is shared.
    """

    title = "hyp"
    LABEL_CHARS = LABEL_CHARS  # of a point's label, as drawn: a specialization whose labels say more may draw more

    # What the box a right click on empty disk opens says beneath it: what Enter does, `__submit_text__`.
    BOX_HINT = "Enter: embed   Shift+Enter: newline   Esc: cancel"

    # The controls, at the right of the status line.
    HINT = "click: center · drag: move · scroll: zoom · right-click: open / add · Shift over a point: its arrows · Home or double-click outside: reset"

    # Where corpora are kept unless --data says otherwise: one directory each.
    HOME = os.path.join(os.path.expanduser("~"), ".hyp")
    # Whether the corpus keeps of each keyed point only what its embedding and place are made of (`Store.KEPT`):
    # for a source that gives every point's text again at each load.
    SLIM = False

    # 1. Hooks ------------------------------------------------------------------

    @classmethod
    def __default_data__(cls, args):
        return os.path.join(cls.HOME, "seeds")

    @classmethod
    def __data_origin__(cls, args):
        """Where `__default_data__` got the corpus directory: named when it cannot be opened."""
        return f"hyp's default, under {cls.HOME}"

    @classmethod
    def __storage_options__(cls, args):
        """The fsspec storage options the corpus directory is opened with."""
        return None

    @classmethod
    def __embedder__(cls, embedder):
        """The embedder the corpus is embedded with, made from the one --embedder names: here, that one."""
        return embedder

    @classmethod
    def __source__(cls, args):
        """The corpus source the `Engine` syncs from, or None for the seed labels."""
        return None

    def __reload__(self):
        """What reload does besides reloading the corpus: here, nothing."""

    def __wants_text__(self):
        """Whether anything is being typed into, so that text input is on: here, the box, a field of the top bar being edited, or the points menu's search."""
        return self.box is not None or self._searching_() or any(getattr(c, "editing", False) for c in self.controls)

    def __snapshot_arrived__(self):
        """What the specialization does as the points are read in, or again: here, nothing."""

    def __setting_changed__(self, name):
        """What the specialization does as setting *name* is toggled in the settings menu: here, nothing."""

    def __equivalent__(self):
        """A line of code that reads what is shown, as it is chosen now -- drawn above the status line, copied by a
        click -- or None for none: here, none."""
        return None

    def __text_rendering__(self):
        """How the windows' texts are drawn, as the settings are now: `(key, fn)` -- *fn* the text drawn for the text
        given, or None for as given; *key* what it depends on, so that it is applied again only when that changes.
        Here, as given."""
        return None, None

    def __where__(self):
        """What the paths shown are relative to -- first in the status line -- or None for nothing: here, nothing."""
        return None

    def __point_shape__(self, i):
        """How point *i* is drawn: "circle", "square" or "diamond" -- here, a circle, every one."""
        return "circle"

    def __points_emphasis__(self):
        """How points stand out, asked once a frame: `{i: "faint" | "bright"}` -- "faint", hollow and receding (somewhere
        else, say); "bright", ringed (in hand) -- every other drawn as ever. Here, none."""
        return {}

    def __points_styles__(self):
        """How the points menu marks its items: `{i: "faint" | "here" | "bright"}` -- as the disk's points stand out
        (`__points_emphasis__`), and "here" for a point of the same kind drawn as ever. Here, as they stand out."""
        return self.__points_emphasis__()

    def __point_shown__(self, i):
        """Whether point *i* is on the disk: here, every one. A corpus that hides some calls `reshow()` as what it hides changes."""
        return True

    def __context_empty__(self, pos):
        """A right click on empty disk, at screen *pos*: here, a box to type a text in, at *pos* (`__submit_text__`)."""
        self.box = TextBox(pos, self.BOX_HINT)

    def __submit_text__(self, text):
        """What the box a right click on empty disk opens does with *text*, on Enter: here, embed it as a point of its own."""
        self.submit(text)

    def __drop_file__(self, path):
        """A file of this computer's, at *path*, dragged onto the window and dropped: here, nothing -- the window says so."""
        self.status = f"dropped {os.path.basename(path)}: this corpus takes no files"

    def __click_point__(self, i, now):
        """Left click on point *i*: slide it to the center."""
        z = self.display(self.positions(now)[i], self.view.isometry(now))
        self.view.center_on(complex(P.unzoom(np.array(z), self.view.k)), now)

    def __context_point__(self, i, pos):
        """Right click on point *i*, at screen *pos*: open it."""
        self.__open_point__(i)

    def __selection_items__(self, picked):
        """What a right click offers to do with the points *picked*, selected -- indices -- as `(text, function)`s; None where
        points cannot be selected: here, None."""
        return None

    def __open_point__(self, i):
        """Right click on point *i*: show its stored text."""
        viewer = TextViewer(self.snap.summaries[i], self.snap.texts[i])
        viewer.title_color = self.title_color(i)
        self.viewers = [viewer]

    def __point_label__(self, i):
        """The label drawn beside point *i*."""
        return self.snap.summaries[i]

    def __point_tag__(self, i):
        """A tag for point *i*, as text, drawn under its label on a line of its own, above its name and datetime; or None: here, none."""
        return None

    def __point_doc__(self, i):
        """Point *i*'s class's documentation, its tooltip's, above the datetime; None for none: here, none."""
        return None

    def __point_description__(self, i):
        """What point *i* is, in words, drawn under its label below its tag, on lines of its own; or None: here, none."""
        return None

    def __point_name__(self, i):
        """A name for point *i*, as text, drawn under its label before its datetime; or None: here, none."""
        return None

    def __point_version__(self, i):
        """A version of point *i*, as text, drawn under its label after its name, as `v<version>`; or None: here, none."""
        return None

    def __point_datetime__(self, i):
        """When point *i* is from, as text, or None: here, when it was added."""
        added = self.snap.points[i].get("added") if self.snap.points else None
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(added)) if added else None

    def __point_link__(self, i):
        """The point point *i* is drawn joined to -- the one it grew from, in a tree of them -- as an index, or None: here, the one its "link", a key, names.

        The engine lays linked points out near each other (`layout.LINK_PULL`).
        """
        point = self.snap.points[i] if self.snap.points else {}
        if not point.get("link"):
            return None
        if self._keyed_[0] is not self.snap:
            self._keyed_ = (self.snap, {p.get("key") or p.get("path"): n for n, p in enumerate(self.snap.points)})
        return self._keyed_[1].get(point["link"])

    def __point_tooltip__(self, i):
        """The tooltip of point *i*: its label, both lines, as the settings show them -- in full, where the label is cut short."""
        sub = self.sublabel(i, full=True)
        return f"{self.__point_label__(i)}\n{sub}" if sub else self.__point_label__(i)


    def __animating__(self):
        """What of the specialization's layers asks to be redrawn: anything with an `animating()` that says so."""
        return []

    def __before_quit__(self):
        """As the window is closed: whether the specialization has work to do first -- begun as a job the window waits on
        (`run_loading`), its bar shown, hyp gone once it is done or Esc stops it, or once closed again. Its job may put
        `quitting` back to False, to stay open: to say what stopped it. Here, none."""
        return False

    def __idle__(self, now):
        """Each pass of the loop, the specialization's own: for what it does now and then -- polling, say -- not drawing."""

    def __draw_layer__(self, layer, now):
        """Draw the specialization's layer *layer*: here, there are none."""

    def __layer_covers__(self, layer, pos):
        """Whether *layer* -- not the disk -- has something at screen *pos*: here, none does."""
        return False

    def __layer_event__(self, layer, ev, now):
        """Handle *ev*, which is *layer*'s -- the frontmost at the mouse, not the disk; whether it was handled."""
        return False

    def layer_at(self, pos):
        """The frontmost layer with something at *pos*: the disk, inside its circle or where no other layer is."""
        for layer in reversed(self.layers):
            if layer == "disk":
                if abs(self.to_disk(pos)) < 1:
                    return "disk"
            elif self.__layer_covers__(layer, pos):
                return layer
        return "disk"

    def bring_to_front(self, layer):
        self.layers.remove(layer)
        self.layers.append(layer)

    def send_to_back(self, layer):
        self.layers.remove(layer)
        self.layers.insert(0, layer)

    def rotate_layers(self):
        """The back layer to the front: Tab."""
        self.layers.append(self.layers.pop(0))

    def _layers_items_(self):
        """The layers menu: front first, each with what can be done with it."""
        items = []
        for layer in reversed(self.layers):
            if layer != self.layers[-1]:
                items.append((f"{layer}: bring to front", ("front", layer)))
            if layer != self.layers[0]:
                items.append((f"{layer}: send to back", ("back", layer)))
        return items

    def _arrange_(self, pick):
        how, layer = pick
        (self.bring_to_front if how == "front" else self.send_to_back)(layer)

    def open_popup(self, items, on_select, pos, empty="none", **kw):
        """Open a menu of *items* on the disk at *pos* -- as a Dropdown takes them, *kw* too -- calling *on_select* with the one picked.

        It opens over the windows open now and under any opened after it, so
        that a pinned list stands over the window it was asked from and under
        what is picked from it.
        """
        self.popup = Dropdown("", items, on_select, empty=empty, **kw)
        self.popup.button = pygame.Rect(pos[0], pos[1], 0, 0)
        self.popup.open = True
        self.popup_under = list(self.viewers)

    def _over_popup_(self):
        """The windows opened after the menu on the disk, which are drawn over it; empty where there is no menu."""
        if self.popup is None:
            return []
        return [v for v in self.viewers if not any(v is u for u in self.popup_under)]

    def _under_window_(self, ev):
        """Whether *ev* is a click where a window drawn over the menu covers it: the window's, since it is the one in view there."""
        if not self._over_popup_():
            return False
        pos = getattr(ev, "pos", None)
        if pos is None and ev.type != pygame.KEYDOWN:
            pos = mouse_pos()  # a wheel carries none: where the mouse is, is where it turns
        return bool(pos is not None and self.viewers[-1].rect.collidepoint(pos))

    def push_viewer(self, viewer):
        """Open *viewer* over the ones open: inset so that they show around it, and below the header of the top one."""
        viewer.inset = 28 * len(self.viewers)
        viewer.over = self.viewers[-1] if self.viewers else None
        self.viewers.append(viewer)

    def run_async(self, fn, then, failed=None):
        """Call *fn* on a thread of its own, then *then* with its result on the UI's.

        For reads a viewer waits on -- they must not queue behind the engine's
        jobs -- and for errors to reach the status line rather than the void.
        With *failed*, the error's line is also handed to it, on the UI's
        thread: for a window that would otherwise show "reading …" forever.
        """

        def run():
            try:
                result = fn()
            except Exception as e:  # shown in the status line
                line = _failed_(e)
                self.worker.events.put(("error", line))
                if failed is not None:
                    self.worker.events.put(("call", lambda: failed(line)))
            else:
                self.worker.events.put(("call", lambda: then(result)))
            finally:
                self.worker.events.put(("read", None))

        self.reading += 1
        self.error = None  # the last error was the last thing asked's: this is another
        threading.Thread(target=run, daemon=True).start()

    def __init__(self, engine, worker, args=None):
        self.args = args
        self.engine = engine
        self.worker = worker
        self.view = View()
        self.snap = None
        self.tween = None  # (from positions, to positions, start time)
        self.status = "starting"
        self.status_since = time.monotonic()  # when the status last changed: when the job's stage began
        self.progress = None  # (done, total) of the job's stage, total None where not yet known; None for no counts
        self.interrupting = False  # Esc was pressed, and the job has not stopped yet
        self.error = None
        self.error_at = 0.0
        self.job_error = None  # the last engine job's to fail: with nothing on the disk, it is why, and does not fade
        self.reading = 0  # run_async reads under way: with the worker's jobs, what the spinner shows
        self.foreground = 0  # run_loading reads under way: the window waits on them, as on an engine job
        self.foreground_cancels = 0  # how many times Esc interrupted them: a read begun before the last is interrupted
        self.box = None
        self._held_ = set()  # the keys down, as KEYDOWN and KEYUP say: what tells a held key's repeat
        self.viewers = []  # open text windows, the last on top
        self.highlighted = ()  # points ringed, as another window -- the dashboard -- points at them
        self.highlighted_said = None  # what is said beside the one point ringed; None: its label
        self.side_windows = []  # `SideWindow`s, open or not: viewers in windows of their own
        self.hover = None
        self.arrows = {}  # (snapshot, point) -> its arrows decoded, or None while they are being decoded: Shift over a point
        self._links_ = (None, [])  # (snapshot, [(point, the one it is joined to)]): `__point_link__`, asked once a snapshot
        self._keyed_ = (None, {})  # (snapshot, {key: point}): what a "link" names
        self.selected = set()  # the points selected, by `_point_key_`: kept as they are read again
        self.marquee = None  # (from, to, the point it began on): the rectangle being dragged to select points
        self.press = None  # where the left button went down, while it is down
        self.last_off_disk = None  # (pos, time) of the last left click off the disk: half a double click
        self.dragging = False
        self.last = None
        self.labels = {}
        self.settings = {"datetimes": True, "line numbers": False, "title colors": True}
        self.settings_menu = Dropdown("settings", self._settings_items_, self._toggle_setting_)
        self.layers_menu = Dropdown("layers", self._layers_items_, self._arrange_)
        self.points_menu = Dropdown("points", self._points_items_, self.go_to, empty="no points",
                                    on_context=lambda i, pos: self.__context_point__(i, pos), search=self._search_points_,
                                    styles=lambda: self.__points_styles__())
        self._points_ = (None, None, None, [])  # (snapshot, settings, reshown, [(text, point)]): every shown point's, as the points menu last listed them
        self._found_ = (None, None, [])  # (that list, the words searched for, items): what its search last found
        self._reshown_ = 0  # bumped as what `__point_shown__` says changes: `shown()` asks it again
        self.quitting = False  # closed, its last work under way (`__before_quit__`): gone once it is done
        self.popup = None  # a menu opened on the disk, at the mouse: see open_popup
        self.popup_under = []  # the windows open when it opened, drawn under it: any other is drawn over it
        self.reload_button = Button("reload", self.reload)
        self.reembed_button = Button("re-embed", self.reembed)
        # A specialization's own controls in the top bar, right to left from the points menu: see draw_chrome.
        self.controls = []
        self.left_controls = []  # as controls are, on the top bar's left, after the layers menu
        # Back to front. A specialization adds layers of its own: see __draw_layer__.
        self.layers = ["disk"]
        self.grid = _grid_()

        # On macOS the click that makes the window active is dropped unless SDL passes it through: an x clicked from
        # another app took two clicks.
        os.environ.setdefault("SDL_MOUSE_FOCUS_CLICKTHROUGH", "1")
        pygame.init()
        pygame.display.set_caption(self.title)
        self.screen = pygame.display.set_mode((1100, 1000), pygame.RESIZABLE)
        # A key held repeats -- Backspace, Delete, the arrows -- as it does everywhere else: pygame's default is once a press.
        pygame.key.set_repeat(KEY_REPEAT_DELAY_MS, KEY_REPEAT_MS)
        try:
            pygame.scrap.init()
        except Exception:
            pass
        pygame.key.stop_text_input()
        self._typing_ = False  # text input on, as `_sync_text_input_` last set it
        self.font = Font("helveticaneue,helvetica,arial", 15)
        self.small = Font("helveticaneue,helvetica,arial", 12)
        self.tiny = Font("helveticaneue,helvetica,arial", 10)
        self.mono = Font("menlo,monaco,couriernew", 13)
        self.clock = pygame.time.Clock()

    # -- geometry -----------------------------------------------------------

    def frame(self):
        w, h = self.screen.get_size()
        return w / 2, (h - 24) / 2, 0.47 * min(w, h - 24)

    def to_screen(self, z):
        cx, cy, R = self.frame()
        return cx + R * z.real, cy - R * z.imag

    def to_disk(self, pos):
        cx, cy, R = self.frame()
        return complex((pos[0] - cx) / R, -(pos[1] - cy) / R)

    def view_point(self, pos, limit):
        """Screen pixel -> view coordinates (before the zoom), clamped inside limit."""
        z = self.to_disk(pos)
        if abs(z) > limit:
            z = z / abs(z) * limit
        return complex(P.unzoom(np.array(z), self.view.k))

    def positions(self, now):
        if self.tween is None:
            return self.snap.positions
        a, b, t0 = self.tween
        s = min(1.0, (now - t0) / RELAYOUT_SECONDS)
        if s >= 1.0:
            self.tween = None
            return b
        return P.geodesic(a, b, ease(s))

    def display(self, data, M):
        return P.zoom(M(data), self.view.k)

    # -- events ---------------------------------------------------------------

    def on_snapshot(self, snap, focus, now):
        start = self._starts_(snap, now) if self.snap is not None and len(self.snap.positions) else None
        if start is not None:
            self.tween = (start, snap.positions, now)
        else:
            # First layout -- or another corpus: open on its center.
            self.view.M, self.view.anim, self.tween = P.Mobius(), None, None
        self.snap, self.arrows = snap, {}
        self.selected &= {self._point_key_(i) for i in range(len(snap.points or ()))}  # one no longer shown is no longer selected
        if focus is not None:
            M = self.view.isometry(now)
            self.view.center_on(M(snap.positions[focus]), now)
        self.__snapshot_arrived__()

    def _starts_(self, snap, now):
        """Where *snap*'s points slide from: each from where the disk shows it now; None for none to slide -- another corpus.

        Points are matched by key, where every point shown has one: a point
        gone is dropped, without the rest being reset, and a new one slides
        from where the point its "link" names was -- a conversation's new
        turn from the one before it -- or else appears where it is. Without
        keys, the first points shown are the first given, and fewer points
        are another corpus.
        """
        old, before = self.positions(now), self.snap.points or ()
        start = np.array(snap.positions, dtype=complex)
        keys = [p.get("key") for p in before]
        if not keys or None in keys:
            if len(old) > len(start):
                return None
            start[: len(old)] = old
            return start
        at = dict(zip(keys, old))
        if not any(p.get("key") in at for p in snap.points):
            return None
        for k, p in enumerate(snap.points):
            was = at.get(p.get("key"), at.get(p.get("link")))
            if was is not None:
                start[k] = was
        return start

    def reload(self):
        """Read the corpus's source again, re-embed what changed, lay it all out afresh, and redraw it."""
        engine = self.engine

        def job(progress):
            engine.reload(progress)
            self.worker.events.put(("snapshot", (engine.snapshot(), None)))
            progress("reloaded")

        self.__reload__()
        self.worker.submit(job)

    def reembed(self):
        """Embed the whole corpus afresh, from its source, lay it out anew, and redraw it: what reload does, for every point, not only the changed."""
        engine = self.engine

        def job(progress):
            engine.reembed(progress)
            self.worker.events.put(("snapshot", (engine.snapshot(), None)))
            progress("re-embedded")

        self.__reload__()
        self.worker.submit(job)

    def submit(self, text):
        engine = self.engine

        def job(progress):
            i = engine.add(text, progress)
            self.worker.events.put(("snapshot", (engine.snapshot(), i)))
            progress(f"added: {engine.store.points[i]['summary']}")

        self.worker.submit(job)

    def run_loading(self, fn, then, failed=None, title="loading …"):
        """Call *fn*(progress) on a thread of its own, the window waiting on it as on an engine job -- the veil, *title* and
        a bar in the middle (`draw_loading`), Esc to interrupt -- then *then* with its result on the UI's thread.

        For a read the user asked for and waits on before anything can be shown: a listing over ssh, a datablock
        instantiated, a page of a table or a gallery. *progress*(msg, done=None, total=None) is the worker's: it says what
        is done, with counts for a bar, and raises `Interrupted` once Esc is pressed, so *fn* stops where it reports.
        *failed* gets the line of an error, as `run_async`'s does; an interrupted read calls neither.
        """
        cancels = self.foreground_cancels

        def progress(msg, done=None, total=None):
            if self.foreground_cancels != cancels:
                raise Interrupted(msg)
            self.worker.status(msg, done, total)

        def run():
            try:
                progress(title)
                result = fn(progress)
            except Interrupted:
                self.worker.events.put(("interrupted", None))
            except Exception as e:  # shown in the status line
                line = _failed_(e)
                self.worker.events.put(("error", line))
                if failed is not None:
                    self.worker.events.put(("call", lambda: failed(line)))
            else:
                self.worker.events.put(("call", lambda: then(result)))
            finally:
                self.worker.events.put(("foreground", None))

        self.foreground += 1
        self.error = None
        threading.Thread(target=run, daemon=True).start()

    def interrupt(self):
        """Stop the engine's job at its next report, and drop those queued -- and a read the window waits on: Esc, while one loads."""
        self.worker.cancel()
        self.foreground_cancels += 1
        self.interrupting = True

    def handle(self, ev, now):
        if self.loading():
            # Everything waits on the job; Esc stops it.
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                self.interrupt()
            else:
                any(c.handle(ev) for c in self.controls if getattr(c, "while_loading", False))
            return
        if ev.type == pygame.DROPFILE:
            self.__drop_file__(ev.file)
            return
        if any(c.handle(ev) for c in [*self.controls, *self.left_controls] if c.visible()) and not self.viewers:
            return
        if self._copy_equivalent_(ev):
            return
        if self.settings_menu.handle(ev) or (not self.viewers and (self.reload_button.handle(ev) or self.reembed_button.handle(ev)
                                                                   or self.points_menu.handle(ev))):
            return
        if len(self.layers) > 1 and not self.viewers and self.layers_menu.handle(ev):
            return
        if self.popup is not None and (ev.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL, pygame.KEYDOWN)
                                       or ev.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP) and getattr(self.popup, "vdrag", None) is not None) \
                and not self._under_window_(ev):
            # The menu's, whatever it is: a click picks an item or, elsewhere, only closes it -- unless it is
            # pinned, which a click off it leaves open, for whatever it is over to handle.
            pinned = getattr(self.popup, "pinned", False)  # a popup need not be a Dropdown: docs' TilePicker is not
            taken = self.popup.handle(ev)
            if not self.popup.open:
                self.popup = None
            if taken or not pinned:
                return
        if self.viewers:
            if ev.type in (pygame.KEYDOWN, pygame.MOUSEWHEEL, pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP) and self.viewers[-1].handle(ev) == "close":
                self.viewers.pop()
            return
        if len(self.layers) > 1:
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_TAB and self.box is None:
                self.rotate_layers()
                return
            pos = getattr(ev, "pos", None) or mouse_pos()
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                # A button going down ends any press before it: one whose release never came -- let go outside
                # the window -- held every click after it for the disk, an x's among them, till a second came.
                self.press, self.dragging = None, False
            layer = self.layer_at(pos) if self.press is None else "disk"  # a drag of the disk stays the disk's
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3):
                self.bring_to_front(layer)  # a click on a layer, wherever it shows, brings it to the front
            if layer != "disk" and self.__layer_event__(layer, ev, now):
                return
            if self.__layer_event__(None, ev, now):  # a layer's drag, or its keys: wherever the mouse is
                return
        if self.box is not None and ev.type in (pygame.TEXTINPUT, pygame.KEYDOWN):
            action = self.box.handle(ev)
            if action == "submit" and self.box.text.strip():
                self.__submit_text__(self.box.text)
            if action in ("submit", "cancel"):
                self.box = None
            return
        if self.box is None and self._select_event_(ev, now):
            return
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.box is not None:
                self.box = None
                return
            if abs(self.to_disk(ev.pos)) < 1:
                self.press = ev.pos
                self.dragging = False
            elif self.double_click_off_disk(ev.pos, now):
                self.reset_view(now)
        elif ev.type == pygame.MOUSEMOTION and self.press is not None:
            if not self.dragging:
                dx, dy = ev.pos[0] - self.press[0], ev.pos[1] - self.press[1]
                if dx * dx + dy * dy < DRAG_PX**2:
                    return
                self.dragging = True
                self.last = self.press
                self.view.M = self.view.isometry(now)  # a drag interrupts a slide
                self.view.anim = None
            self.view.drag(self.view_point(self.last, DRAG_RADIUS), self.view_point(ev.pos, DRAG_RADIUS))
            self.last = ev.pos
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.press is not None:
            if not self.dragging:
                if self.hover is not None:
                    self.__click_point__(self.hover, now)
                else:
                    z = self.to_disk(self.press)
                    self.view.center_on(complex(P.unzoom(np.array(z), self.view.k)), now)
            self.press = None
            self.dragging = False
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3:
            if self.box is not None:
                self.box = None
            if self.hover is not None:
                self.__context_point__(self.hover, ev.pos)
            else:
                self.__context_empty__(ev.pos)
        elif ev.type == pygame.MOUSEWHEEL:
            self.view.zoom_by(ZOOM_STEP ** getattr(ev, "precise_y", ev.y))
        elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_HOME:
            self.reset_view(now)

    def reset_view(self, now):
        """Back to the original view: zoom 1, the corpus center sliding back to the middle."""
        self.view.k = 1.0
        self.view.center_on(self.view.isometry(now)(0j), now)

    def _point_key_(self, i):
        """What point *i* is selected by: its key, or its index where it has none."""
        key = self.snap.points[i].get("key")
        return i if key is None else key

    def selection(self):
        """The points selected, as indices."""
        if not self.selected or self.snap is None:
            return []
        return [i for i in range(len(self.snap.points)) if self._point_key_(i) in self.selected]

    def _clear_selection_(self):
        self.selected = set()

    def _select_event_(self, ev, now):
        """Whether *ev* was for selecting points: a Ctrl or Cmd click, a Shift drag, a right click on what is selected --
        or, clearing it, on empty space -- or Esc."""
        if self.snap is None or self.__selection_items__([]) is None:
            self.marquee = None
            return False
        left = getattr(ev, "button", None) == 1
        if ev.type == pygame.MOUSEBUTTONDOWN and left:
            self.marquee, mods = None, pygame.key.get_mods()
            if mods & pygame.KMOD_SHIFT:
                self.press, self.marquee = None, (ev.pos, ev.pos, self.hover)
            elif mods & (pygame.KMOD_CTRL | pygame.KMOD_META):
                self.press = None
                self._toggle_selected_(self.hover)
            else:
                return False
            return True
        if self.marquee is not None and ev.type == pygame.MOUSEMOTION:
            self.marquee = (self.marquee[0], ev.pos, self.marquee[2])
            return True
        if self.marquee is not None and ev.type == pygame.MOUSEBUTTONUP and left:
            (x0, y0), _, began = self.marquee
            (x1, y1), self.marquee = ev.pos, None
            if (x1 - x0) ** 2 + (y1 - y0) ** 2 < DRAG_PX**2:
                self._toggle_selected_(began)  # a click, not a drag
            elif len(self.snap.positions):
                sx, sy = self.to_screen(self.display(self.positions(now), self.view.isometry(now)))
                inside = (sx >= min(x0, x1)) & (sx <= max(x0, x1)) & (sy >= min(y0, y1)) & (sy <= max(y0, y1))
                self.selected |= {self._point_key_(int(i)) for i in np.flatnonzero(inside)}
            return True
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE and (self.selected or self.marquee):
            self.marquee = None
            self._clear_selection_()
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3:
            picked = self.selection()
            if picked and self.hover is None:
                self._clear_selection_()  # a right click on empty space: what Esc does
                return True
            if len(picked) >= 2 and self.hover in picked:
                # Asked again at every draw: what it says may still be being read.
                self.open_popup(lambda: [*self.__selection_items__(picked), ("select none   Esc", self._clear_selection_)],
                                lambda do: do(), ev.pos)
                return True
        return False

    def _toggle_selected_(self, i):
        """Select point *i*, or no longer; nothing for None."""
        if i is not None:
            self.selected ^= {self._point_key_(i)}

    def double_click_off_disk(self, pos, now):
        """Whether a left click at *pos*, off the disk, is the second of a double click there."""
        double, self.last_off_disk = _double_click_(self.last_off_disk, pos, now)
        return double

    def drain(self, now):
        """Handle what the worker and async reads sent; whether there was any."""
        got = False
        while True:
            try:
                kind, payload = self.worker.events.get_nowait()
            except queue.Empty:
                return got
            got = True
            if kind == "status":
                msg, done, total = payload
                if msg != self.status:
                    self.status_since = now
                self.status, self.progress, self.error = msg, None if done is None else (done, total), None
            elif kind == "interrupted":
                self.status, self.status_since, self.progress = "interrupted", now, None
            elif kind == "error":
                self.error, self.error_at = payload, now
            elif kind == "failed":
                self.job_error = payload
            elif kind == "snapshot":
                self.on_snapshot(*payload, now)
            elif kind == "call":
                payload()
            elif kind == "finished":
                self.worker.pending -= 1
                if not self.worker.pending and not self.foreground:
                    self.progress, self.interrupting = None, False
            elif kind == "read":
                self.reading -= 1
            elif kind == "foreground":
                self.foreground -= 1
                if not self.foreground and not self.worker.pending:
                    self.progress, self.interrupting = None, False

    # -- drawing --------------------------------------------------------------

    def label(self, i, text, sub=None):
        """Point *i*'s label: *text* -- a line each, cut short -- and below it, dimmer, *sub*, its `sublabel`."""
        key = (i, text, sub)
        if key not in self.labels:
            lines = [self.small.render(t if len(t) <= self.LABEL_CHARS else t[: self.LABEL_CHARS - 1] + "…", True, LABEL)
                     for t in text.split("\n")]
            for line in sub.split("\n") if sub else ():
                line = line if len(line) <= SUBLABEL_CHARS else line[: SUBLABEL_CHARS - 1] + "…"
                lines.append(self.tiny.render(line, True, STATUS))
            img = pygame.Surface((max(l.get_width() for l in lines), sum(l.get_height() for l in lines)), pygame.SRCALPHA)
            y = 0
            for line in lines:
                img.blit(line, (0, y))
                y += line.get_height()
            self.labels[key] = img
        return self.labels[key]

    def sublabel(self, i, full=False):
        """What is drawn under point *i*'s label: its tag, its description, then its name, `v<version>` and datetime, each as the settings say; None for none.

        The tag is a line of its own; the rest follows it on that line where
        both fit in SUBLABEL_CHARS, else on the next -- a long tag leaves the
        datetime a line of its own. A long name is cut short, so that the rest
        stays readable, unless *full*. The description goes below the tag, on
        lines of its own, the rest after it: its first line only, unless *full*.
        """
        tag = self.__point_tag__(i) if self.settings.get("tags") else None
        description = self.__point_description__(i) if self.settings.get("descriptions") else None
        if description and not full:
            description = description.strip().split("\n")[0]
        name = self.__point_name__(i) if self.settings.get("names") else None
        if name and len(name) > 30 and not full:
            name = name[:29] + "…"  # so that a long one leaves the rest readable
        version = self.__point_version__(i) if self.settings.get("versions") else None
        parts = [name, f"v{version}" if version else None, self.__point_datetime__(i) if self.settings.get("datetimes") else None]
        rest = " · ".join(p for p in parts if p)
        doc = self.__point_doc__(i) if full else None  # the tooltip's alone: a label has no room for it
        if doc:
            return "\n".join(t for t in (tag, description, doc, rest) if t)
        if description:
            return "\n".join(t for t in (tag, description, rest) if t)
        if not tag:
            return rest or None
        if not rest:
            return tag
        return f"{tag} · {rest}" if len(tag) + 3 + len(rest) <= SUBLABEL_CHARS else f"{tag}\n{rest}"

    def links(self):
        """Every point's link to the one it grew from, `(i, j)`, as `__point_link__` says: asked once a snapshot."""
        if self._links_[0] is not self.snap:
            n = len(self.snap.positions)
            self._links_ = (self.snap, [(i, j) for i in range(n) if (j := self.__point_link__(i)) is not None and 0 <= j < n])
        return self._links_[1]

    def point_color(self, z):
        """A point's color, by where it lies on the disk -- *z*, in data coordinates: its angle the hue, its radius the saturation."""
        col = pygame.Color(0)
        col.hsva = (math.degrees(math.atan2(z.imag, z.real)) % 360, 45 + 40 * min(1.0, abs(z) * 1.5), 95, 100)
        return col

    def title_color(self, i):
        """For a window of point *i*: a function giving its title the point's color, while the settings say to; None otherwise."""
        snap = self.snap
        return lambda: (self.point_color(snap.positions[i]) if self.settings.get("title colors") and i < len(snap.positions)
                        else None)

    def _searching_(self):
        """Whether the points menu is open, its search typed into: not under a window, which the keys go to."""
        return self.points_menu.editing and not self.viewers

    def _points_texts_(self):
        """`(text, point)` of every point on the disk, its label and second line in full, alphabetically."""
        # The snapshot by identity: its own == compares its arrays, which a new one the same size makes ambiguous.
        known = (self.snap, tuple(self.settings.items()), self._reshown_)
        if self._points_[0] is not self.snap or self._points_[1:3] != known[1:]:
            def text(i):
                sub = self.sublabel(i, full=True)
                sub = sub.replace("\n", " · ") if sub else sub  # one line, in a menu
                label = str(self.__point_label__(i)).replace("\n", " · ")  # one line, in a menu
                return f"{label}  ·  {sub}" if sub else label

            on = self.shown()
            self._points_ = (*known, sorted(((text(i), i) for i in range(len(self.snap.positions)) if on[i]), key=lambda t: t[0].lower()))
        return self._points_[3]

    def shown(self):
        """`[bool]`, a point each: whether it is on the disk (`__point_shown__`) -- asked again only for new points or after `reshow()`."""
        n = len(self.snap.positions) if self.snap is not None else 0
        key = (self.snap, self._reshown_)
        was = getattr(self, "_shown_", ((None, None), None))[0]
        if was[0] is not self.snap or was[1] != self._reshown_:  # the snapshot by identity, as in `_points_texts_`
            self._shown_ = (key, np.array([bool(self.__point_shown__(i)) for i in range(n)], dtype=bool))
        return self._shown_[1]

    def reshow(self):
        """What `__point_shown__` says has changed: the disk, its links and the points menu, drawn anew by it."""
        self._reshown_ += 1
        if self.hover is not None and not self.shown()[self.hover]:
            self.hover = None

    def _points_items_(self, words=()):
        """The points whose text holds every one of *words*, in any case, alphabetically: at most POINTS_MENU_LIMIT of them."""
        if self.snap is None:
            return []
        texts = self._points_texts_()
        if self._found_[0] is not texts or self._found_[1] != (words, POINTS_MENU_LIMIT):
            found = [(t, i) for t, i in texts if all(w in t.lower() for w in words)] if words else texts
            items = [(t if len(t) <= POINTS_MENU_CHARS else t[: POINTS_MENU_CHARS - 1] + "…", i) for t, i in found[:POINTS_MENU_LIMIT]]
            if len(found) > POINTS_MENU_LIMIT:
                items.append((f"… and {len(found) - POINTS_MENU_LIMIT:,} more, not listed", None))
            self._found_ = (texts, (words, POINTS_MENU_LIMIT), items)
        return self._found_[2]

    def _search_points_(self, text):
        """The points menu's search: the points holding every word of *text*."""
        return self._points_items_(tuple(text.lower().split()))

    def go_to(self, i, now=None):
        """Slide point *i* to the center of the disk, however far it is; a pick of the points menu."""
        if i is None or self.snap is None or not 0 <= i < len(self.snap.positions):
            return
        now = time.monotonic() if now is None else now
        self.view.center_on(self.view.isometry(now)(self.positions(now)[i]), now, exact=True)

    def _settings_items_(self):
        return [(f"[{'x' if on else ' '}]  {name}", name) for name, on in self.settings.items()]

    def _toggle_setting_(self, name):
        self.settings[name] = not self.settings[name]
        self.__setting_changed__(name)

    def arrowhead(self, line, M, color, at=ARROW_HEAD_AT, size=ARROW_HEAD_PX):
        """An arrowhead on *line* -- points along a geodesic, in data coordinates -- a fraction *at* of the way along it,
        pointing the way it runs: what grew from what. None where the line is drawn too short to hold it."""
        xs, ys = self.to_screen(self.display(line, M))
        pts = np.column_stack([xs, ys])
        lengths = np.hypot(*np.diff(pts, axis=0).T)
        total = float(lengths.sum())
        if total < 3 * size:
            return
        k = min(int(np.searchsorted(np.cumsum(lengths), at * total)), len(lengths) - 1)
        tip, back = pts[k + 1], pts[k]
        d = tip - back
        n = float(np.hypot(*d))
        if n == 0:
            return
        u = d / n
        v = np.array([-u[1], u[0]])
        base = tip - u * size
        pygame.draw.polygon(self.screen, color, [tuple(tip), tuple(base + v * size * 0.55), tuple(base - v * size * 0.55)])

    def polyline(self, data, M, color, width=1):
        pts = np.asarray(self.to_screen(self.display(data, M))).T
        if len(pts) > 1:
            pygame.draw.aalines(self.screen, color, False, pts) if width == 1 else pygame.draw.lines(self.screen, color, False, pts, width)

    def draw(self, now):
        surf = self.screen
        surf.fill(BG)
        # The layers, back to front: the disk, and a specialization's own --
        # the disk see-through over any behind it.
        for layer in self.layers:
            if layer == "disk":
                self.draw_disk(now, see_through=layer != self.layers[0])
            else:
                self.__draw_layer__(layer, now)
        self.draw_chrome(now)

    def draw_disk(self, now, see_through=False):
        """The disk, its points and their labels: opaque, or see-through over the layers behind it."""
        surf = self.screen
        cx, cy, R = self.frame()
        if see_through:
            veil = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
            pygame.draw.circle(veil, (*DISK, DISK_SEE_THROUGH), (cx, cy), R)
            surf.blit(veil, (0, 0))
        else:
            pygame.draw.circle(surf, DISK, (cx, cy), R)
        M = self.view.isometry(now)
        for line in self.grid:
            self.polyline(line, M, GRID)
        pygame.draw.circle(surf, RIM, (cx, cy), R, 2)

        self.hover = None
        if self.snap is not None and len(self.snap.positions):
            data = self.positions(now)
            z = self.display(data, M)
            sx, sy = self.to_screen(z)
            r2 = np.abs(z) ** 2

            mx, my = mouse_pos()
            if self.box is None and not self.viewers and self.popup is None and self.marquee is None and self.layer_at((mx, my)) == "disk":
                d2 = (sx - mx) ** 2 + (sy - my) ** 2
                i = int(np.argmin(d2))
                if d2[i] <= HOVER_PX**2:
                    self.hover = i

            t = np.linspace(0, 1, 40)
            on = self.shown()
            for i, j in self.links():
                if not (on[i] and on[j]):
                    continue
                line = P.geodesic(data[j], data[i], t)  # from the point it grew from, to it
                self.polyline(line, M, LINK)
                self.arrowhead(line, M, LINK)

            if self.hover is not None:
                for j in self.snap.neighbors[self.hover]:
                    if on[j]:
                        self.polyline(P.geodesic(data[self.hover], data[j], t), M, EDGE)

            # Far points first, so the near ones draw over them; size follows
            # the conformal factor, so distance reads as shrinkage.
            emphasis = self.__points_emphasis__()
            for i in np.argsort(-r2):
                if not on[i]:
                    continue
                col = self.point_color(data[i])
                style = emphasis.get(i)
                if style == "faint":
                    col = tuple(int(b + 0.55 * (c - b)) for c, b in zip(col, DISK))  # elsewhere: recedes
                if self.highlighted:
                    col = tuple(int(b + 0.3 * (c - b)) for c, b in zip(col, DISK))  # the rest recede
                rad = 1.5 + 6.0 * (1.0 - r2[i])
                shape = self.__point_shape__(i)
                width = 2 if style == "faint" and rad > 3 else 0  # faint: an outline, hollow
                if shape == "square":
                    side = rad * 1.7
                    pygame.draw.rect(surf, col, pygame.Rect(sx[i] - side / 2, sy[i] - side / 2, side, side), width)
                elif shape == "diamond":
                    d = rad * 1.35
                    pygame.draw.polygon(surf, col, [(sx[i], sy[i] - d), (sx[i] + d, sy[i]), (sx[i], sy[i] + d), (sx[i] - d, sy[i])],
                                        width)
                else:
                    pygame.draw.circle(surf, col, (sx[i], sy[i]), rad, width)
                if style == "bright":
                    pygame.draw.circle(surf, BRIGHT_RING, (sx[i], sy[i]), rad * 1.35 + 4, 2)  # in hand: ringed
                if i == self.hover:
                    pygame.draw.circle(surf, EDGE, (sx[i], sy[i]), rad + 3, 2)
            for i in self.highlighted:
                if i < len(sx):
                    rad = max(4, 1.5 + 6.0 * (1.0 - r2[i]))
                    pygame.draw.circle(surf, self.point_color(data[i]), (sx[i], sy[i]), rad)
                    pygame.draw.circle(surf, EDGE, (sx[i], sy[i]), rad + 5, 3)

            for i in self.selection():
                pygame.draw.circle(surf, SELECTED, (sx[i], sy[i]), max(4, 1.5 + 6.0 * (1.0 - r2[i])) + 4, 2)

            placed = []
            if len(self.highlighted) == 1 and self.highlighted[0] < len(sx):  # the one pointed at is named, wherever it is
                i = self.highlighted[0]
                self.tooltip(self.highlighted_said or self.__point_label__(i), (sx[i], sy[i]))
            for i in () if self.highlighted else [k for k in np.argsort(r2) if on[k]][:MAX_LABELS]:
                if r2[i] > LABEL_RADIUS**2:
                    break
                img = self.label(i, self.__point_label__(i), self.sublabel(i))
                rect = img.get_rect(midleft=(sx[i] + 8, sy[i]))
                if rect.collidelist(placed) < 0:
                    img.set_alpha(int(255 * (1.0 - r2[i] / LABEL_RADIUS**2) ** 0.5))
                    surf.blit(img, rect)
                    placed.append(rect.inflate(6, 2))

            if self.hover is not None:
                if pygame.key.get_mods() & pygame.KMOD_SHIFT and not self.selected:  # with some selected, Shift is to select more
                    self.draw_arrows(self.hover, data, M)
                self.tooltip(self.__point_tooltip__(self.hover), (mx, my))
            if self.marquee is not None:
                (x0, y0), (x1, y1), _ = self.marquee
                pygame.draw.rect(surf, SELECTED, (min(x0, x1), min(y0, y1), abs(x1 - x0) + 1, abs(y1 - y0) + 1), 1)

    def draw_arrows(self, i, data, M):
        """Point *i*'s arrows to its neighbors, each labeled along its arc with what its direction means, and beneath, what that rests on: `Engine.arrow_notes`.

        The first Shift over a point asks for them in the background -- each
        direction read where else it runs in the corpus, then named by Claude,
        every arrow not named before in one question -- and "…" stands in until
        they come. Each is kept, so a point is read once. A reading that
        failed says why, in place of the lines, and is tried again after
        ARROW_RETRY_S.
        """
        from . import claude

        snap, key, now = self.snap, (id(self.snap), i), time.monotonic()
        got = self.arrows.get(key, ())
        if key not in self.arrows or (isinstance(got, tuple) and got and now - got[1] > ARROW_RETRY_S):
            self.arrows[key] = None
            js = [int(j) for j in snap.neighbors[i]]

            def read():
                try:
                    return self.engine.arrow_notes(i, js, claude.ask, self.worker.status)
                except Exception as e:
                    said = str(e) if isinstance(e, claude.Failed) else f"{type(e).__name__}: {e}"
                    self.worker.events.put(("call", lambda: self.arrows.__setitem__(key, (said, time.monotonic()))))
                    raise

            self.run_async(read, lambda notes: self.arrows.__setitem__(key, notes) if key in self.arrows else None)
        got = self.arrows[key]
        failed = isinstance(got, tuple)
        placed = []
        for n, j in enumerate(snap.neighbors[i]):
            z = self.display(P.geodesic(data[i], data[j], np.array([ARROW_AT])), M)
            x, y = (float(c[0]) for c in self.to_screen(z))
            if got is None or failed:
                rows = [("…", STATUS)] if got is None else [(f"no reading: {got[0]}", ARROW_AWAY)]
            else:
                rows = [(got[n]["line"], TIP_FG), (_arrow_evidence_(got[n]), STATUS)]
            imgs = [self.tiny.render(ln, True, color) for text, color in rows for ln in (wrap(self.tiny, text, ARROW_NOTE_PX)[:3] or [""])]
            w, h = max(img.get_width() for img in imgs), sum(img.get_height() for img in imgs)
            rect = pygame.Rect(int(x) + 6, int(y) + 6, w, h).inflate(10, 6)
            rect.clamp_ip(self.screen.get_rect())
            while rect.collidelist(placed) >= 0 and rect.bottom < self.screen.get_height():
                rect.y = placed[rect.collidelist(placed)].bottom + 2
            pygame.draw.rect(self.screen, TIP_BG, rect, border_radius=4)
            pygame.draw.rect(self.screen, EDGE, rect, 1, border_radius=4)
            ty = rect.y + 3
            for img in imgs:
                self.screen.blit(img, (rect.x + 5, ty))
                ty += img.get_height()
            placed.append(rect)
            if failed:
                break  # one box says it: the same for every arrow

    def draw_chrome(self, now):
        """What is over every layer: the text box, the top bar's menus, the text windows, the status line."""
        surf = self.screen
        if self.box is not None:
            self.box.draw(surf, self.font)
        w = surf.get_width()
        sx = w - self.small.size("settings")[0] - 30
        self.settings_menu.draw_button(surf, self.small, sx, 10, STATUS)
        # points, on the right with the rest: its list opens leftward from the window's edge.
        px = sx - self.points_menu.width(self.small) - 14
        self.points_menu.draw_button(surf, self.small, px, 10, STATUS)
        for control in self.controls:
            if control.visible():
                px -= control.width(self.small) + 14
                control.draw_button(surf, self.small, px, 10, STATUS)
        x = 14 + self.reload_button.draw_button(surf, self.small, 14, 10, STATUS) + 12
        x += self.reembed_button.draw_button(surf, self.small, x, 10, STATUS) + 12
        if len(self.layers) > 1:
            x += self.layers_menu.draw_button(surf, self.small, x, 10, STATUS) + 12
        for control in self.left_controls:
            if control.visible():
                x += control.draw_button(surf, self.small, x, 10, STATUS) + 12
        key, fn = self.__text_rendering__()
        over = self._over_popup_()
        for viewer in () if self.highlighted else self.viewers:  # out of the way of what is pointed at on the disk
            if viewer is not None and over and viewer is over[0]:
                self.popup.draw_list(surf, self.small)  # the menu those opened from it are drawn over
            if isinstance(viewer, TextViewer):  # a DiskViewer draws points, not text
                viewer.render(key, fn)
            viewer.draw(surf, self.font, self.mono, numbers=self.settings.get("line numbers"))
        self.settings_menu.draw_list(surf, self.small)
        if not self.viewers:
            self.points_menu.draw_list(surf, self.small)
            self.layers_menu.draw_list(surf, self.small)
            for control in self.controls:
                if control.visible():
                    control.draw_list(surf, self.small)
        if self.popup is not None and not self._over_popup_():
            self.popup.draw_list(surf, self.small)
        if self.loading():
            self.draw_loading(now)
        self.equivalent_line()
        self.statusline(now)
        pygame.display.flip()

    def tooltip(self, text, pos):
        """*text* in a box by *pos*: its first line as a label's, any after it smaller, as a label's second line.

        Each line is wrapped at TIP_WIDTH, or the window's width less a margin
        where that is narrower: a long description runs down, not across.
        """
        width = max(120, min(TIP_WIDTH, self.screen.get_width() - 60))
        first, *rest = text.split("\n")
        lines = [self.font.render(t, True, TIP_FG) for t in _wrap_(self.font, first, width)]
        lines += [self.small.render(t, True, (90, 90, 90)) for line in rest for t in _wrap_(self.small, line, width)]
        w, h = max(l.get_width() for l in lines), sum(l.get_height() for l in lines)
        rect = pygame.Rect(pos[0] + 14, pos[1] + 14, w, h).inflate(16, 10)
        rect.clamp_ip(self.screen.get_rect())
        pygame.draw.rect(self.screen, TIP_BG, rect, border_radius=4)
        y = rect.y + 5
        for line in lines:
            self.screen.blit(line, (rect.x + 8, y))
            y += line.get_height()

    def draw_loading(self, now):
        """While a job loads: a veil over all but the status line, and in the middle the job, its bar and the time it has taken and has left."""
        surf = self.screen
        w, h = surf.get_size()
        veil = pygame.Surface((w, max(0, h - 24)), pygame.SRCALPHA)
        veil.fill((*BG, LOADING_VEIL))
        surf.blit(veil, (0, 0))
        bw = max(120, min(460, w - 60))
        title = self.status
        while len(title) > 1 and self.font.size(title)[0] > bw:
            title = title[:-2] + "…"
        elapsed = now - self.status_since
        if self.progress is None:
            detail, frac = _duration_(elapsed), None
        else:
            done, total = self.progress
            if total is None:
                detail, frac = f"{done:,} found so far · {_duration_(elapsed)}", None
            else:
                frac = min(1.0, done / total) if total else 1.0
                detail = f"{done:,} of {total:,} · {frac:.0%} · {_duration_(elapsed)}"
                if 0 < done < total and elapsed >= 1:
                    detail += f" · about {_duration_(elapsed / done * (total - done))} left"
        hint = "interrupting…" if self.interrupting else "Esc: interrupt"
        lines = [self.font.render(title, True, LABEL), None, self.small.render(detail, True, STATUS),
                 self.small.render(hint, True, DIMMED)]
        heights = [l.get_height() if l is not None else 6 for l in lines]
        card = pygame.Rect(0, 0, bw + 32, sum(heights) + 8 * (len(lines) - 1) + 28)
        card.center = (w // 2, (h - 24) // 2)
        pygame.draw.rect(surf, DISK, card, border_radius=8)
        pygame.draw.rect(surf, RIM, card, 1, border_radius=8)
        x, y = card.x + 16, card.y + 14
        for line, lh in zip(lines, heights):
            if line is None:
                track = pygame.Rect(x, y, bw, lh)
                pygame.draw.rect(surf, GRID, track, border_radius=3)
                if frac is None:  # no total yet: a segment sliding to and fro
                    seg = bw // 4
                    s = 0.5 - 0.5 * math.cos(math.pi * ((now * 0.6) % 2))
                    pygame.draw.rect(surf, BAR, (x + int(s * (bw - seg)), y, seg, lh), border_radius=3)
                elif frac > 0:
                    pygame.draw.rect(surf, BAR, (x, y, max(lh, int(bw * frac)), lh), border_radius=3)
            else:
                surf.blit(line, (x, y))
            y += lh + 8

    def loading(self):
        """Whether an engine job -- reading a corpus's source, embedding it, laying it out -- is under way: the window waits on it."""
        return bool(self.worker.pending or self.foreground)

    def busy(self):
        """Whether data are being loaded or prepared: an engine job, or a read a viewer waits on."""
        return bool(self.worker.pending or self.reading or self.foreground)

    def spinner(self, center, now, radius=7, dots=10):
        """A wheel of *dots* at *center*, the brightest one going round once a second."""
        head = int(now * dots) % dots
        for j in range(dots):
            a = 0.2 + 0.8 * (1.0 - ((head - j) % dots) / dots)  # 1 at the head, fading behind it to 0.2
            color = tuple(int(b + (s - b) * a) for b, s in zip(BG, LABEL))
            angle = 2 * math.pi * j / dots - math.pi / 2
            pygame.draw.circle(self.screen, color, (center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle)), 2)

    def equivalent_line(self):
        """`__equivalent__`'s line, above the status line, in a strip of its own; a click on it copies it."""
        line = self.__equivalent__()
        self._equivalent_ = (line, pygame.Rect(0, 0, 0, 0))
        if not line:
            return
        w, h = self.screen.get_size()
        shown = line if self.mono.size(line + "    click: copy")[0] <= w - 20 else line[: max(10, (w - 20) // self.mono.size("m")[0] - 16)] + "…"
        img = self.mono.render(shown, True, LABEL)
        hint = self.small.render("click: copy", True, STATUS)
        strip = pygame.Rect(0, h - 26 - img.get_height() - 8, w, img.get_height() + 8)
        pygame.draw.rect(self.screen, BG, strip)
        pygame.draw.line(self.screen, STATUS, strip.topleft, strip.topright)
        self.screen.blit(img, (10, strip.y + 4))
        self.screen.blit(hint, (10 + img.get_width() + 16, strip.y + 4 + (img.get_height() - hint.get_height()) // 2))
        self._equivalent_ = (line, strip)

    def _copy_equivalent_(self, ev):
        """Whether *ev* is a click on the equivalent line's strip -- the line copied, and said so."""
        line, strip = getattr(self, "_equivalent_", (None, None))
        if not line or ev.type != pygame.MOUSEBUTTONDOWN or ev.button != 1 or not strip.collidepoint(ev.pos):
            return False
        self.status = "copied: " + line if _copy_(line) else "could not copy"
        return True

    def statusline(self, now):
        w, h = self.screen.get_size()
        n = len(self.snap.texts) if self.snap else 0
        empty = self.error is not None and self.error == self.job_error and self.snap is None and not self.loading()
        if self.error and now - self.error_at > ERROR_S and not empty:
            self.error = None
        msg = f"error: {self.error}" if self.error else self.status
        if empty:
            msg = f"nothing read; reload tries again -- {msg}"
        where = self.__where__()
        left = self.small.render(f"{where + ' · ' if where else ''}{n} texts{f' · {len(self.selected)} selected' if self.selected else ''} · zoom {self.view.k:.2f} · {msg}", True, (240, 120, 110) if self.error else STATUS)
        x = 10
        if self.busy():
            self.spinner((x + 8, h - 20 + left.get_height() // 2), now)
            x += 24
        self.screen.blit(left, (x, h - 20))
        # The controls, as many of them as fit beside the status, from the first: the status is not written over.
        hint, room = self.HINT.split(" · "), w - 10 - (x + left.get_width() + 24)
        while hint and self.small.size(" · ".join(hint))[0] > room:
            hint.pop()
        if hint:
            right = self.small.render(" · ".join(hint), True, STATUS)
            self.screen.blit(right, (w - right.get_width() - 10, h - 20))

    def raise_window(self):
        # Launched from a terminal, macOS leaves the window behind it.
        try:
            pygame.Window.from_display_module().focus()
        except Exception:
            pass

    def _side_of_(self, ev):
        """The side window *ev* is of, or None: the main window's, or no window's. Where it says the mouse is, is kept."""
        window = getattr(ev, "window", None)
        side = next((s for s in self.side_windows if s.window is not None and s.window is window), None)
        if ev.type in (pygame.WINDOWENTER, pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            SideWindow.pointed = side
        return side

    def _point_(self):
        """Keep where the mouse is in the side windows, from its place on the desktop; whether that changed.

        macOS tells only the window in focus that the mouse moves over it, and
        the dashboard's link, clicked, gives the focus to the disk's.
        """
        open_ = [s for s in self.side_windows if s.window is not None]
        if not open_:
            return False
        pos, main = pygame.mouse.get_pos(desktop=True), pygame.Window.from_display_module()
        side = next((s for s in open_ if s.under(pos, main)), None)
        was = SideWindow.pointed, side and side.mouse
        SideWindow.pointed = side
        if side is not None:
            side.mouse = pos[0] - side.window.position[0], pos[1] - side.window.position[1]
        return was != (side, side and side.mouse)

    def _sync_text_input_(self):
        """Text input on exactly while `__wants_text__`: one switch for the whole app, set here only.

        Each box and window turned it on and off itself, and the last to do so
        won: a Claude window opened in place of another was made -- on -- and
        then the old one closed -- off -- and took no typing, in its box or its
        title, though its keys still came.
        """
        wanted = bool(self.__wants_text__())
        if wanted != self._typing_:
            (pygame.key.start_text_input if wanted else pygame.key.stop_text_input)()
            self._typing_ = wanted

    def _repeated_(self, ev):
        """Whether *ev* is a held key's repeat of one of NO_REPEAT, to drop: pygame does not mark a repeat, so the keys down are kept."""
        if ev.type == pygame.KEYUP:
            self._held_.discard(ev.key)
        elif ev.type == pygame.KEYDOWN:
            if ev.key in self._held_ and ev.key in NO_REPEAT:
                return True
            self._held_.add(ev.key)
        return False

    def run(self):
        self.raise_window()
        _say_ready_()  # the window is up: a terminal waiting on it is given back
        while True:
            now = time.monotonic()
            events = pygame.event.get()
            for ev in events:
                side = self._side_of_(ev)
                if ev.type == pygame.QUIT or ev.type == pygame.WINDOWCLOSE and side is None:  # QUIT comes only with the last window's
                    # The specialization's last work first -- a bar, Esc to stop it -- unless closed again meanwhile.
                    if self.quitting or not self.__before_quit__():
                        pygame.quit()
                        return
                    self.quitting = True
                    continue
                if self._repeated_(ev):
                    continue
                if side is not None:
                    side.handle(ev)
                    continue
                self.handle(ev, now)
            news = self.drain(now)
            if self.quitting and not self.loading():  # its last work done, or stopped by Esc: gone
                pygame.quit()
                return
            self.__idle__(now)
            pointed = self._point_()
            self._sync_text_input_()  # after the events and what came back: either may open or close what is typed into
            # Redraw only while something can change on screen; an idle frame
            # at 60 fps costs half a core for nothing.
            moving = (self.view.anim is not None or self.tween is not None
                      or any(getattr(v, "animating", lambda: False)() for v in [*self.viewers, *(s.viewer for s in self.side_windows if s.window is not None), *self.__animating__()]))
            editing = self._searching_() or any(getattr(c, "editing", False) or getattr(c, "scrolling", False) for c in self.controls)
            if events or news or pointed or moving or self.busy() or self.box is not None or editing:
                before = self.highlighted
                self.draw(now)
                for side in self.side_windows:
                    side.draw(self.font, self.mono)
                if self.highlighted != before:
                    self.draw(now)  # a side window drawn found the mouse over something: the disk shows it at once
            self.clock.tick(60 if moving else 30)


def _arrow_evidence_(note):
    """What an arrow's naming rests on, beneath it: how many other pairs make the same move, and how nearly."""
    if note["line"] == "the same embedding":
        return ""
    same, cos = note.get("same", 0), note.get("cos", 0.0)
    if not same:
        return f"no other pair moves this way (nearest cos {cos:.2f})" if cos else "no other pair moves this way"
    return f"the same move in {same} other pair{'s' if same > 1 else ''} · cos up to {cos:.2f}"


def _unscanned_(rel):
    """Why sessions saved under *rel* would not be found by --think' scan, or None: it must be relative, below --dir, and scanned."""
    from .think import SKIP_DIRS

    if "://" in rel or rel.startswith(("/", "~")):
        return "a directory relative to --dir, not a path of its own"
    parts = [p for p in rel.replace("\\", "/").split("/") if p not in ("", ".")]
    if ".." in parts:
        return "below --dir, not above it"
    hidden = [p for p in parts if p.startswith(".") or p in SKIP_DIRS]
    if hidden:
        return f"{hidden[0]} is a directory the scan skips: the sessions would not be found"
    return None


def _connection_errors_():
    """What opening a corpus raises when its directory cannot be reached or made: OSError, and asyncssh's own over ssh."""
    try:
        import asyncssh
    except ImportError:
        return (OSError,)
    return (OSError, asyncssh.Error)


# How long OpenSSH is given to say why an `ssh://` corpus could not be reached.
SSH_DIAGNOSIS_S = 30


def _ssh_diagnosis_(url, storage_options):
    """Why OpenSSH cannot reach *url*'s host, in its own words; None if it can, or the url is not `ssh://`.

    asyncssh reports only `ConnectionLost` when the host's ProxyCommand exits:
    what the ProxyCommand wrote to stderr -- `dbx.anyscale proxy`'s "credentials
    have expired: run `anyscale login`" -- it never shows. `ssh` run with the same
    config shows it, and its own reasons too: no such host, a refused key.
    """
    parts = urllib.parse.urlsplit(str(url))
    if parts.scheme not in ("ssh", "sftp") or not parts.hostname:
        return None
    command = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={SSH_DIAGNOSIS_S}"]
    config = (storage_options or {}).get("config")
    if isinstance(config, str):  # asyncssh also takes a list of them; ssh, one
        command += ["-F", os.path.expanduser(config)]
    if parts.port:
        command += ["-p", str(parts.port)]
    if parts.username:
        command += ["-l", parts.username]
    command += [parts.hostname, "true"]
    # A ProxyCommand that is `python -m <a module its package imports>` warns about it: not the reason.
    env = dict(os.environ, PYTHONWARNINGS="ignore::RuntimeWarning")
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env,
                              timeout=SSH_DIAGNOSIS_S + 15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    said = done.stderr.strip()
    if done.returncode == 0 or not said:
        return None
    return f"{shlex.join(command)} says:\n" + textwrap.indent(said, "       ")


# The environment variable a hyp run in the background is told, by the one that started it, where to say it is up.
READY_FD = "HYP_READY_FD"
# How many logs of runs in the background are kept, the newest.
LOGS_KEPT = 20


def _detach_(argv):
    """Run hyp again, with *argv*, in the background -- a session of its own, its output to a log -- and give the terminal back.

    The terminal waits until the window is up, so that what goes wrong in
    starting -- a corpus that cannot be opened -- is said there: the log's
    end, and the run's exit status. A run in the background is not stopped by
    Ctrl+C there, nor by the terminal closing; closing its window ends it.
    Not `fork`: on macOS, a process that has loaded pygame and Cocoa cannot
    safely go on in a fork of itself.
    """
    logs = os.path.join(Hyp.HOME, "logs")
    os.makedirs(logs, exist_ok=True)
    for old in sorted(f for f in os.listdir(logs) if f.startswith("hyp-") and f.endswith(".log"))[:-(LOGS_KEPT - 1)]:
        try:
            os.remove(os.path.join(logs, old))
        except OSError:
            pass
    log = os.path.join(logs, time.strftime("hyp-%Y%m%d-%H%M%S") + f"-{os.getpid()}.log")
    r, w = os.pipe()
    with open(log, "ab") as out:
        proc = subprocess.Popen([sys.executable, "-m", "hyp", *argv], stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(w,),
                                env={**os.environ, READY_FD: str(w), "PYGAME_HIDE_SUPPORT_PROMPT": "1"})  # its banner said once, here
    os.close(w)
    with os.fdopen(r, "rb") as f:
        said = f.read(2)  # "ok" once the window is up; nothing, should it end before
    if said == b"ok":
        print(f"hyp: running in the background (pid {proc.pid}); its output: {log}")
        return 0
    code = proc.wait()
    with open(log, errors="replace") as f:
        tail = f.read().strip().splitlines()[-20:]
    print("\n".join(tail) or f"hyp: ended before its window was up (exit {code}); its output: {log}", file=sys.stderr)
    return code or 1


def _claude_login_(config, root, email=""):
    """Log in the Claude Code hyp runs, in *config*, here in the terminal: a claude.ai account -- `--claudeai`, never the
    Console's API billing, which has no Remote Control -- then, if asked, its one-time questions for Remote Control answered, in *root*. Its exit status.
    """
    from . import claude  # here, not at the top: claude imports thinkview, which imports this module

    command = claude.claude_command()
    env = {**os.environ, "CLAUDE_CONFIG_DIR": config}
    print(f"hyp: logging in the Claude Code hyp runs, in {config} (its CLAUDE_CONFIG_DIR): choose a claude.ai account")
    done = subprocess.run([command, "auth", "login", "--claudeai", *(("--email", email) if email else ())], env=env, cwd=root)
    if done.returncode:
        return done.returncode
    subprocess.run([command, "auth", "status", "--text"], env=env, cwd=root)
    if sys.stdin.isatty():
        answer = input(f"\nHanding off to the phone by Remote Control (setting 'hand off to the cloud' off) needs Claude "
                       f"Code's one-time questions answered -- a text style, trusting {root}, accepting Remote Control. "
                       "Handing off to the cloud, the default, does not. Answer them now, in a Claude Code session "
                       "that you leave with /exit? [y/N] ")
        if answer.strip().lower() in ("y", "yes"):
            subprocess.run([command, "--remote-control"], env=env, cwd=root)
    print(f"hyp: logged in. hyp's Claude sessions -- and their remote handoffs -- run on this login: {claude.account(command)}")
    return 0


def _without_login_(argv, email):
    """*argv* without --claude-login and the EMAIL it took, however it was spelled."""
    out, skip = [], False
    for i, arg in enumerate(argv):
        if skip:
            skip = False
        elif arg == "--claude-login":
            skip = bool(email) and i + 1 < len(argv) and argv[i + 1] == email
        elif not arg.startswith("--claude-login="):
            out.append(arg)
    return out


def _say_ready_():
    """Tell the hyp that started this one in the background, if one did, that the window is up -- once."""
    fd = os.environ.pop(READY_FD, None)
    if fd is None:
        return
    try:
        os.write(int(fd), b"ok")
        os.close(int(fd))
    except OSError:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hyp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Which corpus is shown, and the options each takes: none of them, the seed texts.
    general = ap.add_argument_group("every corpus")
    general.add_argument("--data", default=None,
                         help="the corpus's own directory, where its embeddings and layout are kept, local or an fsspec url "
                              "(default: ~/.hyp/seeds; with --think, ~/.hyp/think/<one per --dir>; with --journal, "
                              "{DBX_DATALAKE}/.hyp, or .hyp/anchors/ANCHOR)")
    general.add_argument("--reset", action="store_true", help="discard the stored corpus and start over")
    general.add_argument("--n-workers", type=int, default=16,
                         help="threads reading the corpus's source: the documents under --dir, the dbx journal and its "
                              "side files (default: 16)")
    general.add_argument("--embedder", choices=["ollama", "deepseek"], default="ollama",
                         help="ollama: an Ollama embedding model; deepseek: pooled DeepSeek hidden states via transformers")
    general.add_argument("--embed-model", default=None, help=f"default: {EMBED_MODEL} for ollama")
    general.add_argument("--summary-model", default=SUMMARY_MODEL)
    general.add_argument("--seed", type=int, default=0, help="UMAP random state")
    general.add_argument("--fg", action="store_true",
                         help="keep the terminal: run here, its output here, Ctrl+C stopping it (default: run in the "
                              "background once the window is up, the output to ~/.hyp/logs)")
    think = ap.add_argument_group("--think: a directory's documents, and Claude sessions about them")
    think.add_argument("--think", action="store_true",
                      help="the documents -- markdowns and pdfs -- under --dir, one point each, and Claude sessions on them, "
                           "saved there as markdowns of their own. The sessions run on a Claude Code login of their own, in "
                           "--claude-config-dir: log in there once, before the first, with `hyp --think --dir DIR --claude-login`, the same DIR")
    think.add_argument("--dir", default=None, help="the directory scanned, local or an fsspec url (default: the current one)")
    think.add_argument("--claude-dir", default=None, metavar="REL",
                      help="where in --dir each Claude session is saved, as a markdown: a directory relative to --dir, and "
                           "scanned with it, so that the sessions are points too (default: --dir itself)")
    journal = ap.add_argument_group("--journal: dbx's datalake (DBX_DATALAKE)")
    journal.add_argument("--journal", nargs="?", const="pipelines", default=None, metavar="pipelines|exec|ANCHOR",
                         help="with nothing, or 'pipelines', the datalake's pipelines, from dbx.pipejournal(), one point "
                              "each; 'exec', its dbx.exec commands, from dbx.execjournal(); with an ANCHOR, that anchor's "
                              "datablocks, from its build journal")
    journal.add_argument("--dashboard", "--dash", nargs="?", const="", default=None, metavar="PATH",
                         help="a job dashboard, which the top bar's dashboard button opens and closes in a window of its own, local or an fsspec url: its tables' hashes and dbx "
                              "sessions links to their datablocks and dbx.exec commands, each read from the datalake its row "
                              "names -- a datalake given as a path, on the dashboard's host. Without PATH, and without "
                              "--dashboard too: dbx/DASHBOARD.md under the current directory, else $DBX_DASHBOARD. "
                              "With DBX_DATALAKE unset, the dashboard's home datalake is the journal's. A location -- PATH, $DBX_DASHBOARD, a datalake of the "
                              "dashboard's header -- may end in its own storage options, `url|key=val;key=val` (quoted), "
                              "over DBX_STORAGE_OPTIONS key by key")
    journal.add_argument("--filter", default=None, metavar="'KEY=PATTERN, ...'",
                         help="the pipelines, the exec journal, or an ANCHOR's journal, filtered: each KEY a column, each PATTERN a regex "
                              "matched anywhere in it -- `tag=^myproject\\.` the pipelines tagged in myproject's modules; KEY~=PATTERN keeps "
                              "what does not match -- `tag~=sc_qa`; "
                              "the filter field in the top bar changes it")
    which = journal.add_mutually_exclusive_group()
    which.add_argument("--pipelines-all", action="store_true",
                       help="every pipeline created, whether or not anything was built -- not only those with a constructed "
                            "entry datablock, the default; the pipelines menu in the top bar changes it")
    which.add_argument("--pipelines-with-journaled-entrypoints-only", action="store_true",
                       help="only the pipelines with an entry datablock that has written a build journal entry -- any "
                            "event: a build begun, failed or finished, a note, a clear, a ship (dbx.pipejournal(journaled_entrypoints_only=True)) "
                            "-- checked before any is embedded; the pipelines menu in the top bar changes it")
    which.add_argument("--pipelines-with-constructed-entrypoints-only", action="store_true",
                       help="only the pipelines with an entry datablock that was constructed -- built, redirected, copied "
                            "in, updated, touched or noted, or with an --extra-construction-events event: the default")
    journal.add_argument("--extra-construction-events", "--ece", nargs="+", default=[], metavar="EVENT",
                         help="with the pipelines: events that also make an entry datablock count as constructed -- each alone, "
                              "or followed by = or : and the rest: `--ece ckpt` takes a datablock that has checkpointed "
                              "(ckpt=<tag>)")
    journal.add_argument("--remote-python", default=None,
                         help="the python, on the datalake's host, that read runs trueinst() in -- with dbx, ray and the "
                              "project (default: $HYP_REMOTE_PYTHON, else the one each entry records its build ran in, "
                              "else python3)")
    claude_code = ap.add_argument_group(
        "Claude Code: what hyp runs it for -- every corpus's arrows' lines; --think's sessions, and their remote handoffs")
    claude_code.add_argument("--claude-config-dir", default=os.environ.get("HYP_CLAUDE_CONFIG_DIR"), metavar="DIR",
                             help="the Claude Code login, and its record of every conversation, that hyp uses: for "
                                  "arrows' lines in every corpus, and for --think's sessions and their remote handoffs "
                                  "(default: $HYP_CLAUDE_CONFIG_DIR; with --think and a local --dir, that directory's "
                                  ".claude, made if missing; else Claude Code's own, ~/.claude)")
    claude_code.add_argument("--claude-login", nargs="?", const="", default=None, metavar="EMAIL",
                             help="log in the Claude Code of --claude-config-dir, once, with a claude.ai account "
                                  "(claude auth login --claudeai, EMAIL filled in if given), then go on to "
                                  "open --think (with no --think, exit); its one-time questions for Remote Control "
                                  "handoffs are offered, answered only on a yes. The login is kept in that directory, so "
                                  "give the same --think --dir as the runs it is for: `hyp --think --dir DIR "
                                  "--claude-login` logs in DIR/.claude; without --dir it is the current directory's "
                                  ".claude. Log in again there when a turn says the login expired")
    argv = sys.argv[1:] if argv is None else list(argv)
    args = ap.parse_args(argv)

    cls = Hyp
    if args.journal is not None and args.think:
        ap.error("--journal and --think are two corpora: one at a time")
    if (args.pipelines_all or args.pipelines_with_journaled_entrypoints_only or args.pipelines_with_constructed_entrypoints_only) \
            and args.journal is None:
        ap.error("--pipelines-all, --pipelines-with-journaled-entrypoints-only and --pipelines-with-constructed-entrypoints-only "
                 "pick the pipelines of --journal")
    if args.extra_construction_events and args.journal is None:
        ap.error("--extra-construction-events is for the entry datablocks of --journal's pipelines")
    if args.dir is not None and not args.think:
        ap.error("--dir is the directory --think scans")
    if args.claude_dir is not None:
        if not args.think:
            ap.error("--claude-dir is where --think saves Claude sessions")
        if problem := _unscanned_(args.claude_dir):
            ap.error(f"--claude-dir {args.claude_dir}: {problem}")
    if args.dashboard is not None and args.journal is None:
        ap.error("--dashboard opens over --journal: --journal [ANCHOR] --dashboard [PATH]")
    if args.journal is not None and not args.dashboard:
        # --dashboard PATH, else dbx/DASHBOARD.md here, else $DBX_DASHBOARD: --journal's dashboard button opens it.
        here = os.path.abspath("dbx/DASHBOARD.md")
        args.dashboard = here if os.path.isfile(here) else os.environ.get("DBX_DASHBOARD") or (
            here if args.dashboard is not None else None)
    if args.dashboard:
        if "://" not in args.dashboard and "|" not in args.dashboard:
            args.dashboard = os.path.abspath(os.path.expanduser(args.dashboard))  # before the run in the background
            if not os.path.isfile(args.dashboard):
                ap.error(f"--dashboard {args.dashboard}: no such file")
    if args.dashboard and not os.environ.get("DBX_DATALAKE"):
        # No DBX_DATALAKE: the dashboard's home datalake is the journal's. Its rows' own datalakes are still each row's links'.
        from .dashboard import home_datalake, read

        try:
            lake = home_datalake(args.dashboard, read(args.dashboard))
        except Exception as e:
            ap.error(f"--dashboard {args.dashboard}: cannot read it for its datalake, DBX_DATALAKE unset: {e}")
        if not lake:
            ap.error(f"--dashboard {args.dashboard}: no datalake in its header, and DBX_DATALAKE unset")
        os.environ["DBX_DATALAKE"] = lake  # for the run in the background too
    if args.filter and args.journal is None:
        ap.error("--filter filters a journal: --journal [ANCHOR] --filter 'key=pattern, ...'")
    if args.journal is not None:
        from .dbxpipelines import HypDbxJournal as cls, parse_filters

        try:
            parse_filters(args.filter)
        except ValueError as e:
            ap.error(f"--filter: {e}")
    elif args.think:
        from .think import HypThink as cls
    if args.think and not args.claude_config_dir:
        root = cls.root(args)
        if "://" not in root:  # a directory of its own: its sessions, and their login, with it
            args.claude_config_dir = os.path.join(root, ".claude")
            os.makedirs(args.claude_config_dir, exist_ok=True)
    if args.claude_config_dir:
        config = os.path.abspath(os.path.expanduser(args.claude_config_dir))
        if not os.path.isdir(config):
            ap.error(f"--claude-config-dir {args.claude_config_dir}: no such directory -- log Claude Code in there first: "
                     f"CLAUDE_CONFIG_DIR={config} claude auth login")
        os.environ["CLAUDE_CONFIG_DIR"] = config  # for every Claude Code hyp runs, and the run in the background too
    if args.claude_login is not None:
        if not args.claude_config_dir:
            ap.error("--claude-login logs in the Claude Code of --think, in --dir's .claude, or of --claude-config-dir")
        if failed := _claude_login_(os.environ["CLAUDE_CONFIG_DIR"], cls.root(args) if args.think else os.getcwd(),
                                    args.claude_login):
            raise SystemExit(failed)
        if not args.think:  # nothing of its own to open: the login was all that was asked
            raise SystemExit(0)
        argv = _without_login_(argv, args.claude_login)  # the run in the background opens --think, not a second login
    if not args.fg and READY_FD not in os.environ and sys.stdout.isatty():
        raise SystemExit(_detach_(argv))
    origin = "--data" if args.data is not None else cls.__data_origin__(args)
    if args.data is None:
        args.data = cls.__default_data__(args)
    options = cls.__storage_options__(args)
    try:
        store = Store(args.data, options, slim=cls.SLIM)
    except _connection_errors_() as e:
        # The error alone -- "No route to host" -- names neither the corpus nor what chose it.
        # A timeout says nothing at all: its type is all there is.
        said = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        if diagnosis := _ssh_diagnosis_(args.data, options):
            said += f"\n     {diagnosis}"
        raise SystemExit(f"hyp: cannot open the corpus {args.data} ({origin}):\n     {said}") from None
    if args.reset:
        store.clear()
    ollama = Ollama()
    engine = Engine(
        store,
        cls.__embedder__(make_embedder(args.embedder, args.embed_model, ollama)),
        Summarizer(ollama, args.summary_model),
        seed=args.seed,
        source=cls.__source__(args),
    )
    worker = Worker()
    app = cls(engine, worker, args)

    def start(progress):
        ollama.ensure_server(progress)
        engine.start(progress)
        worker.events.put(("snapshot", (engine.snapshot(), None)))
        progress("ready")

    worker.submit(start)
    app.run()


if __name__ == "__main__":
    main()
