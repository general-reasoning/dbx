"""The hyp window's busy spinner: on while data are loaded or prepared, off once they are."""

import os
import re
import sys
import threading
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

pytest.importorskip("pygame", reason="hyp is the [hyp] extra")

from hyp.app import Hyp, Worker


@pytest.fixture
def app():
    return Hyp(engine=None, worker=Worker())


def settle(app, until, timeout=5.0):
    """Drain the app's events until *until()* holds, as its loop would."""
    deadline = time.monotonic() + timeout
    while not until():
        assert time.monotonic() < deadline, "timed out"
        app.drain(time.monotonic())
        time.sleep(0.01)


def test_idle_is_not_busy(app):
    assert not app.busy()


def test_a_read_is_busy_until_its_result_is_handed_back(app):
    release, got = threading.Event(), []
    app.run_async(lambda: release.wait() and 42, got.append)
    assert app.busy()
    app.drain(time.monotonic())
    assert app.busy() and not got
    release.set()
    settle(app, lambda: not app.busy())
    assert got == [42]


def test_a_failed_read_stops_being_busy(app):
    def fail():
        raise OSError("gone")

    app.run_async(fail, lambda _: None)
    settle(app, lambda: not app.busy())
    assert app.error == "OSError: gone"


def test_an_engine_job_is_busy(app):
    release = threading.Event()
    app.worker.submit(lambda progress: release.wait())
    assert app.busy()
    release.set()
    settle(app, lambda: not app.busy())


def test_the_busy_frame_draws(app):
    app.worker.pending = 1
    app.draw(time.monotonic())
    app.worker.pending = 0
    app.draw(time.monotonic())


def test_a_job_reports_its_counts(app):
    release = threading.Event()

    def job(progress):
        progress("reading", 3, 10)
        release.wait()

    app.worker.submit(job)
    settle(app, lambda: app.progress == (3, 10))
    assert app.status == "reading" and app.loading()
    app.draw(time.monotonic())
    release.set()
    settle(app, lambda: not app.loading())
    assert app.progress is None


def test_the_loading_card_draws_with_no_total_and_with_no_counts(app):
    app.worker.pending = 1
    for progress in [(12, None), None, (0, 0), (5, 5)]:
        app.progress = progress
        app.draw(time.monotonic())
    app.worker.pending = 0


def test_esc_interrupts_a_job_at_its_next_report_and_drops_those_queued(app):
    import pygame

    started, release, ran = threading.Event(), threading.Event(), []

    def job(progress):
        started.set()
        release.wait()
        progress("still going")
        ran.append("past the report")

    app.worker.submit(job)
    app.worker.submit(lambda progress: ran.append("queued"))
    started.wait(5)
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode=""), time.monotonic())
    assert app.interrupting
    release.set()
    settle(app, lambda: not app.loading())
    assert ran == [] and app.status == "interrupted" and not app.interrupting


def test_while_loading_the_window_takes_no_input(app):
    import pygame

    release = threading.Event()
    app.worker.submit(lambda progress: release.wait())
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(550, 500)), time.monotonic())
    assert app.box is None
    release.set()
    settle(app, lambda: not app.loading())
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(550, 500)), time.monotonic())
    assert app.box is not None


class Named(Hyp):
    """A Hyp whose points have names and datetimes, as HypDbxJournal' do."""

    NAMES = {0: "gigapath clip", 1: None, 2: "a name far too long to leave the datetime any room at all"}

    def __point_label__(self, i):
        return "gigapath_deep_feature_clip"

    def __point_name__(self, i):
        return self.NAMES[i]

    def __point_version__(self, i):
        return {0: "3"}.get(i)

    def __point_datetime__(self, i):
        return "2026-10-12 15:58"


@pytest.fixture
def named():
    app = Named(engine=None, worker=Worker())
    app.settings = {"names": True, "versions": True, **app.settings}
    return app


def test_the_second_line_is_the_name_then_the_datetime(named):
    assert named.sublabel(0) == "gigapath clip · v3 · 2026-10-12 15:58"
    assert named.sublabel(1) == "2026-10-12 15:58"
    long = named.sublabel(2)
    assert long.endswith("… · 2026-10-12 15:58") and len(long) < 52


def test_names_versions_and_datetimes_toggle_apart(named):
    named._toggle_setting_("names")
    assert named.sublabel(0) == "v3 · 2026-10-12 15:58"
    named._toggle_setting_("datetimes")
    assert named.sublabel(0) == "v3"
    named._toggle_setting_("versions")
    assert named.sublabel(0) is None
    named._toggle_setting_("names")
    assert named.sublabel(0) == "gigapath clip"


def test_names_is_a_setting_only_where_points_have_names(app, named):
    assert "names" not in app.settings
    assert [v for _, v in named._settings_items_()] == ["names", "versions", "datetimes", "line numbers", "title colors"]


def test_the_tooltip_is_the_label_in_full(named):
    assert named.__point_tooltip__(0) == "gigapath_deep_feature_clip\ngigapath clip · v3 · 2026-10-12 15:58"
    assert named.__point_tooltip__(2) == f"gigapath_deep_feature_clip\n{Named.NAMES[2]} · 2026-10-12 15:58"
    for setting in ("names", "versions", "datetimes"):
        named._toggle_setting_(setting)
    assert named.__point_tooltip__(0) == "gigapath_deep_feature_clip"


def test_a_two_line_tooltip_draws(named):
    named.tooltip(named.__point_tooltip__(0), (100, 100))


NESTED = """anchor   pkg.TrainPipeline

── spec ──
{
    'lr': 0.1,
    'data': {
        'table': 'T',
        'cols': {
            'a': 1,
            'b': 2
        }
    },
    'name': 'clip'
}"""


def test_a_double_click_off_the_disk_resets_the_view(app):
    import pygame

    w, h = app.screen.get_size()
    off = (5, 5)  # a corner: off the disk
    assert abs(app.to_disk(off)) > 1
    app.view.k = 3.0

    def click(pos, now):
        app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos), now)

    click(off, 10.0)
    assert app.view.k == 3.0, "one click is not a reset"
    click(off, 10.2)
    assert app.view.k == 1.0
    app.view.k = 3.0
    click(off, 20.0)
    click(off, 21.0)
    assert app.view.k == 3.0, "too slow to be a double click"
    click((w - 5, h - 40), 21.2)
    assert app.view.k == 3.0, "too far apart to be a double click"


def test_a_double_click_on_the_disk_does_not_reset(app):
    import pygame

    w, h = app.screen.get_size()
    on = (w // 2, (h - 24) // 2)
    app.view.k = 3.0
    for t in (10.0, 10.2):
        app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=on), t)
        app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=on), t)
    assert app.view.k == 3.0


@pytest.fixture
def shown(app):
    """A viewer over the app, drawn once, so that it knows where its text is."""
    from hyp.app import TextViewer

    v = TextViewer("t", "alpha beta\ngamma delta\nepsilon")
    app.push_viewer(v)
    app.draw(0)
    return v


def at(v, line, col):
    """The screen position of *line*, *col* of the text *v* shows."""
    bx, top, lh, cw, _, _ = v._body
    return (bx + col * cw, top + line * lh + lh // 2)


def mouse(v, kind, pos):
    import pygame

    return v.handle(pygame.event.Event(kind, button=1, pos=pos, rel=(0, 0), buttons=(1, 0, 0)))


def test_dragging_selects_the_text_under_it(shown):
    import pygame

    mouse(shown, pygame.MOUSEBUTTONDOWN, at(shown, 0, 6))
    mouse(shown, pygame.MOUSEMOTION, at(shown, 1, 5))
    mouse(shown, pygame.MOUSEBUTTONUP, at(shown, 1, 5))
    assert shown.selected_text() == "beta\ngamma"


def test_a_click_clears_the_selection(shown):
    import pygame

    mouse(shown, pygame.MOUSEBUTTONDOWN, at(shown, 0, 0))
    mouse(shown, pygame.MOUSEMOTION, at(shown, 0, 5))
    mouse(shown, pygame.MOUSEBUTTONUP, at(shown, 0, 5))
    assert shown.selected_text() == "alpha"
    mouse(shown, pygame.MOUSEBUTTONDOWN, at(shown, 2, 1))
    mouse(shown, pygame.MOUSEBUTTONUP, at(shown, 2, 1))
    assert shown.selection() is None


def test_copy_takes_the_selection_or_everything(shown, monkeypatch):
    import pygame
    from hyp import app as app_mod

    copied = []
    monkeypatch.setattr(app_mod, "_copy_", lambda text: copied.append(text) or True)
    shown.copy(now=0)
    assert copied == ["alpha beta\ngamma delta\nepsilon"] and "all 30 characters" in shown.note[0]
    monkeypatch.setattr(pygame.key, "get_mods", lambda: pygame.KMOD_META)
    shown.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a))
    assert shown.selected_text() == shown.text
    mouse(shown, pygame.MOUSEBUTTONDOWN, at(shown, 1, 0))
    mouse(shown, pygame.MOUSEMOTION, at(shown, 1, 5))
    mouse(shown, pygame.MOUSEBUTTONUP, at(shown, 1, 5))
    shown.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c))
    assert copied[-1] == "gamma" and "5 characters" in shown.note[0]


def test_escape_clears_a_selection_before_it_closes(shown, monkeypatch):
    import pygame

    monkeypatch.setattr(pygame.key, "get_mods", lambda: pygame.KMOD_META)
    shown.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a))
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    assert shown.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)) is None
    assert shown.selection() is None
    assert shown.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)) == "close"


class Clicked(Hyp):
    """A Hyp recording what its click hooks were asked."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = []

    def __click_point__(self, i, now):
        self.calls.append(("click", i))

    def __context_point__(self, i, pos):
        self.calls.append(("context", i, pos))


def press_release(app, pos, button=1):
    import pygame

    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos), 1.0)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=button, pos=pos), 1.0)


def test_clicks_on_a_point_go_to_its_hooks():
    app = Clicked(engine=None, worker=Worker())
    w, h = app.screen.get_size()
    on = (w // 2, (h - 24) // 2)
    app.hover = 7
    press_release(app, on)
    app.hover = 7
    press_release(app, on, button=3)
    assert app.calls == [("click", 7), ("context", 7, on)]


def test_a_popup_takes_the_next_click(app):
    import pygame

    picked = []
    app.open_popup([("first", 1), ("second", 2)], picked.append, (100, 100))
    app.draw(0)
    row = app.popup.list.y + 4 + app.popup.row_h + app.popup.row_h // 2
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(app.popup.list.x + 10, row)), 1.0)
    assert picked == [2] and app.popup is None

    app.open_popup([("first", 1)], picked.append, (100, 100))
    app.draw(0)
    k = app.view.k
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(600, 600)), 1.0)
    assert picked == [2] and app.popup is None and app.press is None, "a click elsewhere only closes it"
    assert app.view.k == k

    app.open_popup(None, picked.append, (100, 100), empty="none")
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE), 1.0)
    assert app.popup is None


def test_a_popup_near_the_bottom_opens_upwards(app):
    w, h = app.screen.get_size()
    app.open_popup([(f"item {i}", i) for i in range(10)], lambda v: None, (100, h - 20))
    app.draw(0)
    assert app.popup.list.bottom <= h - 20


def test_a_line_with_deeper_lines_after_it_folds():
    from hyp.app import TextViewer

    v = TextViewer("t", NESTED)
    folds = [i for i in range(len(v.paras)) if v.foldable(i)]
    assert [v.paras[i] for i in folds] == ["{", "    'data': {", "        'cols': {"]
    v.toggle(folds[1])  # 'data'
    assert v.folded()[3:] == ["{", "    'lr': 0.1,", "    'data': {  … 5 lines", "    },", "    'name': 'clip'", "}"]
    v.toggle(folds[1])
    assert v.folded() == NESTED.split("\n")


def test_the_fold_menu_and_the_keys_fold_a_level_at_once():
    import pygame
    from hyp.app import TextViewer

    v = TextViewer("t", NESTED)
    v.fold_menu.select(1)
    assert [v.paras[i] for i in sorted(v.collapsed)] == ["    'data': {", "        'cols': {"]
    assert "    'data': {  … 5 lines" in v.folded()
    v.fold_menu.select(None)
    assert not v.collapsed
    v.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_2))
    assert [v.paras[i] for i in sorted(v.collapsed)] == ["        'cols': {"]
    v.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_0))
    assert not v.collapsed


def test_clicking_a_triangle_toggles_its_fold(app):
    import pygame
    from hyp.app import TextViewer

    v = TextViewer("t", NESTED)
    app.push_viewer(v)
    app.draw(0)
    tx, top, lh, cw, rows, gx = v._body
    data = v.paras.index("    'data': {")
    row = next(r for r, (i, first, _) in enumerate(v._wrapped[3]) if i == data and first)
    triangle = (tx - 2 * cw + cw // 2, top + (row - v.top) * lh + lh // 2)
    v.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=triangle))
    assert v.collapsed == {data} and v.selection() is None
    app.draw(0)
    v.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=triangle))
    assert v.collapsed == set()


def test_line_numbers_are_of_the_texts_own_lines(app):
    from hyp.app import TextViewer

    v = TextViewer("t", NESTED)
    v.toggle(v.paras.index("    'data': {"))
    app.push_viewer(v)
    app.settings["line numbers"] = True
    app.draw(0)
    numbered = [i + 1 for i, first, _ in v._wrapped[3] if first]
    assert numbered[:7] == [1, 2, 3, 4, 5, 6, 12], "the folded lines' numbers are skipped, not reused"
    tx_numbered = v._body[0]
    app.settings["line numbers"] = False
    app.draw(0)
    assert v._body[0] < tx_numbered, "without numbers, the text starts further left"


def test_the_reload_button_reloads(app):
    import pygame

    jobs, hooked, snapshots = [], [], []
    app.worker.submit = jobs.append
    app.__reload__ = lambda: hooked.append(True)
    app.engine = SimpleNamespace(reload=lambda progress: None, snapshot=lambda: "SNAP")
    app.draw(0)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.reload_button.button.center), 1.0)
    assert hooked == [True] and len(jobs) == 1

    app.worker.events.put = lambda ev: snapshots.append(ev)
    jobs[0](lambda msg: None)
    assert snapshots[0] == ("snapshot", ("SNAP", None))


from types import SimpleNamespace  # noqa: E402


def test_a_failed_reads_traceback_goes_to_the_terminal(app, capsys):
    def fail():
        raise OSError("gone")

    app.run_async(fail, lambda _: None)
    settle(app, lambda: not app.busy())
    err = capsys.readouterr().err
    assert "Traceback (most recent call last)" in err and "in fail" in err and "OSError: gone" in err


def test_a_failed_engine_jobs_traceback_goes_to_the_terminal(app, capsys):
    def job(progress):
        raise TypeError("'NoneType' object is not callable")

    app.worker.submit(job)
    settle(app, lambda: not app.busy())
    assert app.error == "TypeError: 'NoneType' object is not callable"
    assert "in job" in capsys.readouterr().err


def test_an_error_clears_after_a_while_and_with_the_next_read(app):
    from hyp import app as app_mod

    app.run_async(lambda: 1 / 0, lambda _: None)
    settle(app, lambda: not app.busy())
    assert app.error
    app.statusline(app.error_at + 1)
    assert app.error, "still shown, a moment later"
    app.statusline(app.error_at + app_mod.ERROR_S + 1)
    assert app.error is None
    app.error = "stale"
    app.run_async(lambda: 1, lambda _: None)
    assert app.error is None, "another read: the last one's error is no longer news"


def test_a_double_click_off_a_slice_disk_resets_it(app):
    import pygame

    from hyp.app import DiskViewer

    disk = DiskViewer("d")
    app.push_viewer(disk)
    app.draw(0)
    inside_off_disk = (disk.rect.right - 20, disk.rect.bottom - 20)
    assert disk.rect.collidepoint(inside_off_disk) and abs(disk.to_disk(inside_off_disk)) > 1
    disk.view.k = 3.0
    down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=inside_off_disk)
    assert disk.handle(down) is None
    assert disk.view.k == 3.0, "one click is not a reset"
    assert disk.handle(down) is None
    assert disk.view.k == 1.0


def test_layouts_run_one_at_a_time(monkeypatch):
    """Numba's default threading layer aborts the process when two threads run UMAP at once."""
    from hyp import layout

    inside, most = [0], [0]

    def compute(*a):
        inside[0] += 1
        most[0] = max(most[0], inside[0])
        time.sleep(0.05)
        inside[0] -= 1

    monkeypatch.setattr(layout, "_compute_", compute)
    threads = [threading.Thread(target=layout.compute, args=(None,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most[0] == 1


@pytest.fixture
def placed(app):
    """The app with three points, labeled out of alphabetical order, one far out by the rim."""
    import numpy as np
    from types import SimpleNamespace as NS

    app.snap = NS(positions=np.array([0.1 + 0j, -0.3 + 0.2j, 0.97 + 0j]), summaries=["zeta", "Alpha", "mid"],
                  texts=["z", "a", "m"], neighbors=[[], [], []], points=[{}, {}, {}])
    return app


def test_the_points_menu_lists_every_point_alphabetically(placed):
    assert [(t.split("  ·  ")[0], i) for t, i in placed._points_items_()] == [("Alpha", 1), ("mid", 2), ("zeta", 0)]


def test_a_new_snapshot_the_same_size_replaces_the_last_without_comparing_their_arrays(app):
    """A conversation taken back gives a new snapshot of as many points: told apart from the last by identity, not by its
    dataclass ==, which compares numpy arrays and raises."""
    import numpy as np

    from hyp.engine import Snapshot

    def snap(at):  # the same points, laid out anew: their texts equal, their positions not
        return Snapshot(texts=("one", "two"), summaries=("one", "two"), positions=np.array(at),
                        neighbors=np.zeros((2, 0), dtype=int), points=({}, {}))

    app.snap = snap([0.1 + 0j, -0.3 + 0.2j])
    assert list(app.shown()) == [True, True] and [t for t, _ in app._points_items_()] == ["one", "two"]
    app.snap = snap([0.2 + 0j, -0.1 + 0.4j])
    assert list(app.shown()) == [True, True] and [t for t, _ in app._points_items_()] == ["one", "two"]


def test_the_points_menu_is_cut_short(placed, monkeypatch):
    from hyp import app as app_mod

    monkeypatch.setattr(app_mod, "POINTS_MENU_LIMIT", 2)
    items = placed._points_items_()
    assert [i for _, i in items] == [1, 2, None] and "1 more" in items[-1][0]
    placed.go_to(None)  # the note picks nothing


def _type_(app, text):
    import pygame

    app.handle(pygame.event.Event(pygame.TEXTINPUT, text=text), 0.0)


def _key_down_(app, key):
    import pygame

    app.handle(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode=""), 0.0)


@pytest.fixture
def searched(placed, monkeypatch):
    """The app with its points menu just opened by a click, and the points it goes to."""
    import pygame

    went = []
    monkeypatch.setattr(placed.points_menu, "on_select", went.append)
    placed.points_menu.draw_button(placed.screen, placed.small, 900, 10, (255, 255, 255))
    placed.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=placed.points_menu.button.center), 0.0)
    placed.points_menu.draw_list(placed.screen, placed.small)
    return placed, placed.points_menu, went


def test_typing_in_the_open_points_menu_finds_points_and_enter_goes_to_the_first(searched):
    import pygame

    app, menu, went = searched
    assert menu.open and app.__wants_text__()
    _type_(app, "A")
    assert [i for _, i in menu.current()] == [1, 0], "Alpha and zeta, in any case"
    _key_down_(app, pygame.K_DOWN)
    _key_down_(app, pygame.K_RETURN)
    assert went == [0] and not menu.open and not app.__wants_text__()


def test_the_points_search_reaches_points_the_menu_does_not_list(searched, monkeypatch):
    from hyp import app as app_mod

    app, menu, _ = searched
    monkeypatch.setattr(app_mod, "POINTS_MENU_LIMIT", 1)
    assert [i for _, i in menu.current()] == [1, None]
    _type_(app, "ta ze")
    assert [i for _, i in menu.current()] == [0], "every word, in any order"


def test_esc_clears_the_points_search_then_closes_the_menu(searched):
    import pygame

    app, menu, went = searched
    _type_(app, "nothing has this")
    assert menu.current() == []
    _key_down_(app, pygame.K_RETURN)
    assert menu.open and went == []
    _key_down_(app, pygame.K_ESCAPE)
    assert menu.open and len(menu.current()) == 3
    _key_down_(app, pygame.K_ESCAPE)
    assert not menu.open


def test_a_click_picks_what_the_points_search_found(searched):
    app, menu, went = searched
    _type_(app, "mid")
    menu.draw_list(app.screen, app.small)
    assert menu.field.button.bottom < menu.list.y and menu.field.button.width == menu.list.width
    click(menu, 1, 0)
    assert went == [2] and not menu.open


def test_picking_a_point_centers_it_however_far(placed):
    placed.go_to(2, now=0.0)
    end = placed.view.isometry(100.0)
    assert abs(end(placed.snap.positions[2])) < 1e-6


def test_a_windows_title_takes_its_points_color_while_the_setting_says(placed):
    placed.__open_point__(2)
    color = placed.viewers[-1].title_color
    assert color() == placed.point_color(placed.snap.positions[2])
    placed._toggle_setting_("title colors")
    assert color() is None


def test_a_disabled_menu_does_not_open():
    import pygame

    from hyp.app import Dropdown

    ready = [False]
    menu = Dropdown("tablets", [("all", 1.0)], lambda v: None, enabled=lambda: ready[0])
    menu.button = pygame.Rect(0, 0, 50, 20)
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, 5))
    assert menu.handle(click) and not menu.open
    ready[0] = True
    assert menu.handle(click) and menu.open


# -- a dropdown's right-click copy ----------------------------------------------


@pytest.fixture
def menu(monkeypatch):
    """An open dropdown of three datablocks, drawn once so that its rows are where a click finds them."""
    import pygame
    from hyp import app as app_mod
    from hyp.app import Dropdown

    pygame.font.init()
    copied, picked = [], []
    monkeypatch.setattr(app_mod, "_copy_", lambda text: copied.append(text) or True)
    lake = "/lake"
    items = [(f"A/{k}", f"{lake}/A/{k}") for k in ("1111aaaa", "2222bbbb", "3333cccc")]
    d = Dropdown("datablocks", items, picked.append, copy=lambda p: p[len(lake) + 1 :], copy_hint="right-click: copy anchorkey")
    d.button = pygame.Rect(10, 10, 60, 16)
    d.open = True
    font = pygame.font.Font(None, 16)
    d.draw_list(pygame.Surface((400, 300)), font)
    return d, copied, picked, font


def click(d, button, row):
    import pygame

    pos = (d.list.x + 12, d.list.y + 4 + row * d.row_h + d.row_h // 2)
    return d.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos))


def test_a_right_click_copies_an_items_anchorkey_and_keeps_the_list_open(menu):
    d, copied, picked, _ = menu
    assert click(d, 3, 1)
    assert copied == ["A/2222bbbb"] and picked == [] and d.open
    assert d.note[0] == "copied A/2222bbbb"
    assert click(d, 3, 2) and copied[-1] == "A/3333cccc", "several, one after another"


def test_a_left_click_still_picks(menu):
    d, copied, picked, _ = menu
    assert click(d, 1, 0)
    assert picked == ["/lake/A/1111aaaa"] and copied == [] and not d.open


def test_the_footer_is_no_row(menu):
    """A right-click on the footer -- the hint, or what was copied -- copies nothing."""
    d, copied, _, _ = menu
    assert not click(d, 3, 3)
    assert copied == [] and d.open


def test_a_list_keeps_its_width_as_it_scrolls():
    """As wide as its widest item, wherever that is: not the widest of the rows shown, which changes with every scroll."""
    import pygame
    from hyp.app import Dropdown

    pygame.font.init()
    items = [(f"p{i}", i) for i in range(40)] + [("a point whose label runs on rather long", 40)]
    d = Dropdown("points", items, lambda v: None)
    d.button, d.open = pygame.Rect(10, 10, 60, 16), True
    font, surf = pygame.font.Font(None, 16), pygame.Surface((800, 600))
    widths = set()
    for top in (0, 10, Dropdown.ROWS * 2, len(items) - Dropdown.ROWS):
        d.top = top
        d.draw_list(surf, font)
        widths.add(d.list.width)
    assert widths == {font.size(items[-1][0])[0] + 24}


def test_without_copy_a_right_click_is_not_the_menus(menu):
    import pygame
    from hyp.app import Dropdown

    d, copied, picked, font = menu
    plain = Dropdown("datablocks", d.items, picked.append)
    plain.button, plain.open = d.button, True
    plain.draw_list(pygame.Surface((400, 300)), font)
    assert not click(plain, 3, 1)
    assert copied == [] and picked == [] and plain.open


def test_a_held_key_repeats_but_esc_and_enter_do_not(app):
    import pygame

    down = lambda k: pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")
    up = lambda k: pygame.event.Event(pygame.KEYUP, key=k, mod=0)
    assert pygame.key.get_repeat() == (400, 35), "on, as everywhere else"
    assert not app._repeated_(down(pygame.K_BACKSPACE)) and not app._repeated_(down(pygame.K_BACKSPACE)), "Backspace held repeats"
    assert not app._repeated_(down(pygame.K_ESCAPE)) and app._repeated_(down(pygame.K_ESCAPE)), "Esc held: once"
    app._repeated_(up(pygame.K_ESCAPE))
    assert not app._repeated_(down(pygame.K_ESCAPE)), "pressed again: again"


def test_the_box_keeps_its_hint_inside_it():
    import pygame
    from hyp.app import TextBox, wrap
    from hyp.think import HypThink

    pygame.font.init()
    font, surf = pygame.font.Font(None, 18), pygame.Surface((900, 600))
    box = TextBox((10, 10), HypThink.BOX_HINT)
    box.draw(surf, font)
    assert font.size(HypThink.BOX_HINT)[0] > TextBox.WIDTH - 20, "a hint too long for one line"
    assert all(font.size(ln)[0] <= TextBox.WIDTH - 20 for ln in wrap(font, box.hint, TextBox.WIDTH - 20))
    assert box.rect.width == TextBox.WIDTH and box.rect.height >= 2 * font.get_linesize() * 2


def test_hyp_gives_the_terminal_back_only_with_one_and_not_in_the_foreground(monkeypatch, tmp_path):
    from hyp import app as app_mod

    for var in ("CLAUDE_CONFIG_DIR", "HYP_CLAUDE_CONFIG_DIR"):
        monkeypatch.setenv(var, "")  # what main sets, put back after
    d = str(tmp_path)
    detached = []
    monkeypatch.setattr(app_mod, "_detach_", lambda argv: detached.append(argv) or 0)
    monkeypatch.delenv(app_mod.READY_FD, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    with pytest.raises(SystemExit) as done:
        app_mod.main(["--think", "--dir", d])
    assert done.value.code == 0 and detached == [["--think", "--dir", d]], "run again, in the background, as asked"
    from hyp.think import HypThink

    monkeypatch.setattr(HypThink, "__default_data__", classmethod(lambda cls, args: (_ for _ in ()).throw(RuntimeError("ran here"))))
    for argv in (["--think", "--dir", d, "--fg"], ["--think", "--dir", d]):
        if "--fg" not in argv:
            monkeypatch.setenv(app_mod.READY_FD, "99")  # the run in the background itself
        with pytest.raises(RuntimeError, match="ran here"):
            app_mod.main(argv)
    assert len(detached) == 1


def test_a_run_in_the_background_says_it_is_up_once():
    import os
    from hyp import app as app_mod

    r, w = os.pipe()
    os.environ[app_mod.READY_FD] = str(w)
    app_mod._say_ready_()
    app_mod._say_ready_()  # once only: the variable is gone, and the fd closed
    with os.fdopen(r, "rb") as f:
        assert f.read() == b"ok"
    assert app_mod.READY_FD not in os.environ


def test_a_start_that_fails_in_the_background_is_said_in_the_terminal(tmp_path, monkeypatch, capsys):
    from hyp import app as app_mod

    monkeypatch.setattr(app_mod.Hyp, "HOME", str(tmp_path))
    monkeypatch.setattr(app_mod.sys, "executable", sys.executable)
    code = app_mod._detach_(["--data", "ssh://no-such-host.invalid/corpus"])
    err = capsys.readouterr().err
    assert code == 1 and "cannot open the corpus ssh://no-such-host.invalid/corpus" in err
    assert len(list((tmp_path / "logs").glob("hyp-*.log"))) == 1


def test_a_docs_directorys_claude_runs_on_its_own_dot_claude_unless_one_is_named(monkeypatch, tmp_path):
    import os
    from hyp import app as app_mod
    from hyp.think import HypThink

    stop = classmethod(lambda cls, args: (_ for _ in ()).throw(RuntimeError(os.environ["CLAUDE_CONFIG_DIR"])))
    monkeypatch.setattr(HypThink, "__default_data__", stop)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "")
    monkeypatch.delenv("HYP_CLAUDE_CONFIG_DIR", raising=False)
    notes = tmp_path / "notes"
    notes.mkdir()
    with pytest.raises(RuntimeError, match=re.escape(str(notes / ".claude"))):
        app_mod.main(["--think", "--dir", str(notes), "--fg"])
    assert (notes / ".claude").is_dir(), "made, if missing"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("HYP_CLAUDE_CONFIG_DIR", str(elsewhere))
    with pytest.raises(RuntimeError, match=re.escape(str(elsewhere))):
        app_mod.main(["--think", "--dir", str(notes), "--fg"])
    with pytest.raises(SystemExit):
        app_mod.main(["--think", "--dir", str(notes), "--fg", "--claude-config-dir", str(tmp_path / "missing")])


def test_an_ssh_corpus_that_cannot_be_reached_says_what_its_proxy_command_said(tmp_path):
    from hyp import app as app_mod

    config = tmp_path / "config"
    config.write_text("Host lake\n"
                      "    ProxyCommand sh -c 'echo \"credentials have expired: run anyscale login\" >&2; exit 1'\n")
    said = app_mod._ssh_diagnosis_("ssh://lake/datalake/.hyp", {"config": str(config)})
    assert said is not None and "credentials have expired: run anyscale login" in said
    assert app_mod._ssh_diagnosis_(str(tmp_path), {"config": str(config)}) is None, "a local corpus: no ssh to ask"


@pytest.fixture
def wide(app):
    """An unwrapped viewer over the app, its lines far wider than the window, its first 10 columns frozen; drawn once."""
    from hyp.app import TextViewer

    v = TextViewer("t", "\n".join(f"row {i:02d} │ " + "".join(f"cell{j:03d} " for j in range(80)) for i in range(5)),
                   wrap=False, freeze=10)
    app.push_viewer(v)
    app.draw(0)
    return v


def test_an_unwrapped_line_is_one_row_and_has_a_scrollbar(wide):
    assert len(wide.lines(40)) == 5, "never wrapped"
    assert wide._hbar is not None and wide._hbar[2] > 0


def test_a_sideways_swipe_and_shift_with_the_wheel_scroll_across(wide, monkeypatch):
    import pygame

    wide.handle(pygame.event.Event(pygame.MOUSEWHEEL, x=2, y=0, precise_x=2.0, precise_y=0.0))
    assert wide.left == 8 and wide.top == 0
    monkeypatch.setattr(pygame.key, "get_mods", lambda: pygame.KMOD_SHIFT)
    # Shift with a wheel the system has already turned sideways -- macOS does -- is not turned back.
    wide.handle(pygame.event.Event(pygame.MOUSEWHEEL, x=1, y=0, precise_x=1.0, precise_y=0.0))
    assert wide.left == 12
    wide.handle(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1, precise_x=0.0, precise_y=1.0))
    assert wide.left == 16, "a wheel the system left as it was, turned sideways"


def test_dragging_the_scrollbar_scrolls_across_and_does_not_select(wide):
    import pygame

    track, thumb, most = wide._hbar
    mouse(wide, pygame.MOUSEBUTTONDOWN, thumb.center)
    mouse(wide, pygame.MOUSEMOTION, (track.right + 50, thumb.centery))
    mouse(wide, pygame.MOUSEBUTTONUP, (track.right + 50, thumb.centery))
    assert wide.left == most and wide.selection() is None
    mouse(wide, pygame.MOUSEBUTTONDOWN, (track.x + 1, track.centery))  # the track, left of the thumb: it jumps there
    mouse(wide, pygame.MOUSEBUTTONUP, (track.x + 1, track.centery))
    assert wide.left == 0


def test_the_frozen_columns_stay_and_a_selection_past_them_is_of_the_text_scrolled_to(wide):
    import pygame

    wide.scroll_across(20)
    mouse(wide, pygame.MOUSEBUTTONDOWN, at(wide, 0, 0))
    mouse(wide, pygame.MOUSEMOTION, at(wide, 0, 6))
    mouse(wide, pygame.MOUSEBUTTONUP, at(wide, 0, 6))
    assert wide.selected_text() == "row 00", "the frozen columns: where they are"
    mouse(wide, pygame.MOUSEBUTTONDOWN, at(wide, 0, 10))
    mouse(wide, pygame.MOUSEMOTION, at(wide, 0, 17))
    mouse(wide, pygame.MOUSEBUTTONUP, at(wide, 0, 17))
    assert wide.selected_text() == wide.paras[0][30:37], "past them: 20 columns on"


# -- a long dropdown's scrollbar ------------------------------------------------


def _long_menu_(n):
    """An open dropdown of *n* items, drawn once; and what was picked from it."""
    import pygame
    from hyp.app import Dropdown

    pygame.font.init()
    picked = []
    d = Dropdown("ls", [(f"topic{i}", i) for i in range(n)], picked.append)
    d.button, d.open = pygame.Rect(10, 10, 60, 16), True
    d.draw_list(pygame.Surface((400, 600)), pygame.font.Font(None, 16))
    return d, picked


def _press_(d, kind, pos):
    import pygame

    if kind == pygame.MOUSEMOTION:
        return d.handle(pygame.event.Event(kind, pos=pos, rel=(0, 0), buttons=(1, 0, 0)))
    return d.handle(pygame.event.Event(kind, button=1, pos=pos))


def test_a_long_dropdown_has_a_scrollbar_and_a_short_one_none():
    d, _ = _long_menu_(100)
    track, thumb, most = d._vbar
    assert most == 100 - d.ROWS and track.right <= d.list.right and track.h > thumb.h
    short, _ = _long_menu_(5)
    assert short._vbar is None


def test_dragging_the_thumb_to_the_bottom_shows_the_last_rows():
    import pygame

    d, picked = _long_menu_(100)
    track, thumb, most = d._vbar
    assert _press_(d, pygame.MOUSEBUTTONDOWN, thumb.center)
    assert d.top == 0, "a press on the thumb does not move it"
    assert _press_(d, pygame.MOUSEMOTION, (thumb.centerx, track.bottom + 50))
    assert d.top == most
    assert _press_(d, pygame.MOUSEBUTTONUP, (thumb.centerx, track.bottom + 50))
    assert d.open and picked == [] and d.vdrag is None


def test_a_press_on_the_track_jumps_and_drags_on():
    import pygame

    d, picked = _long_menu_(100)
    track, thumb, most = d._vbar
    assert _press_(d, pygame.MOUSEBUTTONDOWN, (track.centerx, track.centery))
    mid = d.top
    assert 0 < mid < most
    # Not redrawn: the thumb is where the list is scrolled to now.
    assert _press_(d, pygame.MOUSEMOTION, (track.centerx, track.centery - 10))
    assert d.top < mid
    _press_(d, pygame.MOUSEBUTTONUP, (track.centerx, track.centery - 10))
    assert d.open and picked == []
    # Pressed again on the thumb where it is now, without a draw between: no jump.
    top = d.top
    _press_(d, pygame.MOUSEBUTTONDOWN, d._thumb_().center)
    assert d.top == top


def test_a_long_dropdown_still_picks_and_scrolls_by_wheel():
    import pygame

    d, picked = _long_menu_(100)
    assert d.handle(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-3, precise_y=-3.0))
    assert d.top == 3
    assert d.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(d.list.x + 12, d.list.y + 4 + d.row_h // 2)))
    assert picked == [3] and not d.open


def test_a_long_popup_on_the_disk_is_dragged_by_its_scrollbar(app):
    import pygame

    picked = []
    app.open_popup([(f"item{i}", i) for i in range(100)], picked.append, (20, 20))
    app.popup.draw_list(pygame.Surface((400, 600)), pygame.font.Font(None, 16))
    track, thumb, most = app.popup._vbar
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=thumb.center), 0)
    app.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=(thumb.centerx, track.bottom + 50), rel=(0, 0), buttons=(1, 0, 0)), 0)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(thumb.centerx, track.bottom + 50)), 0)
    assert app.popup is not None and app.popup.top == most and app.popup.vdrag is None and picked == []


def _field_(text="tag=sctx"):
    import pygame
    from hyp.app import TextField

    pygame.font.init()
    f = TextField("filter", lambda t: None, text=text)
    f.draw_button(pygame.Surface((600, 60)), pygame.font.Font(None, 18), 10, 10, (255, 255, 255))
    return f


def _key_(f, key, mod=0):
    import pygame

    f.handle(pygame.event.Event(pygame.KEYDOWN, key=key, mod=mod))


def test_a_text_fields_cursor_moves_by_keys_and_edits_happen_there(monkeypatch):
    import pygame

    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    f = _field_("tag=sctx")
    f.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=f.button.center))
    assert f.editing and f.cursor == 8
    _key_(f, pygame.K_LEFT)
    _key_(f, pygame.K_LEFT)
    f.handle(pygame.event.Event(pygame.TEXTINPUT, text="X"))
    assert f.text == "tag=scXtx"
    _key_(f, pygame.K_HOME)
    _key_(f, pygame.K_DELETE)
    assert f.text == "ag=scXtx" and f.cursor == 0
    _key_(f, pygame.K_END)
    _key_(f, pygame.K_BACKSPACE)
    assert f.text == "ag=scXt"
    _key_(f, pygame.K_LEFT, pygame.KMOD_META)
    assert f.cursor == 0


def test_a_click_in_a_text_field_being_edited_places_the_cursor(monkeypatch):
    import pygame

    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    f = _field_("abcdefgh")
    f.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=f.button.center))
    x = f._text_x + f._font.size("abc")[0]
    f.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, f.button.centery)))
    assert f.cursor == 3


@pytest.fixture
def tall(app):
    """A viewer over the app, its text far longer than the window; drawn once."""
    from hyp.app import TextViewer

    v = TextViewer("t", "\n".join(f"line {i:03d}" for i in range(400)))
    app.push_viewer(v)
    app.draw(0)
    return v


def test_text_longer_than_the_window_has_a_scrollbar_down_the_right(tall):
    track, thumb, most = tall._vbar
    assert most == len(tall.lines(80)) - tall._body[4] > 0
    assert track.h == tall._body[4] * tall._body[2], "as tall as the text shown"
    assert thumb.top == track.top and thumb.h < track.h, "at the top, where the text is"


def test_dragging_the_scrollbar_scrolls_the_text_and_does_not_select(tall):
    import pygame

    track, thumb, most = tall._vbar
    mouse(tall, pygame.MOUSEBUTTONDOWN, thumb.center)
    mouse(tall, pygame.MOUSEMOTION, (thumb.centerx, track.bottom + 50))
    mouse(tall, pygame.MOUSEBUTTONUP, (thumb.centerx, track.bottom + 50))
    assert tall.top == most and tall.selection() is None
    mouse(tall, pygame.MOUSEBUTTONDOWN, (track.centerx, track.y + 1))  # the track, above the thumb: it jumps there
    mouse(tall, pygame.MOUSEBUTTONUP, (track.centerx, track.y + 1))
    assert tall.top == 0


def test_text_that_fits_has_no_scrollbar(app):
    from hyp.app import TextViewer

    v = TextViewer("t", "one\ntwo\nthree")
    app.push_viewer(v)
    app.draw(0)
    assert v._vbar is None


def test_text_taller_than_the_window_is_still_selected_across_its_redraws(app, monkeypatch):
    """It is wrapped once a frame, to one width: wrapping it twice -- full, then narrower for the scrollbar -- dropped the selection every frame."""
    import pygame

    from hyp.app import TextViewer

    v = TextViewer("t", "\n".join(f"line {i:03d} some words on it" for i in range(400)))
    app.push_viewer(v)
    app.draw(0)
    tx, top, lh, cw, rows, _ = v._body
    at = lambda c: (tx + c * cw, top + 2 * lh + lh // 2)  # noqa: E731
    mouse(v, pygame.MOUSEBUTTONDOWN, at(2))
    mouse(v, pygame.MOUSEMOTION, at(8))
    mouse(v, pygame.MOUSEBUTTONUP, at(8))
    assert v.selection() == ((2, 2), (2, 8))
    app.draw(0)
    assert v.selection() == ((2, 2), (2, 8)), "the redraw keeps it"
    assert v.selected_text() == "ne 002"

    monkeypatch.setattr(pygame.key, "get_mods", lambda: pygame.KMOD_META)
    v.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a))
    app.draw(0)
    assert v.selection()[0] == (0, 0) and v.selection()[1][0] == len(v._wrapped[2]) - 1, "Cmd+A, kept over a redraw"


def test_a_click_on_a_link_of_tall_text_calls_it(app):
    import pygame

    from hyp.app import TextViewer

    called = []
    v = TextViewer("t", "\n".join(["head"] + [f"line {i}" for i in range(400)] + ["… click here"]))
    v.link = lambda line: (lambda: called.append(line)) if line.startswith("…") else None
    app.push_viewer(v)
    app.draw(0)
    tx, top, lh, cw, rows, _ = v._body
    v.top = len(v._wrapped[2]) - rows
    app.draw(0)
    row = len(v._wrapped[2]) - 1 - v.top
    pos = (tx + 2 * cw, top + row * lh + lh // 2)
    mouse(v, pygame.MOUSEBUTTONDOWN, pos)
    app.draw(0)                                  # as the app redraws between the press and the release
    mouse(v, pygame.MOUSEBUTTONUP, pos)
    assert called == ["… click here"]


def test_a_click_on_a_span_of_a_line_calls_that_spans_link(app):
    import pygame

    from hyp.app import TextViewer

    called = []
    v = TextViewer("t", "aaaa1111 │ bbbb2222\nrow      │ 1", wrap=False)
    v.link_spans = lambda line: [(0, 8, lambda: called.append("a")), (11, 19, lambda: called.append("b"))] if "│ bbbb" in line else []
    app.push_viewer(v)
    app.draw(0)
    tx, top, lh, cw, _, _ = v._body

    def click(col, row=0):
        pos = (tx + col * cw, top + row * lh + lh // 2)
        mouse(v, pygame.MOUSEBUTTONDOWN, pos)
        app.draw(0)
        mouse(v, pygame.MOUSEBUTTONUP, pos)

    click(2)
    click(13)
    click(9)                                     # the separator between them: no link
    click(2, row=1)                              # a line with no spans
    assert called == ["a", "b"]


def test_a_span_the_wrap_moves_or_cuts_is_a_link_on_every_row_it_is_on(app):
    from hyp.app import TextViewer

    h = "ab12" * 16
    v = TextViewer("t", f"{' ' * 12}'hash': '{h}'")
    first = v.paras[0].index(h)
    v.link_spans = lambda line: [(first, first + len(h), "link")]
    for cols in (120, 80, 40):  # whole; moved to the next row; cut
        rows = v.lines(cols)
        linked = "".join(row[a:b] for r, row in enumerate(rows) for a, b, _ in v._spans_(r))
        assert linked == h and (len(rows) > 1) == (cols < 120)


def test_a_pinned_list_stays_open_through_a_click_off_it_until_its_x(app):
    import pygame

    from hyp.app import Dropdown

    picked = []
    menu = Dropdown("", [("one", 1), ("two", 2)], picked.append, pinned=True, keep_open=True)
    menu.button = pygame.Rect(40, 40, 0, 0)
    menu.open = True
    surf = pygame.Surface((800, 600))
    menu.draw_list(surf, app.small)

    row = pygame.Rect(menu.list.x + 1, menu.list.y + 4, menu.list.width - 2, menu.row_h)
    assert menu.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=row.center)) is True
    assert picked == [1] and menu.open, "picked, and still open"
    assert menu.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(600, 500))) is False, \
        "off it: not its click, and it stays"
    assert menu.open
    assert menu.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)) is False, "Esc is the window's"
    assert menu.open

    menu.draw_list(surf, app.small)
    assert menu.closer.width > 0 and menu.list.contains(menu.closer)
    assert menu.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=menu.closer.center)) is True
    assert not menu.open, "its x closes it"


def test_a_popup_stands_over_the_window_it_was_asked_from_and_under_what_is_opened_from_it(app):
    """So that a pinned list is in view over its window, what is picked from it is read over the list, and the list is there again when that closes."""
    import pygame

    from hyp.app import TextViewer

    picked = []
    asked = TextViewer("asked from", "a line")
    app.push_viewer(asked)
    app.open_popup([("one", 1)], picked.append, (400, 300), pinned=True)   # where the next window will cover it
    assert not app._over_popup_(), "nothing opened from it yet: it is drawn over every window"
    v = TextViewer("t", "a line")
    app.push_viewer(v)
    app.draw(0)
    assert app._over_popup_() == [v], "the window opened from it is drawn over it"

    inside = app.popup.list.center
    assert v.rect.collidepoint(inside), "the window covers the list here"
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=inside), 0)
    assert picked == [], "the window is what is in view there: the click is its"
    assert app.popup is not None and app.popup.open

    app.viewers.pop()
    app.draw(0)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.popup.list.center), 0)
    assert picked == [1], "with the window closed, the list is there to pick from again"


def test_a_click_off_a_pinned_popup_reaches_the_window_under_it(app):
    import pygame

    from hyp.app import TextViewer

    v = TextViewer("t", "a line\nanother")
    app.push_viewer(v)
    app.open_popup([("one", 1)], lambda v: None, (40, 40), pinned=True)
    app.draw(0)
    assert app.popup is not None
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=v.close.center), 0)
    assert app.popup is not None, "the popup outlives the window it was over"
    assert not app.viewers, "and the click closed that window"


LONG = "tag=sc_vplan_open_loop:gatik-fleet-nov-2026_val_w6s1hz, tag~=sc_q, spec=qwen-drive-1.0-4b"


def _drawn_(f, n=1):
    """*f* drawn *n* times more; what it shows first."""
    import pygame

    for _ in range(n):
        f.draw_button(pygame.Surface((600, 60)), pygame.font.Font(None, 18), 10, 10, (255, 255, 255))
    return f.first


@pytest.fixture
def held(monkeypatch):
    """The mouse, where `held["at"]` says; a tenth of a second passes at each look at the clock."""
    import hyp.app as module

    state = {"at": (-100, -100), "now": 100.0}
    monkeypatch.setattr(module, "mouse_pos", lambda: state["at"])

    def later():
        state["now"] += 0.1
        return state["now"]

    monkeypatch.setattr(module.time, "monotonic", later)
    return state


@pytest.mark.parametrize("editing", [False, True])
def test_a_text_field_scrolls_while_the_mouse_is_held_at_either_end(held, editing):
    f = _field_(LONG)
    f.editing = editing
    most = _drawn_(f)
    assert most > 0 and not f.scrolling, "its end in view, with the cursor"

    held["at"] = (f._text_x + 2, f.button.centery)
    assert 0 < _drawn_(f, 4) < most and f.scrolling, "on its way, and drawn again for it"
    assert _drawn_(f, 60) == 0 and not f.scrolling, "all the way to the start, the cursor left where it was"
    assert f.cursor == len(LONG)

    held["at"] = (f.button.right - 3, f.button.centery)
    assert _drawn_(f, 60) == most and not f.scrolling

    held["at"] = f.button.center
    assert _drawn_(f, 5) == most, "in the middle, nothing moves"


def test_a_click_in_a_text_field_scrolled_by_the_mouse_places_the_cursor_where_it_shows(held, monkeypatch):
    import pygame

    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    f = _field_(LONG)
    held["at"] = (f._text_x + 2, f.button.centery)
    _drawn_(f, 60)
    x = f._text_x + f._font.size("tag")[0]
    f.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, f.button.centery)))
    assert f.editing and f.cursor == 3

    # Typing with the mouse still there: the text follows the cursor, not the mouse.
    _key_(f, pygame.K_END)
    end = _drawn_(f)
    assert end > 0 and _drawn_(f, 10) == end
    held["at"] = (f._text_x + 3, f.button.centery)
    assert _drawn_(f, 10) < end, "till the mouse moves again"


def test_the_wheel_over_a_text_field_scrolls_it(held, monkeypatch):
    import pygame

    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    f = _field_(LONG)
    most = _drawn_(f)
    wheel = pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1, precise_x=0.0, precise_y=1.0)
    assert not f.handle(wheel), "the mouse elsewhere: not its"
    held["at"] = f.button.center
    assert f.handle(wheel) and _drawn_(f) == most - 3


def _drag_(f, held, x0, x1, release=True):
    """The mouse pressed in *f* at *x0*, taken to *x1*, and let go."""
    import pygame

    y = f.button.centery
    held["at"] = (x0, y)
    f.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x0, y)))
    for x in ((x0 + x1) // 2, x1):
        held["at"] = (x, y)
        assert f.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=(x, y), rel=(0, 0), buttons=(1, 0, 0)))
    if release:
        assert f.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(x1, y)))


@pytest.fixture
def clipboard(monkeypatch):
    """The clipboard, a test's own: a list, its last what is on it."""
    import pygame
    import hyp.app as module

    held = []
    monkeypatch.setattr(module, "_copy_", lambda text: held.append(text) or True)
    monkeypatch.setattr(pygame.scrap, "get_text", lambda: held[-1])
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    return held


def test_the_mouse_dragged_in_a_text_field_selects_and_takes_the_cursor_along(held, clipboard):
    import pygame
    from hyp.app import TextField

    f = _field_("tag=sctx, x=1")
    x = lambda i: f._text_x + f._font.size(f.text[:i])[0]
    _drag_(f, held, x(4), x(8))  # the first click of all: where it is, not at the end
    assert f.selection() == (4, 8) and f.cursor == 8
    surf = pygame.Surface((600, 60))
    f.draw_button(surf, f._font, 10, 10, (255, 255, 255))
    colors = {tuple(surf.get_at((i, f.button.y + 3)))[:3] for i in range(x(4), x(8))}
    assert TextField.SELECTION in colors and tuple(surf.get_at((x(3), f.button.y + 3)))[:3] != TextField.SELECTION
    _key_(f, pygame.K_c, pygame.KMOD_META)
    assert clipboard == ["sctx"] and f.text == "tag=sctx, x=1"
    f.handle(pygame.event.Event(pygame.TEXTINPUT, text="Q"))
    assert f.text == "tag=Q, x=1" and f.cursor == 5 and f.selection() is None
    held["now"] += 10
    _drag_(f, held, x(7), x(0))
    assert f.selection() == (0, 7) and f.cursor == 0, "leftwards too"
    _key_(f, pygame.K_x, pygame.KMOD_META)
    assert f.text == "x=1" and clipboard[-1] == "tag=Q, "
    _key_(f, pygame.K_END)
    _key_(f, pygame.K_v, pygame.KMOD_META)
    assert f.text == "x=1tag=Q, "


def test_a_drag_past_the_end_of_a_text_field_scrolls_and_selects_on(held, clipboard):
    f = _field_(LONG)
    most = _drawn_(f)
    _drag_(f, held, f.button.right - 60, f.button.x - 200, release=False)
    began = f.anchor
    assert most < began < len(LONG) and f.cursor == most
    assert _drawn_(f, 60) == 0 and f.selection() == (0, began)


def test_a_click_at_the_end_of_a_text_field_neither_scrolls_nor_selects(held, clipboard):
    import pygame

    f = _field_(LONG)
    most = _drawn_(f)
    held["at"] = (f._text_x + 2, f.button.centery)
    f.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=held["at"]))
    assert _drawn_(f, 10) == most and f.cursor == most and f.selection() is None


def test_keys_and_a_double_click_select_in_a_text_field(held, clipboard):
    import pygame

    f = _field_("tag=sctx, x=1")
    pos = (f._text_x + f._font.size("tag=sc")[0], f.button.centery)
    for _ in range(2):
        f.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
        f.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pos))
    assert f.selection() == (4, 8)
    _key_(f, pygame.K_LEFT)
    assert f.selection() is None and f.cursor == 4, "to the selection's start"
    _key_(f, pygame.K_RIGHT, pygame.KMOD_SHIFT)
    _key_(f, pygame.K_RIGHT, pygame.KMOD_SHIFT)
    assert f.selection() == (4, 6)
    _key_(f, pygame.K_BACKSPACE)
    assert f.text == "tag=tx, x=1" and f.cursor == 4
    _key_(f, pygame.K_a, pygame.KMOD_META)
    assert f.selection() == (0, len(f.text))
    _key_(f, pygame.K_DELETE)
    assert f.text == "" and f.editing


class Selectable(Hyp):
    """Points that can be selected, and one thing to do with them."""

    def __selection_items__(self, picked):
        return [("count", lambda: self.done.append(list(picked)))]


@pytest.fixture
def selectable(monkeypatch):
    """Three points on the disk, by key, the mouse nowhere; `click(pos, mods, button)` and `drag(a, b, mods)` work it."""
    import numpy as np
    import pygame
    from types import SimpleNamespace as NS

    import hyp.app as module

    app = Selectable(engine=None, worker=Worker())
    app.done, app.mouse, app.mods = [], (-100, -100), 0
    monkeypatch.setattr(module, "mouse_pos", lambda: app.mouse)
    monkeypatch.setattr(pygame.key, "get_mods", lambda: app.mods)

    def snap(*which):
        at = {"a": 0.1 + 0j, "b": -0.3 + 0.2j, "c": 0.5 + 0.5j}
        return NS(positions=np.array([at[k] for k in which]), summaries=list(which), texts=list(which),
                  neighbors=[[] for _ in which], points=[{"key": k} for k in which])

    def send(kind, pos, **kw):
        app.mouse = pos
        app.draw(0)                         # what the mouse is over is found as the disk is drawn
        app.handle(pygame.event.Event(kind, pos=pos, **kw), 0)

    def click(pos, mods=0, button=1):
        app.mods = mods
        send(pygame.MOUSEBUTTONDOWN, pos, button=button)
        send(pygame.MOUSEBUTTONUP, pos, button=button)

    def drag(a, b, mods=0):
        app.mods = mods
        send(pygame.MOUSEBUTTONDOWN, a, button=1)
        send(pygame.MOUSEMOTION, b, rel=(0, 0), buttons=(1, 0, 0))
        send(pygame.MOUSEBUTTONUP, b, button=1)

    def at(i):
        x, y = app.to_screen(app.display(app.snap.positions, app.view.isometry(0)))
        return int(x[i]), int(y[i])

    app.snap = snap("a", "b", "c")
    app.make, app.click, app.drag, app.at = snap, click, drag, at
    return app


def test_points_are_selected_by_ctrl_click_and_shift_drag_together(selectable):
    import pygame

    app = selectable
    before = app.view.isometry(0)(0j)
    app.click(app.at(2), pygame.KMOD_CTRL)
    assert app.selection() == [2]
    (ax, ay), (bx, by) = app.at(0), app.at(1)
    app.drag((min(ax, bx) - 12, min(ay, by) - 12), (max(ax, bx) + 12, max(ay, by) + 12), pygame.KMOD_SHIFT)
    assert app.selection() == [0, 1, 2], "added to what was selected"
    app.click(app.at(1), pygame.KMOD_META)
    assert app.selection() == [0, 2], "a second click: no longer"
    app.click(app.at(1), pygame.KMOD_SHIFT)
    assert app.selection() == [0, 1, 2], "a Shift click that drags nothing is a click"
    assert app.view.isometry(0)(0j) == before and app.view.anim is None, "the disk does not move under it"
    assert app.marquee is None and not app.viewers
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE), 0)
    assert app.selection() == []


def test_a_right_click_lists_what_can_be_done_with_the_points_selected(selectable):
    import pygame

    app = selectable
    app.click(app.at(0), pygame.KMOD_CTRL)
    app.click(app.at(0), button=3)
    assert app.popup is None and len(app.viewers) == 1, "one selected is just the point"
    app.viewers = []
    app.click(app.at(1), pygame.KMOD_CTRL)
    app.click(app.at(2), button=3)
    assert app.popup is None and len(app.viewers) == 1, "a point not selected is itself still"
    app.viewers = []
    app.click(app.at(1), button=3)
    assert [text for text, _ in app.popup.current()] == ["count", "select none   Esc"]
    app.draw(0)
    app.popup.select(app.popup.current()[0][1])
    assert app.done == [[0, 1]]
    app.popup.select(app.popup.current()[1][1])
    assert app.selection() == []


def test_the_selection_is_kept_by_key_as_the_points_are_read_again(selectable):
    import pygame

    app = selectable
    app.click(app.at(0), pygame.KMOD_CTRL)
    app.click(app.at(2), pygame.KMOD_CTRL)
    app.on_snapshot(app.make("c", "b"), None, 0)
    assert app.selection() == [0] and app.selected == {"c"}, "the one gone is no longer selected"


def test_points_are_not_selected_where_nothing_can_be_done_with_them(placed, monkeypatch):
    import pygame

    monkeypatch.setattr(pygame.key, "get_mods", lambda: pygame.KMOD_CTRL)
    placed.draw(0)
    placed.hover = 0
    placed.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(450, 300)), 0)
    assert placed.selection() == []


def test_a_tooltip_breaks_a_name_too_long_for_it_rather_than_cut_it():
    import pygame
    from hyp.app import _wrap_

    pygame.font.init()
    font = pygame.font.Font(None, 16)
    name = "sctx.dbx.pipelines.sc_vplan_open_loop:gatik-fleet-nov-2026_val_w6s1hz_qwen-drive-1.0-4b_reasoning_tuned_ctxdet"
    lines = _wrap_(font, f"{name} and more", 200)
    assert len(lines) > 2 and "".join(lines).replace("and more", " and more") .startswith(name) and "…" not in "".join(lines)
    assert all(font.size(line)[0] <= 200 for line in lines)
    assert lines[0][-1] in "_-:./", "broken after a separator"
