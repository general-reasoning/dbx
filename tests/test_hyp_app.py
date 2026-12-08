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


def test_the_points_menu_is_cut_short(placed, monkeypatch):
    from hyp import app as app_mod

    monkeypatch.setattr(app_mod, "POINTS_MENU_LIMIT", 2)
    items = placed._points_items_()
    assert [i for _, i in items] == [1, 2, None] and "1 more" in items[-1][0]
    placed.go_to(None)  # the note picks nothing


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
    from hyp.docs import HypDocs

    pygame.font.init()
    font, surf = pygame.font.Font(None, 18), pygame.Surface((900, 600))
    box = TextBox((10, 10), HypDocs.BOX_HINT)
    box.draw(surf, font)
    assert font.size(HypDocs.BOX_HINT)[0] > TextBox.WIDTH - 20, "a hint too long for one line"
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
        app_mod.main(["--docs", "--dir", d])
    assert done.value.code == 0 and detached == [["--docs", "--dir", d]], "run again, in the background, as asked"
    from hyp.docs import HypDocs

    monkeypatch.setattr(HypDocs, "__default_data__", classmethod(lambda cls, args: (_ for _ in ()).throw(RuntimeError("ran here"))))
    for argv in (["--docs", "--dir", d, "--fg"], ["--docs", "--dir", d]):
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
    from hyp.docs import HypDocs

    stop = classmethod(lambda cls, args: (_ for _ in ()).throw(RuntimeError(os.environ["CLAUDE_CONFIG_DIR"])))
    monkeypatch.setattr(HypDocs, "__default_data__", stop)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "")
    monkeypatch.delenv("HYP_CLAUDE_CONFIG_DIR", raising=False)
    notes = tmp_path / "notes"
    notes.mkdir()
    with pytest.raises(RuntimeError, match=re.escape(str(notes / ".claude"))):
        app_mod.main(["--docs", "--dir", str(notes), "--fg"])
    assert (notes / ".claude").is_dir(), "made, if missing"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("HYP_CLAUDE_CONFIG_DIR", str(elsewhere))
    with pytest.raises(RuntimeError, match=re.escape(str(elsewhere))):
        app_mod.main(["--docs", "--dir", str(notes), "--fg"])
    with pytest.raises(SystemExit):
        app_mod.main(["--docs", "--dir", str(notes), "--fg", "--claude-config-dir", str(tmp_path / "missing")])


def test_an_ssh_corpus_that_cannot_be_reached_says_what_its_proxy_command_said(tmp_path):
    from hyp import app as app_mod

    config = tmp_path / "config"
    config.write_text("Host lake\n"
                      "    ProxyCommand sh -c 'echo \"credentials have expired: run anyscale login\" >&2; exit 1'\n")
    said = app_mod._ssh_diagnosis_("ssh://lake/datalake/.hyp", {"config": str(config)})
    assert said is not None and "credentials have expired: run anyscale login" in said
    assert app_mod._ssh_diagnosis_(str(tmp_path), {"config": str(config)}) is None, "a local corpus: no ssh to ask"
