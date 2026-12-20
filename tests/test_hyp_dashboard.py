import re
from types import SimpleNamespace

import pytest

from hyp import dashboard

HOME = "/lake"
LAMBDA = "sftp://host/lake"
TEXT = f"""<!-- dbx-dashboard: 4
datalake: {HOME}
datalakes:
  lambda: {LAMBDA}
anchor_prefix: pkg.
-->
# DASHBOARD

## Running

| cluster | job | agent | entrypoint | pipeline hash | dbx session | when | comment |
|---|---|---|---|---|---|---|---|
| Lambda | `f1bae` | sctx | `run('p')` | `2eb65a0e` | `67388d86` | now | x <!-- dbx: lake=lambda hash=2eb65a0e{'1' * 56} session=67388d86-aaaa --> |
| Crusoe + Lambda | `a1` / `b2` | vx | `run('q')` | `c1b41cf3` | `7a65493b` / `4cfde8fd` | now | <!-- dbx: lake=home hash=-- session=7a65493b-bbbb --> <!-- dbx: lake=lambda hash=-- session=4cfde8fd-cccc --> |
| Crusoe | `0a931` | vx | `run('r')` | -- | -- | then | none |

## Shipments

| direction | datablocks | datablock hash | what | size | dbx session | state | comment |
|---|---|---|---|---|---|---|---|
| Lambda → here | Train, Clips | `79fc7add`, `7a3917dc` | weights | 9 GB | `35c818c0` | done | |
| here → Lambda | -- | -- | nothing | 0 | -- | proposed | |
"""


@pytest.fixture(autouse=True)
def hyp_home(tmp_path, monkeypatch):
    """~/.hyp a test's own: what hyp keeps there -- the filter history -- is not the user's."""
    from hyp.app import Hyp

    monkeypatch.setattr(Hyp, "HOME", str(tmp_path / ".hyp"))


def by_text():
    head, shown, links = dashboard.links(TEXT)
    return head, shown, {line[a:b]: k for line, spans in links.items() for a, b, k in spans}


def test_header():
    head, _, _ = by_text()
    assert head == {"version": 4, "datalake": HOME, "datalakes": {"lambda": LAMBDA}, "anchor_prefix": "pkg."}


def test_comments_hidden_and_full_values_used():
    _, shown, got = by_text()
    assert "dbx:" not in shown
    assert got["2eb65a0e"] == ("pipeline", "2eb65a0e" + "1" * 56, LAMBDA)
    assert got["67388d86"] == ("session", "67388d86-aaaa", LAMBDA)


def test_twins_each_their_own_lake():
    _, _, got = by_text()
    assert got["c1b41cf3"] == ("pipeline", "c1b41cf3", HOME)  # hash=--: the prefix
    assert got["7a65493b"] == ("session", "7a65493b-bbbb", HOME)
    assert got["4cfde8fd"] == ("session", "4cfde8fd-cccc", LAMBDA)


def test_shipments_classes_and_hashes_in_order():
    _, _, got = by_text()
    assert got["79fc7add"] == ("datablock", "pkg.Train", "79fc7add", HOME)
    assert got["7a3917dc"] == ("datablock", "pkg.Clips", "7a3917dc", HOME)
    assert got["35c818c0"] == ("session", "35c818c0", HOME)


def test_no_links_without_values_or_header():
    _, _, got = by_text()
    assert not any(k[1] in ("pkg.--", "--") for k in got.values())
    head, shown, links = dashboard.links(TEXT.split("-->", 1)[1])
    assert head is None and links == {}
    head, _, links = dashboard.links(TEXT.replace("dbx-dashboard: 4", "dbx-dashboard: 3"))
    assert head["version"] == 3 and links == {}


def test_without_comment_a_cluster_names_its_lake():
    text = TEXT.replace(f"<!-- dbx: lake=lambda hash=2eb65a0e{'1' * 56} session=67388d86-aaaa -->", "")
    _, _, links = dashboard.links(text)
    got = {line[a:b]: k for line, spans in links.items() for a, b, k in spans}
    assert got["2eb65a0e"] == ("pipeline", "2eb65a0e", LAMBDA)


def test_cli_needs_journal_and_a_file(tmp_path, monkeypatch):
    from hyp.app import main

    monkeypatch.delenv("DBX_DASHBOARD", raising=False)
    with pytest.raises(SystemExit):
        main(["--dashboard", str(tmp_path / "D.md")])  # no --journal
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        main(["--journal", "--dashboard"])  # no dbx/DASHBOARD.md here, no DBX_DASHBOARD


def test_cli_dashboard_precedence(tmp_path, monkeypatch):
    from hyp import app

    seen = []
    monkeypatch.setattr(app, "_detach_", lambda argv: 0)
    monkeypatch.setattr(app.sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv(app.READY_FD, raising=False)
    monkeypatch.setattr(app.argparse.ArgumentParser, "parse_args",
                        lambda self, argv, _p=app.argparse.ArgumentParser.parse_args: seen.append(_p(self, argv)) or seen[-1])
    monkeypatch.chdir(tmp_path)

    def dashboard_of(*argv):
        try:
            app.main(["--journal", *argv])
        except SystemExit:
            pass
        return seen[-1].dashboard

    monkeypatch.delenv("DBX_DASHBOARD", raising=False)
    assert dashboard_of() is None
    monkeypatch.setenv("DBX_DASHBOARD", "ssh://h/D.md|port=2")
    assert dashboard_of() == "ssh://h/D.md|port=2"
    (tmp_path / "dbx").mkdir()
    (tmp_path / "dbx" / "DASHBOARD.md").write_text("x")
    assert dashboard_of() == str(tmp_path / "dbx" / "DASHBOARD.md")
    assert dashboard_of("--dash", "ssh://other/D.md") == "ssh://other/D.md"


def test_split_location():
    assert dashboard.split_location("ssh://h/a/D.md|config=c;port=22", {"port": "2", "x": "1"}) == \
        ("ssh://h/a/D.md", {"port": "22", "x": "1", "config": "c"})
    assert dashboard.split_location("/a/D.md", {"x": "1"}) == ("/a/D.md", {"x": "1"})
    assert dashboard.split_location("/a|b/D.md") == ("/a|b/D.md", {})


def test_header_lakes_keep_their_options():
    text = TEXT.replace(f"lambda: {LAMBDA}", f"lambda: '{LAMBDA}|port=2222'")
    _, _, links = dashboard.links(text)
    got = {line[a:b]: k for line, spans in links.items() for a, b, k in spans}
    assert got["67388d86"] == ("session", "67388d86-aaaa", f"{LAMBDA}|port=2222")


def test_home_datalake():
    assert dashboard.home_datalake("ssh://ws/a/D.md", TEXT) == f"ssh://ws{HOME}"
    assert dashboard.home_datalake("ssh://ws/a/D.md|port=2", TEXT) == f"ssh://ws{HOME}|port=2"
    assert dashboard.home_datalake("/a/D.md", TEXT) == HOME
    assert dashboard.home_datalake("/a/D.md", "# no header") is None


def test_cli_datalake_from_dashboard(tmp_path, monkeypatch):
    from hyp import app

    monkeypatch.setattr(app, "_detach_", lambda argv: 0)
    monkeypatch.setattr(app.sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv(app.READY_FD, raising=False)
    monkeypatch.delenv("DBX_DATALAKE", raising=False)
    monkeypatch.delenv("DBX_DASHBOARD", raising=False)
    (tmp_path / "D.md").write_text(TEXT)
    try:
        app.main(["--journal", "--dash", str(tmp_path / "D.md")])
    except SystemExit:
        pass
    assert app.os.environ["DBX_DATALAKE"] == HOME
    monkeypatch.delenv("DBX_DATALAKE")


def test_markdown_links_what_links_finds():
    head, shown, targets = dashboard.markdown(TEXT)
    assert head["version"] == 4 and "<!--" not in shown and "dbx-dashboard" not in shown
    got = {m[1]: targets[int(m[2])] for m in re.finditer(r"\[`([^`]*)`\]\(hyp:(\d+)\)", shown)}
    assert got == by_text()[2]
    _, with_comments, same = dashboard.markdown(TEXT, comments=True)
    assert "dbx: lake=lambda" in with_comments and same == targets


@pytest.fixture
def journal_app(tmp_path, monkeypatch):
    """A HypDbxJournal with a dashboard, its reads done at once and those of the datalake none."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame", reason="hyp is the [hyp] extra")
    from hyp import dbxpipelines
    from hyp.app import Worker

    path = tmp_path / "D.md"
    path.write_text(TEXT.replace("| x <!--", f"| {'a long comment ' * 60}<!--"))
    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    args = SimpleNamespace(dashboard=str(path))
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker(), args=args)
    monkeypatch.setattr(app, "run_async", lambda fn, then, failed=None: then(fn()))
    return app


def click(handle, pos):
    import pygame

    for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
        handle(pygame.event.Event(kind, button=1, pos=pos))


def test_the_dashboard_opens_and_closes_by_its_button_in_a_window_of_its_own(journal_app):
    app = journal_app
    assert app.side_windows == [], "closed at startup"
    app.draw(1.0)

    def press():
        click(lambda ev: app.handle(ev, 1.0), app.dashboard_button.button.center)

    press()
    assert app.dashboard_window.window is not None and app.viewers == [], "the disk is left clear"
    app.worker.pending = 1
    press()
    assert app.dashboard_window.window is None, "closed, while a job loads too"


def test_the_dashboard_fills_its_window_and_its_links_are_followed(journal_app, monkeypatch):
    app, followed = journal_app, []
    monkeypatch.setattr(app, "_follow_dashboard_", followed.append)
    app._toggle_dashboard_()
    side = app.dashboard_window
    side.draw(app.font, app.mono)
    window = side.viewer.window
    assert window.rect.size == side.window.size
    assert window._laid_.runs[0].text == "DASHBOARD"
    assert window._laid_.width <= window.body.width, "its tables wrapped"
    run = next(r for r in window._laid_.runs if r.text == "2eb65a0e")
    window.sy = max(0, run.y - 40)
    side.draw(app.font, app.mono)
    click(side.handle, (window.body.x - round(window.sx) + run.x + run.w // 2, window.body.y - round(window.sy) + run.y + run.h // 2))
    assert followed == [("pipeline", "2eb65a0e" + "1" * 56, LAMBDA)]
    side.close()


def test_events_go_to_the_window_they_are_of(journal_app, monkeypatch):
    import pygame
    from hyp.app import SideWindow, mouse_pos

    app = journal_app
    app._toggle_dashboard_()
    side = app.dashboard_window
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (5, 6))
    assert app._side_of_(pygame.event.Event(pygame.MOUSEMOTION, pos=(5, 6), window=side.window)) is side
    assert mouse_pos()[0] < 0, "in the dashboard: nothing of the disk is under it"
    assert app._side_of_(pygame.event.Event(pygame.MOUSEMOTION, pos=(5, 6), window=None)) is None
    assert mouse_pos() == (5, 6)
    side.handle(pygame.event.Event(pygame.WINDOWCLOSE, window=side.window))
    assert side.window is None and SideWindow.pointed is None


def test_what_a_link_comes_to_is_said_under_the_dashboards_title(journal_app, monkeypatch):
    app = journal_app
    app._toggle_dashboard_()
    monkeypatch.setattr(app, "run_async", lambda fn, then, failed=None: failed("no route"))
    app._follow_dashboard_(("datablock", "pkg.Eval", "2eb65a0e", LAMBDA))
    assert app.dashboard_window.viewer.window.sub == f"{LAMBDA}: no route"
    app.dashboard_window.close()


def test_a_hashs_entries_are_read_from_its_own_directory(tmp_path):
    import pandas as pd
    from hyp import dbxpipelines

    full = "2eb65a0e" + "1" * 56
    datablock = tmp_path / "pkg.Eval" / "version=11" / "2eb65a0e"
    journal = datablock / ".journal" / "pkg.Eval" / "journal" / full
    journal.mkdir(parents=True)
    pd.DataFrame([{"hash": full, "datetime": "2026-12-15T00-00-00.000000", "event": "create"}]).to_parquet(journal / "e.parquet")
    (tmp_path / "pkg.Eval" / "version=11" / "aaaaaaaa" / ".journal").mkdir(parents=True)
    got = dbxpipelines.hash_entries("pkg.Eval", "2eb65a0e", str(tmp_path), {}, 2)
    assert list(got["hash"]) == [full]
    assert dbxpipelines.hash_entries("pkg.Eval", "bbbbbbbb", str(tmp_path), {}, 2) is None


def test_a_rows_paths_are_put_where_the_lake_is_read():
    from hyp import dbxpipelines

    row = {"datalake": "/mnt/t/lake", "anchorkeypath": "/mnt/t/lake/pkg.Eval/k", "note": "in /mnt/t/lake", "n": 1}
    assert dbxpipelines.relocated(row, "sftp://h/data/lake") == {
        "datalake": "/data/lake", "anchorkeypath": "/data/lake/pkg.Eval/k", "note": "in /mnt/t/lake", "n": 1}
    assert dbxpipelines.relocated(row, "ssh://h/mnt/t/lake") is row


def test_a_comment_quoted_in_the_text_stays():
    _, shown, _ = dashboard.markdown(TEXT.replace("## Running", "ends in `<!-- dbx: lake=home -->`, hidden\n\n## Running"))
    assert "ends in `<!-- dbx: lake=home -->`, hidden" in shown


def test_a_datablocks_window_reads_a_lake_served_at_another_path(tmp_path):
    """Recorded by a job under its own mount, `/mnt/t/lake`, read where the lake is now."""
    import pandas as pd
    from hyp import dbxpipelines

    journal = tmp_path / "pkg.Eval" / "version=1" / "2eb65a0e" / ".journal" / "pkg.Eval" / "journal" / "2eb65a0e11"
    journal.mkdir(parents=True)
    recorded = {"hash": "2eb65a0e11", "datetime": "2026-12-15T00-00-00.000000", "event": "create", "datalake": "/mnt/t/lake",
                "anchorkeypath": "/mnt/t/lake/pkg.Eval/version=1/2eb65a0e"}
    pd.DataFrame([recorded]).to_parquet(journal / "e.parquet")
    row = dbxpipelines.relocated(recorded, str(tmp_path))
    text, newest = dbxpipelines.entrypoint_text(row["anchorkeypath"], row)
    assert newest is not None and "create" in text


def test_a_column_title_links_its_tables_datablocks():
    _, shown, targets = dashboard.markdown(TEXT)
    columns = [targets[int(m[2])] for m in re.finditer(r"\[(pipeline hash|entrypoint hash|datablock hash|datablocks)\]\(hyp:(\d+)\)", shown)]
    assert [c[1] for c in columns] == ["pipeline hash", "datablocks", "datablock hash"]
    assert [k[1] for k in columns[0][2]] == ["2eb65a0e" + "1" * 56, "c1b41cf3"]
    assert [k[1] for k in columns[1][2]] == ["pkg.Train", "pkg.Clips"] and columns[1][2] == columns[2][2]


def test_hovering_a_hash_rings_its_points_and_a_title_all_of_its_columns(journal_app):
    app = journal_app
    rows = [{"entrypaths": "['/l/pkg.Train/version=1/79fc7add']"}, {"hash": "7a3917dcff"}, {"entrypaths": "['/l/pkg.Train/x79fc7add']"}]
    app.snap = SimpleNamespace(points=[{"row": r} for r in rows])
    links = dashboard.markdown(TEXT)[2]
    one = next(k for k in links if k[0] == "datablock" and k[2] == "79fc7add")
    column = next(k for k in links if k[0] == "column" and k[1] == "datablocks")
    assert app._points_of_([one]) == (0,)
    assert app._points_of_(column[2]) == (0, 1)


def test_a_title_clicked_filters_the_disk_to_its_datablocks(journal_app, monkeypatch):
    app, switched = journal_app, []
    app.filters = {"tag": "sc_"}
    monkeypatch.setattr(app, "switch", lambda anchor, filters: switched.append((anchor, filters)))
    column = next(k for k in dashboard.markdown(TEXT)[2] if k[0] == "column" and k[1] == "datablocks")
    app._filter_to_(column)
    app.anchor = "pkg.Train"
    app._filter_to_(column)
    assert switched == [(None, {"tag": "sc_", "entrypath": "/(79fc7add|7a3917dc)"}),
                        ("pkg.Train", {"tag": "sc_", "hash": "^(79fc7add|7a3917dc)"})]


def test_a_hash_clicked_again_brings_its_window_forward(journal_app, monkeypatch):
    app, reads = journal_app, []
    link = ("datablock", "pkg.Eval", "2eb65a0e", "/lake")
    monkeypatch.setattr(app, "run_async", lambda fn, then, failed=None: reads.append(fn))
    shown, other = SimpleNamespace(dashboard_link=link, rect=None), SimpleNamespace()
    app.viewers = [shown, other]
    app._follow_dashboard_(link)
    assert reads == [] and app.viewers == [other, shown]


def test_a_pipelines_hash_opens_its_point_rings_it_and_filters_to_it(journal_app, monkeypatch):
    app, switched = journal_app, []
    app.snap = SimpleNamespace(points=[{"row": {"hash": "ffff"}}, {"row": {"hash": "c1b41cf3aa", "tag": "t"}}], summaries=["a", "b"], texts=["A", "B"])
    monkeypatch.setattr(app, "title_color", lambda i: (1, 2, 3))
    link = ("pipeline", "c1b41cf3", HOME)
    assert app._points_of_([link]) == (1,)
    app._follow_dashboard_(link)
    (shown,) = app.viewers
    assert shown.row["hash"] == "c1b41cf3aa"
    app._follow_dashboard_(link)
    assert app.viewers == [shown]
    monkeypatch.setattr(app, "switch", lambda anchor, filters: switched.append(filters))
    app._filter_to_(("column", "hash", [link]))
    assert switched == [{"hash": "^(c1b41cf3)"}] and app.entrypoints == "all"


def test_a_pipeline_with_no_point_opens_from_the_journal(journal_app, monkeypatch):
    import pandas as pd
    from hyp import dbxpipelines

    app = journal_app
    app.journal = pd.DataFrame([{"hash": "c1b41cf3aa", "event": e, "tag": "t"} for e in ("job:submit", "create")])
    monkeypatch.setattr(dbxpipelines, "entry", lambda r: SimpleNamespace(text="T", extra={"row": dict(r), "name": None}))
    app._follow_dashboard_(("pipeline", "c1b41cf3", LAMBDA))
    assert app.viewers[-1].row["event"] == "create"
    app.viewers = []
    app._follow_dashboard_(("pipeline", "eeeeeeee", HOME))
    assert app.viewers == [] and "not in the pipeline journal" in app.status


def test_a_pipeline_not_in_the_disks_journal_is_read_from_its_jobs_datalake(journal_app, monkeypatch):
    import pandas as pd
    from hyp import dbxpipelines

    app, reads = journal_app, []
    app.journal = pd.DataFrame([{"hash": "ffff", "event": "create"}])
    there = pd.DataFrame([{"hash": "c1b41cf3aa", "event": e, "datetime": d} for e, d in (("create", "1"), ("job:submit", "2"))])
    pipejournal = SimpleNamespace(ANCHOR=".pipelines", read=lambda anchor, datalake, **kw: reads.append(datalake) or there)
    dbx = SimpleNamespace(PipeJournal=pipejournal, default_storage_options=dict, default_datalake=lambda: HOME)
    monkeypatch.setattr(dbxpipelines, "_dbx_", lambda: dbx)
    monkeypatch.setattr(dbxpipelines, "entry", lambda r: SimpleNamespace(text="T", summary="s", extra={"row": dict(r)}))
    app._follow_dashboard_(("pipeline", "c1b41cf3", LAMBDA))
    assert reads == [LAMBDA] and app.viewers[-1].row["event"] == "job:submit", "its newest entry"
    button = next(m for m in app.viewers[-1].menus if getattr(m, "label", "") == "among the pipelines")
    assert not button.visible(), "it is not in the datalake shown"


def test_hovering_in_the_run_loop_rings_the_point_though_the_disk_has_the_focus(journal_app, monkeypatch):
    """No event of the dashboard's comes while the disk is in focus, and the mouse rests where it got to."""
    import numpy as np
    import pygame

    app = journal_app
    app.snap = SimpleNamespace(points=[{"row": {"hash": "2eb65a0e" + "1" * 56, "tag": "a:b"}}, {"row": {"tag": "c:d"}}],
                               positions=np.array([0.1 + 0j, 0.5j]), neighbors=[[], []], summaries=["a", "b"], texts=["A", "B"], added=[])
    monkeypatch.setattr(app, "links", lambda: [])
    monkeypatch.setattr(app, "positions", lambda now: app.snap.positions)
    app._toggle_dashboard_()
    side = app.dashboard_window
    side.draw(app.font, app.mono)
    window = side.viewer.window
    runs = {}
    for r in window._laid_.runs:
        runs.setdefault(r.text, r)
    origin = [0, 0]
    main = pygame.Window.from_display_module()
    main.position = (-5000, 0)  # beside it
    monkeypatch.setattr(app, "raise_window", lambda: None)

    def over(text):
        r = runs[text]
        window.sy = r.y - 40
        window._clamp_()  # as the drawing will
        x, y = side.window.position
        origin[:] = [x + window.body.x - round(window.sx) + r.x + 3, y + window.body.y - round(window.sy) + r.y + 3]

    monkeypatch.setattr(pygame.mouse, "get_pos", lambda desktop=False: tuple(origin) if desktop else (0, 0))
    drawn, steps = [], iter(["pipeline hash", None, "2eb65a0e", None, "67388d86", None, "quit"])
    real = app.draw
    monkeypatch.setattr(app, "draw", lambda now: (drawn.append(app.highlighted), real(now)))
    seen = []

    def events():
        step = next(steps)
        if step is None:
            seen.append((drawn[-1], window.sub))
        elif step == "quit":
            return [pygame.event.Event(pygame.QUIT)]
        else:
            over(step)
        return []

    monkeypatch.setattr(pygame.event, "get", events)
    monkeypatch.setattr(pygame, "quit", lambda: None)
    app.run()
    assert seen[0] == ((0,), "1 on the disk, of 2 named here")
    assert seen[1] == ((0,), "1 on the disk, of 1 named here")
    assert seen[2] == ((), " "), "a session is no point"
    side.close()


def test_the_mouse_is_not_in_a_side_window_the_disk_covers():
    pytest.importorskip("pygame", reason="hyp is the [hyp] extra")
    from hyp.app import SideWindow

    side, main = SideWindow("d", None, (100, 100)), SimpleNamespace(position=(50, 0), size=(100, 100))
    assert not side.under((10, 10), main), "not open"
    side.window = SimpleNamespace(position=(0, 0), size=(100, 100), focused=False)
    assert side.under((10, 10), main) and not side.under((60, 10), main) and not side.under((300, 10), main)
    side.window.focused = True
    assert side.under((60, 10), main), "in front"


def test_a_hashs_jobs_say_where_they_are():
    text = TEXT.replace("## Shipments", """## Queued

| cluster | job | agent | entrypoint | pipeline hash | dbx session | comment |
|---|---|---|---|---|---|---|
| Lambda | `0f96c` | vx | `run('p')` | `2eb65a0e` | -- | twin |

## Shipments""")
    assert dashboard.jobs(text)["2eb65a0e"] == ["Running: Lambda f1bae", "Queued: Lambda 0f96c"]
    assert dashboard.jobs(text)["c1b41cf3"] == ["Running: Crusoe + Lambda a1 / b2"]


def test_a_hash_hovered_is_said_in_full_beside_its_point(journal_app):
    app = journal_app
    app.snap = SimpleNamespace(points=[{"row": {"hash": "79fc7addaa", "entrypaths": "['/l/pkg.Train/79fc7add']", "tag": "pkg.sc:a_long_name"}}], summaries=["s"])
    app._toggle_dashboard_()
    viewer = app.dashboard_window.viewer
    links = dashboard.markdown(TEXT)[2]
    viewer.window.on_hover(f"hyp:{next(i for i, k in enumerate(links) if k[0] == 'datablock' and k[2].startswith('79fc7add'))}")
    assert app.highlighted == (0,) and app.highlighted_said.split("\n")[:2] == ["pkg.sc:a_long_name", "datablock 79fc7add"]
    viewer.window.on_hover(None)
    assert app.highlighted == () and app.highlighted_said is None
    app.dashboard_window.close()


def test_a_lost_connection_is_let_go_of_and_its_error_stays_on_an_empty_disk(journal_app, monkeypatch):
    import fsspec
    from hyp import app as hyp_app

    class SFTPNoConnection(Exception):
        pass

    cleared = []
    monkeypatch.setattr(fsspec, "get_filesystem_class", lambda p: SimpleNamespace(clear_instance_cache=lambda: cleared.append(p)))
    assert "connection was lost" in hyp_app._failed_(SFTPNoConnection("Connection not open")) and cleared == ["ssh", "sftp"]
    assert hyp_app._failed_(ValueError("x")) == "ValueError: x" and len(cleared) == 2
    app = journal_app
    app.snap, app.error, app.job_error, app.error_at = None, "gone", "gone", 0.0
    app.statusline(1000.0)
    assert app.error == "gone"
    app.snap = SimpleNamespace(texts=[])
    app.statusline(1000.0)
    assert app.error is None


def test_a_job_tables_entrypoint_hash_is_its_entry_datablocks_its_anchor_found_by_the_pipeline_journal():
    text = TEXT.replace("| entrypoint | pipeline hash | dbx session | when | comment |",
                        "| entrypoint | pipeline hash | entrypoint hash | dbx session | when | comment |", 1)
    text = text.replace("|---|---|---|---|---|---|---|---|\n| Lambda", "|---|---|---|---|---|---|---|---|---|\n| Lambda", 1)
    text = text.replace("| `run('p')` | `2eb65a0e` | `67388d86` |", "| `run('p')` | `2eb65a0e` | `9d1c0ffe` | `67388d86` |", 1)
    text = text.replace("hash=2eb65a0e", "entrypoint=9d1c0ffe" + "2" * 56 + " hash=2eb65a0e", 1)
    _, _, links = dashboard.links(text)
    got = {line[a:b]: k for line, spans in links.items() for a, b, k in spans}
    assert got["9d1c0ffe"] == ("datablock", None, "9d1c0ffe" + "2" * 56, LAMBDA)
    assert got["2eb65a0e"][0] == "pipeline" and "9d1c0ffe" in dashboard.jobs(text)


def test_an_entry_datablocks_anchor_is_found_by_the_pipeline_journals_entrypaths(monkeypatch):
    from hyp import dbxpipelines

    rows = [{"datalake": "/l", "anchorkeypath": "/l/pkg.P/version=1/aaaa", "anchor": "pkg.P", "key": "version=1/aaaa",
             "entrypaths": ["/l/pkg.Train/version=1/9d1c0ffe22"]}]
    fake = SimpleNamespace(PipeJournal=SimpleNamespace(ANCHOR=".pipelines", read=lambda *a, **k: rows))
    monkeypatch.setattr(dbxpipelines, "_dbx_", lambda: fake)
    assert dbxpipelines.entry_anchor("9d1c0ffe" + "2" * 56, "/l", {}, 1) == "pkg.Train"
    assert dbxpipelines.entry_anchor("deadbeef", "/l", {}, 1) is None
