from hyp import dashboard

HOME = "/lake"
LAMBDA = "sftp://host/lake"
TEXT = f"""<!-- dbx-dashboard: 2
datalake: {HOME}
datalakes:
  lambda: {LAMBDA}
anchor_prefix: pkg.
-->
# DASHBOARD

## Running

| cluster | job | agent | entrypoint | dbx hash | dbx session | when | comment |
|---|---|---|---|---|---|---|---|
| Lambda | `f1bae` | sctx | `run('p')` | `2eb65a0e` | `67388d86` | now | x <!-- dbx: lake=lambda hash=2eb65a0e{'1' * 56} session=67388d86-aaaa --> |
| Crusoe + Lambda | `a1` / `b2` | vx | `run('q')` | `c1b41cf3` | `7a65493b` / `4cfde8fd` | now | <!-- dbx: lake=home hash=-- session=7a65493b-bbbb --> <!-- dbx: lake=lambda hash=-- session=4cfde8fd-cccc --> |
| Crusoe | `0a931` | vx | `run('r')` | -- | -- | then | none |

## Shipments

| direction | datablocks | dbx hash | what | size | dbx session | state | comment |
|---|---|---|---|---|---|---|---|
| Lambda → here | Train, Clips | `79fc7add`, `7a3917dc` | weights | 9 GB | `35c818c0` | done | |
| here → Lambda | -- | -- | nothing | 0 | -- | proposed | |
"""


def by_text():
    head, shown, links = dashboard.links(TEXT)
    return head, shown, {line[a:b]: k for line, spans in links.items() for a, b, k in spans}


def test_header():
    head, _, _ = by_text()
    assert head == {"version": 2, "datalake": HOME, "datalakes": {"lambda": LAMBDA}, "anchor_prefix": "pkg."}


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
    head, _, links = dashboard.links(TEXT.replace("dbx-dashboard: 2", "dbx-dashboard: 3"))
    assert head["version"] == 3 and links == {}


def test_without_comment_a_cluster_names_its_lake():
    text = TEXT.replace(f"<!-- dbx: lake=lambda hash=2eb65a0e{'1' * 56} session=67388d86-aaaa -->", "")
    _, _, links = dashboard.links(text)
    got = {line[a:b]: k for line, spans in links.items() for a, b, k in spans}
    assert got["2eb65a0e"] == ("pipeline", "2eb65a0e", LAMBDA)


def test_cli_needs_journal_and_a_file(tmp_path, monkeypatch):
    import pytest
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
