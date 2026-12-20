"""HypDbxJournal' corpus, from a fake datalake on local disk read by dbx itself."""

import re
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("pygame", reason="hyp is the [hyp] extra")

from hyp import dbxpipelines
from hyp.engine import Engine
from hyp.store import Store

from test_hyp_engine import EchoSummarizer, quiet


@pytest.fixture(autouse=True)
def hyp_home(tmp_path, monkeypatch):
    """~/.hyp a test's own: what hyp keeps there -- the filter history -- is not the user's."""
    from hyp.app import Hyp

    monkeypatch.setattr(Hyp, "HOME", str(tmp_path / ".hyp"))


def write_run(lake, anchor, key, i, spec, signature=None, inline=False, **columns):
    """One pipeline journal entry, laid out as dbx's PipeJournal writes it: *inline*, its spec, signature and cite in it, as since 2026-11-03; else in side files.

    *columns* are recorded in it besides.
    """
    tag = f"pkg.pipelines.{anchor.lower()}"
    cls_dir = lake / ".pipelines" / f"pkg.{anchor}" / tag / key / ".journal" / f"pkg.{anchor}"
    jdir = cls_dir / "journal" / f"h{key}"
    jdir.mkdir(parents=True, exist_ok=True)
    row = {
        "datetime": f"2026-10-{i + 1:02d}T12-00-00.000000",
        "datalake": str(lake),
        "anchor": f"pkg.{anchor}",
        "hash": f"h{key}",
        "keyby": "tag_version_shorthash",
        "key": f"{tag}/{key}",
        "anchorkeypath": f"{lake}/pkg.{anchor}/{tag}/{key}",
        "tag": tag,
        "version": "None",
        "id": f"e{i}",
        "event": "create",
        "note": "None",
        "entrypath": f"{lake}/pkg.Model/v{i}",
        "paths": "{'entrypoint': None}",
        "gitrepo": "/home/u/dbx",
        "wrkrepo": "/tmp/w/dbx",
        **columns,
    }
    for side, content in (("spec", spec), ("signature", signature), ("cite", f"cite {i}")):
        if content is not None and inline:
            row[side] = content
        elif content is not None:
            sdir = cls_dir / side / f"h{key}"
            sdir.mkdir(parents=True, exist_ok=True)
            path = sdir / f"{side}-{i}.{'yaml' if side == 'spec' else 'txt'}"
            path.write_text(content)
            row[side] = str(path)
    pd.DataFrame([row]).to_parquet(jdir / f"pkg.{anchor}-journal-h{key}-{i}.parquet")


def test_urls():
    # Side file paths are as the datalake's host wrote them.
    assert dbxpipelines.rebase("/data/lake/x.yaml", "ssh://host/data/lake") == "ssh://host/data/lake/x.yaml"
    assert dbxpipelines.rebase("/data/lake/x.yaml", "/data/lake") == "/data/lake/x.yaml"


def write_build(lake, entrypath, i, event="build:end"):
    """An entry in the journal of the datablock at *entrypath*, as a Datablock writes its own."""
    jdir = lake / entrypath / ".journal" / "pkg.Model" / "journal" / "hm"
    jdir.mkdir(parents=True, exist_ok=True)
    row = {
        "datetime": f"2026-10-{i + 1:02d}T13-00-00.000000",
        "datalake": str(lake),
        "anchor": "pkg.Model",
        "hash": "hm",
        "key": entrypath.split("/", 1)[1],
        "anchorkeypath": f"{lake}/{entrypath}",
        "tag": "pkg.model",
        "event": event,
    }
    pd.DataFrame([row]).to_parquet(jdir / f"pkg.Model-journal-hm-{i}-{event.replace(':', '-')}.parquet")


def test_pipelines_filtered_by_a_pattern_anywhere_in_a_column(tmp_path, monkeypatch):
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    write_run(tmp_path, "TrainPipeline", "aaaa", 0, "lr: 0.1\n", tag="proj.train:big")
    write_run(tmp_path, "EvalPipeline", "bbbb", 1, "split: test\n", tag="other.proj.eval:small")
    tags = lambda filters: sorted(e.extra["row"]["tag"] for e in dbxpipelines.pipelines(quiet, filters=filters))  # noqa: E731
    assert tags(None) == ["other.proj.eval:small", "proj.train:big"]
    assert tags({"tag": "proj"}) == ["other.proj.eval:small", "proj.train:big"], "contained"
    assert tags({"tag": r"^proj\."}) == ["proj.train:big"], "a regex: a prefix"
    assert tags({"tag": "eval|train"}) == ["other.proj.eval:small", "proj.train:big"]
    assert tags({"tag": "nothing"}) == []


def test_pipelines_aggregate_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    write_run(tmp_path, "TrainPipeline", "aaaa", 0, "lr: 0.1\n", signature="Train(lr: float)")
    write_run(tmp_path, "TrainPipeline", "aaaa", 1, "lr: 0.1\n", signature="Train(lr: float)")
    write_run(tmp_path, "EvalPipeline", "bbbb", 2, "split: test\n")
    entries = dbxpipelines.pipelines(quiet)
    assert [e.summary for e in entries] == ["evalpipeline · 2026-10-03 12:00", "trainpipeline · 2026-10-02 12:00"]
    train = entries[1]
    assert train.extra["label"] == "trainpipeline"
    # Both runs, one point: every entrypath is shown, relative to the datalake.
    assert re.search(r"^entrypaths +pkg\.Model/v1\n +pkg\.Model/v0$", train.text, re.M)
    # Side files are shown by content, not by path.
    assert "spec-0.yaml" not in train.text and "spec-1.yaml" not in train.text
    # A spec is shown, and embedded, as the dict it is.
    assert "── spec ──\n{\n    'lr': 0.1\n}" in train.text
    assert train.embed == "trainpipeline\npkg.TrainPipeline\n{'lr': 0.1}\nTrain(lr: float)"
    # cite right below the table, which ends at paths; the repos and
    # journal_entry_path below everything.
    # paths, as topics would be, one key per line.
    assert re.search(r"^paths +\{\n +'entrypoint': None\n +\}\n\n── cite ──\ncite 1\n", train.text, re.M)
    assert re.search(r"\n\ngitrepo +/home/u/dbx\nwrkrepo +/tmp/w/dbx\njournal_entry_path +\S+$", train.text)
    assert "note" not in train.text  # "None" is dbx's missing value
    assert train.extra["anchor"] == "pkg.TrainPipeline"


class HashEmbedder:
    name = "fake:hash"

    def prepare(self, progress=print):
        pass

    def __call__(self, texts):
        return np.array([np.random.default_rng(abs(hash(t)) % 2**32).normal(size=8) for t in texts], dtype=np.float32)


def test_engine_updates_a_rerun_pipeline_in_place(tmp_path, monkeypatch):
    lake, data = tmp_path / "lake", tmp_path / "data"
    monkeypatch.setenv("DBX_DATALAKE", str(lake))
    for i, name in enumerate("ABCDEF"):
        write_run(lake, f"{name}Pipeline", f"k{i}", i, f"x: {i}\n")
    source = lambda progress: dbxpipelines.pipelines(progress)  # noqa: E731
    Engine(Store(data), HashEmbedder(), EchoSummarizer(), source=source).start(quiet)
    assert len(Store(data)) == 6

    # A pipeline run again with a new spec stays one point, re-embedded.
    write_run(lake, "APipeline", "k0", 9, "x: 99\n")
    engine = Engine(Store(data), HashEmbedder(), EchoSummarizer(), source=source)
    before = engine.store.embeddings.copy()
    engine.start(quiet)
    s = engine.store
    assert len(s) == 6
    a = next(i for i, p in enumerate(s.points) if p["anchor"] == "pkg.APipeline")
    assert "\n    'x': 99\n" in s.points[a]["text"]
    assert not np.allclose(s.embeddings[a], before[a])
    assert s.layout.shape == (6,)


def test_journal_entries_and_constructed_entrypoints(tmp_path, monkeypatch):
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    write_run(tmp_path, "TrainPipeline", "aaaa", 0, "lr: 0.1\n")
    write_run(tmp_path, "TrainPipeline", "aaaa", 1, "lr: 0.2\n")
    write_run(tmp_path, "EvalPipeline", "bbbb", 2, "split: test\n")
    # Of Train's two entrypoints, only v1 was built.
    write_build(tmp_path, "pkg.Model/v1", 3, "build:start")
    write_build(tmp_path, "pkg.Model/v1", 4, "build:end")

    entries = dbxpipelines.journal_entries()
    assert len(entries) == 3
    assert list(entries[entries["tag"] == "pkg.pipelines.trainpipeline"]["hash"]) == ["haaaa", "haaaa"]

    train = f"{tmp_path}/pkg.TrainPipeline/pkg.pipelines.trainpipeline/aaaa"
    assert dbxpipelines.constructed_entrypaths() == {train: [f"{tmp_path}/pkg.Model/v1"]}

    row = {"datalake": str(tmp_path), "journal_entry_path": str(tmp_path / "x.parquet")}
    text, newest = dbxpipelines.entrypoint_text(f"{tmp_path}/pkg.Model/v1", row)
    assert newest["event"] == "build:end"
    assert text.startswith("── events ──\n2026-10-05 13:00:00  build:end\n2026-10-04 13:00:00  build:start\n")
    assert re.search(r"^event +build:end$", text, re.M)


def test_pipelines_by_their_entrypoints(tmp_path, monkeypatch):
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    write_run(tmp_path, "TrainPipeline", "aaaa", 0, "lr: 0.1\n")
    write_run(tmp_path, "TrainPipeline", "aaaa", 1, "lr: 0.2\n")
    write_run(tmp_path, "EvalPipeline", "bbbb", 2, "split: test\n")
    write_run(tmp_path, "TestPipeline", "cccc", 3, "split: val\n")
    write_run(tmp_path, "IdlePipeline", "dddd", 7, "split: none\n")
    # Of Train's two entrypoints, only v1 was built; Eval's, v2, only started; Test's, v3, only noted;
    # Idle's, v7, has no journal at all.
    write_build(tmp_path, "pkg.Model/v1", 4, "build:end")
    write_build(tmp_path, "pkg.Model/v2", 5, "build:start")
    write_build(tmp_path, "pkg.Model/v3", 6, "note")

    def shown(**kw):
        return {e.extra["anchor"]: e.extra["row"]["entrypaths"] for e in dbxpipelines.pipelines(quiet, **kw)}

    v1, v2, v3 = (str([f"{tmp_path}/pkg.Model/v{i}"]) for i in (1, 2, 3))
    assert set(shown()) == set(shown(entrypoints="all")) == {
        "pkg.TrainPipeline", "pkg.EvalPipeline", "pkg.TestPipeline", "pkg.IdlePipeline"}
    assert shown(entrypoints="constructed") == {"pkg.TrainPipeline": v1, "pkg.TestPipeline": v3}
    created = {"pkg.TrainPipeline": v1, "pkg.EvalPipeline": v2, "pkg.TestPipeline": v3}
    assert shown(entrypoints="journaled") == created, "any entry: a build only started, too"
    assert shown(entrypoints="constructed", extra_events=("build:start",)) == created
    assert shown(entrypoints="journaled", extra_events=("ckpt",)) == created, "every entry counts already"
    for gone in ("valid", "built"):
        with pytest.raises(ValueError):
            shown(entrypoints=gone)
    # Filtered first: Train and Test are not checked at all.
    checked = []
    real = dbxpipelines._dbx_().PipeJournal._constructed_entrypaths_
    monkeypatch.setattr(dbxpipelines._dbx_().PipeJournal, "_constructed_entrypaths_",
                        lambda every, **kw: checked.append(set(every)) or real(every, **kw))
    assert shown(entrypoints="constructed", filters={"tag": "eval"}) == {}
    assert checked == [{f"{tmp_path}/pkg.Model/v2"}]


def test_the_corpus_is_kept_in_the_datalake(tmp_path, monkeypatch):
    lake = tmp_path / "lake"
    monkeypatch.setenv("DBX_DATALAKE", str(lake))
    for i, name in enumerate("ABC"):
        write_run(lake, f"{name}Pipeline", f"k{i}", i, f"x: {i}\n")
    cls, args = dbxpipelines.HypDbxJournal, None
    data = cls.__default_data__(args)
    assert data == f"{lake}/.hyp"
    source = lambda progress: dbxpipelines.pipelines(progress)  # noqa: E731
    Engine(Store(data, cls.__storage_options__(args)), HashEmbedder(), EchoSummarizer(), source=source).start(quiet)
    assert sorted(p.name for p in (lake / ".hyp").iterdir()) == ["embeddings.npy", "layout.npy", "meta.json", "points.jsonl"]
    assert len(Store(data)) == 3


def test_no_datalake_is_refused(monkeypatch):
    monkeypatch.delenv("DBX_DATALAKE", raising=False)
    with pytest.raises(SystemExit, match="DBX_DATALAKE"):
        dbxpipelines.HypDbxJournal.__default_data__(None)


def test_the_tag_menu_names_each_run_by_its_var_name(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    write_run(tmp_path, "TrainPipeline", "aaaa", 0, "lr: 0.1\nname: gigapath clip\n")
    write_run(tmp_path, "TrainPipeline", "aaaa", 1, "lr: 0.2\nname: uni clip\n")
    write_run(tmp_path, "TrainPipeline", "aaaa", 2, "lr: 0.3\n")
    entries = dbxpipelines.journal_entries()
    assert sorted(entries["name"].fillna("-")) == ["-", "gigapath clip", "uni clip"]

    app = SimpleNamespace(journal=entries)
    items = [text for text, _ in dbxpipelines.HypDbxJournal._datetimes_(app, "pkg.pipelines.trainpipeline")]
    assert items == [
        "2026-10-03 12:00:00   haaaa   create",
        "2026-10-02 12:00:00   uni clip   haaaa   create",
        "2026-10-01 12:00:00   gigapath clip   haaaa   create",
    ]


def test_a_point_carries_its_var_name(tmp_path, monkeypatch):
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    write_run(tmp_path, "TrainPipeline", "aaaa", 0, "lr: 0.1\nname: gigapath clip\n")
    write_run(tmp_path, "EvalPipeline", "bbbb", 1, "split: test\n")
    by_anchor = {e.extra["anchor"]: e.extra["name"] for e in dbxpipelines.pipelines(quiet)}
    assert by_anchor == {"pkg.TrainPipeline": "gigapath clip", "pkg.EvalPipeline": None}


def test_an_entry_recording_itself_reads_as_one_with_side_files(tmp_path, monkeypatch):
    """Since 2026-11-03 an entry records its spec, cite and the rest in itself; hyp shows, names and embeds it as it did the side files."""
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path / "old"))
    write_run(tmp_path / "old", "TrainPipeline", "aaaa", 0, "lr: 0.1\nname: gigapath clip\n", signature="Sig(lr)")
    [old] = dbxpipelines.pipelines(quiet)
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path / "new"))
    write_run(tmp_path / "new", "TrainPipeline", "aaaa", 0, "lr: 0.1\nname: gigapath clip\n", signature="Sig(lr)", inline=True)
    [new] = dbxpipelines.pipelines(quiet)
    assert new.extra["name"] == old.extra["name"] == "gigapath clip"
    assert new.embed == old.embed
    for shown in ("── cite ──\ncite 0", "── identity ──\nSig(lr)", "'lr': 0.1"):  # a signature alone is read as from August: a identity
        assert shown in new.text and shown in old.text


def test_the_quote_is_read_from_the_entry_or_its_side_file(tmp_path):
    side = tmp_path / ".journal" / "pkg.M" / "quote" / "h" / "pkg.M-quote-h-dt.txt"
    side.parent.mkdir(parents=True)
    side.write_text("$pkg.M(spec={'x': 1})\n")
    assert dbxpipelines.quote_text({"quote": str(side), "journal_entry_path": str(tmp_path)}) == "$pkg.M(spec={'x': 1})"
    assert dbxpipelines.quote_text({"quote": "$pkg.M(spec={'x': 1})", "journal_entry_path": str(tmp_path)}) == "$pkg.M(spec={'x': 1})"
    side.unlink()
    with pytest.raises(FileNotFoundError):
        dbxpipelines.quote_text({"quote": str(side), "journal_entry_path": str(tmp_path)})


def test_the_env_is_shown_as_the_dict_it_is():
    shown, _ = dbxpipelines._side_file_("env", "HOME: /home/u\nAWS_SECRET_ACCESS_KEY: <withheld>\n", "")
    assert "'HOME': '/home/u'" in shown and "<withheld>" in shown


def test_the_exec_commands_of_a_session_are_found_by_its_id(tmp_path, monkeypatch):
    import dbx

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    monkeypatch.setenv("DBX_DIRTY_REPO_OK", "1")
    dbx.exec("1 + 1")
    dbx.exec("2 + 2")
    rows = dbx.execjournal(index=None)
    execs = dbxpipelines.session_execs(str(tmp_path), str(tmp_path))
    for _, r in rows.iterrows():
        [command] = [c for c in execs[r["session"]] if c["id"] == r["id"]]
        text = dbxpipelines.exec_text(command)
        assert text.startswith(f"exec") and r["exec"] in text and r["session"] in text
        assert dbxpipelines.exec_label(command).endswith(f"ok   {r['exec']}")


def test_has_output_only_where_a_capture_was_recorded():
    assert dbxpipelines.has_output({"log": "/lake/.sessions/s/output/master.log"})
    assert not dbxpipelines.has_output({"log": "None"})
    assert not dbxpipelines.has_output({})
    assert not dbxpipelines.has_output(None)


def test_output_text_reads_the_capture_as_it_was_last_drawn(tmp_path):
    log = tmp_path / ".sessions" / "s" / "output" / "master-h-1.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"\x1b[32mstarting\x1b[0m\nepoch 1:  10%|#\repoch 1:  50%|#####\repoch 1: 100%|##########\r\ndone\n")
    row = {"log": str(log), "journal_entry_path": str(tmp_path / "x.parquet")}
    text = dbxpipelines.output_text(row)
    assert text.splitlines()[0] == str(log)
    assert text.splitlines()[2:] == ["starting", "epoch 1: 100%|##########", "done"]


def test_output_text_shows_the_end_of_a_long_capture(tmp_path):
    log = tmp_path / "long.log"
    log.write_text("".join(f"line {i}\n" for i in range(1000)))
    text = dbxpipelines.output_text({"log": str(log), "journal_entry_path": str(tmp_path / "x.parquet")}, limit=100)
    assert "bytes left out" in text.splitlines()[1] and dbxpipelines.all_of_it(text.splitlines()[1])
    assert text.rstrip().endswith("line 999")
    assert "line 0\n" not in text
    whole = dbxpipelines.output_text({"log": str(log), "journal_entry_path": str(tmp_path / "x.parquet")}, limit=None)
    assert "line 0\n" in whole and "bytes left out" not in whole


def test_the_line_saying_what_an_output_left_out_opens_all_of_it(pipelines_app, monkeypatch):
    calls = []
    monkeypatch.setattr(dbxpipelines, "output_text", lambda row, limit: calls.append(limit) or f"/log\n… its first 5 of 9 bytes left out{dbxpipelines.ALL_OF_IT}\n\nend")
    pipelines_app.run_async = lambda fn, then, failed=None: then(fn())
    pipelines_app.viewers = []
    pipelines_app._open_output_({"log": "/log", "datetime": "2026-12-07T09-00-00"})
    window = pipelines_app.viewers[-1]
    window.link(window.paras[1])()
    assert calls == [dbxpipelines.OUTPUT_LIMIT, None] and len(pipelines_app.viewers) == 2
    assert pipelines_app.viewers[-1].link(pipelines_app.viewers[-1].paras[1]) is None, "all of it: nothing more to open"


def test_the_line_a_read_is_cut_short_at_opens_all_of_it(pipelines_app, monkeypatch):
    calls = []
    monkeypatch.setattr(dbxpipelines, "read_text", lambda row, topic, python, limit: calls.append(limit) or f"h\nk\n\nx\n… cut short at 1 of 2 characters{dbxpipelines.ALL_OF_IT}")
    pipelines_app.run_async = lambda fn, then, failed=None: then(fn())
    pipelines_app.run_loading = lambda fn, then, failed=None, title=None: then(fn(lambda *a, **k: None))
    pipelines_app.viewers = []
    pipelines_app._open_topic_({"anchorkeypath": "/lake/a/k"}, ("t",), "read")
    window = pipelines_app.viewers[-1]
    window.link(window.paras[-1])()
    assert calls == [dbxpipelines.READ_LIMIT, None] and len(pipelines_app.viewers) == 2


def test_output_text_of_a_capture_not_yet_uploaded(tmp_path):
    text = dbxpipelines.output_text({"log": str(tmp_path / "absent.log"), "journal_entry_path": str(tmp_path / "x.parquet")})
    assert "may still be running" in text


def test_the_output_button_follows_the_entry_shown():
    from types import SimpleNamespace

    viewer = SimpleNamespace(row={"log": "None"})
    button = dbxpipelines.HypDbxJournal._output_button_(SimpleNamespace(_open_output_=lambda row: None), viewer)
    assert not button.visible()
    viewer.row = {"log": "/lake/.sessions/s/output/master.log"}
    assert button.visible()


def test_session_datablocks_are_read_from_the_session_index(tmp_path):
    def entry_file(entrypath, i, event):
        write_build(tmp_path, entrypath, i, event)
        return next((tmp_path / entrypath).rglob(f"*-{i}-{event.replace(':', '-')}.parquet"))

    written = [
        ("2026-10-12T16-01-00.000000", entry_file("pkg.Model/v1", 1, "build:start")),
        ("2026-10-12T16-02-00.000000", entry_file("pkg.Data/d1", 2, "build:end")),
        ("2026-10-12T16-30-00.000000", entry_file("pkg.Model/v1", 3, "build:end")),
    ]
    # A pipeline's creation, under the same session: filed in the pipeline journal, and left out.
    write_run(tmp_path, "TrainPipeline", "aaaa", 4, "lr: 0.1\n")
    written.append(("2026-10-12T16-00-00.000000", next((tmp_path / ".pipelines").rglob("*-journal-*.parquet"))))
    index = tmp_path / ".sessions" / "s1"
    index.mkdir(parents=True)
    for j, (dt, path) in enumerate(written):
        (index / f"m{j}.txt").write_text(f"{dt}\n{path}")

    row = {"session": "s1", "datalake": str(tmp_path), "journal_entry_path": str(tmp_path / "x.parquet")}
    assert [b[:2] for b in dbxpipelines.session_datablocks(row)] == [
        (f"{tmp_path}/pkg.Model/v1", "build:end"),
        (f"{tmp_path}/pkg.Data/d1", "build:end"),
    ]
    assert dbxpipelines.session_datablocks({**row, "session": "not-a-command"}) == []
    assert dbxpipelines.session_datablocks({**row, "session": "None"}) == []


def datablock_row(tmp_path):
    """A datablock's journal row as a window keeps one: strings, its topics and paths recorded as dbx records them."""
    akp = tmp_path / "pkg.Probe" / "aa20"
    (akp / "fit" / "labels").mkdir(parents=True)
    (akp / "fit" / "labels" / "labels.npz").write_bytes(b"x" * 10)
    (akp / "coef").mkdir()
    (akp / "coef" / "coef.npy").write_bytes(b"y" * 20)
    return {
        "datalake": str(tmp_path),
        "journal_entry_path": str(tmp_path / "x.parquet"),
        "anchorkeypath": str(akp),
        "topics": "{'fit': {'labels': DATAFILE('labels.npz')}, 'coef': DATAFILE('coef.npy'), 'cache': SYNTHETIC}",
        "paths": str({"fit": {"labels": str(akp / "fit" / "labels" / "labels.npz")}, "coef": str(akp / "coef" / "coef.npy"), "cache": None}),
    }


def test_topics_are_the_recorded_leaves(tmp_path):
    assert dbxpipelines.topics(datablock_row(tmp_path)) == [(("fit", "labels"), True), (("coef",), True), (("cache",), False)]
    assert dbxpipelines.topics({"topics": "None"}) == []
    assert dbxpipelines.topics(None) == []


def test_ls_lists_the_recorded_path(tmp_path):
    text = dbxpipelines.ls_text(datablock_row(tmp_path), ("fit", "labels"))
    assert text.splitlines()[0].startswith("ls fit/labels of ")
    assert re.search(r"^\s+10  \S+/fit/labels/labels\.npz$", text, re.M)


class FakeRemote:
    """A value left on the worker: its repr only by name, as a dbx Remote proxy forwards it."""

    def __init__(self, value):
        self._value = value

    def __getattr__(self, name):
        return getattr(self._value, name)


FakeRemote.__name__ = "Remote"


@pytest.fixture
def remote_dbx(monkeypatch):
    """dbx as read_text uses it, with no Ray: an entry whose trueinst() is recorded, and an SshRay that starts nothing."""
    import dbx

    calls = {"trueinst": [], "session": []}

    class Block:
        def read(self, *topic):
            return {"classes": FakeRemote(["a", "b"]), "n": 3, "long": "x" * 50}[topic[0]]

    class Entry(dict):
        def trueinst(self, **kwargs):
            calls["trueinst"].append(kwargs)
            return Block()

        def read(self, thing, raw=False):
            return "$pkg.Datablock()" if thing == "quote" else None

    monkeypatch.setattr(dbx.BuildJournal, "read_entries", lambda paths, **kw: [Entry(gitrepo="/home/me/dbx:/home/me/proj")])
    monkeypatch.setattr(dbx.BuildJournalEntry, "column", staticmethod(lambda entry, name: entry.get(name)))
    monkeypatch.setattr(dbx.SshRay, "session", classmethod(lambda cls, host, python: calls["session"].append((host, python)) or SimpleNamespace(address="ray://localhost:9")))
    monkeypatch.setitem(dbxpipelines._REMOTE_, "key", None)
    return calls


from types import SimpleNamespace  # noqa: E402


def test_read_instantiates_on_the_datalakes_host_and_keeps_the_datablock(remote_dbx):
    row = {"journal_entry_path": "ssh://host/data/lake/e.parquet", "id": "e1", "anchorkeypath": "/data/lake/pkg.Probe/aa20"}
    text = dbxpipelines.read_text(row, ("classes",), python="~/envs/x/bin/python")
    assert text.splitlines()[0].endswith("trueinst() on host")
    assert text.splitlines()[1:] == ["(a proxy to the value on host)", "", "['a', 'b']"]
    assert remote_dbx["session"] == [("host", "~/envs/x/bin/python")]
    assert remote_dbx["trueinst"] == [{"address": "ray://localhost:9", "gitrepo": "/home/me/dbx:/home/me/proj"}]
    # Read again: the same datablock, not another worker.
    assert dbxpipelines.read_text(row, ("n",)).splitlines()[1:] == ["builtins.int", "", "3"]
    assert len(remote_dbx["trueinst"]) == 1
    # Another entry: instantiated afresh.
    dbxpipelines.read_text({**row, "id": "e2"}, ("n",))
    assert len(remote_dbx["trueinst"]) == 2


def test_the_head_runs_in_the_python_the_entrys_build_recorded(remote_dbx, monkeypatch):
    import dbx

    monkeypatch.setattr(dbx.BuildJournal, "read_entries", lambda paths, **kw: [
        type("E", (dict,), {"trueinst": lambda self, **kw: object(), "read": lambda self, *a, **k: None})(
            python="/env/bin/python")])
    dbxpipelines.read_text({"journal_entry_path": "ssh://host/lake/e.parquet", "id": "e1"}, ("n",))
    assert remote_dbx["session"] == [("host", "/env/bin/python")]


def test_an_override_beats_the_recorded_python_and_python3_stands_in_for_none():
    assert dbxpipelines.remote_python({"python": "/env/bin/python"}, "/other/bin/python") == "/other/bin/python"
    assert dbxpipelines.remote_python({"python": "/env/bin/python"}) == "/env/bin/python"
    assert dbxpipelines.remote_python({}) == dbxpipelines.FALLBACK_PYTHON


def test_a_local_datalake_instantiates_here(remote_dbx):
    text = dbxpipelines.read_text({"journal_entry_path": "/data/lake/e.parquet", "id": "e1"}, ("n",))
    assert text.splitlines()[0].endswith("trueinst() on here")
    assert remote_dbx["trueinst"] == [{}] and remote_dbx["session"] == []


def test_a_long_read_is_cut_short(remote_dbx):
    text = dbxpipelines.read_text({"journal_entry_path": "/e.parquet", "id": "e1"}, ("long",), limit=10)
    last = text.splitlines()[-1]
    assert last.startswith("… cut short at 10 of 52 characters") and dbxpipelines.all_of_it(last), "a link to all of it, where it is cut"
    whole = dbxpipelines.read_text({"journal_entry_path": "/e.parquet", "id": "e1"}, ("long",), limit=None)
    assert not any(dbxpipelines.all_of_it(line) for line in whole.splitlines()) and len(whole.splitlines()[-1]) == 52


def test_a_failed_read_shows_its_traceback(remote_dbx):
    text = dbxpipelines.read_text({"journal_entry_path": "/e.parquet", "id": "e1"}, ("nope",))
    assert "KeyError: 'nope'" in text


@pytest.fixture
def pipelines_app(monkeypatch):
    """A HypDbxJournal with one point and no reads behind it."""
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from hyp.app import Worker

    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker())
    row = {"anchorkeypath": "/lake/pkg.Train/k", "datalake": "/lake", "tag": "pkg.train"}
    app.snap = SimpleNamespace(points=[{"row": row}], summaries=["train"], texts=["t"])
    app.constructed = {"/lake/pkg.Train/k": ["/lake/pkg.Model/v1", "/lake/pkg.Model/v2"]}
    app.opened = []
    monkeypatch.setattr(app, "__open_point__", lambda i: app.opened.append(("pipeline", i)))
    monkeypatch.setattr(app, "_open_entrypoint_", lambda row, p, color=None: app.opened.append(("entrypoint", p)))
    return app


def test_a_left_click_on_a_pipeline_opens_it(pipelines_app):
    pipelines_app.__click_point__(0, 1.0)
    assert pipelines_app.opened == [("pipeline", 0)]


def test_a_right_click_on_a_pipeline_lists_its_entrypoints_there(pipelines_app):
    pipelines_app.__context_point__(0, (200, 150))
    popup = pipelines_app.popup
    assert popup.open and popup.button.topleft == (200, 150)
    assert popup.current() == [("pkg.Model/v1", "/lake/pkg.Model/v1"), ("pkg.Model/v2", "/lake/pkg.Model/v2")]
    popup.select("/lake/pkg.Model/v2")
    assert pipelines_app.opened == [("entrypoint", "/lake/pkg.Model/v2")], "no pipeline window under it"


def test_a_pipelines_version_is_its_recorded_one(pipelines_app):
    point = pipelines_app.snap.points[0]
    assert pipelines_app.__point_version__(0) is None
    point["row"]["version"] = "None"
    assert pipelines_app.__point_version__(0) is None
    point["row"]["version"] = "2"
    assert pipelines_app.__point_version__(0) == "2"
    assert "versions" in pipelines_app.settings and pipelines_app.settings["versions"]


def test_note_follows_slices_and_dfn_follows_cite_deslashed(tmp_path):
    dfn = r"""table: '$pkg.T(spec={\'n\': 1})'""" + "\n"
    for name, text in (("cite.txt", "$pkg.T(spec={})"), ("dfn.txt", dfn), ("spec.yaml", "n: 1\n"),
                       ("note.txt", "slices recorded:\nwhat can be read")):
        (tmp_path / name).write_text(text)
    row = {"anchor": "pkg.T", "tag": "pkg.t", "datetime": "2026-10-12T20-54-57.071615",
           "topics": "{'done': DATAFILE('done')}", "paths": "{'done': '/x/done'}",
           "slices": "{'features': None, 'labels': None}", "note": str(tmp_path / "note.txt"),
           "session": "s1", "cite": str(tmp_path / "cite.txt"), "dfn": str(tmp_path / "dfn.txt"),
           "spec": str(tmp_path / "spec.yaml"), "journal_entry_path": str(tmp_path / "e.parquet")}
    lines = dbxpipelines.entry(row).text.split("\n")
    at = {ln.split()[0]: i for i, ln in enumerate(lines) if ln and not ln.startswith(" ")}
    assert at["slices"] < at["note"] < at["session"], "the note right after what can be read"
    assert lines[at["note"]].endswith("slices recorded:") and lines[at["note"] + 1].strip() == "what can be read"
    sections = [ln for ln in lines if ln.startswith("── ")]
    assert sections[:3] == ["── cite ──", "── spec ──", "── dfn ──"]
    dfn = lines[lines.index("── dfn ──") + 1 :]
    assert dfn[0] == "table: '$pkg.T(spec={'n': 1})'", "shown deslashed"



def test_the_doc_is_right_under_the_anchor():
    row = {"tag": "pkg.t", "doc": "what T is", "anchor": "pkg.T", "datetime": "2026-10-12T20-54-57.071615"}
    lines = dbxpipelines.entry(row).text.split("\n")
    assert lines[0].split()[0] == "anchor" and lines[1].split(maxsplit=1) == ["doc", "what T is"]


def test_a_vars_docs_are_beside_their_values_in_the_spec_or_the_manifests():
    row = {"anchor": "pkg.T", "datetime": "2026-10-12T20-54-57.071615", "vardocs": "n: how many\nm: the map\n",
           "manifest": "anchor: pkg.T\nspec:\n  n: 1\n  m:\n    n: 2\n  k: 3\n"}
    lines = dbxpipelines.entry(row).text.split("\n")
    assert "        'n': 1,  # how many" in lines and "        'm': {  # the map" in lines
    assert "            'n': 2" in lines and "        'k': 3" in lines, "a nested key or an undocumented one, as it was"
    assert not any(ln.startswith("vardocs") for ln in lines), "shown beside the values, not as a row"
    row.pop("manifest")
    row["spec"] = "n: 1\n"
    assert "    'n': 1  # how many" in dbxpipelines.entry(row).text.split("\n")


def test_without_docs_an_entry_shows_no_doc_row_topic_doc_or_var_doc():
    row = {"anchor": "pkg.T", "doc": "what T is\nin two lines", "datetime": "2026-10-12T20-54-57.071615",
           "topics": "{'done': DATAFILE('done', doc='the marker')}", "vardocs": "n: how many\n", "spec": "n: 1\nm: 'a  # b'\n"}
    text = dbxpipelines.entry(row).text
    assert "what T is" in text and "the marker" in text and "  # how many" in text
    bare = dbxpipelines.without_docs(text)
    assert "what T is" not in bare and "in two lines" not in bare and "the marker" not in bare and "how many" not in bare
    assert "    'n': 1," in bare.split("\n") and "'a  # b'" in bare and "datetime" in bare


def test_without_docs_a_documented_key_is_its_value_alone():
    recorded = ("{'s': DATADICT('s.json', n=Annotated['int', Doc(\"clips, [all], ']'\")], "
                "d=Annotated[dict(m='float', x=Annotated['float', Doc('x')]), Doc('d')], doc='the summary')}")
    assert dbxpipelines.drop_annotations(recorded) == ("{'s': DATADICT('s.json', n='int', d=dict(m='float', x='float'), "
                                                       "doc='the summary')}")
    row = {"anchor": "pkg.T", "datetime": "2026-10-12T20-54-57.071615", "topics": recorded}
    bare = dbxpipelines.without_docs(dbxpipelines.entry(row).text)
    assert "Annotated" not in bare and "Doc(" not in bare and "n='int'" in bare

def test_reload_picks_up_new_pipelines_and_lays_out_afresh(tmp_path, monkeypatch):
    from hyp import layout

    lake, data = tmp_path / "lake", tmp_path / "data"
    monkeypatch.setenv("DBX_DATALAKE", str(lake))
    for i, name in enumerate("ABCDEF"):
        write_run(lake, f"{name}Pipeline", f"k{i}", i, f"x: {i}\n")
    engine = Engine(Store(data), HashEmbedder(), EchoSummarizer(), source=lambda progress: dbxpipelines.pipelines(progress))
    engine.start(quiet)
    assert len(engine.store) == 6
    write_run(lake, "GPipeline", "k6", 6, "x: 6\n")
    laid = []
    real = layout.compute
    monkeypatch.setattr(layout, "compute", lambda emb, **kw: laid.append(kw) or real(emb, **kw))
    engine.reload(quiet)
    assert len(engine.store) == 7 and engine.store.layout.shape == (7,)
    assert laid == [{"seed": 0, "links": []}], "laid out afresh, not seeded from the old layout"
    assert len(Store(data)) == 7, "and saved"


def test_reload_rereads_what_pipeline_windows_keep(pipelines_app):
    reads = []
    pipelines_app.run_async = lambda fn, then, failed=None: reads.append(fn)
    pipelines_app.sessions = {"s1": []}
    pipelines_app.__reload__()
    assert pipelines_app.journal is None and pipelines_app.constructed is None and pipelines_app.sessions == {}
    assert len(reads) == 3, "the pipeline journal, the entry datablocks, the anchors"


class RestEmbedder:
    """A base embedder whose vectors are what the test says: by the text after the label."""
    name = "fake:rest"

    def __init__(self, vectors):
        self.vectors = vectors

    def prepare(self, progress=print):
        pass

    def __call__(self, texts):
        return np.array([self.vectors[t] for t in texts], dtype=np.float32)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_a_labels_vector_is_its_own_and_near_its_neighbours():
    v = dbxpipelines.LabelFirstEmbedder.label_vector
    assert np.allclose(v("gigapath_probe_partition"), v("gigapath_probe_partition"))
    assert abs(np.linalg.norm(v("x")) - 1) < 1e-6
    assert cosine(v("gigapath_probe_partition"), v("gigapath_probe")) > cosine(v("gigapath_probe_partition"), v("pancan_tile_fold"))


def test_one_label_outweighs_any_difference_in_the_rest():
    rest = {"a": [1.0, 0.0], "b": [-1.0, 0.0], "c": [1.0, 0.0]}
    emb = dbxpipelines.LabelFirstEmbedder(RestEmbedder(rest))
    same_a, same_b, other = emb(["gigapath_probe_partition\na", "gigapath_probe_partition\nb", "pancan_tile_fold\nc"])
    assert cosine(same_a, same_b) >= 0.8 - 1e-6, "opposite rests, one label: still alike"
    assert cosine(same_a, same_b) > cosine(same_a, other), "identical rests, other labels: less alike"
    assert emb.name == "label-first(3):fake:rest"


def test_pipelines_sharing_a_label_lie_together():
    from hyp import layout

    rng = np.random.default_rng(0)
    labels = ["gigapath_probe_partition", "gigapath_deep_feature_clip", "pancan_tile_fold", "pancan_tile_clip"]
    texts = [f"{lab}\n{lab}-{i}" for lab in labels for i in range(12)]
    rest = {t.split("\n")[1]: rng.normal(size=32) for t in texts}
    positions = layout.compute(dbxpipelines.LabelFirstEmbedder(RestEmbedder(rest))(texts), seed=0)
    near = layout.nearest(np.stack([positions.real, positions.imag], axis=1), 3)
    agree = np.mean([texts[j].split("\n")[0] == texts[i].split("\n")[0] for i in range(len(texts)) for j in near[i]])
    assert agree > 0.9


def test_a_pipelines_embed_text_starts_with_its_label(tmp_path, monkeypatch):
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    write_run(tmp_path, "TrainPipeline", "aaaa", 0, "lr: 0.1\n")
    (e,) = dbxpipelines.pipelines(quiet)
    assert e.embed.split("\n")[:2] == ["trainpipeline", "pkg.TrainPipeline"]
    assert isinstance(dbxpipelines.HypDbxJournal.__embedder__(RestEmbedder({})), dbxpipelines.LabelFirstEmbedder)


class FakeTablet:
    """A tablet of FakeTable: *n* rows, a vector and a label each."""

    def __init__(self, i, n):
        self.i, self.n = i, n

    def n_rows(self, s):
        return self.n

    def data(self, *specs):
        vec = [np.full(4, self.i * 100 + r, dtype=np.int16) for r in range(self.n)]
        lab = [f"bag{self.i}"] * self.n
        return {"features": {"final": vec}, "bag_name": {"bag_name": lab}}


class FakeTable:
    n_tablets = 5

    def tablet(self, i):
        return FakeTablet(i, 10 + i)


@pytest.fixture
def fake_table(monkeypatch):
    import dbx

    monkeypatch.setattr(dbx, "eval", lambda quote: FakeTable(), raising=False)
    return FakeTable()


SLICED_ROW = {"journal_entry_path": "ssh://host/lake/e.parquet", "id": "e1", "anchorkeypath": "/lake/pkg.T/k",
              "datalake": "/lake",
              "slices": "{'features': {'final': 'ndarray:int8'}, 'bag_name': {'bag_name': 'str'}, 'tiles': None}"}


def test_declared_columns_are_the_journals():
    assert dbxpipelines.declared_columns(SLICED_ROW) == {"features": {"final": "ndarray:int8"}, "bag_name": {"bag_name": "str"}}
    assert dbxpipelines.recorded_slices(SLICED_ROW) == ["features", "bag_name", "tiles"]
    assert dbxpipelines.declared_columns({"slices": "{'tiles': None}"}) == {}, "a bare DATASLICE declares nothing to view"
    assert dbxpipelines.declared_columns({"slices": "None"}) == {} and dbxpipelines.declared_columns(None) == {}


def test_describe_plans_by_the_first_tablet(fake_table):
    describe, _ = dbxpipelines._remote_fns_()
    assert describe("$q", ["features"]) == {"tablets": 5, "rows0": {"features": 10}}


@pytest.mark.parametrize("workers", [1, 2])
def test_sample_takes_rows_of_each_tablet(fake_table, workers):
    _, sample = dbxpipelines._remote_fns_()
    specs = [("features", ["final"]), ("bag_name", ["bag_name"])]
    got = sample("$q", specs, [1, 3], 1.0, 4, 0, workers, ("features", "final"), ("bag_name", "bag_name"))
    assert got["X"].shape == (8, 4) and got["X"].dtype == np.float32 and got["errors"] == []
    assert [t for t, _ in got["rows"]] == [1] * 4 + [3] * 4, "per_tablet rows of each, in tablet order"
    assert got["labels"] == ["bag1"] * 4 + ["bag3"] * 4
    assert all(got["X"][k][0] == t * 100 + r for k, (t, r) in enumerate(got["rows"])), "each vector its row's"
    half = sample("$q", specs[:1], [0, 4], 0.5, None, 0, workers, ("features", "final"), None)
    assert len(half["X"]) == 5 + 7 and half["labels"] is None


def test_slice_sample_runs_in_the_pinned_worker(fake_table, monkeypatch):
    class Handle:
        def run(self, fn, *args):
            return fn(*args)

    monkeypatch.setattr(dbxpipelines, "_quote_and_handle_", lambda row, python: ("$q", Handle()))
    X, L, rows, errors = dbxpipelines.slice_sample(SLICED_ROW, ("features", "final"), ("bag_name", "bag_name"),
                                                   tablets=[0, 2], workers=1, per_tablet=3)
    assert X.shape == (6, 4) and L == ["bag0"] * 3 + ["bag2"] * 3 and rows[0][0] == 0 and not errors


def test_the_window_samples_what_is_picked_and_shows_it(pipelines_app, monkeypatch):
    from types import SimpleNamespace as NS

    from hyp import layout

    app = pipelines_app
    app.run_async = lambda fn, then, failed=None: then(fn())
    calls = []
    monkeypatch.setattr(dbxpipelines, "slice_plan", lambda row, python: {"tablets": 532, "rows0": {"features": 286}})
    monkeypatch.setattr(dbxpipelines, "slice_sample", lambda row, data, labels, fraction, **kw: calls.append((data, labels, fraction, kw))
                        or (np.eye(6, dtype=np.float32), ["a", "a", "b", "b", "c", "c"], [(0, r) for r in range(6)], []))
    monkeypatch.setattr(layout, "compute", lambda X, seed=0, links=(): np.linspace(0, 0.5, len(X)).astype(complex))
    window = NS(row=SLICED_ROW)
    menus = app._slice_menus_(window)
    data = window.slice_menus["data"]
    assert [v for _, v in data.current()] == [("features", "final", ()), ("bag_name", "bag_name", ())]
    data.select(("features", "final", ()))
    window.slice_menus["labels"].select(("bag_name", "bag_name", ()))
    count, fraction, per, expect = app._plan_(window)
    assert (count, per, expect) == (64, 63, 63 * 64), "auto: 64 tablets, 4,000 rows split among them"
    menus[-1].on_click()
    (data_, labels_, fraction_, kw), = calls
    assert data_ == ("features", "final", ()) and labels_ == ("bag_name", "bag_name", ())
    assert len(kw["tablets"]) == 64 and kw["per_tablet"] == 63 and kw["workers"] == dbxpipelines.DEFAULT_WORKERS
    disk = app.viewers[-1]
    assert len(disk.positions) == 6 and disk.note is None and [l for _, l, _ in disk.legend] == ["a", "b", "c"]


def test_tablets_and_workers_are_shown_dimmed_until_the_plan_is_read(pipelines_app):
    from types import SimpleNamespace as NS

    app = pipelines_app
    window = NS(row=SLICED_ROW)
    app._slice_menus_(window)
    tablets, workers = window.slice_menus["tablets"], window.slice_menus["workers"]
    assert tablets.visible() and workers.visible() and not tablets.enabled() and not workers.enabled()
    key = (str(SLICED_ROW.get("journal_entry_path")), str(SLICED_ROW.get("id")))
    app.slice_info[key] = {"tablets": 532, "rows0": {}}
    assert tablets.enabled() and workers.enabled()
    app.slice_info[key] = {"tablets": 1, "rows0": {}}
    assert not tablets.visible() and not workers.visible(), "one tablet: nothing to choose"


def test_undeclared_slices_can_not_be_viewed(pipelines_app):
    from types import SimpleNamespace as NS

    window = NS(row={**SLICED_ROW, "slices": "{'tiles': None, 'annotations': None}"})
    app = pipelines_app
    menus = app._slice_menus_(window)
    assert window.slice_menus["data"].visible() and window.slice_menus["data"].current() == []
    assert "declare none" in window.slice_menus["data"].empty
    assert not window.slice_menus["rows"].visible() and not menus[-1].visible()


DICT_ROW = {**SLICED_ROW, "slices": ("{'features': {'final': 'ndarray:int8'}, "
                                     "'annotations': {'annotations': {'cohort': 'str', 'gdc': {'stage': 'str', 'age': 'int'}}}}")}


def test_a_dict_column_is_offered_key_by_key():
    assert dbxpipelines.column_choices(DICT_ROW) == [
        ("features", "final", (), "ndarray:int8"),
        ("annotations", "annotations", ("cohort",), "str"),
        ("annotations", "annotations", ("gdc", "stage"), "str"),
        ("annotations", "annotations", ("gdc", "age"), "int"),
    ]


class FakeDictTable(FakeTable):
    """Its rows' annotations a dict, as data() reads a dict column narrowed to the keys asked: one key, the leaf; two, a pruned dict."""

    asked = []

    def tablet(self, i):
        table = self

        class Tablet(FakeTablet):
            def data(self, *specs):
                table.asked.append(specs)
                got = super().data()
                selections = dict(specs).get("annotations", [])
                rows = [{"cohort": f"c{self.i}", "gdc": {"stage": f"s{r % 2}"}} for r in range(self.n)]
                if len(selections) == 1 and isinstance(selections[0], tuple):
                    path = selections[0][1:]
                    leaf = rows
                    for k in path:
                        leaf = [v[k] for v in leaf]
                    got["annotations"] = {"annotations": leaf}
                else:
                    got["annotations"] = {"annotations": rows}
                return got

        return Tablet(i, 10 + i)


def test_a_key_of_a_dict_column_labels_the_points(monkeypatch):
    import dbx

    monkeypatch.setattr(dbx, "eval", lambda quote: FakeDictTable(), raising=False)

    class Handle:
        def run(self, fn, *args):
            return fn(*args)

    monkeypatch.setattr(dbxpipelines, "_quote_and_handle_", lambda row, python: ("$q", Handle()))
    FakeDictTable.asked = []
    X, L, rows, errors = dbxpipelines.slice_sample(DICT_ROW, ("features", "final", ()), ("annotations", "annotations", ("gdc", "stage")),
                                                   tablets=[0, 1], workers=1, per_tablet=4)
    assert FakeDictTable.asked[0] == (("features", ["final"]), ("annotations", [("annotations", "gdc", "stage")]))
    assert set(L) <= {"s0", "s1"} and len(L) == 8 and not errors
    # Two keys of one column: dbx hands back the dict pruned to both, and each pick is walked to its own.
    FakeDictTable.asked = []
    X, L, rows, errors = dbxpipelines.slice_sample(DICT_ROW, ("features", "final", ()), ("annotations", "annotations", ("cohort",)),
                                                   tablets=[1], workers=1, per_tablet=3)
    assert L == ["c1"] * 3


def test_a_dumps_datablocks_are_shown_not_made(tmp_path, monkeypatch):
    """A dfn holds its upstream datablocks: reading it for show must not instantiate them -- here, with whatever code this process has."""
    monkeypatch.setitem(sys.modules, "nowhere_pkg", None)  # not importable: making it would fail
    dump = tmp_path / "dfn.yaml"
    dump.write_text(
        "spec:\n"
        "  columns: !!python/tuple [annotations, case_id]\n"
        "  upstream: !!python/object:nowhere_pkg.Datablock\n"
        "    spec: {fold: 1}\n"
        "  fn: !!python/name:nowhere_pkg.fn ''\n"
    )
    data = dbxpipelines.read_dump(str(dump))
    assert data["spec"]["columns"] == ("annotations", "case_id")
    assert repr(data["spec"]["upstream"]) == "nowhere_pkg.Datablock({'spec': {'fold': 1}})"
    assert repr(data["spec"]["fn"]) == "nowhere_pkg.fn"
    shown, _ = dbxpipelines._side_file_("dfn", str(dump), "")
    assert "nowhere_pkg.Datablock({" in shown and "'fold': 1" in shown


def test_an_entry_datablocks_title_takes_its_pipelines_color(pipelines_app, monkeypatch):
    app = pipelines_app
    app.settings["title colors"] = True
    monkeypatch.setattr(app, "_show_entrypoint_", lambda window, row, p: None)
    pipeline_color = lambda: (1, 2, 3)  # noqa: E731
    dbxpipelines.HypDbxJournal._open_entrypoint_(app, {"datalake": "/lake"}, "/lake/pkg.Datablock/aa", pipeline_color)
    assert app.viewers[-1].title_color is pipeline_color


def test_extra_construction_events_reach_the_pipejournal(monkeypatch):
    import dbx
    import pandas as pd

    seen = {}
    monkeypatch.setattr(dbx, "pipejournal", lambda **kw: seen.update(kw) or pd.DataFrame())
    assert dbxpipelines.constructed_entrypaths(4, ("ckpt",)) == {}
    assert seen["constructed_entrypoints_only"] and seen["extra_construction_events"] == ("ckpt",)


def test_ece_is_the_short_of_extra_construction_events_and_is_for_pipejournal(monkeypatch):
    from hyp import app as app_mod

    with pytest.raises(SystemExit):
        app_mod.main(["--ece", "ckpt"])
    parsed = {}
    monkeypatch.setattr(app_mod, "Store", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("parsed")))
    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "__default_data__", classmethod(lambda cls, args: parsed.update(vars(args)) or "/x"))
    with pytest.raises(RuntimeError, match="parsed"):
        app_mod.main(["--journal", "--ece", "ckpt", "fit:end"])
    assert parsed["extra_construction_events"] == ["ckpt", "fit:end"]


def test_a_pipelines_window_lists_its_sessions_datablocks_and_opens_them(pipelines_app, monkeypatch):
    app = pipelines_app
    app.snap.positions = np.array([0.2 + 0j])
    row = {**app.snap.points[0]["row"], "session": "s1", "journal_entry_path": "/lake/.pipelines/x/e.parquet"}
    app.snap.points[0]["row"] = row
    app.sessions["s1"] = [("/lake/pkg.Model/v1", "build:end"), ("/lake/pkg.Data/d1", "build:end")]
    dbxpipelines.HypDbxJournal.__open_point__(app, 0)
    viewer = app.viewers[-1]
    session = next(m for m in viewer.menus if getattr(m, "label", "") == "session datablocks")
    assert session.visible()
    assert [v for _, v in session.current()] == ["/lake/pkg.Model/v1", "/lake/pkg.Data/d1", dbxpipelines.SESSION_DISKS["session"]], "then all of them, on a disk"
    session.select("/lake/pkg.Data/d1")
    assert app.opened == [("entrypoint", "/lake/pkg.Data/d1")]
    viewer.row = {**row, "session": None}
    assert not session.visible()


JOURNAL_ROWS = [
    {"anchor": "pkg.Model", "anchorkeypath": "/lake/pkg.Model/v1", "datetime": "2026-10-12 10:00:00", "event": "build:start",
     "journal_entry_path": "ssh://host/lake/pkg.Model/v1/.journal/e2.parquet", "datalake": "/lake", "tag": "pkg.models:FIRST"},
    {"anchor": "pkg.Model", "anchorkeypath": "/lake/pkg.Model/v1", "datetime": "2026-10-11 10:00:00", "event": "build:end",
     "journal_entry_path": "ssh://host/lake/pkg.Model/v1/.journal/e1.parquet", "datalake": "/lake", "tag": "pkg.models:FIRST"},
    {"anchor": "pkg.Model", "anchorkeypath": "/lake/pkg.Model/v2", "datetime": "2026-10-13 10:00:00", "event": "build:end",
     "journal_entry_path": "ssh://host/lake/pkg.Model/v2/.journal/e3.parquet", "datalake": "/lake", "tag": "pkg.models:SECOND"},
    {"anchor": "pkg.Model", "anchorkeypath": "/lake/.pipelines/pkg.Model/p", "datetime": "2026-10-13 11:00:00", "event": "create",
     "journal_entry_path": "ssh://host/lake/.pipelines/pkg.Model/p/.journal/e4.parquet", "datalake": "/lake", "tag": "pkg.models:PIPE"},
]


@pytest.fixture
def anchor_journal(monkeypatch):
    import dbx

    monkeypatch.setattr(dbx, "default_datalake", lambda: "ssh://host/lake")
    monkeypatch.setattr(dbx.BuildJournal, "list", lambda anchor, **kw: [f"f{i}" for i in range(len(JOURNAL_ROWS))])
    monkeypatch.setattr(dbx.BuildJournal, "read_frame", lambda files, **kw: pd.DataFrame(JOURNAL_ROWS))
    monkeypatch.setattr(dbxpipelines, "_side_file_", lambda *a: None)
    monkeypatch.setattr(dbxpipelines, "var_name", lambda row: None)


def test_an_anchors_datablocks_are_its_newest_entries_and_no_pipelines(anchor_journal):
    found = dbxpipelines.datablocks("pkg.Model", progress=lambda *a: None, n_workers=2)
    assert [e.key for e in found] == ["/lake/pkg.Model/v2", "/lake/pkg.Model/v1"]
    assert found[1].extra["row"]["event"] == "build:start", "a datablock's newest entry"


def test_journal_without_an_anchor_is_the_pipelines_and_with_one_its_datablocks(monkeypatch):
    from hyp import app as app_mod

    chosen = []

    def stop(cls, args):
        chosen.append((cls.__name__, args.journal))
        raise RuntimeError("chosen")

    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "__default_data__", classmethod(stop))
    for argv in (["--journal"], ["--journal", "pipelines"], ["--journal", "pkg.Model"]):
        with pytest.raises(RuntimeError, match="chosen"):
            app_mod.main(argv)
    assert chosen == [("HypDbxJournal", "pipelines"), ("HypDbxJournal", "pipelines"), ("HypDbxJournal", "pkg.Model")]
    # An anchor's journal first, the pipelines picked later: what they are read with is given at the start.
    for argv in (["--journal", "pkg.Model", "--ece", "ckpt"],
                 ["--journal", "pkg.Model", "--pipelines-with-constructed-entrypoints-only"],
                 ["--journal", "--pipelines-with-journaled-entrypoints-only"],
                 ["--journal", "--pipelines-all"]):
        with pytest.raises(RuntimeError, match="chosen"):
            app_mod.main(argv)
    for argv in (["--pipejournal"],
                 ["--pipelines-with-journaled-entrypoints-only"],
                 ["--journal", "--pipelines-valid-entrypoints-only"],
                 ["--journal", "--pipelines-constructed-entrypoints-only"],
                 ["--journal", "--pipelines-with-journaled-entrypoints-only", "--pipelines-with-constructed-entrypoints-only"],
                 ["--pipelines-all"],
                 ["--journal", "--pipelines-all", "--pipelines-with-constructed-entrypoints-only"]):
        with pytest.raises(SystemExit):
            app_mod.main(argv)
    with pytest.raises(RuntimeError, match="chosen"):
        app_mod.main(["--journal", "--filter", "tag=x"])  # the pipelines take one too
    with pytest.raises(SystemExit):
        app_mod.main(["--filter", "tag=x"]), "a filter is a journal's"
    with pytest.raises(SystemExit):
        app_mod.main(["--journal", "pkg.Model", "--filter", "no equals sign"])


def _blocked_lake_(tmp_path):
    """A datalake path no corpus can be made under: below a plain file."""
    (tmp_path / "file").write_text("")
    return str(tmp_path / "file" / "lake")


def test_a_corpus_that_cannot_be_opened_says_where_it_came_from(tmp_path, monkeypatch):
    from hyp import app as app_mod

    monkeypatch.setenv("DBX_DATALAKE", _blocked_lake_(tmp_path))
    monkeypatch.delenv("DBX_STORAGE_OPTIONS", raising=False)
    with pytest.raises(SystemExit, match=r"\(from DBX_DATALAKE; read as a local path\)"):
        app_mod.main(["--journal"])
    monkeypatch.setenv("DBX_STORAGE_OPTIONS", "protocol=ssh")
    assert dbxpipelines.HypDbxJournal.__data_origin__(None) == "from DBX_DATALAKE", "a protocol makes it not local"
    monkeypatch.delenv("DBX_STORAGE_OPTIONS")
    with pytest.raises(SystemExit, match=r"\(--data\)"):
        app_mod.main(["--journal", "--data", _blocked_lake_(tmp_path)])


def test_an_anchors_corpus_is_kept_apart_from_the_pipelines(anchor_journal):
    from types import SimpleNamespace as NS

    assert dbxpipelines.HypDbxJournal.__default_data__(NS(journal="pkg.Model")) == "ssh://host/lake/.hyp/anchors/pkg.Model"
    assert dbxpipelines.HypDbxJournal.__default_data__(NS(journal="pipelines")) == "ssh://host/lake/.hyp"


@pytest.fixture
def journal_app(anchor_journal, monkeypatch):
    import os
    from types import SimpleNamespace as NS

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from hyp.app import Worker

    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker(), args=NS(journal="pkg.Model", n_workers=2))
    found = dbxpipelines.datablocks("pkg.Model", progress=lambda *a: None, n_workers=2)
    app.snap = NS(positions=np.array([0.1 + 0j, 0.2 + 0j]), summaries=[e.summary for e in found], texts=[e.text for e in found],
                  points=[{**e.extra} for e in found])
    return app


def test_a_click_on_a_datablock_opens_its_window_titled_by_the_anchors_datablocks(journal_app):
    app = journal_app
    assert app.title == "hyp: dbx pkg.Model" and app.constructed == {}
    app.__click_point__(1, 0.0)
    window = app.viewers[-1]
    title = window.menus[0]
    assert title.value == "/lake/pkg.Model/v1"
    assert [v for _, v in title.current()] == ["/lake/pkg.Model/v2", "/lake/pkg.Model/v1"]


def test_a_right_click_on_a_datablock_lists_its_sessions_datablocks(journal_app):
    app = journal_app
    app.snap.points[0]["row"]["session"] = "s9"
    app.sessions["s9"] = [("/lake/pkg.Data/d1", "build:end")]
    app.__context_point__(0, (10, 10))
    assert [v for _, v in app.popup.current()] == ["/lake/pkg.Data/d1"]
    app.popup.select("/lake/pkg.Data/d1")
    assert app.viewers[-1].menus[0].value == "/lake/pkg.Data/d1"


def test_a_datablocks_tag_is_under_its_label_and_the_datetime_after_it_or_below(journal_app):
    app = journal_app
    assert app.__point_label__(0) == "models:SECOND" and app.__point_tag__(0) == "pkg.models:SECOND"
    assert app.sublabel(0) == "pkg.models:SECOND · 2026-10-13 10:00"
    app.snap.points[0]["row"]["tag"] = "pkg.some.rather.long.package.models:SECOND"
    assert app.sublabel(0) == "pkg.some.rather.long.package.models:SECOND\n2026-10-13 10:00"
    app.label(0, app.__point_label__(0), app.sublabel(0))  # three lines draw
    app.snap.points[0]["row"]["tag"] = "None"
    assert app.sublabel(0) == "2026-10-13 10:00", "dbx writes a missing tag as None"


def test_a_description_is_below_the_tag_its_first_line_unless_in_full(journal_app):
    app = journal_app
    app.snap.points[0]["row"]["description"] = "the second model\ntrained twice"
    assert app.sublabel(0) == "pkg.models:SECOND\nthe second model\n2026-10-13 10:00"
    assert app.sublabel(0, full=True) == "pkg.models:SECOND\nthe second model\ntrained twice\n2026-10-13 10:00"
    app.settings["descriptions"] = False
    assert app.sublabel(0) == "pkg.models:SECOND · 2026-10-13 10:00"
    app.settings["descriptions"] = True
    app.snap.points[0]["row"]["description"] = "None"
    assert app.sublabel(0) == "pkg.models:SECOND · 2026-10-13 10:00", "dbx writes a missing description as None"
    app._toggle_setting_("tags")
    assert app.sublabel(1) == "2026-10-12 10:00"


def test_a_pipeline_is_labeled_by_its_tag_already_and_shows_it_no_more(pipelines_app):
    assert pipelines_app.__point_tag__(0) is None


def test_a_quote_is_rerun_by_dbx_eval_as_recorded_quoted_for_bash():
    """What bash hands dbx.pprint is dbx.eval of the quote, exactly as recorded: its nested datablocks bare, as only dbx.eval reads them."""
    import ast
    import subprocess

    quote = """$pkg.T(spec={'s': "a $b `c` \\\\ d", 'up': pkg.U(spec={'n': 1})}, tag='x')"""
    for cite in (False, True):
        line = dbxpipelines.rerun_line(quote, cite=cite)
        assert line.startswith('dbx.pprint "')
        # What bash makes of the argument: printed, by bash itself, in dbx.pprint's place.
        arg = subprocess.run(["bash", "-c", "printf %s " + line[len("dbx.pprint "):]], capture_output=True, text=True, check=True).stdout
        call = ast.parse(arg, mode="eval").body
        if cite:
            assert call.func.attr == "cite" and not call.args
            call = call.func.value
        assert ast.unparse(call.func) == "dbx.eval" and ast.literal_eval(call.args[0]) == quote


def test_the_quote_and_cite_buttons_follow_the_entry_shown_and_open_the_line(journal_app, tmp_path):
    app = journal_app
    (tmp_path / "quote.txt").write_text("$pkg.T(spec={'n': 1})\n")
    app.__click_point__(0, 0.0)
    app.run_async = lambda fn, then, failed=None: then(fn())  # the quote read at once: the journal's, by the click, never
    window = app.viewers[-1]
    quote, cite = [m for m in window.menus if getattr(m, "label", None) in ("quote", "cite")]
    window.row = {"quote": "None"}
    assert not quote.visible() and not cite.visible()
    window.row = {"quote": str(tmp_path / "quote.txt"), "journal_entry_path": str(tmp_path / "e.parquet"), "datetime": "2026-10-13 10:00:00",
                  "revision": "aaaaaaaaaaaa:bbbbbbbbbbbb"}
    assert quote.visible() and cite.visible()
    cite.on_click()
    line = app.viewers[-1]
    assert line.text == dbxpipelines.rerun_line("$pkg.T(spec={'n': 1})", cite=True), "unpinned at first"
    how, pin = line.menus
    assert pin.visible() and pin.label.startswith("[ ]")
    pin.on_click()
    assert line.text.startswith("dbx.pprint --revision=aaaaaaaaaaaa:bbbbbbbbbbbb \"dbx.eval(") and line.text.endswith(".cite()\"")
    assert pin.label == "[x]  --revision=aaaaaaaa:bbbbbbbb"
    how.select("quote")
    assert line.text == dbxpipelines.rerun_line("$pkg.T(spec={'n': 1})", revision="aaaaaaaaaaaa:bbbbbbbbbbbb")
    assert how.label.startswith("quote · 2026-10-13 10:00:00")


def test_an_entry_with_no_revision_has_no_pin(journal_app, tmp_path):
    app = journal_app
    (tmp_path / "quote.txt").write_text("$pkg.T()\n")
    app.run_async = lambda fn, then, failed=None: then(fn())
    app._open_rerun_({"quote": str(tmp_path / "quote.txt"), "revision": "None"}, "quote")
    assert not app.viewers[-1].menus[1].visible()
    assert app.viewers[-1].text == dbxpipelines.rerun_line("$pkg.T()") == r'''dbx.pprint "dbx.eval(\"\$pkg.T()\")"'''


@pytest.mark.parametrize("text, filters", [
    ("", {}),
    ("tag=gigapath", {"tag": "gigapath"}),
    ("tag=gigapath, event=build:end|note", {"tag": "gigapath", "event": "build:end|note"}),
    ("tag=a{1,3}, version=3", {"tag": "a{1,3}", "version": "3"}),
    (" key.with.dots = v , ", {"key.with.dots": "v"}),
])
def test_filters_are_key_equals_pattern_separated_by_commas(text, filters):
    assert dbxpipelines.parse_filters(text) == filters
    assert dbxpipelines.parse_filters(dbxpipelines.format_filters(filters)) == filters


@pytest.mark.parametrize("text", ["tag", "=x", "oops, tag=a"])
def test_a_filter_without_its_key_is_refused(text):
    with pytest.raises(ValueError):
        dbxpipelines.parse_filters(text)


def test_an_anchors_filters_reach_its_journal(monkeypatch):
    import dbx

    seen = {}
    monkeypatch.setattr(dbx, "default_datalake", lambda: "ssh://host/lake")
    monkeypatch.setattr(dbx.BuildJournal, "list", lambda anchor, **kw: [])
    monkeypatch.setattr(dbx.BuildJournal, "read_frame", lambda files, **kw: seen.update(kw) or pd.DataFrame())
    assert dbxpipelines.datablocks("pkg.Model", progress=lambda *a: None, filters={"tag": "first"}) == []
    assert seen["tag"] == "first"


def test_the_journal_menu_lists_the_pipelines_the_execs_then_the_anchors(pipelines_app):
    app = pipelines_app
    assert app.journal_menu.current() is None, "the anchors, still being read"
    app.anchors = ["pkg.Data", "pkg.Model"]
    assert app.journal_menu.current() == [("pipelines", dbxpipelines.PIPELINES), ("exec", dbxpipelines.EXEC),
                                          ("pkg.Data", "pkg.Data"), ("pkg.Model", "pkg.Model")]
    assert app.filter_field.visible(), "the pipelines take a filter too"


@pytest.fixture
def switching(pipelines_app, monkeypatch):
    """The app with its switches recorded, not run: (anchor, filters) each."""
    import dbx

    monkeypatch.setattr(dbx, "default_datalake", lambda: "ssh://host/lake")
    jobs = []
    pipelines_app.worker.submit = jobs.append
    return pipelines_app, jobs


def test_the_pipelines_menu_picks_them_by_their_entrypoints(switching, monkeypatch):
    app, jobs = switching
    sources = []
    monkeypatch.setattr(dbxpipelines, "journal_source", lambda *a: sources.append(a))
    menu = app.entrypoints_menu
    assert menu.label == "pipelines with constructed entrypoints" and menu.visible(), "the default"
    assert [v for _, v in menu.current()] == ["all", "journaled", "constructed"]
    menu.select("journaled")
    assert app.entrypoints == "journaled" and menu.label == "pipelines with journaled entrypoints"
    assert len(jobs) == 1 and sources[-1][3] == "journaled", "the pipelines shown: read again"
    menu.select("journaled")
    assert len(jobs) == 1, "the same: nothing to read"
    app.anchors = ["pkg.Model"]
    app.journal_menu.select("pkg.Model")
    menu.select("all")
    assert app.entrypoints == "all" and len(jobs) == 2, "an anchor shown: no read, only the setting"
    app.journal_menu.select(dbxpipelines.PIPELINES)
    assert len(jobs) == 3 and sources[-1][0] is None and sources[-1][3] == "all", "set before the pipelines are picked"


@pytest.mark.parametrize("flags, entrypoints", [({}, "constructed"),
                                                ({"pipelines_all": True}, "all"),
                                                ({"pipelines_with_constructed_entrypoints_only": True}, "constructed"),
                                                ({"pipelines_with_journaled_entrypoints_only": True}, "journaled")])
def test_the_cli_flags_set_the_menu(monkeypatch, flags, entrypoints):
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from hyp.app import Worker

    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    args = SimpleNamespace(journal="pipelines", filter=None, n_workers=4, extra_construction_events=["ckpt"],
                           remote_python=None, **flags)
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker(), args=args)
    assert app.entrypoints == entrypoints
    sources = []
    monkeypatch.setattr(dbxpipelines, "pipelines", lambda progress, **kw: sources.append(kw) or [])
    dbxpipelines.HypDbxJournal.__source__(args)(quiet)
    assert sources == [{"n_workers": 4, "filters": {}, "entrypoints": entrypoints, "extra_events": ("ckpt",)}]


def test_picking_an_anchor_switches_to_its_datablocks(switching):
    app, jobs = switching
    app.anchors = ["pkg.Model"]
    app.journal_menu.select("pkg.Model")
    assert app.anchor == "pkg.Model" and app.snap is None and app.viewers == [] and len(jobs) == 1
    assert app.title == "hyp: dbx pkg.Model" and app.journal_menu.label == "journal: pkg.Model"
    assert app.filter_field.visible() and app.constructed == {}
    assert app.HINT == dbxpipelines.HypDbxJournal.HINTS["anchor"]
    app.journal_menu.select(dbxpipelines.PIPELINES)
    assert app.anchor is None and app.HINT == dbxpipelines.HypDbxJournal.HINTS["pipelines"] and len(jobs) == 2


def test_a_filter_submitted_switches_to_the_filtered_datablocks(switching):
    app, jobs = switching
    app.switch("pkg.Model")
    app.filter_field.text = "tag=first, event=build:end"
    app.filter_field._apply_ = None
    app.filter_field.on_submit(app.filter_field.text)
    assert app.filters == {"tag": "first", "event": "build:end"} and len(jobs) == 2
    app.filter_field.on_submit("nonsense")
    assert app.error.startswith("filter:") and len(jobs) == 2, "refused: no switch"


def test_a_switch_opens_the_journals_own_corpus_and_shows_it(switching, monkeypatch, tmp_path):
    from hyp import store as store_mod

    app, jobs = switching
    opened = []
    monkeypatch.setattr(store_mod, "Store", lambda data, options, slim=False: opened.append(data) or "STORE")
    calls = []
    app.engine = SimpleNamespace(switch=lambda store, source: calls.append(("switch", store)),
                                 start=lambda progress: calls.append(("start",)), snapshot=lambda: "SNAP")
    app.switch("pkg.Model", {"tag": "x"})
    jobs[-1](lambda *a: None)
    assert opened == ["ssh://host/lake/.hyp/anchors/pkg.Model"] and calls == [("switch", "STORE"), ("start",)]
    assert ("snapshot", ("SNAP", None)) in list(app.worker.events.queue)


def test_a_datablock_of_a_switched_to_anchor_opens_its_window(switching, anchor_journal):
    app, jobs = switching
    app.switch("pkg.Model")
    found = dbxpipelines.datablocks("pkg.Model", progress=lambda *a: None, n_workers=2)
    app.snap = SimpleNamespace(positions=np.array([0.1 + 0j, 0.2 + 0j]), summaries=[e.summary for e in found],
                               texts=[e.text for e in found], points=[{**e.extra} for e in found])
    dbxpipelines.HypDbxJournal.__open_point__(app, 0)
    assert app.opened == [("entrypoint", "/lake/pkg.Model/v2")], "the datablock's own window, as an entry datablock's"


def test_a_datablock_menu_copies_the_anchorkey_a_journal_filter_matches():
    """Right-click on a datablock menu's item: its path less the row's lake -- what anchorkeypath= matches by containment."""
    cls = dbxpipelines.HypDbxJournal
    kw = cls._copies_anchorkey_(cls, {"datalake": "ssh://host/lake"})
    assert kw["copy"]("ssh://host/lake/pkg.Datablock/version=2/1234abcd") == "pkg.Datablock/version=2/1234abcd"
    assert kw["copy"]("/elsewhere/pkg.Datablock/1234abcd") == "/elsewhere/pkg.Datablock/1234abcd", "another lake's, whole"
    assert "anchorkey" in kw["copy_hint"]


def test_an_anchors_journal_is_listed_then_read_against_the_total(anchor_journal, monkeypatch):
    import dbx

    def list_(anchor, progress, **kw):
        progress("listing", 1, None)
        progress("listing", 3, None)
        return ["f0", "f1", "f2"]

    def read_frame(files, progress, **kw):
        assert files == ["f0", "f1", "f2"]
        progress("reading", 1, 3)
        return pd.DataFrame(JOURNAL_ROWS)

    monkeypatch.setattr(dbx.BuildJournal, "list", list_)
    monkeypatch.setattr(dbx.BuildJournal, "read_frame", read_frame)
    told = []
    dbxpipelines.datablocks("pkg.Model", progress=lambda msg, done=None, total=None: told.append((msg, done, total)), n_workers=2)
    listing, reading = "dbx.BuildJournal.list('pkg.Model')", "dbx.BuildJournal.read_frame(3 journal files of pkg.Model)"
    assert told[:5] == [(listing, None, None), (listing, 1, None), (listing, 3, None), (reading, 0, 3), (reading, 1, 3)]
    assert told[-1][1:] == (2, 2), "and then the side files, counted"


def test_a_pipelines_exec_menu_lists_every_command_that_touched_it(tmp_path, monkeypatch):
    """Not only the command that wrote the entry shown: the one that built its entry datablock, too; and no other."""
    import dbx
    from test_pipelines import Flat

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    monkeypatch.setenv("DBX_DIRTY_REPO_OK", "1")
    dbx.exec("Flat(spec={'n': 5}).create()", Flat=Flat)
    root = Flat(spec={"n": 5}).create()  # outside dbx.exec: no command of its own
    dbx.exec("root.var.leaf.build(); root.build()", root=root)
    dbx.exec("1 + 1")

    journal = dbxpipelines.journal_entries()
    row = {k: v for k, v in journal.iloc[0].items()}
    lake = str(tmp_path)
    execs = dbxpipelines.session_execs(lake, lake)
    items = dbxpipelines.HypDbxJournal._exec_items_(lake, execs, dbxpipelines.pipeline_sessions(row, journal))
    assert [execs[s][i]["exec"] for _, (_, s, i) in items] == ["root.var.leaf.build(); root.build()", "Flat(spec={'n': 5}).create()"]


@pytest.fixture
def diffed(tmp_path, monkeypatch):
    """A pipeline journal of one anchor: three hashes under its tag, run in that order, and a fourth under another tag.

    Each records its `type`, as every entry has since it was a column: without one, `signature` is read as an older
    journal's, where it held the type.
    """
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    for i, (key, lr) in enumerate((("aaaa", 0.1), ("bbbb", 0.2), ("cccc", 0.2))):
        write_run(tmp_path, "TrainPipeline", key, i, f"lr: {lr}\n", signature=f"(spec={{'lr': {lr}, 'seed': {i}}})", inline=True,
                  type="(spec=...)/version=None")
    write_run(tmp_path, "TrainPipeline", "dddd", 3, "lr: 0.4\n", signature="(spec={'lr': 0.4, 'seed': 0})", inline=True,
              type="(spec=...)/version=None")
    entries = dbxpipelines.journal_entries()
    other = entries["hash"] == "hdddd"
    entries.loc[other, "tag"] = "pkg.pipelines.other"
    return entries


def test_the_hashes_a_diff_chooses_among_are_the_tags_newest_first(diffed):
    row = dict(diffed[diffed["hash"] == "haaaa"].iloc[0])
    assert list(dbxpipelines.diff_hashes(diffed, row)) == ["hcccc", "hbbbb", "haaaa"]
    assert list(dbxpipelines.diff_hashes(diffed, row, tag_only=False)) == ["hdddd", "hcccc", "hbbbb", "haaaa"]


def test_diff_text_says_each_differing_leaf_hash_by_hash(diffed):
    frame = dbxpipelines.diff_frame(diffed, ["hcccc", "hbbbb", "haaaa"], "signature")
    legend = {h: f"legend {h}" for h in frame.columns}
    text = dbxpipelines.diff_text(frame, legend, "signature")
    assert text.split("\n")[:3] == ["legend hcccc", "legend hbbbb", "legend haaaa"]
    assert "spec.lr\n    hcccc   0.2\n    hbbbb   0.2\n    haaaa   0.1\n" in text
    assert "spec.seed\n    hcccc   2\n    hbbbb   1\n    haaaa   0\n" in text


def test_diff_text_of_nothing_differing(diffed):
    frame = dbxpipelines.diff_frame(diffed, ["hcccc", "haaaa"], "ops")
    text = dbxpipelines.diff_text(frame, {}, "ops")
    assert text.startswith("hcccc\nhaaaa\n\ntag\n")       # the headers, there in every mode
    assert text.endswith(dbxpipelines.diff_nothing(frame, "ops"))


def test_the_diff_window_compares_what_is_picked(pipelines_app, diffed):
    app = pipelines_app
    app.journal = diffed
    app.run_async = lambda fn, then, failed=None: then(fn())
    row = dict(diffed[diffed["hash"] == "haaaa"].iloc[0])
    app.viewers = [SimpleNamespace(row=row)]
    app._open_diff_(row, diffed)
    window = app.viewers[-1]
    mode, layout, scope, fields, picks = window.menus
    layout.select("list")                              # a block per field, as these read it
    assert picks.label == "hashes · 3 of 3" and "spec.seed" in window.text and "hdddd" not in window.text

    scope.on_click()                                   # the whole anchor
    assert picks.label == "hashes · 4 of 4" and "hdddd" in window.text

    picks.select("none")
    assert window.text.startswith("pick at least two hashes")
    picks.select("haaaa")
    picks.select("hdddd")
    assert picks.label == "hashes · 2 of 4"
    assert "spec.lr\n    hdddd   0.4\n    haaaa   0.1" in window.text
    marks = {h: t[:11] for t, h in picks.current()[2:]}
    assert marks["haaaa"] == "[x] * haaaa", "the window's own hash, starred"
    assert marks["hbbbb"] == "[ ]   hbbbb" and marks["hdddd"] == "[x]   hdddd"

    mode.select("ops")
    # These two differ in no op, but they are different datablocks: their tags differ, and the diff says so.
    assert mode.label == "diff · ops" and "no difference in ops" not in window.text
    assert "tag\n    hdddd   'pkg.pipelines.other'" in window.text


def test_a_pipeline_window_diffs_against_a_second_hash_picked_from_its_menu(pipelines_app, diffed):
    app = pipelines_app
    app.journal = diffed
    app.run_async = lambda fn, then, failed=None: then(fn())
    row = dict(diffed[diffed["hash"] == "haaaa"].iloc[0])
    viewer = SimpleNamespace(row=row)
    app.viewers = [viewer]
    menu = app._pipeline_diff_menu_(viewer)
    items = [h for _, h in menu.current()]
    assert items == ["hcccc", "hbbbb", "hdddd", dbxpipelines.DIFF_SEVERAL], "its tag's first, then its anchor's"

    menu.select("hdddd")                               # under another tag: the pair, across the anchor
    window = app.viewers[-1]
    mode, layout, scope, fields, picks = window.menus
    layout.select("list")                              # a block per field, as these read it
    assert picks.label == "hashes · 2 of 4" and scope.label.startswith("[ ]")
    assert "spec.lr\n    hdddd   0.4\n    haaaa   0.1" in window.text

    app.viewers = [viewer]
    menu.select(dbxpipelines.DIFF_SEVERAL)             # the tag's every hash, as the window opened before
    assert app.viewers[-1].menus[4].label == "hashes · 3 of 3"


def test_a_datablock_window_diffs_against_its_anchors_build_journal(pipelines_app, diffed):
    app = pipelines_app
    app.run_async = lambda fn, then, failed=None: then(fn())
    row = dict(diffed[diffed["hash"] == "hbbbb"].iloc[0])
    key = (str(row.get("datalake", "")), str(row.get("journal_entry_path", "")), str(row.get("anchor", "")))
    app.anchor_journals[key] = diffed                  # as read, once, for every window of the anchor
    window = SimpleNamespace(row=row)
    app.viewers = [window]
    menu = app._datablock_diff_menu_(window)
    assert [h for _, h in menu.current()] == ["hcccc", "haaaa", "hdddd", dbxpipelines.DIFF_SEVERAL]
    menu.select("haaaa")
    table = app.viewers[-1].text
    assert table.split("\n")[0].split("│")[-1].strip() == "spec.seed", "a table, by default: a column per field"
    app.viewers[-1].menus[1].select("list")
    assert "spec.seed\n    hbbbb   1\n    haaaa   0" in app.viewers[-1].text


def test_a_toggling_menu_stays_open_as_items_are_picked():
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from hyp.app import Dropdown

    picked = []
    menu = Dropdown("m", [("a", 1), ("b", 2)], picked.append, keep_open=True)
    menu.open, menu.row_h = True, 18
    menu.list = pygame.Rect(0, 20, 100, 18 * 2 + 8)
    menu.handle(SimpleNamespace(type=pygame.MOUSEBUTTONDOWN, button=1, pos=(10, 24)))
    assert picked == [1] and menu.open
    menu.handle(SimpleNamespace(type=pygame.MOUSEBUTTONDOWN, button=1, pos=(500, 500)))
    assert picked == [1] and not menu.open


@pytest.mark.parametrize("column", ["ops", "kwargs"])
def test_ops_are_shown_as_a_dict_under_their_name(column):
    """`ops`, the operational kwargs -- `kwargs` in an entry from before the rename -- shown as the dict they are, after spec."""
    row = {"anchor": "pkg.Model", "tag": "pkg.model", "spec": "lr: 0.1\n", column: "n_workers: 4\n"}
    text = dbxpipelines.entry(row).text
    assert "── ops ──\n{\n    'n_workers': 4\n}" in text
    assert "── kwargs ──" not in text
    assert text.index("── spec ──") < text.index("── ops ──"), "ops after the cite and spec, before the quote"


# The exec journal: --journal exec --------------------------------------------


def test_the_exec_journal_is_its_commands_newest_first_labeled_by_their_comments(tmp_path, monkeypatch):
    import dbx

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    monkeypatch.setenv("DBX_DIRTY_REPO_OK", "1")
    dbx.exec("1 + 1  # two", capture_output=True)
    dbx.exec("2 + 2")
    found = dbxpipelines.execs(quiet, n_workers=2)
    assert [e.extra["row"]["exec"] for e in found] == ["2 + 2", "1 + 1  # two"]
    assert [e.extra["label"] for e in found] == ["2 + 2", "two"]
    assert found[1].embed.startswith("two\n1 + 1  # two")
    assert found[1].key == found[1].extra["row"]["id"] and found[0].key != found[1].key
    row = found[1].extra["row"]
    assert row["datalake"] == str(tmp_path) and row["journal_entry_path"] == f"{tmp_path}/.exec/.journal"
    assert dbxpipelines.has_output(row) and row["log"].endswith(".log"), "its master capture"
    assert not dbxpipelines.has_output(found[0].extra["row"]), "nothing captured"
    assert [e.extra["row"]["exec"] for e in dbxpipelines.execs(quiet, filters={"comment": "^two$"})] == ["1 + 1  # two"]


def test_an_empty_exec_journal_is_no_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    assert dbxpipelines.execs(quiet) == []


def test_journal_exec_is_the_exec_journal_kept_apart(anchor_journal, monkeypatch):
    from types import SimpleNamespace as NS

    from hyp import app as app_mod

    assert dbxpipelines.anchor_of("exec") == dbxpipelines.anchor_of(".exec") == dbxpipelines.EXEC
    assert dbxpipelines.HypDbxJournal.__default_data__(NS(journal="exec")) == "ssh://host/lake/.hyp/exec"
    chosen = []

    def stop(cls, args):
        chosen.append(args.journal)
        raise RuntimeError("chosen")

    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "__default_data__", classmethod(stop))
    with pytest.raises(RuntimeError, match="chosen"):
        app_mod.main(["--journal", "exec", "--filter", "comment=nightly"])
    assert chosen == ["exec"]


EXEC_ROW = {"exec": "dbx.Apple().build()  # apples", "comment": "apples", "id": "e1", "session": "s1",
            "datetime": "2026-12-01T10-00-00.000000", "success": "True", "datalake": "/lake",
            "journal_entry_path": "/lake/.journal/exec", "log": "/lake/.journal/sessions/s1/output/master.log"}


@pytest.fixture
def exec_app(anchor_journal, monkeypatch):
    import os
    from types import SimpleNamespace as NS

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from hyp.app import Worker

    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker(), args=NS(journal="exec", n_workers=2))
    app.snap = NS(positions=np.array([0.1 + 0j]), summaries=["apples"], texts=["exec  dbx.Apple().build()"],
                  points=[{"row": dict(EXEC_ROW), "label": "apples"}])
    app.sessions["s1"] = [("/lake/pkg.Apple/a1", "build:end"), ("/lake/pkg.Pear/p1", "build:end")]
    return app


def test_the_exec_journal_is_titled_and_listed_in_the_journal_menu(exec_app):
    app = exec_app
    assert app.title == "hyp: dbx exec" and app.journal_menu.label == "journal: exec"
    app.anchors = ["pkg.Apple"]
    assert [v for _, v in app.journal_menu.current()] == [dbxpipelines.PIPELINES, dbxpipelines.EXEC, "pkg.Apple"]


def test_a_click_on_a_command_opens_its_record_its_sessions_datablocks_and_output(exec_app):
    app = exec_app
    app.__click_point__(0, 0.0)
    [window] = app.viewers
    session, output = window.menus
    assert window.row["id"] == "e1" and output.visible()
    assert [v for _, v in session.current()] == ["/lake/pkg.Apple/a1", "/lake/pkg.Pear/p1", dbxpipelines.SESSION_DISKS["session"]], "then all of them, on a disk"
    session.select("/lake/pkg.Pear/p1")
    dblk = app.viewers[-1]
    assert dblk.menus[0].value == "/lake/pkg.Pear/p1"
    assert [v for _, v in dblk.menus[0].current()] == ["/lake/pkg.Apple/a1", "/lake/pkg.Pear/p1"], "its title: the session's datablocks"


def test_a_right_click_on_a_command_lists_its_sessions_datablocks(exec_app):
    app = exec_app
    app.__context_point__(0, (10, 10))
    assert [v for _, v in app.popup.current()] == ["/lake/pkg.Apple/a1", "/lake/pkg.Pear/p1"]
    app.popup.select("/lake/pkg.Apple/a1")
    assert app.viewers[-1].menus[0].value == "/lake/pkg.Apple/a1"


@pytest.mark.parametrize("tag, label", [
    ("sctx.dbx.pipelines.sc_clips:nuscenes-v1.0_val_tagged_w6s1hz", "sc_clips:nuscenes-v1.0_val_tagged_w6s1hz"),
    ("sctx.dbx.pipelines.sc_clips:av2-sensor_train", "sc_clips:av2-sensor_train"),
    ("sctx.dbx.pipelines.ScClipsPipeline", "ScClipsPipeline"),
    ("Model", "Model"),
])
def test_a_label_cuts_the_module_off_a_tag_and_keeps_a_dotted_preset_name(tag, label):
    assert dbxpipelines.tail(tag) == label


def test_a_pipeline_point_is_labeled_by_its_tag_cut_or_qualified_its_preset_said_once(pipelines_app):
    app = pipelines_app
    tag = "sctx.dbx.pipelines.sc_clips:nuscenes-v1.0_val"
    app.snap = SimpleNamespace(points=[{"row": {"tag": tag, "datetime": "2026-12-03T11-03-00"}, "name": "nuscenes-v1.0_val"},
                                       {"row": {"tag": "sctx.dbx.pipelines.SCRepresentationPipeline"}, "name": "smoke"}],
                               summaries=["a", "b"], texts=["", ""], positions=[0j, 0.1j])
    assert app.__point_label__(0) == "sc_clips:nuscenes-v1.0_val"
    assert app.sublabel(0) == "2026-12-03 11:03", "the preset, which the label ends with, not again"
    assert app.__point_name__(1) == "smoke", "a name the tag does not end with stays"
    assert app.qualified_button.label == "[ ] qualified names"

    app.qualified_button.on_click()
    assert app.settings["qualified names"] and app.qualified_button.label == "[x] qualified names"
    assert app.__point_label__(0) == tag
    app._toggle_setting_("qualified names")             # the settings menu's item: the same setting
    assert app.__point_label__(0) == "sc_clips:nuscenes-v1.0_val" and app.qualified_button.label == "[ ] qualified names"


def test_a_datablock_points_full_tag_is_its_label_or_the_line_under_it(pipelines_app):
    app = pipelines_app
    app.anchor = "pkg.Model"
    app.snap = SimpleNamespace(points=[{"row": {"tag": "sctx.dbx.pipelines.sc_clips:v1.0"}}], summaries=["a"], texts=[""], positions=[0j])
    assert (app.__point_label__(0), app.__point_tag__(0)) == ("sc_clips:v1.0", "sctx.dbx.pipelines.sc_clips:v1.0")
    app._toggle_setting_("qualified names")
    assert (app.__point_label__(0), app.__point_tag__(0)) == ("sctx.dbx.pipelines.sc_clips:v1.0", None)


def test_a_filter_keeps_the_journals_corpus_open_and_reads_only_the_journal(switching, monkeypatch):
    from hyp import store as store_mod

    app, jobs = switching
    opened = []
    monkeypatch.setattr(store_mod, "Store", lambda data, options, slim=False: opened.append(data) or SimpleNamespace(root=data))
    calls = []
    engine = SimpleNamespace(store=None, snapshot=lambda: "SNAP", start=lambda progress: None)

    def switch(store, source):
        engine.store = store
        calls.append(store.root)

    engine.switch = switch
    app.engine = engine
    app.switch("pkg.Model")
    jobs[-1](lambda *a: None)
    read = []
    monkeypatch.setattr(app, "_read_journals_", lambda: read.append(1))
    said = []
    app.switch("pkg.Model", {"tag": "x"})
    jobs[-1](said.append)
    assert opened == ["ssh://host/lake/.hyp/anchors/pkg.Model"], "opened once"
    assert calls == [opened[0]] * 2 and read == [] and said[0].startswith("reading the journal, filtered: tag=x")
    app.switch(None)
    jobs[-1](lambda *a: None)
    assert opened[-1] == "ssh://host/lake/.hyp" and read == [1], "another journal: its own corpus"


def test_a_window_shows_cite_spec_ops_quote_signature_identity_repr_in_that_order():
    row = {"anchor": "pkg.T", "hash": "h", "datetime": "2026-12-08T09-00-00",
           **{c: f"{c} text" for c in ("repr", "identity", "signature", "ops", "spec", "quote", "cite")}}
    text = dbxpipelines.entry(row).text
    heads = [line[3:-3] for line in text.split("\n") if line.startswith("── ")]
    assert heads == ["cite", "spec", "ops", "quote", "signature", "identity", "repr"]
    old = dbxpipelines.entry({**{k: v for k, v in row.items() if k != "identity"}, "type": "identity text"}).text
    assert "── identity ──\nidentity text" in old and "── type ──" not in old, "type, as entries before 2026-12-08 name it"
    then = dbxpipelines.entry({**{k: v for k, v in row.items() if k != "identity"}, "manifest": "(spec=x)version=1"}).text
    assert "── identity ──\n(spec=x)version=1" in then and "── manifest ──" not in then, "manifest, as entries of 2026-12-08 name it"


def test_a_window_shows_cluster_run_and_log_at_the_bottom_just_above_python():
    row = {"anchor": "pkg.T", "hash": "h", "datetime": "2026-12-07T09-00-00", "cluster": "kube", "run": "r1",
           "log": "/lake/log.txt", "python": "/venv/bin/python", "host": "head", "version": "1"}
    names = [line.split()[0] for line in dbxpipelines.entry(row).text.split("\n") if line.strip()]
    assert names[-5:] == ["cluster", "run", "log", "python", "host"]


def test_a_quote_is_shown_laid_out_as_its_cite_and_embedded_as_recorded(tmp_path, monkeypatch):
    from tests.test_journal_compact import Entry

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    dblk = Entry(spec={"n": 1}, tag="pkg.a:one").create()
    quote, cite = dblk.quote(), dblk.cite()
    shown, compact = dbxpipelines._side_file_("quote", quote, "")
    assert compact == quote and "\n" not in quote
    # A quote has every keyword, a cite the spec and tag: the same layout, the quote longer.
    assert shown.split("\n")[:4] == cite.split("\n")[:4] and shown.endswith("\n)")


def test_a_compacted_datablocks_window_shows_its_entries_from_its_anchors_compacted_journal(tmp_path, monkeypatch):
    import os

    import dbx
    from tests.test_journal_compact import Leaf

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    dblk = Leaf(spec={"n": 7})
    dblk.build()
    dblk.note("noted")
    Leaf(spec={"n": 8}).build()
    row = {"datalake": str(tmp_path), "journal_entry_path": str(tmp_path)}
    before, newest = dbxpipelines.entrypoint_text(dblk.anchorkeypath, row, n_workers=2)
    dbx.BuildJournal.UNSAFE_compact([dblk.anchor], OVERRIDE=True, allow_unlocked=True)
    own = os.path.relpath(dblk.anchorkeypath, str(tmp_path))
    assert len(dbx.BuildJournal.read(own, datalake=str(tmp_path), n_workers=2)) == 0, "its own entries moved into the anchor's"
    after, compacted = dbxpipelines.entrypoint_text(dblk.anchorkeypath, row, n_workers=2)
    assert not after.startswith("No journal entries")
    assert after.split("\n\n")[0] == before.split("\n\n")[0], "the same events, newest first"
    assert compacted["hash"] == newest["hash"] and compacted["event"] == "note"


def test_session_datablocks_read_a_commands_references_even_compacted(tmp_path, monkeypatch):
    import dbx
    from tests.test_journal_compact import Leaf

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    monkeypatch.setenv("DBX_DIRTY_REPO_OK", "1")
    dbx.exec("tests.test_journal_compact.Leaf(spec={'n': 5}).build()")
    (command,) = pd.DataFrame(dbx.execjournal(index=None)).to_dict("records")
    refs = dbx.BuildJournal.session_entries(command["session"], datalake=str(tmp_path))
    assert refs and all(r.startswith("{") for r in refs), "references, not paths"
    row = {"session": command["session"], "datalake": str(tmp_path), "journal_entry_path": str(tmp_path)}
    path = Leaf(spec={"n": 5}).anchorkeypath
    assert [b[:2] for b in dbxpipelines.session_datablocks(row)] == [(path, "build:end")]
    assert len(dbxpipelines.session_datablocks(row)[0][2]) == 1, "its build's tree"
    dbx.BuildJournal.UNSAFE_compact([Leaf().anchor], OVERRIDE=True, allow_unlocked=True)
    assert [b[:2] for b in dbxpipelines.session_datablocks(row)] == [(path, "build:end")], "from the anchor's compacted journal"


@pytest.mark.parametrize("anchor, filters, entrypoints, extra, line", [
    (None, {}, "all", (), "dbx.pipejournal()"),
    (None, {"tag": "sctx.dbx.pipelines.sc_vqa"}, "constructed", (),
     "dbx.pipejournal(constructed_entrypoints_only=True, tag='sctx.dbx.pipelines.sc_vqa')"),
    (None, {"var": "name=x"}, "constructed", ("ckpt",),
     "dbx.pipejournal(constructed_entrypoints_only=True, extra_construction_events=('ckpt',), var='name=x')"),
    (None, {}, "journaled", ("ckpt",), "dbx.pipejournal(journaled_entrypoints_only=True)"),
    (".exec", {"success": "False", "exec:start:datetime": "2026"}, "constructed", (),
     "dbx.execjournal(success='False', **{'exec:start:datetime': '2026'})"),
    ("pkg.Model", {"event": "build:end"}, "all", (),
     "dbx.buildjournal('pkg.Model', event='build:end').drop_duplicates('anchorkeypath')"),
])
def test_the_equivalent_line_names_the_dbx_call_with_the_choices(anchor, filters, entrypoints, extra, line):
    assert dbxpipelines.journal_call(anchor, filters, entrypoints, extra) == line


def test_the_equivalent_line_reads_what_hyp_shows(tmp_path, monkeypatch):
    import dbx
    from tests.test_journal_compact import Entry, Leaf

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    Entry(spec={"n": 1}, tag="pkg.a:one").create().build()
    Entry(spec={"n": 2}, tag="pkg.a:two").create()
    Entry(spec={"n": 3}, tag="pkg.b:three").create().note("noted")
    Leaf(spec={"n": 9}).build()
    for filters in ({}, {"tag": "pkg.a"}, {"var": "n=3"}):
        for entrypoints in dbxpipelines.ENTRYPOINTS:
            shown = [e.extra["row"]["hash"] for e in dbxpipelines.pipelines(quiet, n_workers=2, filters=filters, entrypoints=entrypoints)]
            read = eval(dbxpipelines.journal_call(None, filters, entrypoints), {"dbx": dbx})
            assert shown == [str(h) for h in read["hash"]], (filters, entrypoints)
    anchor = Leaf().anchor
    shown = [e.extra["row"]["anchorkeypath"] for e in dbxpipelines.datablocks(anchor, quiet, n_workers=2, filters={"event": "build:end"})]
    read = eval(dbxpipelines.journal_call(anchor, {"event": "build:end"}), {"dbx": dbx})
    assert shown == list(read["anchorkeypath"]) and len(shown) == 2


def test_the_equivalent_line_follows_the_choices_and_a_click_on_it_copies_it(monkeypatch):
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from hyp import app as app_mod
    from hyp.app import Worker

    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    args = SimpleNamespace(journal="pipelines", filter="tag=sctx.dbx.pipelines.sc_vqa", n_workers=4,
                           extra_construction_events=None, remote_python=None,
                           pipelines_with_journaled_entrypoints_only=False,
                           pipelines_with_constructed_entrypoints_only=True)
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker(), args=args)
    assert app.__equivalent__() == "dbx.pipejournal(constructed_entrypoints_only=True, tag='sctx.dbx.pipelines.sc_vqa')"
    app.filters = {}
    app.entrypoints = "all"
    assert app.__equivalent__() == "dbx.pipejournal()"
    app.equivalent_line()
    line, strip = app._equivalent_
    assert line == "dbx.pipejournal()" and strip.height > 0
    copied = []
    monkeypatch.setattr(app_mod, "_copy_", lambda text: copied.append(text) or True)
    assert not app._copy_equivalent_(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, strip.y - 5)))
    assert app._copy_equivalent_(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, strip.y + 2)))
    assert copied == ["dbx.pipejournal()"] and app.status == "copied: dbx.pipejournal()"


def test_an_entry_shows_its_datalake_as_read_from_here_and_its_host_and_python_last():
    row = {"anchor": "pkg.A", "datalake": "/mnt/lake", "gitrepo": "/g", "python": "/venv/bin/python", "host": "head",
           "journal_entry_path": "ssh://lake-host/mnt/lake/pkg.A/.journal/x.parquet", "event": "build:end"}
    text = dbxpipelines.entry(row).text
    assert re.search(r"\ndatalake +ssh://lake-host/mnt/lake\n +recorded as /mnt/lake\n", text)
    assert re.search(r"\n\npython +/venv/bin/python\nhost +head\ngitrepo +/g\njournal_entry_path +ssh://lake-host/", text)
    assert re.search(r"\ndatalake +/mnt/lake\n", dbxpipelines.entry({**row, "journal_entry_path": "/mnt/lake/x"}).text)


def test_a_compacted_entry_is_read_through_a_url_that_keeps_its_ssh_host(tmp_path, monkeypatch):
    import dbx
    from tests.test_journal_compact import Leaf

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    dblk = Leaf(spec={"n": 7})
    dblk.build()
    dbx.BuildJournal.UNSAFE_compact([dblk.anchor], OVERRIDE=True, allow_unlocked=True)
    monkeypatch.setattr(dbx, "fs_full_path", lambda fs, path: "ssh://lake-host" + path)  # as an sftp filesystem names it
    df = dbxpipelines.compacted_entries(dblk.anchorkeypath, dblk.anchor, str(tmp_path))
    assert len(df) and all(str(u).startswith("ssh://lake-host/") for u in df["journal_entry_path"])


def test_the_status_line_starts_with_the_datalake(monkeypatch, tmp_path):
    import os
    from types import SimpleNamespace as NS

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from hyp.app import Worker

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker(), args=NS(journal="pkg.Model", n_workers=2))
    assert app.__where__() == f"DBX_DATALAKE={tmp_path}"
    app.statusline(0)


def test_a_pipeline_window_diffs_its_entry_datablocks_each_picked_in_or_out(pipelines_app, diffed, monkeypatch):
    app = pipelines_app
    app.run_async = lambda fn, then, failed=None: then(fn())
    newest = diffed.drop_duplicates("hash").copy()
    newest.loc[newest["hash"] == "hdddd", "anchor"] = "pkg.Other"     # entry datablocks may be of other classes
    read = []
    monkeypatch.setattr(dbxpipelines, "entrypoint_rows", lambda paths, row, n_workers=16: read.append(paths) or newest)
    viewer = SimpleNamespace(row=app.snap.points[0]["row"])
    app.viewers = [viewer]
    button = app._entry_diff_button_(viewer)
    assert button.visible(), "two constructed entry datablocks"
    button.on_click()
    assert read == [["/lake/pkg.Model/v1", "/lake/pkg.Model/v2"]]
    window = app.viewers[-1]
    mode, layout, scope, fields, picks = window.menus
    layout.select("list")                              # a block per field, as these read it
    assert window.title.startswith("diff · 4 entry datablocks") and not scope.visible()
    assert picks.label == "hashes · 4 of 4", "every one picked, whatever its anchor"
    picks.select("hbbbb")
    picks.select("hcccc")
    assert picks.label == "hashes · 2 of 4" and "spec.lr\n    hdddd   0.4\n    haaaa   0.1" in window.text
    assert all(t.startswith(("[x]  ", "[ ]  ")) for t, _ in picks.current()[2:]), "no window's own hash to star"

    app.constructed = {"/lake/pkg.Train/k": ["/lake/pkg.Model/v1"]}
    assert not button.visible(), "one is nothing to compare"


def _two_pipelines_(app, diffed):
    """The app with the pipelines haaaa and hdddd on its disk, sharing one constructed entry datablock of three."""
    rows = [dict(diffed[diffed["hash"] == h].iloc[0]) for h in ("haaaa", "hdddd")]
    app.snap = SimpleNamespace(points=[{"row": r, "key": r["hash"]} for r in rows], summaries=["a", "d"], texts=["a", "d"])
    app.journal = diffed
    app.run_async = lambda fn, then, failed=None: then(fn())
    lake = str(rows[0]["datalake"])
    app.constructed = {str(rows[0]["anchorkeypath"]): [f"{lake}/pkg.Model/v1", f"{lake}/pkg.Model/v2"],
                       str(rows[1]["anchorkeypath"]): [f"{lake}/pkg.Model/v2", f"{lake}/pkg.Model/v3"]}
    return lake


def test_pipelines_selected_are_diffed_as_those_of_one_window_are(pipelines_app, diffed):
    app = pipelines_app
    _two_pipelines_(app, diffed)
    (said, diff), _ = app.__selection_items__([0, 1])
    assert said == "diff   2 pipelines"
    diff()
    window = app.viewers[-1]
    mode, layout, scope, fields, picks = window.menus
    layout.select("list")
    assert window.title == "diff · 2 pipelines" and picks.label == "hashes · 2 of 2" and not scope.visible()
    assert "spec.lr\n    hdddd   0.4\n    haaaa   0.1" in window.text

    app.viewers, app.journal = [], None
    diff()
    assert not app.viewers and "still being read" in app.status


def test_the_entry_datablocks_of_pipelines_selected_are_diffed_together(pipelines_app, diffed, monkeypatch):
    app = pipelines_app
    lake = _two_pipelines_(app, diffed)
    read = []
    monkeypatch.setattr(dbxpipelines, "entrypoint_rows", lambda paths, row, n_workers=16: read.extend(paths) or diffed.iloc[:3])
    _, (said, diff) = app.__selection_items__([0, 1])
    assert said == "diff entrypoints   3 constructed, of 2 pipelines", "the one they share, once"
    diff()
    assert sorted(read) == [f"{lake}/pkg.Model/v{i}" for i in (1, 2, 3)]
    assert app.viewers[-1].title == "diff · 3 entry datablocks of 2 pipelines"

    app.viewers, app.constructed = [], {}
    diff()
    assert not app.viewers and "nothing to compare" in app.status
    app.constructed = None
    assert "reading" in app.__selection_items__([0, 1])[1][0]


def test_an_anchors_datablocks_selected_are_diffed_and_commands_are_not_selected(pipelines_app, diffed, monkeypatch):
    app = pipelines_app
    _two_pipelines_(app, diffed)
    app.anchor = "pkg.Model"
    monkeypatch.setattr(dbxpipelines, "entrypoint_rows", lambda paths, row, n_workers=16: diffed[diffed["anchorkeypath"].isin(paths)])
    [(said, diff)] = app.__selection_items__([0, 1])
    assert said == "diff   2 datablocks"
    diff()
    assert app.viewers[-1].title == "diff · 2 datablocks"
    app.anchor = dbxpipelines.EXEC
    assert app.__selection_items__([]) is None


def test_entrypoint_rows_are_each_datablocks_newest_entry_newest_first(tmp_path, monkeypatch):
    from tests.test_journal_compact import Leaf

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    one, two = Leaf(spec={"n": 1}), Leaf(spec={"n": 2})
    one.build()
    two.build()
    one.note("later")
    row = {"datalake": str(tmp_path), "journal_entry_path": str(tmp_path)}
    df = dbxpipelines.entrypoint_rows([two.anchorkeypath, one.anchorkeypath, f"{tmp_path}/{one.anchor}/nothing"], row, n_workers=2)
    assert list(df["anchorkeypath"]) == [one.anchorkeypath, two.anchorkeypath] and list(df["event"]) == ["note", "build:end"]
    diff = dbxpipelines.diff_frame(df, [str(h) for h in df["hash"]], "signature")   # as the diff window reads them
    assert "spec.n" in diff.index


def _documented_topics_():
    from dbx.datablocks import DATADIR, DATAFILE, render_topics

    return render_topics({"sr": DATADIR({"{split}": DATAFILE("{scene}.npz", doc="one scene, of SR")}, doc="SR's, by split",
                                        over={"split": "train, or val"}),
                          "rows": DATAFILE("rows.csv", doc="one row per frame")}, doc=True)


def test_topic_docs_are_dropped_from_a_windows_topics_alone():
    row = {"anchor": "pkg.A", "topics": _documented_topics_(), "note": "doc='kept'", "spec": "{'doc': 'kept'}"}
    text = dbxpipelines.entry(row).text
    bare = dbxpipelines.without_topic_docs(text)
    assert "doc=" in text and "over=" in text
    topics = bare.split("\nnote")[0]
    assert "doc=" not in topics and "DATAFILE('{scene}.npz')" in topics and "DATAFILE('rows.csv')" in topics
    assert "over=" in topics and "'split': 'train, or val'" in topics, "the range of a placeholder: structure, kept"
    assert "doc='kept'" in bare and bare.split("\nnote")[1] == text.split("\nnote")[1], "nothing else touched"
    assert dbxpipelines.without_topic_docs("anchor  pkg.A") == "anchor  pkg.A"


def test_drop_kwargs_respects_strings_and_brackets():
    text = "F('a, doc=1', doc='x, y', over={'k': ('v', 'w')}, note='n')"
    assert dbxpipelines.drop_kwargs(text, ("doc", "over")) == "F('a, doc=1', note='n')"
    assert dbxpipelines.drop_kwargs("F('it\\'s', doc='a\\'b')", ("doc",)) == "F('it\\'s')"


def test_the_topic_docs_setting_renders_the_open_windows_again(pipelines_app):
    from hyp.app import TextViewer

    app = pipelines_app
    text = dbxpipelines.entry({"anchor": "pkg.A", "topics": _documented_topics_()}).text
    viewer = TextViewer("t", text)
    app.viewers = [viewer]
    assert app.settings[dbxpipelines.DOCS] is False, "off, at first: the files alone"
    viewer.render(*app.__text_rendering__())
    assert "doc=" not in viewer.text and viewer.given == text
    app._toggle_setting_(dbxpipelines.DOCS)
    viewer.render(*app.__text_rendering__())
    assert viewer.text == text
    viewer.set_text("other")
    viewer.render(*app.__text_rendering__())
    assert viewer.text == "other"


def test_a_redirection_is_laid_out_a_key_a_line_to_fold():
    from hyp.app import TextViewer

    row = {"anchor": "pkg.A", "redirection": "{'filter': {'hash': 'abc'}, 'topics': ['a', 'b'], 'specialization': {'spec': {'n': 1}}}"}
    viewer = TextViewer("t", dbxpipelines.entry(row).text)
    i = viewer.paras.index("── redirection ──") + 1
    assert viewer.foldable(i) and len([p for p in viewer.paras if p.startswith(" ")]) >= 7


def _repr_of_(fqcn, spec, tag=None):
    """A datablock as `Datablock.__repr__` writes it: every spec value the string of its repr, every operational kwarg."""
    spec = {k: v if isinstance(v, str) and v.startswith("sctx.") else repr(v) for k, v in spec.items()}
    return (f"{fqcn}(spec={spec!r}, tag={tag!r}, info=True, verbose=False, debug=False, detailed=False, revision=None, "
            "keyby='version_shorthash', uuid16=False, redirect=True, SPECIALIZATIONS=[], validate_vars=True, "
            "storage_options={}, local=None, local_must_exist=False)")


def _repr_evals_():
    clips = _repr_of_("sctx.dbx.datablocks.SCClips", {"root": "/data", "n_frames": 6.0})
    ev = _repr_of_("sctx.dbx.datablocks.SCVQAEval", {"adapter": None, "adapter_ckpt": "last", "as_video": False, "clips": clips},
                   tag="t1")
    return ev


def _assert_cited_(text):
    for bad in ("info=", "storage_options=", "keyby=", "'None'", "\"'last'\"", "'6.0'"):
        assert bad not in text, bad
    lines = text.split("\n")
    assert any(line.startswith("            $sctx.dbx.datablocks.SCVQAEval(") for line in lines), "an element of the tuple"
    assert "                    'adapter': None," in lines and "                    'adapter_ckpt': 'last'," in lines
    assert "                    'clips': $sctx.dbx.datablocks.SCClips(" in lines, "nested two deep"
    assert "                            'root': '/data'," in lines and "                            'n_frames': 6.0," in lines
    assert "                tag='t1'," in lines


def test_a_recorded_cite_and_quote_of_reprs_read_as_the_spec():
    ev = _repr_evals_()
    cite = f"$sctx.dbx.datablocks.SCVQAComparison(tag='cmp', spec={{'evals': ({ev}, {ev})}})"
    quote = f"$sctx.dbx.datablocks.SCVQAComparison(spec={{'evals': {repr('(' + ev + ', ' + ev + ')')}}})"
    text = dbxpipelines.entry({"anchor": "pkg.A", "cite": cite, "quote": quote}).text
    _assert_cited_(text.split("── quote ──")[0])
    _assert_cited_(text.split("── quote ──")[1])


def test_a_cite_that_does_not_parse_is_shown_as_recorded():
    text = dbxpipelines.entry({"anchor": "pkg.A", "cite": "not (a call"}).text
    assert "── cite ──\nnot (a call" in text


def test_redirection_is_shown_after_the_quote():
    row = {"anchor": "pkg.A", "cite": "$pkg.A(spec={'n': 1})", "quote": "$pkg.A(spec={'n': 1})", "dfn": "x",
           "redirection": "{'filter': {'hash': 'abc'}}", "topics": "{'a': DATAFILE('a')}"}
    text = dbxpipelines.entry(row).text
    heads = [line for line in text.split("\n") if line.startswith("── ")]
    assert heads == ["── cite ──", "── quote ──", "── redirection ──", "── dfn ──"]
    assert not any(line.startswith("redirection") for line in text.split("\n")), "not in the table"
    without = dbxpipelines.entry({k: v for k, v in row.items() if k != "quote"}).text
    assert [line for line in without.split("\n") if line.startswith("── ")] == ["── cite ──", "── redirection ──", "── dfn ──"]


def test_topics_lay_out_a_long_marker_call_an_argument_a_line():
    topics = ("{'summary': DATADICT('summary.yaml', kind='str', questionnaire='int', clips='int', models='list', "
              "extra=dict(hash='str', path='str')), 'viz': DATADIR(DATAFILE('{scene}_{end}.mp4'), "
              "over={'scene': 'one scene of the split', 'end': 'the last frame of the clip'}), 'x': DATAFILE('x.npz')}")
    assert dbxpipelines.topic_lines(topics) == [
        "{",
        "    'summary': DATADICT('summary.yaml',",
        "        kind='str',",
        "        questionnaire='int',",
        "        clips='int',",
        "        models='list',",
        "        extra=dict(hash='str', path='str'),",
        "    ),",
        "    'viz': DATADIR(",
        "        DATAFILE('{scene}_{end}.mp4'),",
        "        over={",
        "            'scene': 'one scene of the split',",
        "            'end': 'the last frame of the clip',",
        "        },",
        "    ),",
        "    'x': DATAFILE('x.npz')",
        "}",
    ]
    assert dbxpipelines.topic_lines("{'a': <object>}") == dbxpipelines.dict_lines("{'a': <object>}"), "unparsed: as before"


def test_a_sessions_pipeline_refs_are_left_out_unread():
    import json

    assert dbxpipelines._pipeline_ref_(json.dumps({"anchor": "pkg.P", "journal": ".pipelines", "hash": "h"}))
    assert not dbxpipelines._pipeline_ref_(json.dumps({"anchor": "pkg.A", "hash": "h"}))
    assert not dbxpipelines._pipeline_ref_("/lake/pkg.A/k/.journal/x.parquet"), "a path, from before references"


def test_the_session_menu_offers_disks_of_the_session_the_pipeline_and_the_tree(pipelines_app, monkeypatch):
    import numpy as np

    app = pipelines_app
    app.run_async = lambda fn, then, failed=None: then(fn())
    row = {"session": "s1", "datalake": "/lake", "anchorkeypath": "/lake/pkg.A/a1", "pipeline": "p1", "tree": "t1"}
    viewer = SimpleNamespace(row=row, title_color=None)
    app.sessions["s1"] = [("/lake/pkg.A/a1", "build:end", {"t1"}, {"p1"}), ("/lake/pkg.B/b1", "build:end", {"t1"}, {"p1"}),
                          ("/lake/pkg.C/c1", "UNSAFE_redirect", {"t2"}, {"p1"}), ("/lake/pkg.D/d1", "build:end", {"t3"}, {"p2"})]
    disks = {p: t for t, p in app._session_items_(viewer, row) if p in dbxpipelines.SESSION_DISKS.values()}
    assert [t for t in disks.values()] == ["── on a disk: the session's 4 …", "── on a disk: this pipeline's 3 …",
                                           "── on a disk: this tree's 2 …"]
    read = []

    def entries(paths, r, n_workers=16):
        read.append(paths)
        return [dbxpipelines.Entry(key=p, text=p, embed=p, summary=p,
                                   extra={"row": {"anchor": "pkg." + p.split("pkg.")[1][0], "anchorkeypath": p, "event": "build:end"}})
                for p in paths]

    monkeypatch.setattr(dbxpipelines, "entrypoint_entries", entries)
    app.engine = SimpleNamespace(embedder=lambda texts: np.eye(len(texts), 4))
    pick = app._session_pick_(viewer, lambda: row, lambda p: None)
    for group, expect in (("session", 4), ("pipeline", 3), ("tree", 2)):
        app.viewers = [viewer]
        pick(dbxpipelines.SESSION_DISKS[group])
        disk = app.viewers[-1]
        assert disk.title.startswith(f"{group} ") and len(disk.positions) == expect == len(read[-1])
    disk.on_open(1)
    assert app.opened[-1] == ("entrypoint", "/lake/pkg.B/b1"), "a click on a point opens its datablock's window"

    create = {"session": "s1", "datalake": "/lake", "event": "create", "id": "p2"}   # a pipeline window: the pipeline it is
    assert app._session_group_(SimpleNamespace(row=create), "pipeline") == (["/lake/pkg.D/d1"], "p2")
    assert app._session_group_(SimpleNamespace(row=create), "tree") == ([], None)
    app.sessions["s1"] = app.sessions["s1"][:1]
    assert [p for _, p in app._session_items_(viewer, row)] == ["/lake/pkg.A/a1"], "one is no disk"


def test_the_tree_menu_lists_the_trees_datablocks_each_under_the_one_nesting_it_then_their_disk(pipelines_app, monkeypatch):
    app = pipelines_app
    app.run_async = lambda fn, then, failed=None: then(fn())
    row = {"session": "s1", "datalake": "/lake", "anchorkeypath": "/lake/pkg.A/a1", "tree": "t1"}
    viewer = SimpleNamespace(row=row, title_color=None)
    app.sessions["s1"] = [("/lake/pkg.B/b1", "build:end", {"t1"}, set()), ("/lake/pkg.A/a1", "build:end", {"t1"}, set()),
                          ("/lake/pkg.C/c1", "UNSAFE_redirect", {"t1"}, set()), ("/lake/pkg.D/d1", "build:end", {"t2"}, set())]
    reads = {"/lake/pkg.A/a1": {"anchor": "pkg.A", "hash": "a", "spec": "n: 1\n"},
             "/lake/pkg.B/b1": {"anchor": "pkg.B", "hash": "b", "spec": "up: !!python/object:pkg.A\n  anchor: null\n  debug: false\n  spec:\n    n: 1\n"},
             "/lake/pkg.C/c1": {"anchor": "pkg.C", "hash": "c",
                                "passport": "anchor: pkg.C\nhash: c\nspec:\n  b:\n    anchor: pkg.B\n    hash: b\n    spec: {}\n"}}
    monkeypatch.setattr(dbxpipelines, "entrypoint_entries",
                        lambda paths, r, n: [SimpleNamespace(extra={"read": {**reads[p], "anchorkeypath": p}}) for p in paths])
    assert app._tree_items_(viewer, row) == [
        ("pkg.C/c1   UNSAFE_redirect", "/lake/pkg.C/c1"),       # its manifest, recorded as passport, names B by its hash
        ("└─ pkg.B/b1   build:end", "/lake/pkg.B/b1"),          # B's spec, from before manifests, nests A's
        ("    └─ pkg.A/a1   build:end", "/lake/pkg.A/a1"),
        ("── on a disk: this tree's 3 …", dbxpipelines.SESSION_DISKS["tree"]),
    ]
    app.sessions["s1"] = app.sessions["s1"][1:2]
    assert app._tree_items_(viewer, row) == [("pkg.A/a1   build:end", "/lake/pkg.A/a1")], "one is no tree, nor a disk"
    app.sessions.pop("s1")
    app.run_async = lambda fn, then, failed=None: None
    assert app._tree_items_(viewer, row) is None, "while the session is read"


def test_a_tree_shows_a_shared_child_under_each_parent_and_a_cycle_once():
    children = {"r": ["a", "b"], "a": ["s"], "b": ["s"], "s": [], "x": ["y"], "y": ["x"]}
    assert dbxpipelines.tree_order(["r", "a", "b", "s"], children) == [(0, "r"), (1, "a"), (2, "s"), (1, "b"), (2, "s")]
    assert dbxpipelines.tree_order(["x", "y"], children) == [(0, "x"), (1, "y")]


def test_a_click_on_a_disk_viewers_point_opens_it_where_it_can(monkeypatch):
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from hyp.app import DiskViewer

    opened = []
    disk = DiskViewer("d", on_open=opened.append)
    disk.set_points([0j, 0.5 + 0j], ["a", "b"])
    disk._frame = (100, 100, 100)
    disk.press, disk.dragging, disk.hover = (150, 100), False, 1
    disk.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(150, 100)))
    assert opened == [1]


def test_a_remote_read_instantiates_the_rows_own_entry_of_a_compacted_journal(monkeypatch):
    import dbx

    entries = [{"id": "other", "quote": "q0"}, {"id": "mine", "quote": "q1"}]
    picked = []

    class E(dict):
        def trueinst(self, **kw):
            picked.append(self["id"])
            return "datablock"

        def read(self, name, raw=False):
            return self["quote"]

    monkeypatch.setattr(dbx.BuildJournal, "read_entries", classmethod(lambda cls, paths, **kw: [E(x) for x in entries]))
    monkeypatch.setattr(dbx.BuildJournalEntry, "column", staticmethod(lambda e, c: e.get(c)))
    monkeypatch.setitem(dbxpipelines._REMOTE_, "key", None)
    assert dbxpipelines._remote_datablock_({"journal_entry_path": "/lake/A/.journal/A/journal/A-journal-compacted.parquet",
                                        "id": "mine"}, None) == "datablock"
    assert picked == ["mine"]


def test_the_diff_window_offers_topics_and_shows_a_declaration_as_it_reads():
    import dbx
    import pandas as pd
    from dbx.journals import _Declaration_

    assert [m for m, _ in dbxpipelines.DIFF_MODES] == list(dbx.BuildJournalFrame.DIFF_MODES)
    diff = pd.DataFrame({"h1": ["t", None, ("rows",), _Declaration_("DATAFILE('rows.csv')")],
                         "h2": ["t", None, ("rows",), _Declaration_("DATAFILE('rows.parquet')")]},
                        index=pd.Index(["tag", "VERSION", "TOPICS", "rows"], name="topics"), dtype=object)
    text = dbxpipelines.diff_text(diff, {"h1": "one", "h2": "two"}, "topics")
    assert "rows\n    h1   DATAFILE('rows.csv')\n    h2   DATAFILE('rows.parquet')" in text


def test_a_side_file_cut_short_is_marked_and_read_in_full_from_the_read_menu_or_its_cut_line(pipelines_app):
    from hyp.app import TextViewer

    long = "\n".join(f"line {i}" for i in range(3000))
    row = {"anchor": "pkg.T", "hash": "h", "datetime": "2026-12-07T09-00-00", "cite": long, "spec": "{'n': 1}"}
    text = dbxpipelines.entry(row).text
    lines = text.split("\n")
    at = next(k for k, line in enumerate(lines) if dbxpipelines.cut_column(line) == "cite")
    assert len(long) > dbxpipelines.SIDE_FILE_LIMIT and lines[at - 1] == long[: dbxpipelines.SIDE_FILE_LIMIT].split("\n")[-1]
    assert dbxpipelines.cut_columns(text) == ["cite"], "spec, whole, is not"
    assert dbxpipelines.cut_columns("t\n\n── cite ──\nx\n…\n\n── spec ──\ny") == ["cite"], "a corpus made before the cut line"
    assert dbxpipelines.side_text(row, "cite") == long

    window = TextViewer("T", text)
    window.row = {k: str(v) for k, v in row.items()}
    pipelines_app.run_async = lambda fn, then, failed=None: then(fn())
    pipelines_app.viewers = [window]
    menu = pipelines_app._read_menu_(window)
    items = pipelines_app._read_items_(window)
    assert menu.visible() and items == [("cite: in full -- cut short here", (dbxpipelines.CUT, "cite"))], "no topics: only what is cut"
    menu.on_select(items[0][1])
    full = pipelines_app.viewers[-1]
    assert full is not window and full.given == long, "a window of its own, scrollable, with all of it"

    # The cut line itself: a link, clicked where it is drawn.
    assert window.link(lines[at]) is not None and window.link(lines[0]) is None
    window.lines(200)
    row_of = next(r for r, (i, first, _) in enumerate(window._wrapped[3]) if i == at and first)
    window._link_at_(row_of)()
    assert pipelines_app.viewers[-1] is not full and pipelines_app.viewers[-1].given == long


def test_the_read_menu_is_hidden_with_nothing_to_read(pipelines_app):
    from hyp.app import TextViewer

    window = TextViewer("T", "short\n\n── cite ──\nx")
    window.row = {"anchor": "pkg.T"}
    assert not pipelines_app._read_menu_(window).visible()


def test_a_spec_recorded_before_shows_a_nested_datablock_by_its_anchor_and_spec_alone():
    old = ("n: 3\nup: !!python/object:pkg.Up\n  SPECIALIZATIONS: null\n  anchor: null\n  debug: false\n"
           "  spec:\n    x: 5\n  storage_options:\n    config: /home/me/.cfg\n  tag: t\n")
    shown, compact = dbxpipelines._side_file_("spec", old, "")
    assert "SPECIALIZATIONS" not in shown and "storage_options" not in shown and "debug" not in shown
    assert dbxpipelines.unpacked_spec(dbxpipelines.load_dump(old)) == {"n": 3, "up": {"anchor": "pkg.Up", "spec": {"x": 5}}}
    assert "storage_options" in compact, "embedded as recorded: no point moves"


def test_an_entrys_manifest_follows_its_cite_in_place_of_its_spec():
    import yaml

    manifest = {"anchor": "pkg.T", "hash": "h", "VERSION": "2", "TOPICS": {"out": "DATAFILE('out.txt')"},
                "spec": {"n": 1, "up": {"anchor": "pkg.U", "hash": "u", "VERSION": None, "TOPICS": {}, "spec": {"x": 5}}}}
    row = {"anchor": "pkg.T", "hash": "h", "datetime": "2026-12-07T09-00-00", "cite": "c", "spec": "n: 1\n",
           "manifest": yaml.dump(manifest, sort_keys=False), "ops": "{}\n"}
    text = dbxpipelines.entry(row).text
    heads = [line[3:-3] for line in text.split("\n") if line.startswith("── ")]
    assert heads == ["cite", "manifest", "ops"], "the spec is the manifest's"
    body = text.split("── manifest ──\n", 1)[1]
    assert [line.strip().split(":")[0] for line in body.split("\n")[1:6]] == ["'anchor'", "'hash'", "'VERSION'", "'TOPICS'", "'out'"]
    assert "── spec ──" in dbxpipelines.entry({k: v for k, v in row.items() if k != "manifest"}).text, "an entry from before"
    as_recorded = {**{k: v for k, v in row.items() if k != "manifest"}, "passport": row["manifest"]}
    assert dbxpipelines.entry(as_recorded).text == text, "a manifest recorded as passport, on 2026-12-08"


def test_a_diff_table_has_a_row_per_hash_and_a_column_per_field_that_differs():
    import pandas as pd

    na = dbxpipelines._dbx_().BuildJournalFrame.DIFF_NA
    frame = pd.DataFrame({"aaaa1111": ["pkg:t", "1", ("out",), None, 1],
                          "bbbb2222": ["pkg:t", "2", ("out",), na, 2]},
                         index=["tag", "VERSION", "TOPICS", "spec.runs[0].adapter", "spec.runs[0].n"], dtype=object)
    text, frozen = dbxpipelines.diff_table(frame, {"aaaa1111": "aaaa1111 *", "bbbb2222": "bbbb2222"}, "signature")
    head, rule, a, b = text.split("\n")
    assert [c.strip() for c in head.split("│")] == ["hash", "VERSION", "spec.runs[0].adapter", "spec.runs[0].n"], \
        "tag and TOPICS are the same in both: no columns"
    assert [c.strip() for c in a.split("│")] == ["aaaa1111 *", "'1'", "None", "1"], "None as None, not as nan"
    assert [c.strip() for c in b.split("│")] == ["bbbb2222", "'2'", "N/A", "2"]
    assert a[:frozen].rstrip(" │") == "aaaa1111 *", "the hash column is the one kept in view"


def test_a_diff_table_with_nothing_differing_says_so():
    import pandas as pd

    frame = pd.DataFrame({"a": ["t", "1", ()], "b": ["t", "1", ()]}, index=["tag", "VERSION", "TOPICS"], dtype=object)
    assert dbxpipelines.diff_table(frame, {}, "ops") == (dbxpipelines.diff_nothing(frame, "ops"), 0)


def test_a_diff_windows_mode_menu_picks_a_mode_not_its_description():
    items = [(said, m) for m, said in dbxpipelines.DIFF_MODES]
    assert [value for _, value in items] == ["signature", "ops", "topics"]


SPEC_DUMP = """
evals: !!python/object:sctx.dbx.datablocks.SCVQAEval
  anchor: sctx.dbx.datablocks.SCVQAEval
  spec:
    adapter: null
    clips: !!python/object:sctx.dbx.datablocks.SCClips
      anchor: sctx.dbx.datablocks.SCClips
      spec:
        cameras: !!python/tuple [front, front_left]
        clip_s: 6.0
      SPECIALIZATIONS: []
      storage_options: {}
    views: all5
  keyby: version_shorthash
  SPECIALIZATIONS: []
stride_s: 3.0
"""


def test_a_cite_is_laid_out_from_the_spec_the_entry_records():
    """What the entry records as a cite holds each nested datablock as its whole `__repr__`; the spec it records is the same datablocks as data."""
    row = {"anchor": "pkg.Cmp", "tag": "pkg.pipelines.cmp:preset", "spec": SPEC_DUMP,
           "cite": "$pkg.Cmp(tag='pkg.pipelines.cmp:preset', spec={'evals': 'sctx...SCVQAEval(spec={...}, info=True)'})"}
    cited = dbxpipelines.entry(row).text.split("── cite ──")[1].split("── ")[0]
    lines = cited.split("\n")
    assert "$pkg.Cmp(" in lines and "    tag='pkg.pipelines.cmp:preset'," in lines and "    spec={" in lines
    assert "        'evals': {" in lines and "            'anchor': 'sctx.dbx.datablocks.SCVQAEval'," in lines
    assert "                'clips': {" in lines, "a nested datablock, a level deeper"
    assert "                        'cameras': ('front', 'front_left')," in lines
    assert "        'stride_s': 3.0" in lines
    for operational in ("info=", "keyby=", "SPECIALIZATIONS", "storage_options"):
        assert operational not in cited, operational


def test_a_cite_of_an_entry_recording_no_spec_is_laid_out_from_its_own_text():
    row = {"anchor": "pkg.A", "cite": "$pkg.A(tag='t', spec={'n': '1'})"}
    cited = dbxpipelines.entry(row).text.split("── cite ──")[1]
    assert "$pkg.A(" in cited and "    tag='t'," in cited and "        'n': '1'," in cited


def test_a_diff_of_every_field_keeps_those_the_hashes_agree_on(diffed):
    frame = dbxpipelines.diff_frame(diffed, ["hcccc", "hbbbb"], "signature", differing=False)
    assert list(frame.index) == ["tag", "VERSION", "TOPICS", "spec.lr", "spec.seed"]
    assert list(frame.loc["spec.lr"]) == [0.2, 0.2], "the same in both, and a row all the same"


def test_a_diff_table_of_every_field_keeps_the_headers_too():
    import pandas as pd

    frame = pd.DataFrame({"aaaa1111": ["pkg:t", "1", ("out",), 1],
                          "bbbb2222": ["pkg:t", "1", ("out",), 2]},
                         index=["tag", "VERSION", "TOPICS", "spec.n"], dtype=object)
    text, _ = dbxpipelines.diff_table(frame, {}, "signature", differing=False)
    assert [c.strip() for c in text.split("\n")[0].split("│")] == ["hash", "tag", "VERSION", "TOPICS", "spec.n"]


def test_the_diff_window_lists_every_field_when_asked(pipelines_app, diffed):
    app = pipelines_app
    app.journal = diffed
    app.run_async = lambda fn, then, failed=None: then(fn())
    row = dict(diffed[diffed["hash"] == "hbbbb"].iloc[0])
    app.viewers = [SimpleNamespace(row=row)]
    app._open_diff_(row, diffed)
    window = app.viewers[-1]
    mode, layout, scope, fields, picks = window.menus
    layout.select("list")
    picks.select("none")
    picks.select("hbbbb")
    picks.select("hcccc")
    assert fields.label.startswith("[x]"), "only what differs, as it opens"
    assert "spec.lr" not in window.text, "the same in both"

    fields.on_click()
    assert fields.label.startswith("[ ]")
    assert "spec.lr\n    hcccc   0.2\n    hbbbb   0.2" in window.text


def test_a_quote_is_laid_out_from_the_spec_too_keeping_its_operational_keywords():
    quote = ("$pkg.Cmp(spec={'evals': \"sctx...SCVQAEval(spec={...}, info=True)\"}, "
             "tag='pkg.pipelines.cmp:preset', verbose=True, build_delay=3)")
    row = {"anchor": "pkg.Cmp", "tag": "pkg.pipelines.cmp:preset", "spec": SPEC_DUMP, "quote": quote}
    quoted = dbxpipelines.entry(row).text.split("── quote ──")[1].split("── ")[0]
    lines = quoted.split("\n")
    assert "$pkg.Cmp(" in lines and "    spec={" in lines
    assert "        'evals': {" in lines and "            'anchor': 'sctx.dbx.datablocks.SCVQAEval'," in lines
    assert "                        'cameras': ('front', 'front_left')," in lines
    assert "    tag='pkg.pipelines.cmp:preset'," in lines, "its keywords follow the spec, a line each"
    assert "    verbose=True," in lines and "    build_delay=3," in lines, "a quote keeps its ops: it runs the build again"
    for of_a_repr in ("info=", "SPECIALIZATIONS", "storage_options"):
        assert of_a_repr not in quoted, of_a_repr


def test_a_quote_of_an_entry_recording_no_spec_is_laid_out_from_its_own_text():
    row = {"anchor": "pkg.A", "quote": "$pkg.A(spec={'n': '1'}, verbose=True)"}
    quoted = dbxpipelines.entry(row).text.split("── quote ──")[1]
    assert "$pkg.A(" in quoted and "        'n': '1'," in quoted


def test_a_diff_tree_has_a_row_per_field_nested_under_what_holds_it_and_a_column_per_hash():
    import pandas as pd

    na = dbxpipelines._dbx_().BuildJournalFrame.DIFF_NA
    frame = pd.DataFrame({"aaaa1111": ["pkg:t", "1", ("out",), 1, None],
                          "bbbb2222": ["pkg:t", "2", ("out",), 2, na]},
                         index=["tag", "VERSION", "TOPICS", "spec.up.spec.n", "spec.lr"], dtype=object)
    text, frozen = dbxpipelines.diff_tree(frame, {"aaaa1111": "aaaa1111 *", "bbbb2222": "bbbb2222"}, "signature")
    lines = text.split("\n")
    assert [c.strip() for c in lines[0].split("│")] == ["field", "aaaa1111 *", "bbbb2222"], "a column per hash"
    fields = [line.split("│")[0].rstrip() for line in lines[2:]]
    assert fields == ["VERSION", "spec", "    up", "        spec", "            n", "    lr"], \
        "tag and TOPICS are the same in both; a nested field is indented under what holds it"
    assert [c.strip() for c in lines[2].split("│")] == ["VERSION", "'1'", "'2'"]
    assert [c.strip() for c in lines[3].split("│")] == ["spec", "", ""], "a branch carries no value of its own"
    assert [c.strip() for c in lines[6].split("│")] == ["n", "1", "2"]
    assert [c.strip() for c in lines[7].split("│")] == ["lr", "None", "N/A"]
    assert lines[2][:frozen].rstrip(" │") == "VERSION", "the field column is the one kept in view"


def test_a_diff_tree_with_nothing_differing_says_so():
    import pandas as pd

    frame = pd.DataFrame({"a": ["t", "1", ()], "b": ["t", "1", ()]}, index=["tag", "VERSION", "TOPICS"], dtype=object)
    assert dbxpipelines.diff_tree(frame, {}, "ops") == (dbxpipelines.diff_nothing(frame, "ops"), 0)


def test_a_diff_trees_branches_fold_the_fields_under_them():
    import pandas as pd

    from hyp.app import TextViewer

    frame = pd.DataFrame({"a": ["t", "1", (), 1, 3], "b": ["t", "1", (), 2, 4]},
                         index=["tag", "VERSION", "TOPICS", "spec.up.n", "spec.lr"], dtype=object)
    text, _ = dbxpipelines.diff_tree(frame, {}, "signature")
    viewer = TextViewer("diff", text)
    folds = [i for i in range(len(viewer.paras)) if viewer.foldable(i)]
    assert [viewer.paras[i].split("│")[0].strip() for i in folds] == ["spec", "up"]
    viewer.toggle(folds[0])
    assert [line.split("│")[0].strip() for line in viewer.folded()][2:] == ["spec"], "its three fields folded away"
    assert viewer.folded()[-1].endswith("… 3 lines")


def test_the_diff_window_lays_the_fields_out_as_a_tree_when_asked(pipelines_app, diffed):
    app = pipelines_app
    app.journal = diffed
    app.run_async = lambda fn, then, failed=None: then(fn())
    row = dict(diffed[diffed["hash"] == "hbbbb"].iloc[0])
    app.viewers = [SimpleNamespace(row=row)]
    app._open_diff_(row, diffed)
    window = app.viewers[-1]
    mode, layout, scope, fields, picks = window.menus
    picks.select("none")
    picks.select("hbbbb")
    picks.select("hcccc")
    layout.select("tree")
    assert layout.label == "layout · tree"
    assert window.wrap is False and window.freeze > 0
    head = window.text.split("\n")[0]
    assert [c.strip() for c in head.split("│")][0] == "field"
    assert len(head.split("│")) == 3, "a column per hash picked"
    assert "    seed" in window.text.split("\n")[-1], "spec.seed, nested under spec"


def test_a_diff_names_every_hash_wherever_its_layout_puts_it():
    text = "field      │ aaaa1111  2026 │ bbbb2222  2026\nspec.n     │ 1              │ 2"
    spans = dbxpipelines.diff_links(text, ["aaaa1111", "bbbb2222"])
    head, row = text.split("\n")
    assert spans[head] == [(13, 21, "aaaa1111"), (30, 38, "bbbb2222")], "the tree's heading: a span per hash"
    assert head[13:21] == "aaaa1111" and head[30:38] == "bbbb2222"
    assert row not in spans, "no hash named there"


def test_clicking_a_hash_of_a_diff_opens_that_datablocks_window(pipelines_app, diffed):
    app = pipelines_app
    app.journal = diffed
    app.run_async = lambda fn, then, failed=None: then(fn())
    row = dict(diffed[diffed["hash"] == "hbbbb"].iloc[0])
    app.viewers = [SimpleNamespace(row=row)]
    opened = []
    app._open_entrypoint_ = lambda r, path, *args, **kwargs: opened.append((str(r.get("hash")), path))
    app._open_diff_(row, diffed)
    window = app.viewers[-1]
    mode, layout, scope, fields, picks = window.menus
    picks.select("none")
    picks.select("hbbbb")
    picks.select("hcccc")

    for name in ("table", "tree", "list"):
        layout.select(name)
        lines = window.text.split("\n")
        at, (first, past, clicked) = next((i, window.link_spans(line)[0])
                                          for i, line in enumerate(lines) if window.link_spans(line))
        assert lines[at][first:past] in ("hbbbb", "hcccc"), name
        clicked()
        assert opened[-1] == (lines[at][first:past], str(diffed[diffed["hash"] == lines[at][first:past]].iloc[0]["anchorkeypath"])), name


def _identities_():
    """Four hashes whose signatures agree and whose identities do not: a VERSION and a TOPICS apart."""
    import pandas as pd

    return pd.DataFrame({"aaaa1111": ["pkg:t", "1", ("out",)],
                         "bbbb2222": ["pkg:t", "2", ("out",)],
                         "cccc3333": ["pkg:t", "2", ("out", "viz")],
                         "dddd4444": ["pkg:t", "2", ("out", "viz")]},
                        index=["tag", "VERSION", "TOPICS"], dtype=object)


def test_a_diff_table_of_hashes_alike_in_signature_shows_the_version_and_topics_they_differ_in():
    """The hole: four hashes with one signature between them are still four datablocks, and the table must say why."""
    frame = _identities_()
    text, _ = dbxpipelines.diff_table(frame, {}, "signature")
    assert "no difference" not in text, "their identities differ: VERSION and TOPICS"
    head = [c.strip() for c in text.split("\n")[0].split("│")]
    assert head == ["hash", "VERSION", "TOPICS"], "the headers that differ, and no agreeing field"
    assert "'1'" in text and "'2'" in text


def test_a_diff_tree_of_hashes_alike_in_signature_shows_them_too():
    frame = _identities_()
    text, _ = dbxpipelines.diff_tree(frame, {}, "signature")
    assert "no difference" not in text
    assert [line.split("│")[0].strip() for line in text.split("\n")[2:]] == ["VERSION", "TOPICS"]


def test_a_diff_list_of_hashes_alike_in_signature_does_not_claim_they_are_the_same():
    frame = _identities_()
    text = dbxpipelines.diff_text(frame, {}, "signature")
    assert "no difference" not in text
    assert "VERSION" in text and "TOPICS" in text


def test_hashes_alike_in_every_field_say_so_and_point_at_the_other_modes():
    import pandas as pd

    frame = pd.DataFrame({"a": ["t", "1", ("out",)], "b": ["t", "1", ("out",)]},
                         index=["tag", "VERSION", "TOPICS"], dtype=object)
    said = dbxpipelines.diff_table(frame, {}, "ops")[0]
    assert said.startswith("no difference in ops among these 2")
    assert "tag, VERSION and TOPICS included" in said and "try the other modes" in said
    assert dbxpipelines.diff_tree(frame, {}, "ops")[0] == said
    assert dbxpipelines.diff_text(frame, {}, "ops").endswith(said)


def test_a_key_ending_in_a_tilde_keeps_what_does_not_match():
    from dbx.journals import filter_journal_frame

    assert dbxpipelines.parse_filters("tag=sc_, tag ~= sc_qa|sc_wm") == {"tag": "sc_", "tag~": "sc_qa|sc_wm"}
    df = pd.DataFrame({"tag": ["sc_qa:x", "sc_vqa:y", "other"], "event": ["create"] * 3})
    assert list(filter_journal_frame(df, **dbxpipelines.parse_filters("tag=sc_, tag~=sc_qa"))["tag"]) == ["sc_vqa:y"]
    assert len(filter_journal_frame(df, **{"nope~": "x"})) == 3, "a column not there drops none"


def test_filters_are_kept_newest_first_once_each_and_only_so_many(tmp_path):
    path = str(tmp_path / "h" / "filters.json")
    assert dbxpipelines.filter_history(path) == []
    for i in range(dbxpipelines.FILTERS_KEPT + 5):
        dbxpipelines.keep_filter(path, f"tag={i}")
    dbxpipelines.keep_filter(path, "tag=10")
    dbxpipelines.keep_filter(path, "")
    kept = dbxpipelines.filter_history(path)
    assert kept[:2] == ["tag=10", f"tag={dbxpipelines.FILTERS_KEPT + 4}"]
    assert len(kept) == dbxpipelines.FILTERS_KEPT and kept.count("tag=10") == 1


def test_an_earlier_filter_is_picked_under_the_field(pipelines_app, monkeypatch):
    import pygame

    app, applied = pipelines_app, []
    for text in ("event=note", "tag=sc_qa", "tag=sc_wm"):
        dbxpipelines.keep_filter(app._filters_path_(), text)
    field = app.filter_field
    monkeypatch.setattr(field, "on_submit", applied.append)
    surf, font = app.screen, app.small

    def edit():
        field.draw_button(surf, font, 400, 10, (200, 200, 200))
        field.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=field.button.center))
        field.draw_list(surf, font)

    def key(k):
        field.handle(pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode=""))

    edit()
    assert field.offered() == ["tag=sc_wm", "tag=sc_qa", "event=note"]
    field.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(field.list.x + 5, field.list.y + field._row_h + 3)))
    assert applied == ["tag=sc_qa"] and not field.editing
    edit()
    assert field.offered() == ["tag=sc_wm", "event=note"], "not the one in force"
    key(pygame.K_DOWN), key(pygame.K_DOWN), key(pygame.K_RETURN)
    assert applied[-1] == "event=note"
    edit()
    field.text, field.cursor = "", 0
    field.handle(pygame.event.Event(pygame.TEXTINPUT, text="wm"))
    assert field.offered() == ["tag=sc_wm"]
    key(pygame.K_TAB)
    assert field.text == "tag=sc_wm" and field.editing, "in the field, to edit"


def test_a_filter_applied_is_kept(pipelines_app, monkeypatch):
    app = pipelines_app
    app.engine = SimpleNamespace(store=None)
    monkeypatch.setattr(dbxpipelines, "corpus_dir", lambda anchor=None: "/c")
    monkeypatch.setattr(dbxpipelines, "journal_source", lambda *a: None)
    monkeypatch.setattr(app.worker, "submit", lambda fn: None)
    app.filter_field.on_submit("tag=sc_, tag~=sc_q")
    assert dbxpipelines.filter_history(app._filters_path_()) == ["tag=sc_, tag~=sc_q"]


def test_the_constructed_menu_is_dimmed_for_a_pipeline_with_none(pipelines_app):
    app = pipelines_app
    row = app.snap.points[0]["row"]
    app._open_pipeline_(row, None, "train", "t")
    menu = next(m for m in app.viewers[0].menus if getattr(m, "label", "") == "constructed entry datablocks")
    assert menu.enabled()
    app.constructed = None
    assert menu.enabled(), "still read: it says so"
    app.constructed = {}
    assert not menu.enabled()


def menu_of(viewer, label):
    return next(m for m in viewer.menus if getattr(m, "label", "") == label)


def test_the_session_menu_is_dimmed_once_its_session_is_known_to_hold_none(pipelines_app, monkeypatch):
    app, asked = pipelines_app, []
    monkeypatch.setattr(app, "run_async", lambda fn, then, failed=None: asked.append((fn, then)))
    app._open_pipeline_({**app.snap.points[0]["row"], "session": "s1"}, None, "train", "t")
    menu = menu_of(app.viewers[0], "session datablocks")
    assert menu.enabled() and menu.enabled() and len(asked) == 1, "read once, as it is drawn; not dimmed till then"
    asked[0][1]([])
    assert not menu.enabled()
    app.sessions["s1"] = [("/lake/pkg.Model/v1", "build:end", set(), set())]
    assert menu.enabled()
    app.sessions["s1"], app.unread["s1"] = [], "OSError: gone"
    assert menu.enabled() and menu.empty() == "not read: OSError: gone"


def test_created_datablocks_are_the_entry_datablocks_journaled_built_or_not(pipelines_app, monkeypatch):
    app = pipelines_app
    row = app.snap.points[0]["row"]
    key = row["anchorkeypath"]
    app._open_pipeline_(row, None, "train", "t")
    menu = menu_of(app.viewers[0], "created datablocks")
    assert menu.enabled() and menu.current() is None, "the journal is still read"
    app.journal = pd.DataFrame([{"anchorkeypath": key, "entrypath": f"/lake/pkg.Model/v{i}"} for i in (3, 1, 3, 4)])
    monkeypatch.setattr(app, "run_async", lambda fn, then, failed=None: then(fn()))
    monkeypatch.setattr(dbxpipelines, "journaled_entrypaths", lambda paths, n: [p for p in paths if not p.endswith("v4")])
    assert menu.current() == [("pkg.Model/v3", "/lake/pkg.Model/v3"), ("pkg.Model/v1   constructed", "/lake/pkg.Model/v1")]
    app.created = {key: []}
    assert not menu.enabled()


def test_journaled_entrypaths_are_those_with_any_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    monkeypatch.setattr(dbxpipelines, "datalake", lambda: str(tmp_path))
    write_build(tmp_path, f"{tmp_path}/pkg.Model/v1", 1, event="build:start")
    assert dbxpipelines.journaled_entrypaths([f"{tmp_path}/pkg.Model/v2", f"{tmp_path}/pkg.Model/v1"]) == [f"{tmp_path}/pkg.Model/v1"]


# -- hashes in a datablock's window ----------------------------------------------


_OWN_, _UP_, _UPUP_ = ("a1" * 32, "b2" * 32, "c3" * 32)
_HASHED_ = f"""── events ──
2026-12-16 11:24:30  build:end

anchor         pkg.Top
key            version=4/{_OWN_[:8]}
hash           {_OWN_}
code           {"d4" * 32}
revision       {"e5" * 20}
anchorkeypath  pkg.Top/version=4/{_OWN_[:8]}
paths          {{
                   'out': '/lake/pkg.Other/some:tag/version=3/f6f6f6f6/out/out.json',
                   'far': '/elsewhere/pkg.Other/version=3/a7a7a7a7/out.json'
               }}

── manifest ──
'anchor': 'pkg.Top',
'hash': '{_OWN_}',
'spec': {{
    'up': {{
        'anchor': 'pkg.Up',
        'hash': '{_UP_}',
        'spec': {{
            'up': {{
                'VERSION': '1',
                'anchor': 'pkg.UpUp',
                'hash': '{_UPUP_}'
            }}
        }}
    }}
}}"""
_HASHED_ROW_ = {"datalake": "/lake", "anchorkeypath": f"/lake/pkg.Top/version=4/{_OWN_[:8]}"}


def test_the_hashes_of_an_entry_that_are_datablocks():
    own = _HASHED_ROW_["anchorkeypath"]
    assert dbxpipelines.datablock_hashes(_HASHED_, _HASHED_ROW_) == {
        _OWN_[:8]: (None, own), "f6f6f6f6": (None, "/lake/pkg.Other/some:tag/version=3/f6f6f6f6"),
        _OWN_: ("pkg.Top", own), _UP_: ("pkg.Up", None), _UPUP_: ("pkg.UpUp", None)}, \
        "neither the code, nor the revision, nor another datalake's"


def test_a_hash_clicked_opens_its_datablock_over_the_window(pipelines_app, monkeypatch):
    from hyp.app import TextViewer

    app = pipelines_app
    window = TextViewer(None, _HASHED_)
    window.row = _HASHED_ROW_
    app.viewers = [window]
    spans = app._hash_links_(window, {"datalake": "/lake"}, _HASHED_)

    def click(h):
        line = next(ln for ln in window.paras if h in ln)
        next(fn for a, b, fn in spans(line) if line[a:b] == h)()

    asked = []
    monkeypatch.setattr(app, "run_async", lambda fn, then, failed=None: then(fn()))
    monkeypatch.setattr(dbxpipelines, "hash_datablock", lambda h, anchor, row, n: asked.append((anchor, h)) or (
        "/lake/pkg.Up/version=1/b2b2b2b2" if anchor == "pkg.Up" else None))
    click("f6f6f6f6")
    click(_UP_)
    assert app.opened == [("entrypoint", "/lake/pkg.Other/some:tag/version=3/f6f6f6f6"), ("entrypoint", "/lake/pkg.Up/version=1/b2b2b2b2")]
    click(_UPUP_)
    assert asked == [("pkg.Up", _UP_), ("pkg.UpUp", _UPUP_)] and len(app.opened) == 2 and "not in its journal" in app.status
    app.viewers = []
    click(_UP_)
    assert len(app.opened) == 2, "the window closed meanwhile: nothing opens"
    assert spans(f"revision       {'e5' * 20}") == ()


def test_a_nested_datablocks_tag_is_shown_from_the_quote_however_deep():
    upup = {"anchor": "pkg.UpUp", "hash": "c3", "spec": {"x": 1}}
    up = {"anchor": "pkg.Up", "hash": "b2", "spec": {"ups": [upup], "plain": "pkg.Up"}}
    spec = {"line": {**upup}, "n": 2, "up": up}
    row = {"anchor": "pkg.Top", "tag": "top", "spec": yaml.safe_dump(spec),
           "manifest": "anchor: pkg.Top\nhash: a1\n" + yaml.safe_dump({"spec": spec}),
           "quote": "$pkg.Top(tag='top', spec={'line': '$pkg.UpUp(spec={}, tag=\\'lined\\')', 'n': 2, "
                    "'up': pkg.Up(tag='mid', spec={'plain': 'pkg.Up', 'ups': [pkg.UpUp(tag='deep', spec={'x': 1})]}, n_gpus=1)}, n_gpus=2)"}
    for column in ("manifest", "spec", "quote", "cite"):
        value = row.get(column) or "$pkg.Top(spec={})"
        shown, compact = dbxpipelines._side_file_(column, value, "", row=row)
        got = [line.strip() for line in shown.split("\n")]
        for anchor, tag in (("pkg.UpUp", "lined"), ("pkg.Up", "mid"), ("pkg.UpUp", "deep")):
            assert any(a == f"'anchor': '{anchor}'," and b == f"'tag': '{tag}'," for a, b in zip(got, got[1:])) or \
                f"'anchor': '{anchor}', 'tag': '{tag}'" in shown, (column, tag, shown)
        assert "lined" not in compact or column == "quote", "what it is embedded from is as recorded"
    untagged = dbxpipelines._side_file_("manifest", row["manifest"], "", row={**row, "quote": "not a call"})[0]
    assert "'tag'" not in untagged and "pkg.UpUp" in untagged


def test_entries_whose_datetimes_were_read_as_text_and_as_timestamps_sort_together():
    """Entry datablocks of several pipelines, read from several journals: some datetimes text, some timestamps."""
    from hyp import dbxpipelines as dp

    journal = pd.DataFrame({"hash": ["a", "b", "c"], "anchor": ["X"] * 3, "tag": ["t"] * 3,
                            "datetime": pd.Series(["2026-12-16T21:37:00", pd.Timestamp("2026-12-16 21:38"), "2026-12-16T21:36:00"], dtype=object)})
    assert list(dp.diff_hashes(journal, None)) == ["b", "a", "c"]



MANIFEST_TEXT = """── manifest ──
{
    'anchor': 'pkg.Plan',
    'hash': 'aaaaaaaa11',
    'VERSION': '6',
    'TOPICS': {
        'clips': "DATAFILE('clips.jsonl')",
        'grads': "DATADIR(DATADICT('{r}.npz', a='int'))"
    },
    'spec': {
        'mpc': {
            'anchor': 'pkg.MPC',
            'tag': 'sc_mpc',
            'hash': 'bbbbbbbb22',
            'VERSION': '2',
            'TOPICS': {
                'plans': "DATAFILE('plans.jsonl')",
                'group': {
                    'rows': "DATAFILE('rows.parquet')"
                }
            },
            'spec': {'doc': "DATAFILE('x', doc='a spec value, not a topic')"}
        }
    }
}"""


def test_nested_topics_are_documented_from_their_own_entries_their_docs_on_lines_of_their_own():
    docs = {"aaaaaaaa11": dbxpipelines.topic_docs("{'clips': DATAFILE('clips.jsonl', doc='the clips'), "
                                                  "'grads': DATADIR(DATADICT('{r}.npz', a='int'), doc='a file each', over={'r': 'recordings'})}"),
            "bbbbbbbb22": {("plans",): "DATAFILE('plans.jsonl', doc='the plans')",
                           ("group", "rows"): "DATAFILE('rows.parquet', doc='rows')"}}
    shown = dbxpipelines.documented_topics(MANIFEST_TEXT, docs)
    assert "        'clips': DATAFILE('clips.jsonl',\n            doc='the clips',\n        )," in shown, "indented under its topic"
    assert "\n            over={'r': 'recordings'},\n" in shown and "\n            doc='a file each',\n" in shown
    assert "\n                        doc='rows',\n" in shown, "a group's topic, a level deeper"
    assert "\n                    doc='the plans',\n" in shown
    assert "doc='a spec value, not a topic'" in shown and shown.count("'spec': {'doc'") == 1, "a spec is no TOPICS"
    assert not any("\\'" in line for line in shown.split("\n")), "no quote escaped"


def test_the_topic_docs_render_a_window_documented_and_as_recorded(journal_app):
    app = journal_app
    app.documented_texts["text"] = "text, documented"
    app.settings[dbxpipelines.DOCS] = True
    key, fn = app.__text_rendering__()
    assert fn("text") == "text, documented" and fn("other") == "other"
    app.documented_version += 1
    assert app.__text_rendering__()[0] != key, "rendered again as docs arrive"
    app.settings[dbxpipelines.DOCS] = False
    assert app.__text_rendering__()[1]("text") == "text"


def test_a_nested_marker_is_documented_only_where_its_identity_is_the_one_recorded():
    docs = {"bbbbbbbb22": {("plans",): "DATAFILE('other.jsonl', doc='another topic')"}}
    assert dbxpipelines.documented_topics(MANIFEST_TEXT, docs) == MANIFEST_TEXT


def test_a_datablock_window_toggles_the_topic_docs(journal_app, monkeypatch):
    app = journal_app
    read = []
    monkeypatch.setattr(app, "_document_nested_", lambda window, text: read.append(window))
    app.__click_point__(1, 0.0)
    window = app.viewers[-1]
    window.row = {"hash": "h"}
    button = next(m for m in window.menus if getattr(m, "label", "").endswith("] docs"))
    assert button.label == "[ ] docs" and button.visible()
    button.on_click()
    assert app.settings[dbxpipelines.DOCS] and button.label == "[x] docs" and read == [window]
    assert app.__text_rendering__()[1]("t") == "t", "every window rendered with them"
    button.on_click()
    assert button.label == "[ ] docs" and app.__text_rendering__()[1] is dbxpipelines.without_docs


def test_a_nested_datablocks_topics_are_documented_with_its_hash_after_them_as_a_spec_sorts_it():
    text = """── spec ──
{
    'mpc': {
        'TOPICS': {
            'plans': "DATAFILE('plans.jsonl')"
        },
        'VERSION': '2',
        'anchor': 'pkg.MPC',
        'hash': 'bbbbbbbb22',
        'spec': {}
    }
}"""
    shown = dbxpipelines.documented_topics(text, {"bbbbbbbb22": {("plans",): "DATAFILE('plans.jsonl', doc='the plans')"}})
    assert "doc='the plans'" in shown


def test_a_datablocks_doc_is_in_its_tooltip_above_its_datetime_and_not_in_its_label(journal_app):
    app = journal_app
    row = app.snap.points[0]["row"]
    row["doc"] = "a model, trained"
    assert app.__point_doc__(0) is None, "with the docs off, at first"
    app.settings[dbxpipelines.DOCS] = True
    lines = app.__point_tooltip__(0).split("\n")
    assert "a model, trained" in lines and lines[lines.index("a model, trained") + 1].endswith(app.__point_datetime__(0))
    assert "a model, trained" not in (app.sublabel(0) or "")
    for none in (None, "", "Datablock"):
        row["doc"] = none
        assert "Datablock" not in app.__point_tooltip__(0).split("\n")[1:]


def test_a_right_click_on_empty_space_clears_the_selection(journal_app):
    import pygame

    app = journal_app
    app.selected = {app._point_key_(0), app._point_key_(1)}
    app.hover = None
    right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(5, 5))
    assert app._select_event_(right, 0.0)
    assert app.selected == set() and app.popup is None, "cleared, no menu"
    app.selected, app.hover = {app._point_key_(0), app._point_key_(1)}, 0
    assert app._select_event_(right, 0.0) and app.selected and app.popup is not None, "on a selected point: its diff menu"
