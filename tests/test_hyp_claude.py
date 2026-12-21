"""hyp --think' Claude sessions: run through a fake Claude Code CLI, saved in the directory scanned, found again, resumed."""

import json
import re
import os
import stat
import sys
import time
from types import SimpleNamespace as NS

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest
import subprocess

from hyp import app as app_mod
from hyp import claude, notes, think, thinkview
from hyp.app import Worker
from hyp.engine import Engine
from hyp.store import Store

from test_hyp_engine import EchoSummarizer, HashEmbedder, quiet

# A stand-in for `claude -p ... --output-format stream-json`: each run's argv, cwd and stdin logged; its reply
# FAKE_REPLY (words streamed), or FAKE_FAIL's message as a failed result, or FAKE_STDERR on stderr with no result.
FAKE = r'''#!{python}
import json, os, sys
if sys.argv[1:3] == ["auth", "login"]:  # logged, as a run is, with the login's directory: what hyp ran it in
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(), "config": os.environ.get("CLAUDE_CONFIG_DIR")}}) + "\n")
    sys.exit(0)
if sys.argv[1:3] == ["auth", "status"]:  # FAKE_ACCOUNT, as `claude auth status --json` says it; read before stdin, which it never gets
    print(os.environ.get("FAKE_ACCOUNT", json.dumps({{"loggedIn": True, "email": "me@example.com", "orgName": "Example Org",
                                                      "orgId": "org-now", "subscriptionType": "team"}})))
    sys.exit(0)
if "--cloud" in sys.argv and "-p" in sys.argv:  # a message sent to a cloud session: logged, as the cloud has it
    cloud = sys.argv[sys.argv.index("--cloud") + 1]
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "posted": sys.argv[-1], "to": cloud}}) + "\n")
    print(json.dumps({{"ok": True, "session_id": cloud, "url": "https://claude.ai/code/" + cloud}}))
    sys.exit(0)
if "--cloud" in sys.argv:  # a cloud session begun: its url said, and Claude Code left running
    import time
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(), "cloud": sys.argv[sys.argv.index("--cloud") + 1]}}) + "\n")
    if os.environ.get("FAKE_CLOUD_FAIL"):
        print(os.environ["FAKE_CLOUD_FAIL"], flush=True)
        sys.exit(1)
    print("Created cloud session: a task\nView: https://claude.ai/code/session_01FAKEcloud?from=cli&m=0\n"
          "Resume with: claude --teleport session_01FAKEcloud", flush=True)
    while True:
        time.sleep(0.2)
if "--teleport" in sys.argv:  # a cloud session brought here: its record written once something is typed, as Claude Code's is
    import subprocess, time, uuid
    cloud = sys.argv[sys.argv.index("--teleport") + 1]
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd()}}) + "\n")
    if os.environ.get("FAKE_CLOUD_FILE"):  # what the cloud changed: on a branch of its own, checked out
        subprocess.run(["git", "checkout", "-q", "-b", "claude/fake-cloud"], check=True)
        with open(os.environ["FAKE_CLOUD_FILE"], "w") as f:
            f.write("written in the cloud\n")
        subprocess.run(["git", "add", "-A"], check=True)
        subprocess.run(["git", "commit", "-q", "-m", "from the cloud"], check=True)
    if os.environ.get("FAKE_CLOUD_RENAME"):  # asked there to rename it: CLAUDE.md's script run, on a branch of its own
        subprocess.run(["git", "checkout", "-q", "-b", "claude/fake-rename"], check=True)
        there = {{**os.environ, "CLAUDE_CODE_REMOTE": "true", "CLAUDE_CODE_REMOTE_SESSION_ID": "cse_" + sys.argv[-1][len("session_"):]}}
        path = subprocess.run([sys.executable, ".hyp/cloud-conversation.py", "--rename", os.environ["FAKE_CLOUD_RENAME"]],
                              env=there, check=True, capture_output=True, text=True).stdout.strip()
        subprocess.run(["git", "add", path], check=True)
        subprocess.run(["git", "commit", "-q", "-m", "renamed in the cloud"], check=True)
        if os.environ.get("FAKE_CLOUD_STAYS"):  # pushed there, and not checked out here: as --teleport may leave it
            subprocess.run(["git", "push", "-q", "origin", "claude/fake-rename"], check=True)
            subprocess.run(["git", "checkout", "-q", "-"], check=True)
            subprocess.run(["git", "branch", "-q", "-D", "claude/fake-rename"], check=True)
    print("Teleporting session\nSession resumed\n\u276f ", flush=True)
    typed = sys.stdin.readline().strip()
    home = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "here")
    os.makedirs(home, exist_ok=True)
    rec = lambda kind, content: json.dumps({{"type": kind, "uuid": str(uuid.uuid4()), "timestamp": "2026-10-26T10:00:00Z",
                                             "message": {{"role": kind, "content": content}}}}) + "\n"
    with open(os.path.join(home, str(uuid.uuid4()) + ".jsonl"), "w") as f:
        f.write(json.dumps({{"type": "attachment", "attachment": {{"type": "remote_session_change", "url": "https://claude.ai/code/" + cloud}}}}) + "\n")
        f.write(rec("user", "[hyp] This conversation began in hyp ... read them first."))
        f.write(rec("assistant", [{{"type": "text", "text": "I have the conversation."}}]))
        for said, answer in json.loads(os.environ.get("FAKE_CLOUD", "[]")):
            f.write(rec("user", said))
            f.write(rec("assistant", [{{"type": "text", "text": answer}}]))
        f.write(rec("user", typed))
        f.write(rec("assistant", [{{"type": "text", "text": "OK"}}]))
    print("OK", flush=True)
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({{"typed": typed, "then": sys.stdin.readline().strip()}}) + "\n")
    sys.exit(0)
if "--resume" in sys.argv and "-p" not in sys.argv:  # a session handed off: interactive, /remote-control typed at its prompt
    import time
    from datetime import datetime, timezone
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(), "stdin": ""}}) + "\n")
    if os.environ.get("FAKE_SILENT"):
        print("Claude Code, saying nothing of Remote Control", flush=True)
        time.sleep(30)
    if os.environ.get("FAKE_API_BILLING"):
        print("Claude Code  Opus 5.5 \u00b7 API Usage Billing", flush=True)
        time.sleep(30)
    if os.environ.get("FAKE_FIRST_RUN"):
        print("Let's get started. Choose the text style that looks best with your terminal", flush=True)
        time.sleep(30)
    print("Claude Code  resumed\n\u276f ", flush=True)
    typed = sys.stdin.readline().strip()
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({{"typed": typed}}) + "\n")
    if os.environ.get("FAKE_CONSENT"):
        print("Remote Control  1. Enable Remote Control Opens a secure connection to claude.ai.  2. Never mind", flush=True)
        with open(os.environ["FAKE_LOG"], "a") as f:
            f.write(json.dumps({{"consent": sys.stdin.readline().strip() == ""}}) + "\n")
    sid = sys.argv[sys.argv.index("--resume") + 1]
    home = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "here")
    os.makedirs(home, exist_ok=True)
    now = lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with open(os.path.join(home, sid + ".jsonl"), "a") as f:  # what is said on the phone, as Claude Code records it
        for said, answer in json.loads(os.environ.get("FAKE_PHONE", "[]")):
            f.write(json.dumps({{"type": "user", "timestamp": now(), "message": {{"role": "user", "content": said}}}}) + "\n")
            f.write(json.dumps({{"type": "user", "timestamp": now(), "isMeta": True, "message": {{"role": "user", "content": "a note"}}}}) + "\n")
            f.write(json.dumps({{"type": "assistant", "timestamp": now(),
                                 "message": {{"role": "assistant", "model": "claude-sonnet-5-5", "content": [{{"type": "text", "text": answer}}]}}}}) + "\n")
    print("\x1b[1m /rc connecting\u2026\x1b[0m https://claude.ai/code/session_01FAKEurl\u2714", flush=True)
    while True:
        time.sleep(0.2)
text = sys.stdin.read()
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(), "stdin": text}}) + "\n")
if os.environ.get("FAKE_STDERR"):
    sys.stderr.write(os.environ["FAKE_STDERR"])
    sys.exit(1)
def put(e):
    print(json.dumps(e), flush=True)
sid = sys.argv[sys.argv.index("--session-id" if "--session-id" in sys.argv else "--resume") + 1]
record = None
if os.environ.get("FAKE_RECORD"):  # each turn recorded, as Claude Code does: a fork copies its source's record up to --resume-session-at
    import uuid
    home = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "here")
    os.makedirs(home, exist_ok=True)
    record = os.path.join(home, sid + ".jsonl")
    if "--fork-session" in sys.argv:
        src, at = sys.argv[sys.argv.index("--resume") + 1], sys.argv[sys.argv.index("--resume-session-at") + 1]
        kept = []
        for line in open(os.path.join(home, src + ".jsonl")):
            kept.append(line)
            if json.loads(line).get("uuid") == at:
                break
        else:
            put({{"type": "result", "subtype": "error_during_execution", "is_error": True, "result": f"no message {{at}}"}})
            sys.exit(1)
        open(record, "w").writelines(kept)
seen = [json.loads(ln).get("message", {{}}).get("content") for ln in open(record)] if record and os.path.exists(record) else []
seen = [c for c in seen if isinstance(c, str) and not c.startswith("[hyp] ")]
seen = "|".join(c.strip() for c in seen if isinstance(c, str)) + ("|" if seen else "") + text.strip()
model = {{"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}}.get(sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "", "claude-opus-5-5")
put({{"type": "system", "subtype": "init", "session_id": sid, "model": model}})
put({{"type": "rate_limit_event", "rate_limit_info": {{"unifiedWindows": {{"five_hour": {{"utilization": 0.71}}, "seven_day": {{"utilization": 0.65}}}}}}}})
if os.environ.get("FAKE_FAIL"):
    put({{"type": "result", "subtype": "error_during_execution", "is_error": True, "result": os.environ["FAKE_FAIL"]}})
    sys.exit(1)
put({{"type": "stream_event", "event": {{"type": "content_block_start", "content_block": {{"type": "text", "text": ""}}}}}})
reply = os.environ.get("FAKE_REPLY", "Hello there.").replace("{{seen}}", seen)
if record:
    with open(record, "a") as f:
        f.write(json.dumps({{"type": "user", "uuid": str(uuid.uuid4()), "message": {{"role": "user", "content": text}}}}) + "\n")
        f.write(json.dumps({{"type": "assistant", "uuid": str(uuid.uuid4()),
                             "message": {{"role": "assistant", "content": [{{"type": "text", "text": reply}}]}}}}) + "\n")
for w in reply.split(" "):
    put({{"type": "stream_event", "event": {{"type": "content_block_delta", "delta": {{"type": "text_delta", "text": w + " "}}}}}})
if os.environ.get("FAKE_TOOL"):
    put({{"type": "stream_event", "event": {{"type": "content_block_start", "content_block": {{"type": "tool_use", "name": "Read"}}}}}})
    put({{"type": "stream_event", "event": {{"type": "content_block_start", "content_block": {{"type": "text", "text": ""}}}}}})
    put({{"type": "stream_event", "event": {{"type": "content_block_delta", "delta": {{"type": "text_delta", "text": "After reading."}}}}}})
put({{"type": "result", "subtype": "success", "is_error": False, "result": "(final)", "session_id": sid, "total_cost_usd": 0.25,
     "usage": {{"input_tokens": 10, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 2000, "output_tokens": 300}}}})
'''


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """The fake CLI, as HYP_CLAUDE; `cli.runs()` what each run was given."""
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text(FAKE.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "runs.jsonl"
    monkeypatch.setenv("HYP_CLAUDE", str(path))
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))  # where the conversations handed off are recorded
    for v in ("FAKE_REPLY", "FAKE_FAIL", "FAKE_STDERR", "FAKE_TOOL", "FAKE_ACCOUNT", "FAKE_PHONE", "FAKE_FIRST_RUN",
              "FAKE_API_BILLING", "FAKE_SILENT", "FAKE_CONSENT", "FAKE_RECORD", "FAKE_CLOUD", "FAKE_CLOUD_FILE",
              "FAKE_CLOUD_FAIL", "FAKE_CLOUD_RENAME", "FAKE_CLOUD_STAYS"):
        monkeypatch.delenv(v, raising=False)
    return NS(runs=lambda: [json.loads(ln) for ln in log.read_text().splitlines()] if log.exists() else [])


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "notes"
    root.mkdir()
    (root / "a.md").write_text("# Alpha\n")
    return root


def test_a_first_turn_starts_the_session_by_its_id_in_the_directory_with_read_only_tools(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_REPLY", "Hello there, from Claude.")
    s = claude.Session(str(tree))
    got = []
    assert s.send("Hi\nsecond line", got.append) == "Hello there, from Claude."
    assert "".join(got).strip() == "Hello there, from Claude."
    (run,) = cli.runs()
    argv = run["argv"]
    assert run["cwd"] == os.path.realpath(tree) and run["stdin"] == "Hi\nsecond line"
    assert argv[argv.index("--session-id") + 1] == s.id and "--resume" not in argv
    assert "--tools=Read,Glob,Grep" in argv and "--allowedTools=Read,Glob,Grep" in argv
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk" and argv[argv.index("--output-format") + 1] == "stream-json"
    assert str(tree) in argv[argv.index("--append-system-prompt") + 1]
    assert s.resumable and s.model == "claude-opus-5-5" and s.title() == "Hi"
    s.send("Again")
    argv = cli.runs()[1]["argv"]
    assert argv[argv.index("--resume") + 1] == s.id and "--session-id" not in argv, "the next turn resumes it"


def test_a_tool_claude_uses_is_noted_in_the_reply(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_TOOL", "1")
    reply = claude.Session(str(tree)).send("read a.md")
    assert "*Read …*" in reply and reply.endswith("After reading.")


def test_a_session_is_saved_as_one_markdown_and_resumed_from_it(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_REPLY", "First answer.")
    s = claude.Session(str(tree), "sessions")
    s.send("First question")
    url = s.save()
    assert os.path.dirname(url) == str(tree / "sessions") and os.listdir(tree / "sessions") == [os.path.basename(url)]
    fields, body = thinkview.front_matter(open(url).read())
    assert claude.is_session(fields) and fields["session"] == s.id and fields["title"] == "First question"
    assert fields["model"] == "claude-opus-5-5" and "## You" in body and "First answer." in body

    monkeypatch.setenv("FAKE_REPLY", "Second answer.")
    again = claude.Session.load(url, str(tree), "sessions")
    assert again.id == s.id and again.resumable and again.md_url == url and "First answer." in again.prior
    again.send("Second question")
    argv = cli.runs()[-1]["argv"]
    assert argv[argv.index("--resume") + 1] == s.id
    again.save()
    text = open(url).read()
    assert text.count("First answer.") == 1 and "Second answer." in text and thinkview.front_matter(text)[0]["title"] == "First question"


def test_a_failed_or_cancelled_turn_is_not_kept(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "Not logged in · Please run /login")
    s = claude.Session(str(tree))
    with pytest.raises(claude.Failed, match="not logged in"):
        s.send("something")
    assert s.turns == []
    monkeypatch.delenv("FAKE_FAIL")
    monkeypatch.setenv("FAKE_STDERR", "Error: No conversation found with session ID: x")
    with pytest.raises(claude.Failed, match="no record of this session"):
        s.send("again")
    monkeypatch.delenv("FAKE_STDERR")
    assert claude.Session(str(tree)).send("x", cancelled=lambda: True) is None


def test_no_cli_says_how_to_get_one(tree, monkeypatch):
    monkeypatch.setenv("HYP_CLAUDE", str(tree / "no-such-claude"))
    with pytest.raises(claude.Failed, match="could not run Claude Code"):
        claude.Session(str(tree)).send("x")


def test_a_url_directory_gives_claude_no_tools():
    s = claude.Session("ssh://host/notes", command="claude")
    argv = s._args_()
    assert "--tools=" in argv and s._cwd_() == os.path.expanduser("~")
    assert "cannot see the documents" in argv[argv.index("--append-system-prompt") + 1]


def test_front_matter_is_read_and_not_drawn():
    fields, body = thinkview.front_matter("---\nhyp: claude-session\nsession: abc\n---\n\n# Title\n")
    assert fields == {"hyp": "claude-session", "session": "abc"} and body.strip() == "# Title"
    assert [b.kind for b in thinkview.parse_markdown("---\na: 1\n---\n# T\n")] == ["heading"]
    assert thinkview.front_matter("# no front matter\n---\n") == (None, "# no front matter\n---\n")


@pytest.fixture
def saved(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_REPLY", "An answer.")
    s = claude.Session(str(tree))
    s.send("What is alpha?")
    return tree, s.save()


def test_a_saved_conversation_is_a_point_a_turn_labeled_by_its_title_and_its_name(saved):
    tree, url = saved
    found = {d.key: d for d in think.documents(str(tree), progress=lambda *a: None)}
    assert set(found) == {str(tree / "a.md"), f"{url}#0"}
    d = found[f"{url}#0"]
    assert d.extra["kind"] == think.TURN and d.extra["path"] == url and d.extra["turn"] == 0
    assert d.summary == "What is alpha? › What is alpha?", "its conversation's title, then its name: its first words, till Claude names it"
    assert "An answer." in d.embed and "link" not in d.extra


@pytest.fixture
def app(saved, monkeypatch):
    from hyp.app import Worker

    tree, url = saved
    a = think.HypThink(engine=None, worker=Worker(), args=NS(dir=str(tree), claude_dir="sessions"))
    a.run_async = lambda fn, then, *failed: then(fn())
    a.refreshed = 0
    a.settings["sessions on remote"] = False  # on, by default: the tests of handing off turn it on
    a.settings["hand off to the cloud"] = False  # on, by default: Remote Control's tests are of the phone; the cloud's turn it on

    def refresh(progress):
        a.refreshed += 1
        return True

    a.engine = NS(refresh=refresh, snapshot=lambda: a.snap, shards={}, shattered={})
    found = think.documents(str(tree), progress=lambda *a: None)
    a.snap = NS(positions=np.array([0.1 + 0.1j, -0.4 + 0.2j]), summaries=[d.summary for d in found],
                texts=[d.text for d in found], neighbors=np.array([[1], [0]]), points=[dict(d.extra) for d in found])
    monkeypatch.setenv("FAKE_REPLY", "Reply one.")
    return a


def _snap_of_(tree, **kw):
    """The disk's points as the source gives them from the files under *tree*: positions none to speak of."""
    found = think.documents(str(tree), progress=lambda *a: None, **kw)
    return NS(positions=np.zeros(len(found), dtype=complex), summaries=[d.summary for d in found], texts=[d.text for d in found],
              neighbors=np.zeros((len(found), 0), dtype=int), points=[{"key": d.key, **d.extra} for d in found])


def _turn_(app, url, n):
    """Where turn *n* of the conversation saved at *url* is among *app*'s points."""
    return next(k for k, p in enumerate(app.snap.points) if p.get("path") == url and p.get("turn") == n)


def _type_(window, text):
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text=text))
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"))


def test_the_claude_button_opens_a_window_a_third_of_the_area_in_the_middle(app):
    app.open_claude()
    window = app.center
    assert isinstance(window, claude.ClaudeWindow) and app.layers[-1] == "center" and app.focus is window
    app.draw(0)
    a, r = app.area(), window.rect
    assert r.center == a.center and r.width * r.height == pytest.approx(a.width * a.height / 3, rel=0.02)
    app.open_claude()
    assert app.center is window, "one at a time"


def test_every_turn_is_saved_into_the_claude_dir_and_embedded_at_once(app, saved):
    tree, _ = saved
    app.open_claude()
    window = app.center
    _type_(window, "Hello Claude")
    app.drain(0)  # the reply's deltas, as the loop hands them over
    assert window.session.turns == [("Hello Claude", "Reply one.")] and not window.busy()
    (saved_md,) = os.listdir(tree / "sessions")
    assert "Reply one." in (tree / "sessions" / saved_md).read_text() and app.refreshed == 1, "before it is closed"
    _type_(window, "Once more")
    app.drain(0)
    assert (tree / "sessions" / saved_md).read_text().count("Reply one.") == 2 and app.refreshed == 2
    app.draw(0)
    app._close_(window)
    assert os.listdir(tree / "sessions") == [saved_md] and app.refreshed == 2, "closed: nothing left to file"


def test_a_window_closed_unused_saves_nothing(app, saved):
    tree, _ = saved
    app.open_claude()
    app._close_(app.center)
    assert not (tree / "sessions").exists() and app.refreshed == 0


def test_a_click_on_a_saved_session_resumes_it_where_it_was_saved(app, saved, cli):
    _, url = saved
    i = next(k for k, p in enumerate(app.snap.points) if p["kind"] == think.TURN)
    app.__click_point__(i, 0.0)
    window = app.center
    assert isinstance(window, claude.ClaudeWindow) and window.session.md_url == url and window.session.resumable
    _type_(window, "And beta?")
    app._close_(window)
    text = open(url).read()
    assert "What is alpha?" in text and "And beta?" in text and "Reply one." in text
    assert "--resume" in cli.runs()[-1]["argv"]


def test_what_is_typed_reaches_the_session_wherever_the_mouse_is(app, monkeypatch):
    app.open_claude()
    app.draw(0)
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (2, app.screen.get_height() // 2))  # off the window
    app.handle(pygame.event.Event(pygame.TEXTINPUT, text="typed away"), 0)
    assert app.center.text == "typed away"


def test_a_turn_that_fails_says_why_and_gives_the_text_back(app, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "Not logged in · Please run /login")
    app.run_async = think.HypThink.run_async.__get__(app)  # on its thread, as in the app
    app.open_claude()
    window = app.center
    _type_(window, "Hello")
    deadline = time.monotonic() + 10
    while (app.busy() or window.busy()) and time.monotonic() < deadline:
        app.drain(0)
        time.sleep(0.01)
    assert not window.busy() and "not logged in" in window.note and window.text == "Hello" and window.session.turns == []


@pytest.mark.parametrize("rel, ok", [("sessions", True), ("notes/claude", True), ("./s", True),
                                     ("/abs", False), ("../up", False), (".claude", False), ("node_modules/x", False)])
def test_claude_dir_must_be_a_scanned_directory_under_dir(rel, ok):
    from hyp import app as app_mod

    assert (app_mod._unscanned_(rel) is None) == ok
    if not ok:
        with pytest.raises(SystemExit):
            app_mod.main(["--think", "--claude-dir", rel])
    with pytest.raises(SystemExit):
        app_mod.main(["--claude-dir", "sessions"])  # with --think only


def test_a_session_is_embedded_whole_and_no_document_by_its_front_matter(tree):
    long = "x " * 6000
    (tree / "fm.md").write_text("---\ntitle: noise\nid: 1234\n---\n\n# Body\n")
    s = claude.Session(str(tree))
    s.turns = [("question", long + "the end of it")]
    url = s.save()
    found = {d.key: d for d in think.documents(str(tree), progress=lambda *a: None)}
    assert found[str(tree / "fm.md")].embed == "fm.md\n\n# Body" , "front matter is not embedded"
    session = found[f"{url}#0"]
    assert session.embed.endswith("the end of it") and s.id not in session.embed and "hyp:" not in session.embed
    assert len(session.text) <= think.TEXT_CHARS, "what the point keeps to show is as any document's"


class CountingEmbedder:
    name = "fake:count"

    def __init__(self):
        self.seen = []

    def prepare(self, progress=print):
        pass

    def __call__(self, texts):
        self.seen += list(texts)
        return np.array([[float(len(t)), 1.0 + t.count("b")] for t in texts], dtype=np.float32)


def test_a_long_text_is_embedded_a_piece_at_a_time_and_a_short_one_as_it_was():
    base = CountingEmbedder()
    emb = think.ChunkedEmbedder(base, chunk=100)
    short = "name.md\n\n" + "a" * 100
    assert np.array_equal(emb([short]), base([short])), "one piece: the base's own vector"
    assert emb.name == base.name, "so a corpus is not embedded again"
    long = "name.md\n\n" + ("a" * 80 + "\n\n") + ("b" * 80 + "\n\n") + "c" * 30
    pieces = emb.pieces(long)
    assert len(pieces) == 3 and all(p.startswith("name.md\n\n") for p in pieces) and pieces[1].endswith("b" * 80)
    base.seen.clear()
    (v,) = emb([long])
    assert base.seen == pieces
    units = [u / np.linalg.norm(u) for u in base(pieces)]
    mean = np.mean(units, axis=0)
    assert np.allclose(v / np.linalg.norm(v), mean / np.linalg.norm(mean), atol=1e-6)


def test_a_refresh_embeds_what_changed_and_nudges_the_layout_from_where_it_was(tmp_path, monkeypatch):
    from hyp import layout
    from hyp.engine import Engine
    from hyp.store import Store

    from test_hyp_engine import EchoSummarizer, quiet

    texts = {f"k{i}": f"text {i}" for i in range(6)}
    source = lambda progress: [think.Doc(key=k, text=t, embed=t, summary=k) for k, t in texts.items()]
    rng = np.random.default_rng(0)
    embedder = type("Random", (), {"name": "fake:rand", "prepare": lambda self, progress=print: None,
                                   "__call__": lambda self, ts: rng.normal(size=(len(ts), 8)).astype(np.float32)})()
    engine = Engine(Store(tmp_path), embedder, EchoSummarizer(), source=source)
    engine.start(quiet)
    before = engine.store.layout.copy()
    seen, real = {}, layout.compute
    monkeypatch.setattr(layout, "compute", lambda e, previous=None, seed=0, links=(): (seen.__setitem__("previous", previous), real(e, previous=previous, seed=seed, links=links))[1])
    assert engine.refresh(quiet) is False and "previous" not in seen, "nothing new: nothing laid out"
    texts["k6"] = "a new one"
    assert engine.refresh(quiet) is True
    assert np.array_equal(seen["previous"], before) and len(engine.store.layout) == 7


def test_a_sessions_usage_adds_up_turn_by_turn_and_is_kept_with_it(cli, tree):
    s = claude.Session(str(tree))
    s.send("one")
    s.send("two")
    assert s.usage == {"tokens_in": 6020, "tokens_out": 600, "cost_usd": 0.5}
    line = s.usage_line()
    assert line == "claude-opus-5-5 · 6.0k in · 600 out · ≈$0.50 at API rates"
    assert re.fullmatch(r"quota \(as of \d\d:\d\d\): 5 h 29% left · 7 d 35% left", s.quota_line())
    again = claude.Session.load(s.save(), str(tree))
    assert again.usage == s.usage and again.model == "claude-opus-5-5"
    again.send("three")
    assert again.usage["tokens_in"] == 9030, "counted on from where it was saved"


def test_the_model_is_switched_from_the_next_turn_on_and_kept_with_the_session(cli, tree):
    s = claude.Session(str(tree))
    s.send("one")
    assert "--model" not in cli.runs()[-1]["argv"], "Claude Code's default, unless one is asked for"
    assert [s.switch() or s.choice for _ in claude.MODELS] == ["opus", "sonnet", "haiku", None]
    s.switch(), s.switch(), s.switch()
    s.send("two")
    argv = cli.runs()[-1]["argv"]
    assert argv[argv.index("--model") + 1] == "haiku" and "--resume" in argv and s.model == "claude-haiku-5-5"
    again = claude.Session.load(s.save(), str(tree))
    assert again.choice == "haiku"


def test_a_click_on_the_model_switches_it_and_the_usage_is_shown(app):
    app.open_claude()
    window = app.center
    app.draw(0)
    assert "in · " in window.sub and "API rates" in window.sub
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.chip.center))
    assert window.session.choice == "opus"


def test_the_quota_says_what_is_left_and_when_it_resets():
    s = claude.Session("/tmp")
    assert s.quota_line() == "quota: known after a turn"
    now = time.mktime((2026, 10, 21, 9, 0, 0, 0, 0, -1))
    s.plan = {"five_hour": {"utilization": 0.04, "resetsAt": now + 3600},
              "seven_day": {"utilization": 0.41, "resetsAt": now + 3 * 86400}}
    assert s.quota_line(now) == "quota: 5 h 96% left (resets 10:00) · 7 d 59% left (resets Sat 09:00)"
    s.overage = True
    assert s.quota_line(now).endswith(" · on overage")


def test_the_account_is_who_claude_code_is_logged_in_as(cli, monkeypatch):
    assert claude.account() == "me@example.com · Example Org · team plan"
    monkeypatch.setenv("FAKE_ACCOUNT", json.dumps({"loggedIn": False}))
    assert claude.account().startswith("not logged in")
    monkeypatch.setenv("FAKE_ACCOUNT", "not json")
    assert claude.account() is None


def test_the_account_is_read_as_a_window_opens_and_after_each_turn(app, cli, monkeypatch):
    reads = []
    monkeypatch.setattr(claude, "account", lambda real=claude.account: reads.append(1) or real())
    app.open_claude()
    window = app.center
    app.draw(0)
    assert window.sub.split("\n")[0].startswith("Claude Code as me@example.com · Example Org · team plan · "), "the account first"
    assert "quota: known after a turn" in window.sub.split("\n")[1]
    _type_(window, "Hello")
    app.drain(0)
    app.draw(0)
    assert re.search(r"quota \(as of \d\d:\d\d\): 5 h 29% left · 7 d 35% left$", window.sub)
    assert window.session.plan_account == window.account and len(reads) == 2, "opened, and after the turn"
    app._close_(window)
    app.open_claude()
    assert app.center.account == window.account and len(reads) == 3, "read again for the next window"


def test_an_account_switched_to_is_shown_and_the_quota_said_to_be_the_old_ones_till_a_turn(app, cli, monkeypatch):
    app.open_claude()
    window = app.center
    _type_(window, "Hello")
    app.drain(0)
    monkeypatch.setenv("FAKE_ACCOUNT", json.dumps({"loggedIn": True, "email": "other@example.com", "orgName": "Other",
                                                   "subscriptionType": "max"}))
    app._close_(window)
    app.open_claude(window.session)  # the same session, the turn's quota with it
    again = app.center
    app.draw(0)
    head, usage = again.sub.split("\n")
    assert head.startswith("Claude Code as other@example.com · Other · max plan"), "the account switched to"
    assert usage.endswith("-- me@example.com's; a turn shows this account's")
    _type_(again, "Again")
    app.drain(0)
    app.draw(0)
    assert again.session.plan_account == again.account and "a turn shows" not in again.sub


def _click_title_(window):
    """A click at the title's end -- where the cursor goes, now that a click places it -- and its release."""
    pos = (window.title_rect.right - 1, window.title_rect.centery)
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pos))


def test_a_sessions_title_is_edited_in_its_window_and_relabels_its_point(app, saved):
    tree, url = saved
    i = next(k for k, p in enumerate(app.snap.points) if p["kind"] == think.TURN)
    app.__click_point__(i, 0.0)
    window = app.center
    app.draw(0)
    assert window.title == "Claude · What is alpha?"
    _click_title_(window)
    assert window.naming.text == "What is alpha?" and window.naming.cursor == len("What is alpha?")
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE, mod=pygame.KMOD_META, unicode=""))
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="Alpha, explained"))
    assert window.text == "", "the title takes what is typed, not the box"
    refreshed = app.refreshed
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"))
    assert window.naming is None and app.refreshed == refreshed + 1, "filed at once"
    fields, body = thinkview.front_matter(open(url).read())
    assert fields["title"] == "Alpha, explained" and body.lstrip().startswith("# Claude · Alpha, explained")
    found = {d.key: d for d in think.documents(str(tree), progress=lambda *a: None)}
    first = found[f"{url}#0"]
    assert first.summary == "Alpha, explained › What is alpha?" and first.extra["updated"] == fields["updated"]


def test_escape_puts_the_title_back_and_keeps_the_window_open(app):
    app.open_claude()
    window = app.center
    app.draw(0)
    _click_title_(window)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text=" and more"))
    assert window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode="")) is None
    assert window.naming is None and window.session._title_ is None and app.center is window


def test_a_title_given_before_any_turn_waits_for_the_first(app, saved):
    tree, _ = saved
    app.open_claude()
    window = app.center
    app.draw(0)
    _click_title_(window)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text=" named"))
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"))
    assert not (tree / "sessions").exists(), "no turn: no file to write"
    _type_(window, "Hello")
    app.drain(0)
    (md,) = os.listdir(tree / "sessions")
    assert thinkview.front_matter((tree / "sessions" / md).read_text())[0]["title"] == "named"


def test_a_sessions_point_is_dated_by_its_last_turn(app, saved):
    _, url = saved
    i = next(k for k, p in enumerate(app.snap.points) if p["kind"] == think.TURN)
    app.snap.points[i]["updated"] = "2026-10-20T08:15:42"
    assert app.__point_datetime__(i) == "2026-10-20 08:15"


def _right_click_empty_disk_(app, kind="claude"):
    """A right click on empty disk -- off any window, off any point -- and *kind* picked from its menu: the box it opens."""
    app.draw(0)
    app.hover = None
    w = app.center
    pos = (w.rect.left - 30, w.rect.centery) if w is not None else app.area().center
    assert app.layer_at(pos) == "disk"
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=pos), 0)
    assert [v for _, v in app.popup.current()] == ["claude", "file", "dir"], \
        "Claude, a new file, or a new directory: a file of this computer's is dropped on the window"
    app.popup.select(kind)
    app.popup = None
    return app.box


def test_a_text_typed_on_empty_disk_is_asked_of_claude_in_a_new_session(app, saved):
    tree, _ = saved
    box = _right_click_empty_disk_(app)
    assert box is not None and "ask Claude" in box.hint
    app.handle(pygame.event.Event(pygame.TEXTINPUT, text="What is in here?"), 0)
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"), 0)
    app.drain(0)
    window = app.center
    assert app.box is None and isinstance(window, claude.ClaudeWindow)
    assert window.session.turns == [("What is in here?", "Reply one.")], "its first turn, not a point of its own"
    first = window.session
    app.__submit_text__("Another thing")
    app.drain(0)
    assert app.center.session is not first and app.center.session.turns[0][0] == "Another thing", "a new session each time"
    assert len(os.listdir(tree / "sessions")) == 2


def test_a_right_click_on_a_document_can_ask_claude_about_it(app, saved):
    from hyp.think import TilePicker

    tree, _ = saved
    i = next(k for k, p in enumerate(app.snap.points) if p["path"].endswith("a.md"))
    app.__context_point__(i, (100, 100))
    picker = app.popup
    assert isinstance(picker, TilePicker)
    app.draw(0)
    picker.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=picker.claude_row().center))
    window = app.center
    assert not picker.open and isinstance(window, claude.ClaudeWindow) and window.text == "About a.md: "
    assert window.session.turns == [], "the question is the user's to finish and send"


def test_a_point_with_no_file_shows_its_text_and_reads_nothing(app, monkeypatch):
    monkeypatch.setattr(think, "load", lambda *a: pytest.fail("no file to load"))
    app.snap.points[0] = {"key": None}
    app.snap.texts[0] = "Yep"
    app.place(0, "center")
    assert isinstance(app.center.doc, thinkview.MarkdownDoc)


def _key_(window, key, mod=0):
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=key, mod=mod, unicode=""))


def test_a_title_is_edited_anywhere_in_it_by_its_cursor(app, monkeypatch):
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_claude()
    window = app.center
    window.session.rename("alpha gamma")
    app.draw(0)
    assert window.title == "Claude · alpha gamma"
    _click_title_(window)
    app.draw(0)
    e = window.naming
    _key_(window, pygame.K_LEFT, pygame.KMOD_ALT)  # a word back: before "gamma"
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="beta "))
    assert e.text == "alpha beta gamma" and e.cursor == len("alpha beta ")
    _key_(window, pygame.K_HOME)
    _key_(window, pygame.K_DELETE)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="A"))
    _key_(window, pygame.K_RIGHT, pygame.KMOD_META)
    assert e.text == "Alpha beta gamma" and e.cursor == len(e.text)
    _key_(window, pygame.K_LEFT)
    _key_(window, pygame.K_BACKSPACE)
    assert e.text == "Alpha beta gama" and e.cursor == len("Alpha beta gam")
    font = window._font_
    x0, lead, first = e._laid_
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x0 + font.size(lead + "Alpha")[0], window.title_rect.centery)))
    assert e.cursor == len("Alpha"), "a click places the cursor"
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"))
    assert window.naming is None and window.session.title() == "Alpha beta gama"


def test_a_new_session_is_titled_from_nothing_not_its_start_time(app):
    app.open_claude()
    window = app.center
    app.draw(0)
    assert window.title.startswith("Claude · 20"), "shown by its start time until it has a title"
    _click_title_(window)
    assert window.naming.text == ""


def test_a_long_title_scrolls_to_keep_the_cursor_in_view():
    from hyp.thinkview import LineEdit

    pygame.font.init()
    font, surf = pygame.font.Font(None, 18), pygame.Surface((400, 40))
    e = LineEdit("word " * 40)
    e.draw(surf, font, 0, 0, 200, (255, 255, 255), prefix="Claude · ")
    x0, lead, first = e._laid_
    assert first > 0 and lead.endswith("…") and font.size(lead + e.text[first:e.cursor])[0] <= 200
    e.cursor = 0
    e.draw(surf, font, 0, 0, 200, (255, 255, 255), prefix="Claude · ")
    assert e._laid_[2] == 0, "back at the start, unscrolled"


def test_a_click_in_the_box_keeps_the_title_and_typing_goes_there(app):
    app.open_claude()
    window = app.center
    window.session.rename("old")
    app.draw(0)
    _click_title_(window)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text=" and new"))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.input.center))
    assert window.naming is None and window.session.title() == "old and new", "kept, not lost"
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="a question"))
    assert window.text == "a question" and window.session.title() == "old and new"


def test_a_click_on_the_disk_keeps_the_title_too(app):
    app.open_claude()
    window = app.center
    window.session.rename("old")
    app.draw(0)
    _click_title_(window)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="er"))
    off = (window.rect.left - 5, window.rect.centery)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=off), 0)
    assert window.naming is None and window.session.title() == "older"


def test_one_click_closes_a_window_after_a_press_whose_release_never_came(app):
    i = next(k for k, p in enumerate(app.snap.points) if p["path"].endswith("a.md"))
    app.place(i, "center")
    app.draw(0)
    window = app.center
    app.press = (5, 5)  # the disk's: let go outside the window, its release never came
    app.capture = window
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.close.center), 0)
    assert app.center is None, "the first click, not the second"


def test_the_activating_click_is_passed_through_on_macos(app):
    assert os.environ.get("SDL_MOUSE_FOCUS_CLICKTHROUGH") == "1"


@pytest.fixture
def typing(monkeypatch):
    """Whether pygame's text input is on, as the app last switched it: its start and stop recorded."""
    state = NS(on=False)
    monkeypatch.setattr(pygame.key, "start_text_input", lambda: setattr(state, "on", True))
    monkeypatch.setattr(pygame.key, "stop_text_input", lambda: setattr(state, "on", False))
    return state


def test_typing_reaches_a_session_that_replaced_another_its_title_then_its_box(app, typing):
    app._typing_ = False
    app.open_claude()
    app._sync_text_input_()
    assert typing.on, "a session's window is typed into"
    first = app.center
    _right_click_empty_disk_(app)
    app.handle(pygame.event.Event(pygame.TEXTINPUT, text="first question"), 0)
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"), 0)
    app.drain(0)
    app._sync_text_input_()
    window = app.center
    assert app.box is None and window is not first and window.session.turns, "a new session, in place of the first"
    assert typing.on, "still on: the old window closing and the box closing no longer turn it off"
    app.draw(0)
    _click_title_(window)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="Named"))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.input.center))
    app._sync_text_input_()
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="next"))
    assert typing.on and window.text == "next" and window.session.title().endswith("Named")
    app._close_(window)
    app._sync_text_input_()
    assert not typing.on, "nothing typed into: off"


def test_a_title_is_selected_by_drag_shift_and_double_click_and_the_selection_replaced(app, monkeypatch):
    from hyp import app as app_mod

    copied = []
    monkeypatch.setattr(app_mod, "_copy_", lambda text: copied.append(text) or True)
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_claude()
    window = app.center
    window.session.rename("alpha beta gamma")
    app.draw(0)
    _click_title_(window)
    app.draw(0)
    e, font = window.naming, window._font_
    x0, lead, first = e._laid_
    at = lambda i: (x0 + font.size(lead + e.text[first:i])[0], window.title_rect.centery)
    # a drag over "beta", then typed over
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=at(6)))
    window.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=at(10), rel=(1, 0), buttons=(1, 0, 0)))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=at(10)))
    assert e.selection() == (6, 10)
    app.draw(0)  # the selection drawn, highlighted
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="BETA"))
    assert e.text == "alpha BETA gamma" and e.selection() is None
    # Shift+Left twice, then Backspace
    for _ in range(2):
        _key_(window, pygame.K_LEFT, pygame.KMOD_SHIFT)
    assert e.selection() == (8, 10)
    _key_(window, pygame.K_BACKSPACE)
    assert e.text == "alpha BE gamma" and e.cursor == 8
    # a double click selects a word; Cmd+X cuts it
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=at(12)))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=at(12)))
    assert e.selection() == (9, 14)
    _key_(window, pygame.K_x, pygame.KMOD_META)
    assert copied == ["gamma"] and e.text == "alpha BE "
    # Cmd+A, Cmd+C; Left collapses to the start
    _key_(window, pygame.K_a, pygame.KMOD_META)
    _key_(window, pygame.K_c, pygame.KMOD_META)
    assert copied[-1] == "alpha BE " and e.selection() == (0, 9)
    _key_(window, pygame.K_LEFT)
    assert e.selection() is None and e.cursor == 0


def test_a_first_click_on_the_title_places_the_cursor_where_it_lands(app):
    app.open_claude()
    window = app.center
    window.session.rename("alpha beta")
    app.draw(0)
    font = window._font_
    x = window.title_rect.x + font.size("Claude · alph")[0]
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, window.title_rect.centery)))
    assert window.naming.cursor == 4


def test_a_layouts_text_reads_back_as_written():
    from hyp.thinkview import MarkdownDoc

    pygame.font.init()
    doc = MarkdownDoc("# Title\n\nA paragraph long enough to wrap onto a second line here.\n\n```\nx = 1\ny = 2\n```\n")
    laid = doc.layout(220, 1.0)
    runs = laid.runs
    assert len({r.y for r in runs if r.block == 1}) > 1, "the paragraph wrapped"
    text = laid.text_between((0, 0), (len(runs) - 1, len(runs[-1].text)))
    assert text == "Title\n\nA paragraph long enough to wrap onto a second line here.\n\nx = 1\ny = 2"


def test_the_transcript_is_selected_by_a_drag_copied_and_pasted_into_the_box(app, monkeypatch):
    from hyp import app as app_mod

    clipboard = []
    monkeypatch.setattr(app_mod, "_copy_", lambda text: clipboard.append(text) or True)
    monkeypatch.setattr(pygame.scrap, "get_text", lambda: clipboard[-1] if clipboard else "")
    app.open_claude()
    window = app.center
    _type_(window, "Hello")
    app.drain(0)
    app.draw(0)
    laid = window._laid_
    k = next(i for i, r in enumerate(laid.runs) if "Reply one." in r.text)
    r = laid.runs[k]
    ox, oy = window.body.x - window.sx, window.body.y - window.sy
    at = lambda c: (ox + r.x + r.font.size(r.text[:c])[0], oy + r.y + r.h // 2)
    start = r.text.index("Reply one.")
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=at(start)))
    window.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=at(start + len("Reply one")), rel=(1, 0), buttons=(1, 0, 0)))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=at(start + len("Reply one"))))
    assert window.selection_text() == "Reply one" and window.press is None, "selected, not panned"
    app.draw(0)  # highlighted
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c, mod=pygame.KMOD_META, unicode=""))
    assert clipboard == ["Reply one"]
    monkeypatch.setattr(pygame.key, "get_mods", lambda: pygame.KMOD_META)
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v, mod=pygame.KMOD_META, unicode=""))
    assert window.text == "Reply one", "fed back to Claude, in the box"


def test_a_drag_off_the_text_still_pans(app):
    i = next(k for k, p in enumerate(app.snap.points) if p["path"].endswith("a.md"))
    app.place(i, "center")
    window = app.center
    window.set_doc(thinkview.MarkdownDoc("# Alpha\n"))
    app.draw(0)
    empty = (window.body.right - 20, window.body.bottom - 20)
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=empty))
    assert window.press is not None and not window.selecting


def test_a_turn_is_embedded_by_what_was_asked_and_answered_not_its_file_title_or_markup(saved):
    tree, url = saved
    d = {d.key: d for d in think.documents(str(tree), progress=lambda *a: None)}[f"{url}#0"]
    assert d.embed == "What is alpha?\n\nAn answer.", "the question first: what each piece is embedded under"


def test_said_leaves_out_the_markup_and_keeps_what_was_said():
    body = "# Claude · Topic\n\n## You\n\nA question?\n\n## Claude\n\nAn answer, with a ## heading of its own.\n\n## Claude's view\n"
    assert claude.said(body) == "A question?\n\nAn answer, with a ## heading of its own.\n\n## Claude's view"


def test_reembed_embeds_all_afresh_and_drops_what_the_source_no_longer_gives(tmp_path):
    from hyp.engine import Engine
    from hyp.store import Store

    from test_hyp_engine import EchoSummarizer

    texts = {f"k{i}": f"text {i}" for i in range(6)}
    source = lambda progress: [think.Doc(key=k, text=t, embed=t, summary=k) for k, t in texts.items()]
    calls = []
    rng = np.random.default_rng(0)

    def embed(ts):
        calls.append(list(ts))
        return rng.normal(size=(len(ts), 8)).astype(np.float32)

    embedder = type("Random", (), {"name": "fake:rand", "prepare": lambda self, progress=print: None,
                                   "__call__": lambda self, ts: embed(ts)})()
    engine = Engine(Store(tmp_path), embedder, EchoSummarizer(), source=source)
    engine.start(lambda *a, **k: None)
    engine.store.add(["Yep"], ["Yep"], np.ones((1, 8), dtype=np.float32))  # a typed text: no file, no key
    engine.store.notes = {"n": {"line": "kept"}}
    before = engine.store.embeddings.copy()
    calls.clear()
    engine.reembed(lambda *a, **k: None)
    s = engine.store
    assert [p["key"] for p in s.points] == list(texts) and len(s.embeddings) == 6, "the typed text is gone"
    assert sorted(t for c in calls for t in c) == sorted(texts.values()), "every entry embedded again, not only the changed"
    assert not np.allclose(s.embeddings, before[:6]) and len(s.layout) == 6 and s.notes == {"n": {"line": "kept"}}
    again = Store(tmp_path)
    again.load()
    assert len(again.points) == 6, "saved"


def test_there_is_no_claude_button_a_right_click_opens_a_session(app):
    assert not any(getattr(c, "label", "") == "Claude" for c in app.controls)
    assert app.reembed_button.label == "re-embed"


def test_a_few_points_are_placed_by_their_distances_not_on_a_ring():
    from hyp import layout

    near = np.array([1.0, 0.1, 0.0])
    e = np.stack([near, near + [0.0, 0.15, 0.0], [0.0, 0.2, 1.0]])  # two close, one apart
    w = layout.compute(e)
    d = lambda a, b: abs(w[a] - w[b])
    assert d(0, 1) < 0.5 * min(d(0, 2), d(1, 2)), "the two that mean alike, together"
    assert max(abs(w)) == pytest.approx(layout.FEW_RADIUS)
    again = layout.compute(e, previous=w * np.exp(1j))
    assert np.allclose(again, w * np.exp(1j)), "relaid, it keeps its turn"


def _press_(window, pos, kind=pygame.MOUSEBUTTONDOWN):
    window.handle(pygame.event.Event(kind, button=1, pos=pos) if kind != pygame.MOUSEMOTION
                  else pygame.event.Event(kind, pos=pos, rel=(1, 0), buttons=(1, 0, 0)))


def test_the_box_selects_by_the_mouse_and_undoes(app, monkeypatch):
    from hyp import app as app_mod

    clipboard = []
    monkeypatch.setattr(app_mod, "_copy_", lambda text: clipboard.append(text) or True)
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_claude()
    window = app.center
    for word in ("alpha ", "beta ", "gamma"):
        window.handle(pygame.event.Event(pygame.TEXTINPUT, text=word))
    app.draw(0)
    e = window.edit
    x, y, lh, first, font = e._laid_
    at = lambda i: (x + font.size(e.text[:i])[0], y + lh // 2)
    _press_(window, at(6))
    _press_(window, at(10), pygame.MOUSEMOTION)
    _press_(window, at(10), pygame.MOUSEBUTTONUP)
    assert e.selection() == (6, 10) and window.press is None, "selected in the box, not the transcript panned"
    _key_(window, pygame.K_c, pygame.KMOD_META)
    assert clipboard == ["beta"], "the box's selection, not the transcript's"
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="BETA"))
    assert window.text == "alpha BETA gamma"
    _key_(window, pygame.K_z, pygame.KMOD_CTRL)
    assert window.text == "alpha beta gamma" and e.selection() is None, "Ctrl+Z: the replacement undone"
    _key_(window, pygame.K_z, pygame.KMOD_META)
    assert window.text == "", "Cmd+Z: the typing undone, one run at a time"
    _key_(window, pygame.K_z, pygame.KMOD_META | pygame.KMOD_SHIFT)
    _key_(window, pygame.K_y, pygame.KMOD_CTRL)
    assert window.text == "alpha BETA gamma", "redone, both"


def test_the_box_takes_lines_and_moves_between_them(app, monkeypatch):
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_claude()
    window = app.center
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="first"))
    _key_(window, pygame.K_RETURN, pygame.KMOD_SHIFT)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="second"))
    app.draw(0)
    e = window.edit
    assert window.text == "first\nsecond" and window.session.turns == [], "Shift+Enter: a new line, nothing sent"
    _key_(window, pygame.K_UP)
    assert e.cursor == len("first"), "up a line, as far along as it will go"
    _key_(window, pygame.K_DOWN, pygame.KMOD_SHIFT | pygame.KMOD_META)
    assert e.selection() == (len("first"), len("first\nsecond")), "Cmd+Shift+Down: selected to the end"
    monkeypatch.setattr(pygame.scrap, "get_text", lambda: "pasted\r\nlines")
    _key_(window, pygame.K_v, pygame.KMOD_META)
    assert window.text == "firstpasted\nlines", "pasted over the selection, its lines kept"
    _key_(window, pygame.K_RETURN)
    app.drain(0)
    assert window.session.turns[0][0] == "firstpasted\nlines" and window.text == ""


def test_a_long_line_wraps_in_the_box_and_a_click_lands_on_its_row(app, monkeypatch):
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_claude()
    window = app.center
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="word " * 60))
    app.draw(0)
    e = window.edit
    x, y, lh, first, font = e._laid_
    rows = e._rows_
    assert len(rows) > 2 and all(font.size(window.text[a:b].rstrip())[0] <= window.input.width for a, b in rows)
    r = first + 1
    _press_(window, (x + 1, y + lh + lh // 2))
    assert e.cursor == rows[r][0], "a click at the second row shown: its start"


def test_the_title_undoes_too(app, monkeypatch):
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_claude()
    window = app.center
    window.session.rename("old")
    app.draw(0)
    _click_title_(window)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text=" and new"))
    _key_(window, pygame.K_z, pygame.KMOD_META)
    assert window.naming.text == "old"


def test_symbols_a_font_lacks_are_drawn_from_a_fallback_not_as_boxes():
    from hyp import fonts

    pygame.font.init()
    f = fonts.Font("helveticaneue,helvetica,arial", 15)
    text = "⊙: ∧-like intro, ∨-like elim (Díaz-Caro–Dowek)"
    runs = f._runs_(text)
    drawn_by = {ch: font for font, piece in runs for ch in piece}
    for ch in "⊙∧∨":
        assert fonts._drawn_(drawn_by[ch], ch) != fonts._drawn_(drawn_by[ch], fonts.NO_GLYPH), f"{ch} drawn, not boxed"
    assert drawn_by["D"] is f.font and drawn_by["í"] is f.font, "what the font has, it draws itself"
    img = f.render(text, True, (255, 255, 255))
    assert img.get_size()[0] == f.size(text)[0], "measured as drawn: the cursor and selections land on it"
    assert f.render("plain", True, (255, 255, 255)).get_size() == f.font.render("plain", True, (255, 255, 255)).get_size()


def test_cmd_plus_and_minus_zoom_a_sessions_transcript_not_type_into_its_box(app):
    app.open_claude()
    window = app.center
    z = window.zoom
    _key_(window, pygame.K_EQUALS, pygame.KMOD_META)
    assert window.zoom > z and window.text == ""
    _key_(window, pygame.K_MINUS, pygame.KMOD_META)
    _key_(window, pygame.K_MINUS, pygame.KMOD_META)
    assert window.zoom < z
    _key_(window, pygame.K_0, pygame.KMOD_META)
    assert window.zoom == 1.0


def _right_click_title_(app, window):
    app.draw(0)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(window.rect.centerx, window.rect.y + 12)), 0)
    return app.popup


def test_a_right_click_on_a_title_bar_moves_the_window_and_the_center_expands_it(app):
    from hyp.think import TilePicker

    app.open_claude()
    window = app.center
    picker = _right_click_title_(app, window)
    assert isinstance(picker, TilePicker) and picker.on_claude is None
    picker.on_select("right half")
    app.popup = None
    assert app.center is None and app.tiles == {"right half": window}
    app._sync_text_input_()
    app.draw(0)
    assert window.rect.left >= app.area().centerx - 10, "drawn in the right half"
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="still typed into"))
    assert window.text == "still typed into" and app.__wants_text__()
    app.open_claude()
    assert app.tiles == {"right half": window} and app.focus is window, "the one open, where it is: not another"
    _right_click_title_(app, window).on_select("center")
    app.popup = None
    app.draw(0)
    assert app.center is window and window.rect.size == app.area().size, "expanded: the whole area"


def test_a_documents_window_moves_too_and_what_it_covers_closes(app):
    i = next(k for k, p in enumerate(app.snap.points) if p["path"].endswith("a.md"))
    app.place(i, "top left")
    doc = app.tiles["top left"]
    app.place(i, "bottom right")
    other = app.tiles["bottom right"]
    _right_click_title_(app, doc).on_select("bottom half")
    app.popup = None
    assert app.tiles == {"bottom half": doc} and other not in app.windows()


def test_a_right_click_in_a_windows_body_is_no_title_bars(app):
    app.open_claude()
    window = app.center
    app.draw(0)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=window.body.center), 0)
    assert app.popup is None


def test_markdown_from_empty_disk_opens_in_the_middle_to_go_on_writing_and_is_saved(app, saved):
    from hyp import notes

    tree, _ = saved
    box = _right_click_empty_disk_(app, "file")
    assert "markdown" in box.hint
    app.handle(pygame.event.Event(pygame.TEXTINPUT, text="My notes: on QBism"), 0)
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"), 0)
    window = app.center
    assert app.box is None and isinstance(window, notes.NoteWindow)
    md = tree / "my-notes-on-qbism.md"
    assert md.read_text() == "My notes: on QBism\n" and app.refreshed == 1, "saved at once, and embedded"
    app._sync_text_input_()
    assert app.__wants_text__()
    app.draw(0)
    a, r = app.area(), window.rect
    assert r.center == a.center and r.width * r.height == pytest.approx(a.width * a.height / 3, rel=0.02), "a Claude session's size"
    for ev in (pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"),
               pygame.event.Event(pygame.TEXTINPUT, text="A second line.")):
        window.handle(ev)
    assert window.edit.text == "My notes: on QBism\n\nA second line.", "Enter: a new line, nothing submitted"
    app.draw(0)
    assert "unsaved" in window.sub
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=pygame.KMOD_META, unicode=""))
    assert md.read_text() == "My notes: on QBism\n\nA second line." and app.refreshed == 2
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text=" More."))
    app._close_(window)
    assert md.read_text().endswith("A second line. More."), "closed: what was unsaved, saved"
    app.open_note("My notes: on QBism\n")
    assert (tree / "my-notes-on-qbism-2.md").exists(), "a name taken: not written over"


def test_a_markdown_being_written_expands_from_its_title_bar(app):
    app.open_note("Draft\n")
    window = app.center
    _right_click_title_(app, window).on_select("center")
    app.popup = None
    app.draw(0)
    assert app.center is window and window.rect.size == app.area().size


def test_a_notes_name_is_its_first_line(tmp_path):
    from hyp import notes

    assert notes._stem_("# QM: TT -- Formalisation (draft)\nbody") == "qm-tt-formalisation-draft"
    assert notes._stem_("   \n") == "note"
    n = notes.Note(str(tmp_path), "")
    assert n.save().endswith("/note.md") and not n.dirty()


def test_a_markdowns_title_is_its_files_name_edited_in_place_and_kept_renames_it(app, saved, monkeypatch):
    tree, _ = saved
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_note("Draft notes\n")
    window = app.center
    old = tree / "draft-notes.md"
    assert old.exists()
    app.draw(0)
    assert window.title == "Markdown · draft-notes.md"
    _click_title_(window)
    assert window.naming.text == "draft-notes"
    _key_(window, pygame.K_a, pygame.KMOD_META)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="wrong"))
    _key_(window, pygame.K_z, pygame.KMOD_META)
    assert window.naming.text == "draft-notes", "undone"
    _key_(window, pygame.K_a, pygame.KMOD_META)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="draft-QBism"))
    refreshed = app.refreshed
    _key_(window, pygame.K_RETURN)
    assert window.naming is None and not old.exists() and (tree / "draft-QBism.md").read_text() == "Draft notes\n"
    assert app.refreshed == refreshed + 1, "filed under its new name"
    (tree / "taken.md").write_text("someone else's")
    app.draw(0)
    _click_title_(window)
    _key_(window, pygame.K_a, pygame.KMOD_META)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="taken"))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.body.center))  # a click off it keeps it
    assert (tree / "taken.md").read_text() == "someone else's" and "taken" in window.problem
    assert (tree / "draft-QBism.md").exists(), "refused: not written over, not moved"


def test_a_markdown_named_before_its_first_save_takes_the_name(tmp_path):
    from hyp import notes

    n = notes.Note(str(tmp_path), "First line\n")
    assert n.rename("chosen") and n.name() == "chosen.md"
    assert n.save().endswith("/chosen.md")


def test_a_markdowns_text_selects_undoes_and_copies_as_the_claude_box_does(app, monkeypatch):
    from hyp import app as app_mod

    clipboard = []
    monkeypatch.setattr(app_mod, "_copy_", lambda text: clipboard.append(text) or True)
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_note("alpha beta gamma\n")
    window = app.center
    app.draw(0)
    e = window.edit
    x, y, lh, first, font = e._laid_
    at = lambda i: (x + font.size(e.text[:i])[0], y + lh // 2)
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=at(6)))
    window.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=at(10), rel=(1, 0), buttons=(1, 0, 0)))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=at(10)))
    _key_(window, pygame.K_c, pygame.KMOD_META)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="BETA"))
    assert clipboard == ["beta"] and e.text == "alpha BETA gamma\n"
    _key_(window, pygame.K_z, pygame.KMOD_CTRL)
    assert e.text == "alpha beta gamma\n"


def test_the_preview_splits_the_window_renders_as_written_and_its_bar_moves(app, monkeypatch):
    monkeypatch.setattr(pygame.key, "get_mods", lambda: 0)
    app.open_note("# Heading\n\nSome *text*.\n")
    window = app.center
    app.draw(0)
    assert window.preview_rect.height == 0 and window.text_rect == window.body
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.preview_button.center))
    app.draw(0)
    p, t = window.preview_rect, window.text_rect
    assert window.previewed and p.bottom < t.top and p.height == pytest.approx(t.height, abs=8), "split in half"
    doc = window._preview_[1]
    assert [r.text for r in doc.layout(p.width - 10, 1.0).runs][:1] == ["Heading"], "rendered: the heading a heading"
    window.edit.cursor = len(window.edit.text)
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="More."))
    app.draw(0)
    assert window._preview_[1] is not doc and "More." in window._preview_[0], "as it is written"
    bar = window._bar_()
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=bar.center))
    window.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=(bar.centerx, window.body.y + window.body.height // 4), rel=(0, -1), buttons=(1, 0, 0)))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=bar.center))
    app.draw(0)
    assert window.split == pytest.approx(0.25, abs=0.02) and window.preview_rect.height < window.text_rect.height
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: window.preview_rect.center)
    window.handle(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-1, precise_y=-1.0))
    assert window.edit.top == 0, "the wheel over the preview scrolls the preview, not the text"
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.preview_button.center))
    assert not window.previewed


def test_the_preview_renders_mermaid(app, monkeypatch):
    from hyp import thinkview

    asked = []
    monkeypatch.setattr(thinkview.Mermaid, "state", lambda self, source: asked.append(source) or "pending")
    app.open_note("A diagram:\n\n```mermaid\ngraph TD; A-->B\n```\n")
    window = app.center
    window.toggle_preview()
    app.draw(0)
    assert "graph TD; A-->B" in asked and window.animating(), "drawn again till the diagram is in"


def _until_(cond, timeout=10):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.05)
    return cond()


PHONE = json.dumps([["And on the phone?", "Answered there."]])


def test_a_handoff_runs_the_session_with_remote_control_reads_its_url_and_the_phones_turns_come_back(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_PHONE", PHONE)
    s = claude.Session(str(tree))
    s.send("Here first")
    h = claude.Handoff(s)
    h.start()
    assert _until_(lambda: h.url is not None), h.problem
    assert h.url == "https://claude.ai/code/session_01FAKEurl" and h.problem is None
    runs = cli.runs()
    argv = next(r["argv"] for r in runs if "argv" in r and r["argv"][:2] == ["--resume", s.id] and "-p" not in r["argv"])
    assert "--remote-control" not in argv, "resumed, interactive: Remote Control asked for at its prompt, not with it"
    assert "--fork-session" not in argv, "resumed as itself: the phone is given its history"
    assert {"typed": "/remote-control hyp · Here first"} in runs, "so the phone is given the conversation, history and all"
    qr = h.qr()
    assert len(qr) == len(qr[0]) > 20 and any(any(row) for row in qr)
    h.stop()
    assert not h.alive()
    assert s.take_back(h.started) == 1, "one turn there: its note left out"
    assert s.turns[-1] == ("And on the phone?", "Answered there.") and s.model == "claude-sonnet-5-5"


def test_what_claude_code_asks_only_once_is_said_not_answered(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_FIRST_RUN", "1")
    s = claude.Session(str(tree))
    s.send("Here first")
    h = claude.Handoff(s)
    h.start()
    assert _until_(lambda: h.problem is not None)
    assert "run `claude --remote-control` once in a terminal" in h.problem and h.url is None and not h.alive()


def test_the_remote_button_saves_hands_off_shows_the_qr_and_take_back_writes_the_phones_turns_into_the_md(app, saved, monkeypatch):
    _, url = saved
    monkeypatch.setenv("FAKE_PHONE", PHONE)
    i = next(k for k, p in enumerate(app.snap.points) if p["kind"] == think.TURN)
    app.__click_point__(i, 0.0)
    window = app.center
    _type_(window, "One more here")
    app.drain(0)
    window.session.turns.append(("typed, not yet saved", "nor this"))  # unsaved, as the button is clicked
    app.draw(0)
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.remote_button.center))
    assert "typed, not yet saved" in open(url).read(), "saved before it goes"
    assert _until_(lambda: window.handoff.url is not None)
    app.draw(0)  # the QR code over the transcript
    assert any("on me@example.com's claude.ai" in line for line in window.handoff_lines), "whose account it is on"
    window.handle(pygame.event.Event(pygame.TEXTINPUT, text="not now"))
    _key_(window, pygame.K_RETURN)
    assert "on the phone" in window.note and window.session.turns[-1][0] != "not now"
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.remote_button.center))
    assert window.handoff is None and "1 turn from the phone" in window.note
    assert "And on the phone?" in open(url).read() and "Answered there." in open(url).read(), "the .md brought up to date"


def test_a_session_closed_goes_to_the_phone_and_reopened_comes_back(app, saved, monkeypatch):
    _, url = saved
    monkeypatch.setenv("FAKE_PHONE", PHONE)
    app.settings["sessions on remote"] = True
    i = next(k for k, p in enumerate(app.snap.points) if p["kind"] == think.TURN)
    app.__click_point__(i, 0.0)
    window = app.center
    _type_(window, "Last word here")
    app.drain(0)
    app._close_(window)
    handoff = app.handoffs[window.session.id]
    assert "Last word here" in open(url).read(), "saved before it went"
    assert _until_(lambda: handoff.url is not None) and "on the phone" in app.status
    app.snap = _snap_of_(saved[0])  # the disk brought up to date: the turn typed, a point of its own
    app.__click_point__(_turn_(app, url, 1), 0.0)  # the conversation's last turn: the conversation, to go on with
    again = app.center
    assert again.handoff is None and window.session.id not in app.handoffs and not handoff.alive()
    assert again.session.turns[-1] == ("And on the phone?", "Answered there.")
    assert "Answered there." in open(url).read()


def test_a_session_with_no_turn_is_closed_not_handed_off(app):
    app.settings["sessions on remote"] = True
    app.open_claude()
    app._close_(app.center)
    assert app.handoffs == {}


def test_reopened_what_was_said_elsewhere_since_its_save_comes_in_without_a_handoff(app, saved, tmp_path):
    _, url = saved
    sid = thinkview.front_matter(open(url).read())[0]["session"]
    home = tmp_path / "claude-config" / "projects" / "here"
    home.mkdir(parents=True)
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 5))  # after the save
    old = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
    (home / f"{sid}.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"type": "user", "timestamp": old, "message": {"role": "user", "content": "What is alpha?"}},
        {"type": "user", "timestamp": at, "message": {"role": "user", "content": "From a terminal, later"}},
        {"type": "assistant", "timestamp": at, "message": {"role": "assistant", "content": [{"type": "text", "text": "Noted."}]}},
    ]) + "\n")
    i = next(k for k, p in enumerate(app.snap.points) if p["kind"] == think.TURN)
    app.__click_point__(i, 0.0)
    window = app.center
    assert window.session.turns == [("From a terminal, later", "Noted.")], "only what is newer than the save"
    assert "From a terminal, later" in open(url).read()


def test_a_conversation_begun_under_the_default_login_is_carried_over_to_hyps_own(tmp_path, monkeypatch):
    default, own = tmp_path / "default", tmp_path / "own"
    (default / "projects" / "here").mkdir(parents=True)
    (default / "projects" / "here" / "abc.jsonl").write_text('{"type": "user"}\n')
    monkeypatch.setattr(claude, "DEFAULT_CONFIG", str(default))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(own))
    assert claude.carry_over("abc") and (own / "projects" / "here" / "abc.jsonl").exists()
    assert not claude.carry_over("abc"), "there already: not again"
    assert "CLAUDE_CONFIG_DIR=" + str(own) in claude.login_hint()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(default))
    assert not claude.carry_over("abc") and claude.login_hint() == "run `claude auth login` in a terminal"


def test_an_api_billing_login_is_said_to_need_a_claude_ai_one(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_API_BILLING", "1")
    s = claude.Session(str(tree))
    s.send("Here first")
    h = claude.Handoff(s)
    h.start()
    assert _until_(lambda: h.problem is not None)
    assert "API usage billing" in h.problem and "claude auth login" in h.problem and not h.alive()


def test_a_handoff_that_never_connects_is_given_up_saying_what_the_screen_said(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_SILENT", "1")
    monkeypatch.setattr(claude.Handoff, "CONNECT_S", 1)
    s = claude.Session(str(tree))
    s.send("Here first")
    h = claude.Handoff(s)
    h.start()
    assert _until_(lambda: h.problem is not None)
    assert "did not connect in 1 s" in h.problem and "saying nothing of Remote Control" in h.problem and not h.alive()


def test_claude_login_logs_in_hyps_own_claude_code_with_a_claude_ai_account(cli, tmp_path, monkeypatch, capsys):
    from hyp import app as app_mod

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "")  # what main sets, put back after
    monkeypatch.delenv("HYP_CLAUDE_CONFIG_DIR", raising=False)
    notes = tmp_path / "notes"
    notes.mkdir()
    detached = []
    monkeypatch.setattr(app_mod, "_detach_", lambda argv: detached.append(argv) or 0)
    monkeypatch.setattr(app_mod.sys.stdout, "isatty", lambda: True)
    with pytest.raises(SystemExit) as done:
        app_mod.main(["--think", "--dir", str(notes), "--claude-login", "me@example.com"])
    assert done.value.code == 0
    assert detached == [["--think", "--dir", str(notes)]], "logged in, it goes on to open --think, and logs in no second time"
    (login,) = [r for r in cli.runs() if r["argv"][:2] == ["auth", "login"]]
    assert login["argv"] == ["auth", "login", "--claudeai", "--email", "me@example.com"], "a claude.ai account, never the Console's"
    assert login["config"] == str(notes / ".claude") and login["cwd"] == os.path.realpath(notes)
    assert "me@example.com · Example Org · team plan" in capsys.readouterr().out, "the login said, as it now is"
    assert app_mod._without_login_(["--claude-login", "--think"], "") == ["--think"]
    assert app_mod._without_login_(["--think", "--claude-login=a@b.c"], "a@b.c") == ["--think"]
    with pytest.raises(SystemExit) as done:
        app_mod.main(["--claude-login"])
    assert done.value.code == 2, "nothing to log in: no --think, no --claude-config-dir"


def test_remote_controls_consent_where_asked_is_accepted_as_what_was_asked_for(cli, tree, monkeypatch):
    monkeypatch.setenv("FAKE_CONSENT", "1")
    s = claude.Session(str(tree))
    s.send("Here first")
    h = claude.Handoff(s)
    h.start()
    assert _until_(lambda: h.url is not None), h.problem
    assert {"consent": True} in cli.runs() and h.problem is None
    h.stop()


def test_a_conversation_handed_off_before_goes_as_a_fresh_copy_so_the_phone_has_all_of_it(app, saved, tmp_path):
    _, url = saved
    sid = thinkview.front_matter(open(url).read())[0]["session"]
    home = tmp_path / "claude-config" / "projects" / "here"
    home.mkdir(parents=True, exist_ok=True)
    old = home / f"{sid}.jsonl"
    old.write_text("\n".join(json.dumps(e) for e in [
        {"type": "user", "sessionId": sid, "message": {"role": "user", "content": "What is alpha?"}},
        {"type": "bridge-session", "sessionId": sid, "bridgeSessionId": "cse_01OLD"},
        {"type": "system", "subtype": "bridge_status", "sessionId": sid, "url": "https://claude.ai/code/session_01OLD"},
        {"type": "history-suppression", "sessionId": sid, "cause": "restored_owner_mismatch"},
    ]) + "\n")
    i = next(k for k, p in enumerate(app.snap.points) if p["kind"] == think.TURN)
    app.__click_point__(i, 0.0)
    window = app.center
    app.draw(0)
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.remote_button.center))
    copy = window.session.id
    assert copy != sid and not old.exists(), "a fresh copy, the old one gone: one copy still"
    text = (home / f"{copy}.jsonl").read_text()
    assert "What is alpha?" in text and "01OLD" not in text and sid not in text, "all of it, its own, no claude.ai session"
    assert "history-suppression" not in text, "its history not kept from the phone"
    assert thinkview.front_matter(open(url).read())[0]["session"] == copy, "the markdown follows it"
    assert _until_(lambda: window.handoff.url is not None)
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window.remote_button.center))


def test_a_conversation_never_handed_off_goes_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    (tmp_path / "projects" / "here").mkdir(parents=True)
    (tmp_path / "projects" / "here" / "abc.jsonl").write_text(json.dumps({"type": "user", "sessionId": "abc"}) + "\n")
    assert claude.fresh_copy("abc") is None and (tmp_path / "projects" / "here" / "abc.jsonl").exists()


def test_a_handoffs_qr_code_is_drawn_as_its_url_comes_not_at_the_next_event(app):
    app.open_claude()
    window = app.center
    window.handoff = NS(url=None, problem=None, qr=lambda: None)
    app.draw(0)
    assert window.animating(), "waiting: drawn again"
    window.handoff.url = "https://claude.ai/code/session_01X"  # come on its thread, between frames
    window.handoff.qr = lambda: [[1, 0], [0, 1]]
    assert window.animating(), "come, and not yet shown: drawn again, with no event to ask for it"
    app.draw(0)
    assert not window.animating(), "shown: nothing more to draw"


def test_a_conversation_run_under_another_organization_goes_as_a_copy_under_this_one(cli, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    home = tmp_path / "projects" / "here"
    home.mkdir(parents=True)
    rows = [{"type": "user", "uuid": "u1", "sessionId": "abc", "message": {"role": "user", "content": "Begun at work"}},
            {"type": "attachment", "uuid": "a1", "parentUuid": "u1", "sessionId": "abc",
             "attachment": {"type": "credential_org", "organizationUuid": "org-before"}},
            {"type": "assistant", "uuid": "r1", "parentUuid": "a1", "sessionId": "abc", "message": {"content": [{"type": "text", "text": "ok"}]}}]
    (home / "abc.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    copy = claude.fresh_copy("abc")
    out = [json.loads(line) for line in (home / f"{copy}.jsonl").read_text().splitlines()]
    assert [r["uuid"] for r in out] == ["u1", "a1", "r1"], "every record kept: none of them the claude.ai session's"
    assert out[1]["attachment"]["organizationUuid"] == "org-now" and all(r["sessionId"] == copy for r in out)
    assert claude.fresh_copy(copy) is None, "under this organization already, never handed off: as it is"


def _chain_(rows):
    """The uuids read back from the newest record, as Claude Code reads a conversation."""
    by = {r["uuid"]: r for r in rows if r.get("uuid")}
    r, out = [r for r in rows if r.get("uuid")][-1], []
    while r is not None:
        out.append(r["uuid"])
        r = by.get(r.get("parentUuid"))
    return out[::-1]


def test_a_copy_keeps_the_conversations_chain_whole_where_records_are_left_out(cli, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    home = tmp_path / "projects" / "here"
    home.mkdir(parents=True)
    rows = [{"type": "user", "uuid": "u1", "parentUuid": None, "sessionId": "abc", "message": {"role": "user", "content": "first"}},
            {"type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": "abc", "message": {"content": []}},
            {"type": "system", "subtype": "bridge_status", "uuid": "b1", "parentUuid": "a1", "sessionId": "abc", "url": "x"},
            {"type": "user", "uuid": "u2", "parentUuid": "b1", "sessionId": "abc", "message": {"role": "user", "content": "second"}},
            {"type": "assistant", "uuid": "a2", "parentUuid": "u2", "sessionId": "abc", "message": {"content": []}}]
    (home / "abc.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    copy = claude.fresh_copy("abc")
    out = [json.loads(line) for line in (home / f"{copy}.jsonl").read_text().splitlines()]
    assert _chain_(out) == ["u1", "a1", "u2", "a2"], "read back whole: the record left out passed over, not a break"


def test_a_conversation_already_broken_is_mended_in_its_copy(cli, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    home = tmp_path / "projects" / "here"
    home.mkdir(parents=True)
    rows = [{"type": "user", "uuid": "u1", "parentUuid": None, "sessionId": "abc", "message": {"role": "user", "content": "first"}},
            {"type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": "abc", "message": {"content": []}},
            {"type": "user", "uuid": "u2", "parentUuid": "gone", "sessionId": "abc", "message": {"role": "user", "content": "second"}},
            {"type": "assistant", "uuid": "a2", "parentUuid": "u2", "sessionId": "abc", "message": {"content": []}}]
    (home / "abc.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    copy = claude.fresh_copy("abc")
    assert copy is not None, "broken: copied, to mend it"
    out = [json.loads(line) for line in (home / f"{copy}.jsonl").read_text().splitlines()]
    assert _chain_(out) == ["u1", "a1", "u2", "a2"]


def test_every_session_goes_on_remote_as_hyp_starts_but_one_open_here(app, saved, tmp_path, monkeypatch):
    tree, url = saved
    monkeypatch.setenv("FAKE_PHONE", PHONE)
    sid = thinkview.front_matter(open(url).read())[0]["session"]
    home = tmp_path / "claude-config" / "projects" / "here"
    home.mkdir(parents=True, exist_ok=True)
    (home / f"{sid}.jsonl").write_text(json.dumps({"type": "user", "uuid": "u1", "sessionId": sid,
                                                   "message": {"role": "user", "content": "What is alpha?"}}) + "\n")
    app.settings["sessions on remote"] = True
    app.__snapshot_arrived__()
    assert list(app.handoffs) == [sid] and "on remote: 1 Claude session" in app.status
    handoff = app.handoffs[sid]
    assert _until_(lambda: handoff.url is not None)
    app.__snapshot_arrived__()
    assert list(app.handoffs) == [sid], "once, as hyp starts: not at every snapshot"
    i = next(k for k, p in enumerate(app.snap.points) if p["kind"] == think.TURN)
    app.__click_point__(i, 0.0)
    window = app.center
    assert app.handoffs == {} and not handoff.alive(), "opened here: taken back"
    assert window.session.turns[-1] == ("And on the phone?", "Answered there.")
    app._close_(window)
    assert list(app.handoffs) == [window.session.id], "closed: on remote again"
    for h in app.handoffs.values():
        h.stop()


def test_sessions_stay_here_with_the_setting_off(app):
    app.settings["sessions on remote"] = False
    app.__snapshot_arrived__()
    assert app.handoffs == {}


# -- a session's turns, as points of their own ---------------------------------------------------------------------


def test_a_transcript_is_parted_into_its_turns():
    body = "\n".join(["# Claude · t", "", "## You", "", "one?", "", "## Claude", "", "first", "", "## Claude", "", "more",
                      "", "## You", "", "```", "## You", "```", "", "## Claude", "", "second", ""])
    assert claude.turns(body) == [("one?", "first\n\nmore"), ("```\n## You\n```", "second")]
    assert claude.turns("# Claude · t\n\nnothing said") == []


@pytest.fixture
def turns(cli, tree, tmp_path, monkeypatch):
    """hyp --think on a real engine, over a saved session of three turns: Claude's naming of their questions, faked and recorded."""
    s = claude.Session(str(tree))
    for q in ("What is alpha?", "How does beta relate to it?", "And gamma, finally?"):
        monkeypatch.setenv("FAKE_REPLY", " ".join([f"About {q.split()[-1]}"] * 400))  # long: the transcript scrolls
        s.send(q)
    url = s.save()
    asked = []

    def ask(prompt, timeout=180, command=None):
        asked.append(prompt)
        n = int(re.search(r"exactly (\d+) lines", prompt).group(1))
        return "\n".join(f"{k + 1}. Topic {len(asked)}.{k + 1}" for k in range(n))

    monkeypatch.setattr(claude, "ask", ask)
    data = tmp_path / "data"
    args = NS(dir=str(tree), claude_dir="", data=str(data))
    embedder = HashEmbedder()
    engine = Engine(Store(str(data)), embedder, EchoSummarizer(), source=think.HypThink.__source__(args))
    engine.start(quiet)
    a = think.HypThink(engine=engine, worker=Worker(), args=args)
    a.run_async = lambda fn, then, *failed: then(fn())
    a.settings["sessions on remote"] = False
    a.on_snapshot(engine.snapshot(), None, 0.0)
    session = next(n for n, p in enumerate(a.snap.points) if p.get("kind") == think.TURN and p["turn"] == 0)
    return NS(app=a, url=url, asked=asked, embedder=embedder, data=data, session=session, n=len(a.snap.points))


def _settle_(app, timeout=30):
    """Drain what the worker and the reads send till nothing is under way: sharding is an engine job, on the worker's thread."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.drain(0.0)
        if not app.worker.pending and app.worker.events.empty():
            return
        time.sleep(0.01)
    raise AssertionError(f"still under way after {timeout} s: {app.status}")


# -- web access ---------------------------------------------------------------------------------------------------------


def test_with_web_on_claude_may_search_the_web_and_fetch_pages_and_is_told_so(cli, tree):
    s = claude.Session(str(tree))
    s.send("one")
    argv = cli.runs()[-1]["argv"]
    assert "--tools=Read,Glob,Grep" in argv and "cannot reach the web" in argv[argv.index("--append-system-prompt") + 1]
    s.web = True
    s.send("two")
    argv = cli.runs()[-1]["argv"]
    assert "--tools=Read,Glob,Grep,WebSearch,WebFetch" in argv and "--allowedTools=Read,Glob,Grep,WebSearch,WebFetch" in argv
    assert "search the web" in argv[argv.index("--append-system-prompt") + 1]
    assert "--tools=Read,Glob,Grep,WebSearch,WebFetch" in s.handoff_args(), "and so does the phone"
    remote = claude.Session("ssh://host/notes")
    remote.web = True
    assert remote._tools_()[0] == "WebSearch,WebFetch", "a url's documents: none of their tools, but the web's"


def test_web_access_is_a_setting_kept_with_the_corpus_and_turned_on_for_the_next_turn(app, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    app.args.data = str(data)
    assert app.settings["web access"] is False
    app.open_claude()
    window = app._claude_window_()
    assert not window.session.web
    app._toggle_setting_("web access")
    assert window.session.web and "web access on" in app.status
    assert json.loads((data / "settings.json").read_text()) == {"web access": True}
    again = think.HypThink(engine=None, worker=app.worker, args=app.args)
    assert again.settings["web access"] is True, "kept with the corpus"


# -- branches ----------------------------------------------------------------------------------------------------------


@pytest.fixture
def three(cli, tree, monkeypatch):
    """A conversation of three turns, saved, Claude Code's record of it kept: each reply says every prompt it has seen."""
    monkeypatch.setenv("FAKE_RECORD", "1")
    monkeypatch.setenv("FAKE_REPLY", "seen:{seen}")
    s = claude.Session(str(tree))
    for word in ("apple", "banana", "cherry"):
        s.send(word)
    s.save()
    return s


def test_a_branch_forks_claude_codes_conversation_after_its_turn_and_keeps_only_its_own_turns(three, cli, tree):
    loaded = claude.Session.load(three.md_url, str(tree))
    branch = loaded.branch(1)
    assert branch.above is loaded and branch.fork == 1 and branch.upstream() == [("apple", "seen:apple")] and not branch.own()
    assert branch.title() == "apple ⑂ 1", "no title of its own yet: its parent's, as a branch's"
    assert branch.send("date") == "seen:apple|date", "Claude has the turns before the branch, and not those after"
    argv = cli.runs()[-1]["argv"]
    at = argv[argv.index("--resume-session-at") + 1]
    assert argv[argv.index("--resume") + 1] == three.id and "--fork-session" in argv
    assert argv[argv.index("--session-id") + 1] == branch.id != three.id
    assert at == claude.anchor(three.id, 1) and at != claude.anchor(three.id, 2)
    url = branch.save()
    text = open(url).read()
    assert '\nparent: "' + os.path.basename(three.md_url) + '"\nfork: 1\n' in text, "its parent's file, beside it, and the turns kept"
    assert "## You\n\napple" not in text and "## You\n\ndate" in text, "only its own turns"
    again = claude.Session.load(url, str(tree))
    assert again.path() == [("apple", "seen:apple"), ("date", "seen:apple|date")] and again.title() == "date"
    assert again.send("elder") == "seen:apple|date|elder", "a branch goes on from its own record"
    assert claude.Session.load(three.md_url, str(tree)).path()[2] == ("cherry", "seen:apple|banana|cherry"), "the parent, as it was"


def test_a_branch_of_a_branch_grows_from_whichever_holds_the_turn(three, tree):
    loaded = claude.Session.load(three.md_url, str(tree))
    b = loaded.branch(2)
    b.send("date")
    b.save()
    b = claude.Session.load(b.md_url, str(tree))
    assert b.branch(3) is b, "its own last turn: no branch, the box goes on from it"
    assert b.branch(1).above.md_url == three.md_url, "a turn of its upstream: a branch of the branch that holds it"
    c = b.branch(1)
    assert c.send("fig") == "seen:apple|fig" and c.source is b, "forked from the conversation clicked in, which has the turn"
    sibling = b.branch(2)
    assert sibling.above is b.above and sibling.fork == 2 and sibling is not b, "the turn it forks after: a sibling, made anew"
    assert b.above.branch(3) is b.above, "the parent's own last turn: the parent, to go on with"


def test_a_branch_whose_parent_is_gone_shows_its_own_turns_and_says_so(three, tree):
    b = claude.Session.load(three.md_url, str(tree)).branch(1)
    b.send("date")
    b.save()
    os.remove(three.md_url)
    lost = claude.Session.load(b.md_url, str(tree))
    assert lost.lost == three.md_url and lost.path() == [("date", "seen:apple|date")]
    assert f"A branch of {three.md_url}, which cannot be read" in claude.ClaudeWindow(lost, lambda w, t: None)._transcript_()
    lost.save()
    assert claude.parent_url(lost.md_url, thinkview.front_matter(open(lost.md_url).read())[0]) == three.md_url, "the link kept"


def test_a_turn_counts_as_claude_code_records_prompts(cli):
    events = [{"type": "user", "uuid": "u1", "message": {"content": "one"}},
              {"type": "assistant", "uuid": "a1", "message": {"content": [{"type": "tool_use"}]}},
              {"type": "user", "uuid": "t1", "message": {"content": [{"type": "tool_result", "content": "x"}]}},
              {"type": "assistant", "uuid": "a1b", "message": {"content": [{"type": "text", "text": "done"}]}},
              {"type": "user", "uuid": "m", "isMeta": True, "message": {"content": "a note"}},
              {"type": "user", "uuid": "c", "message": {"content": "<command-name>/x</command-name>"}},
              {"type": "user", "uuid": "u2", "message": {"content": "two"}},
              {"type": "assistant", "uuid": "a2", "message": {"content": [{"type": "text", "text": "ok"}]}}]
    home = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "here")
    os.makedirs(home, exist_ok=True)
    with open(os.path.join(home, "conv.jsonl"), "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    assert [claude.anchor("conv", k) for k in (0, 1, 2, 3)] == [None, "a1b", "a2", None]


def test_every_turn_is_a_point_joined_to_the_one_before_and_a_click_goes_on_from_it(three, cli, tree, monkeypatch):
    a = think.HypThink(engine=None, worker=Worker(), args=NS(dir=str(tree), claude_dir=""))
    a.run_async = lambda fn, then, *failed: then(fn())
    a.settings["sessions on remote"] = False
    a.snap = _snap_of_(tree)
    url = three.md_url
    first, second, last = (_turn_(a, url, n) for n in range(3))
    assert sorted(a.links()) == sorted([(second, first), (last, second)]), "each turn joined to the one before"
    assert a.snap.summaries[first] == "apple › apple" and a.snap.summaries[second] == "apple › banana", "its title, then its name"
    assert a.__point_datetime__(last) and a.__point_datetime__(second) is None, "dated: its branch's last turn"

    a.__click_point__(second, 0.0)
    window = a._claude_window_()
    assert window.session.above.md_url == url and window.session.fork == 2 and not window.session.resumable
    assert "banana" in window._transcript_() and "cherry" not in window._transcript_(), "up to the turn clicked"
    a._close_(window)
    assert len(think.documents(str(tree), progress=lambda *x: None)) == 4, "closed unasked: no branch kept"
    a.__click_point__(last, 0.0)
    assert a._claude_window_().session.md_url == url and a._claude_window_().session.resumable, "its last: the branch itself"

    a.__click_point__(second, 0.0)
    monkeypatch.setenv("FAKE_REPLY", "Noted.")
    _type_(a._claude_window_(), "date")
    branch = a._claude_window_().session.md_url
    assert cli.runs()[-1]["argv"][cli.runs()[-1]["argv"].index("--resume") + 1] == three.id, "forked from the conversation"
    a.snap = _snap_of_(tree)
    new = _turn_(a, branch, 0)
    assert a.snap.points[new]["link"] == f"{url}#1" and a.__point_link__(new) == _turn_(a, url, 1), "joined to the turn it goes on from"
    assert a.snap.summaries[new] == "apple › date", "a branch's turns under the conversation's root title, not the branch's"
    assert a.snap.texts[new].endswith("Noted.") and "banana" not in a.snap.texts[new], "the turn's own words only"


def test_a_branch_of_a_branch_is_joined_to_the_turn_it_goes_on_from_whichever_file_holds_it(three, tree):
    b = claude.Session.load(three.md_url, str(tree)).branch(2)
    b.send("date")
    b.send("elder")
    b.save()
    c = claude.Session.load(b.md_url, str(tree)).branch(3)  # after b's own first turn, not its last: a branch of b
    assert c.above.md_url == b.md_url and c.fork == 3
    c.send("fig")
    c.save()
    d = claude.Session.load(c.md_url, str(tree)).branch(1)  # after the first turn of all: a branch of the conversation's first file
    assert d.above.md_url == three.md_url
    d.send("grape")
    d.save()
    links = {p["key"]: p.get("link") for p in _snap_of_(tree).points}
    assert links[f"{b.md_url}#0"] == f"{three.md_url}#1"
    assert links[f"{c.md_url}#0"] == f"{b.md_url}#0", "turn 3 of the path: b's own first, after the 2 it keeps"
    assert links[f"{d.md_url}#0"] == f"{three.md_url}#0"


def test_turns_not_yet_named_are_named_by_claude_in_the_background_and_relabeled(turns):
    a = turns.app
    _settle_(a)
    labels = sorted(a.snap.summaries[k] for k, p in enumerate(a.snap.points) if p.get("kind") == think.TURN)
    assert labels == [f"What is alpha? › Topic 1.{n}" for n in (1, 2, 3)], "named at once, as the points came in, under its title"
    assert "User: What is alpha? || Claude: About alpha?" in turns.asked[0], "each turn by what was asked and answered"
    assert len(turns.asked) == 1 and sorted(json.loads((turns.data / "words.json").read_text()).values()) == [
        "Topic 1.1", "Topic 1.2", "Topic 1.3"]
    a.__snapshot_arrived__()
    assert len(turns.asked) == 1, "named once"


def test_turns_claude_cannot_name_keep_their_first_words_and_are_not_asked_again(cli, tree, monkeypatch):
    s = claude.Session(str(tree))
    s.send("What is alpha, at length and in detail?")
    s.save()
    asked = []

    def down(prompt, timeout=180, command=None):
        asked.append(prompt)
        raise claude.Failed("Claude Code is not logged in")

    monkeypatch.setattr(claude, "ask", down)
    a = think.HypThink(engine=None, worker=Worker(), args=NS(dir=str(tree), claude_dir=""))
    a.run_async = lambda fn, then, *failed: then(fn())
    a.settings["sessions on remote"] = False
    a.snap = _snap_of_(tree)
    a.__snapshot_arrived__()
    assert "Claude could not name them: Claude Code is not logged in" in a.status and len(asked) == 1
    a.__snapshot_arrived__()
    assert len(asked) == 1, "not asked again till hyp starts again"
    assert a.snap.points[_turn_(a, s.md_url, 0)]["words"] == "What is alpha, at length …"


# -- handing off to the cloud ------------------------------------------------------------------------------------------


def _sh_(cwd, *args):
    import subprocess

    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def github(tree, tmp_path):
    """*tree* a git repository whose remote is github.com/me/notes, as its .hyp-github says: pushed, by git's url.insteadOf, to a bare one here."""
    bare = tmp_path / "github.git"
    _sh_(tmp_path, "git", "init", "-q", "--bare", str(bare))
    _sh_(tree, "git", "init", "-q", "-b", "main")
    for k, v in (("user.email", "me@example.com"), ("user.name", "Me"), (f"url.{bare}.insteadOf", "git@github.com:me/notes.git")):
        _sh_(tree, "git", "config", k, v)
    _sh_(tree, "git", "remote", "add", "origin", "git@github.com:me/notes.git")
    (tree / claude.GITHUB_FILE).write_text("me/notes\n")
    _sh_(tree, "git", "add", "-A")
    _sh_(tree, "git", "commit", "-q", "-m", "notes")
    _sh_(tree, "git", "push", "-q", "-u", "origin", "main")
    return NS(bare=bare, log=lambda: _sh_(tree, "git", "--git-dir", str(bare), "log", "--format=%s", "main"),
              here=lambda: _sh_(tree, "git", "log", "--format=%s"))


@pytest.fixture
def other(tree, github, tmp_path):
    """Another computer: a clone of *github*'s repository, as the second computer's --dir."""
    there = tmp_path / "other"
    _sh_(tmp_path, "git", "clone", "-q", "-b", "main", str(github.bare), str(there))
    for k, v in (("user.email", "me@example.com"), ("user.name", "Me"), (f"url.{github.bare}.insteadOf", "git@github.com:me/notes.git")):
        _sh_(there, "git", "config", k, v)
    _sh_(there, "git", "remote", "set-url", "origin", "git@github.com:me/notes.git")
    (there / claude.GITHUB_FILE).write_text("me/notes\n")  # not committed, there as here
    return there


def test_a_push_brings_in_what_another_computer_pushed_first(tree, github, other):
    (other / "theirs.md").write_text("# theirs\n")
    claude.commit_files(str(other), ["theirs.md"], "theirs")
    assert claude.push(str(other)).startswith("pushed 1 commit")
    (tree / "mine.md").write_text("# mine\n")
    claude.commit_files(str(tree), ["mine.md"], "mine")
    said = claude.push(str(tree))
    assert said == "pushed 1 commit to me/notes; 1 commit from GitHub brought in first"
    assert github.log().splitlines()[:2] == ["mine", "theirs"] and (tree / "theirs.md").exists()
    claude.fetch(str(other))
    assert claude.behind(str(other)) == 1


def test_a_push_meeting_the_same_lines_changed_elsewhere_is_undone_and_names_the_file(tree, github, other):
    (other / "a.md").write_text("theirs\n")
    claude.commit_files(str(other), ["a.md"], "theirs")
    claude.push(str(other))
    (tree / "a.md").write_text("mine\n")
    claude.commit_files(str(tree), ["a.md"], "mine")
    head = _sh_(tree, "git", "rev-parse", "HEAD")
    with pytest.raises(claude.Failed, match=r"another computer changed a\.md too"):
        claude.push(str(tree))
    assert _sh_(tree, "git", "rev-parse", "HEAD") == head and (tree / "a.md").read_text() == "mine\n", "left as it was"
    assert not (tree / ".git" / "rebase-merge").exists() and github.log().splitlines()[0] == "theirs"


def test_a_conversation_is_one_computer_s_at_a_time_claimed_on_github(tree, github, other):
    url = str(tree / "a.md")
    theirs = str(other / "a.md")
    assert claude.claim(str(tree), url, "mac") is None
    assert claude.claim(str(tree), url, "mac") is None, "its own already"
    assert claude.claim(str(other), theirs, "laptop") == "mac"
    assert claude.owners(str(other)) == {"a.md": "mac"}
    claude.release(str(other), theirs, "laptop")
    assert claude.owners(str(tree)) == {"a.md": "mac"}, "given up only by who has it"
    claude.release(str(tree), url, "mac")
    assert claude.owners(str(tree)) == {}
    assert claude.claim(str(other), theirs, "laptop") is None


def test_a_conversation_in_the_cloud_is_taken_back_by_one_computer_only(tree, github, other):
    url, theirs = str(tree / "a.md"), str(other / "a.md")
    claude.claim(str(tree), url, "mac")
    assert claude.claim(str(tree), url, claude.CLOUD, frm="mac") is None, "handed off"
    assert claude.claim(str(other), theirs, "laptop") == claude.CLOUD, "not taken from the cloud without saying so"
    assert claude.claim(str(other), theirs, "laptop", frm=claude.CLOUD) is None, "taken back there"
    assert claude.claim(str(tree), url, "mac", frm=claude.CLOUD) == "laptop", "and so not here"


def test_a_claim_racing_another_is_refused_by_github_and_told_who_won(tree, github, other, monkeypatch):
    url, theirs = str(tree / "a.md"), str(other / "a.md")
    real = claude._owner_
    raced = []

    def stale(top, remote, ref):  # as read, before the other computer's claim landed
        if not raced:
            raced.append(1)
            assert claude.claim(str(other), theirs, "laptop") is None
            return None, None
        return real(top, remote, ref)

    monkeypatch.setattr(claude, "_owner_", stale)
    assert claude.claim(str(tree), url, "mac") == "laptop"


def test_hyp_polls_github_and_says_what_another_computer_pushed(app, saved, github, other):
    (other / "theirs.md").write_text("# theirs\n")
    claude.commit_files(str(other), ["theirs.md"], "theirs")
    claude.push(str(other))
    claude.claim(str(other), str(other / "a.md"), "laptop")
    app.__idle__(1000.0)
    assert app.behind == 1 and "GitHub has 1 commit from another computer" in app.status
    assert app.owners == {"a.md": "laptop"}
    app.status = ""
    app.__idle__(1001.0)
    assert app.status == "", "polled again only after POLL_S"


def test_a_conversation_open_on_another_computer_says_so_and_is_given_up_as_it_closes(app, saved, github, other):
    tree, url = saved
    rel = os.path.relpath(url, str(tree))
    claude.push_files(str(tree), [rel], "conversation")
    claude.pull(str(other))
    claude.claim(str(other), str(other / rel), "laptop")
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    assert window.note is not None and "open on laptop too" in window.note
    claude.release(str(other), str(other / rel), "laptop")
    app._close_(window)
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    assert claude.owners(str(tree)) == {rel: claude.machine()}
    app._close_(window)
    assert claude.owners(str(tree)) == {}, "closed here, handed off nowhere: no one's"


def test_a_claim_with_force_takes_it_from_whoever_has_it(tree, github, other):
    url = str(tree / "a.md")
    claude.claim(str(other), str(other / "a.md"), "laptop")
    assert claude.claim(str(tree), url, "mac") == "laptop"
    assert claude.claim(str(tree), url, "mac", force=True) is None and claude.owner(str(tree), url) == "mac"


def _left_on_(tree, url, other, who="laptop"):
    """*url*'s conversation pushed, and claimed on the other computer by *who*: left there, say, by a hyp that stopped."""
    rel = os.path.relpath(url, str(tree))
    claude.push_files(str(tree), [rel], "conversation")
    claude.pull(str(other))
    assert claude.claim(str(other), str(other / rel), who, force=True) is None
    return rel


def test_a_conversation_open_elsewhere_is_taken_anyway_from_the_menu(app, saved, github, other, monkeypatch):
    tree, url = saved
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (10, 10))
    _left_on_(tree, url, other)
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    lines = [t for t, _ in app.popup.current()]
    assert "is open on laptop too" in lines[0] and ("Take it anyway", "take") in app.popup.current()
    app.popup.select("take")
    assert claude.owner(str(tree), url) == claude.machine() and window.note == "taken from laptop"


def test_a_hand_off_by_hand_of_a_conversation_claimed_elsewhere_asks_and_left_does_nothing(app, saved, github, other,
                                                                                        monkeypatch):
    tree, url = saved
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (10, 10))
    app.settings["hand off to the cloud"] = True
    app.__click_point__(_turn_(app, url, 0), 0.0)  # here first: then left claimed on the laptop
    window = app.center
    _left_on_(tree, url, other)
    app._hand_off_(window)
    assert "is laptop's" in app.popup.current()[0][0]
    app.popup.select(None)
    assert window.handoff is None and claude.owner(str(tree), url) == "laptop", "left: nothing done"


def test_a_hand_off_by_hand_takes_a_claim_left_behind_anyway_and_goes(app, saved, github, other, monkeypatch):
    tree, url = saved
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (10, 10))
    app.settings["hand off to the cloud"] = True
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    _left_on_(tree, url, other)
    app._hand_off_(window)
    app.popup.select("take")
    if app.popup is not None:  # more to push than the conversation: asked too
        app.popup.select("go")
    assert isinstance(window.handoff, claude.CloudHandoff)
    assert _until_(lambda: window.session.cloud is not None) and claude.owner(str(tree), url) == claude.CLOUD


def test_claude_md_says_what_a_session_begun_in_the_cloud_does_and_is_rewritten_only_inside_its_markers(tree, github):
    (tree / "CLAUDE.md").write_text("# My notes\n\nMine.\n")
    assert claude.install_cloud_instructions(str(tree), "sessions") == [claude.CLOUD_SCRIPT_PATH, "CLAUDE.md"]
    text = (tree / "CLAUDE.md").read_text()
    assert text.startswith("# My notes\n\nMine.\n") and claude.CLOUD_SCRIPT_PATH in text and "CLAUDE_CODE_REMOTE" in text
    assert claude.install_cloud_instructions(str(tree), "sessions") == [], "as it should be: nothing written"
    (tree / "CLAUDE.md").write_text(text.replace("once, before", "OLD") + "After.\n")
    assert claude.install_cloud_instructions(str(tree), "sessions") == ["CLAUDE.md"]
    again = (tree / "CLAUDE.md").read_text()
    assert again.count(claude.CLOUD_BEGIN) == 1 and "OLD" not in again and again.endswith("After.\n")


def _run_cloud_script_(where, *args, env=None):
    import subprocess
    import sys

    return subprocess.run([sys.executable, claude.CLOUD_SCRIPT_PATH, *args], cwd=where, capture_output=True, text=True,
                          env={**os.environ, **(env or {})})


CLOUD_ENV = {"CLAUDE_CODE_REMOTE": "true", "CLAUDE_CODE_REMOTE_SESSION_ID": "cse_01PHONEbegun"}


def test_the_cloud_script_writes_the_conversation_once_by_its_cloud_session_and_nothing_outside_the_cloud(tree, github):
    claude.install_cloud_instructions(str(tree), "sessions")
    done = _run_cloud_script_(tree, "Prime  gaps", env=CLOUD_ENV)
    path = done.stdout.strip()
    assert done.returncode == 0 and path.startswith("sessions/" + claude.PREFIX)
    s = claude.Session.load(str(tree / path), str(tree), "sessions")
    assert (s.cloud, s.away, s.title(), s.path()) == ("session_01PHONEbegun", True, "Prime gaps", [])
    assert _run_cloud_script_(tree, "Again", env=CLOUD_ENV).stdout.strip() == path, "once"
    not_cloud = _run_cloud_script_(tree, "Here", env={"CLAUDE_CODE_REMOTE": "", "CLAUDE_CODE_REMOTE_SESSION_ID": ""})
    assert not_cloud.returncode != 0 and len(os.listdir(tree / "sessions")) == 1


def _begun_on_phone_(other, title="Prime gaps", branch="claude/prime-gaps-x1"):
    """A cloud session begun on the phone, on *other*'s clone, as CLAUDE.md tells it: its file written, committed, pushed."""
    _sh_(other, "git", "checkout", "-q", "-b", branch)
    path = _run_cloud_script_(other, title, env=CLOUD_ENV).stdout.strip()
    _sh_(other, "git", "add", path)
    _sh_(other, "git", "commit", "-q", "-m", "a conversation begun in the cloud")
    _sh_(other, "git", "push", "-q", "origin", branch)
    return path


def test_the_cloud_script_renames_this_session_s_conversation_by_its_id_or_the_file_given(tree, github):
    claude.install_cloud_instructions(str(tree), "")
    path = _run_cloud_script_(tree, "Prime gaps", env=CLOUD_ENV).stdout.strip()
    done = _run_cloud_script_(tree, "--rename", "Twin  primes", env=CLOUD_ENV)
    assert done.returncode == 0 and done.stdout.strip() == path
    text = (tree / path).read_text()
    assert 'title: "Twin primes"' in text and "\n# Claude · Twin primes\n" in text and "Prime gaps" not in text
    assert claude.Session.load(str(tree / path), str(tree)).cloud == "session_01PHONEbegun", "the rest as it was"
    other = {**CLOUD_ENV, "CLAUDE_CODE_REMOTE_SESSION_ID": "cse_01NOFILE"}
    missing = _run_cloud_script_(tree, "--rename", "X", env=other)
    assert missing.returncode != 0 and "--file" in missing.stderr
    given = _run_cloud_script_(tree, "--file", "a.md", "--rename", "X", env=other)
    assert given.returncode != 0 and "no conversation of hyp's" in given.stderr and (tree / "a.md").read_text() == "# Alpha\n"
    s = claude.Session(str(tree))
    s.turns, s.resumable = [("Hi", "Hello.")], True
    url = s.save()
    assert _run_cloud_script_(tree, "--file", os.path.relpath(url, str(tree)), "--rename", "Greeting", env=other).returncode == 0
    assert claude.Session.load(url, str(tree)).title() == "Greeting", "a hyp conversation's file, named by the first message"


def test_claude_md_says_how_to_rename(tree, github):
    claude.install_cloud_instructions(str(tree), "")
    text = (tree / "CLAUDE.md").read_text()
    assert "## Renaming this conversation" in text and f"{claude.CLOUD_SCRIPT_PATH} --rename" in text and "--file" in text


def test_a_conversation_renamed_in_the_cloud_on_request_comes_home_renamed(app, saved, github, monkeypatch):
    tree, url = saved
    claude.install_cloud_instructions(str(tree), "")
    s = claude.Session.load(url, str(tree))
    s.cloud, s.away, s.cloud_seen, s.cloud_upto = "session_01RENAMED", True, 0, len(s.path())
    s.save()
    claude.push_files(str(tree), [claude.CLOUD_SCRIPT_PATH, "CLAUDE.md", os.path.relpath(url, str(tree))], "handed off")
    app.snap = _snap_of_(tree)
    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["Rename it Alpha notes", "Renamed."]]))
    monkeypatch.setenv("FAKE_CLOUD_RENAME", "Alpha notes")
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    assert window.note == "1 turn from the cloud" and window.session.title() == "Alpha notes"
    assert claude.Session.load(url, str(tree)).title() == "Alpha notes", "saved so: not written back over"


def test_a_rename_left_on_the_cloud_s_branch_unmerged_comes_home_too(app, saved, github, monkeypatch):
    tree, url = saved
    claude.install_cloud_instructions(str(tree), "")
    s = claude.Session.load(url, str(tree))
    s.cloud, s.away, s.cloud_seen, s.cloud_upto = "session_01RENAMED", True, 0, len(s.path())
    s.save()
    claude.push_files(str(tree), [claude.CLOUD_SCRIPT_PATH, "CLAUDE.md", os.path.relpath(url, str(tree))], "handed off")
    app.snap = _snap_of_(tree)
    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["Rename it Alpha notes", "Renamed."]]))
    monkeypatch.setenv("FAKE_CLOUD_RENAME", "Alpha: Gödel notes")
    monkeypatch.setenv("FAKE_CLOUD_STAYS", "1")
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    assert window.note == "1 turn from the cloud" and _sh_(tree, "git", "branch", "--show-current") == "main"
    assert window.session.title() == "Alpha: Gödel notes" and claude.Session.load(url, str(tree)).title() == "Alpha: Gödel notes"
    assert claude.cloud_title(str(tree), url) is None, "once committed here, newer than the cloud's: none newer there"


def test_a_title_given_here_and_not_yet_saved_wins_over_the_cloud_s(tree, github):
    s = claude.Session(str(tree))
    s.turns, s.resumable = [("Hi", "Hello.")], True
    url = s.save()
    text = open(url).read().replace(f'title: "{s.title()}"', 'title: "From the cloud"')
    open(url, "w").write(text)
    h = claude.CloudHandoff(s)
    s.rename("Mine")
    h._adopt_title_()
    assert s.title() == "Mine"
    s.renamed = False
    h._adopt_title_()
    assert s.title() == "From the cloud"


def test_a_conversation_begun_in_the_cloud_is_found_on_its_branch_once(tree, github, other):
    claude.install_cloud_instructions(str(tree), "sessions")
    claude.push_files(str(tree), [claude.CLOUD_SCRIPT_PATH, "CLAUDE.md"], "hyp: CLAUDE.md")
    claude.pull(str(other))
    path = _begun_on_phone_(other)
    found, seen = claude.cloud_begun(str(tree), "sessions")
    assert found == [str(tree / path)] and claude.Session.load(found[0], str(tree), "sessions").cloud == "session_01PHONEbegun"
    os.remove(found[0])
    assert claude.cloud_begun(str(tree), "sessions", seen)[0] == [], "a branch looked at, not again till it moves"
    points = [d for d in think.documents(str(tree), progress=lambda *a: None) if d.extra.get("kind") == think.TURN]
    assert points == []


def test_a_conversation_begun_in_the_cloud_is_a_point_to_open(tree, github):
    claude.install_cloud_instructions(str(tree), "sessions")
    path = _run_cloud_script_(tree, "Prime gaps", env=CLOUD_ENV).stdout.strip()
    (p,) = [d for d in think.documents(str(tree), progress=lambda *a: None) if d.extra.get("path") == str(tree / path)]
    assert p.extra["words"] == think.BEGUN_IN_CLOUD and p.extra["turn"] == 0 and p.extra["away"] and "Prime gaps" in p.text


def test_hyp_finds_a_conversation_begun_on_the_phone_and_brings_it_home_opened(app, saved, github, other, monkeypatch):
    tree, _ = saved
    app.__idle__(1000.0)  # the first poll: CLAUDE.md written, and committed
    assert "hyp: CLAUDE.md" in github.here() and (tree / "CLAUDE.md").exists()
    claude.push(str(tree))
    claude.pull(str(other))
    path = _begun_on_phone_(other)
    app.__idle__(2000.0)
    url = str(tree / path)
    assert "1 conversation begun in the cloud" in app.status and os.path.exists(url)
    assert github.here().splitlines()[0] == "hyp: conversations begun in the cloud" and claude.owner(str(tree), url) == claude.CLOUD
    app.snap = _snap_of_(tree)
    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["Are there infinitely many twin primes?", "Nobody knows yet."]]))
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    assert window.handoff is None and window.note == "1 turn from the cloud"
    assert window.session.path() == [("Are there infinitely many twin primes?", "Nobody knows yet.")]
    assert claude.owner(str(tree), url) == claude.machine() and not window.session.away


def test_a_cloud_handoff_pushes_the_conversation_and_begins_a_cloud_session_given_it_whole(cli, tree, github, monkeypatch):
    monkeypatch.setenv("FAKE_RECORD", "1")
    s = claude.Session(str(tree))
    s.send("What is alpha?")
    s.save()
    h = claude.CloudHandoff(s)
    h.start()
    assert _until_(lambda: h.url is not None or h.problem is not None) and h.problem is None
    assert h.url == "https://claude.ai/code/session_01FAKEcloud" and s.cloud == "session_01FAKEcloud" and h.qr() is not None
    assert thinkview.front_matter(open(s.md_url).read())[0]["cloud"] == "session_01FAKEcloud", "where it went, in its file"
    assert github.log().splitlines()[0] == "hyp: What is alpha?, to the cloud", "the conversation pushed first"
    told = next(r["cloud"] for r in cli.runs() if "cloud" in r)
    assert told.startswith(claude.HYP_MARK) and "**You** (turn 1):\n\nWhat is alpha?\n\n**Claude:**\n\nHello there." in told, \
        "every turn as it was said: what the phone shows"
    assert "Reply only: Ready." in told
    _until_(lambda: h.pid is None)
    assert h.pid is None, "what began it here is done: the cloud session goes on"


def test_a_file_named_with_its_extension_is_made_of_that_kind_and_checked_in_as_it_closes(app, saved, github):
    tree, _ = saved
    _right_click_empty_disk_(app, "file")
    app.handle(pygame.event.Event(pygame.TEXTINPUT, text="solver.py"), 0)
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"), 0)
    window = app.center
    assert isinstance(window, notes.NoteWindow) and (tree / "solver.py").read_text() == "", "made, empty, as named"
    app.draw(0)
    assert window.title == "File · solver.py" and not window.preview_button.width, "no markdown: nothing to preview"
    window.edit.text = "print('hi')\n"
    app._close_(window)
    _until_(lambda: "committed" in (app.status or ""))
    assert (tree / "solver.py").read_text() == "print('hi')\n"
    assert github.here().splitlines()[0] == "hyp: solver.py", "committed and pushed: for a cloud session to see"


def test_an_uploaded_file_is_copied_in_and_checked_in_and_one_of_a_name_taken_refused(app, saved, github, tmp_path):
    tree, _ = saved
    local = tmp_path / "elsewhere" / "kernel.cpp"
    local.parent.mkdir()
    local.write_text("int main() {}\n")
    app.upload(f"'{local}'")
    _until_(lambda: "uploaded" in (app.status or ""))
    assert (tree / "kernel.cpp").read_text() == "int main() {}\n"
    assert "committed" in app.status and github.here().splitlines()[0] == "hyp: kernel.cpp, uploaded"
    local.write_text("changed\n")
    app.handle(pygame.event.Event(pygame.DROPFILE, file=str(local)), 0)
    assert "already" in app.status and (tree / "kernel.cpp").read_text() == "int main() {}\n", "a name taken: refused"
    other = tmp_path / "elsewhere" / "util.h"
    other.write_text("#pragma once\n")
    app.handle(pygame.event.Event(pygame.DROPFILE, file=str(other)), 0)
    assert (tree / "util.h").exists() and "uploaded util.h" in app.status, "dropped on the window: uploaded"
    app.upload(str(tmp_path / "missing.py"))
    assert app.status.startswith("upload: no file at")


def _tree_app_(app):
    """*app*'s disk as a directory tree: a.md, sub/b.md, sub/deep/c.py, and the saved conversation's turn."""
    tree = app.root(app.args)
    pts = [{"kind": "markdown", "rel": "a.md", "path": f"{tree}/a.md"},
           {"kind": "markdown", "rel": "sub/b.md", "path": f"{tree}/sub/b.md"},
           {"kind": "text", "rel": "sub/deep/c.py", "path": f"{tree}/sub/deep/c.py"},
           {"kind": think.DIR, "rel": "sub", "path": f"{tree}/sub"},
           {"kind": think.DIR, "rel": "sub/deep", "path": f"{tree}/sub/deep"},
           {"kind": think.TURN, "path": f"{tree}/s.md", "turn": 0}]
    app.snap = NS(points=pts, positions=np.zeros(len(pts), dtype=complex))
    app.reshow()
    return lambda: [p.get("rel", "turn") for p, on in zip(pts, app.shown()) if on]


def test_the_directory_open_shows_its_own_files_and_directories_each_drawn_as_its_kind(app):
    shown = _tree_app_(app)
    assert shown() == ["a.md", "sub", "turn"], "--dir's own: a.md and sub/ -- not what is deeper -- and Claude"
    assert [app.__point_shape__(i) for i in (0, 3, 5)] == ["circle", "square", "diamond"], "a file, a directory, a turn"
    assert app.__point_label__(3) == "sub/"
    app.__click_point__(3, 0)
    assert app.cwd == "sub" and shown() == ["sub/b.md", "sub/deep", "turn"], "a directory opened: its own"
    assert app.__point_label__(1) == "b.md" and app.__point_label__(4) == "deep/", "named in the directory open"
    assert app.path_parts() == [os.path.basename(app.root(app.args)), "sub"]
    app.toggle_sessions()
    assert shown() == ["sub/b.md", "sub/deep"] and app.sessions_button.label == "show Claude"
    app.open_dir("sub/deep")
    app.path_bar.draw_button(app.screen, app.small, 300, 10, (200, 200, 200))  # as the top bar draws it
    assert len(app.path_bar.rects) == 3, "the top, sub, deep: each a part of the path in the top bar"
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.path_bar.rects[1].center), 0)
    assert app.cwd == "sub", "a click on a part of the path: back up to it"
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.path_bar.rects[0].center), 0)
    assert app.cwd == "" and app.path_parts() == [os.path.basename(app.root(app.args))]


def test_a_new_file_and_an_upload_land_in_the_directory_open(app, saved, tmp_path):
    tree, _ = saved
    _tree_app_(app)
    app.open_dir("sub")
    app.open_file("path/to/solver.py")
    assert (tree / "sub" / "path" / "to" / "solver.py").exists(), "its directories made, under the one open"
    app.open_file("/top.py")
    assert (tree / "top.py").exists(), "a leading /: from --dir"
    local = tmp_path / "k.cpp"
    local.write_text("int main() {}\n")
    app.handle(pygame.event.Event(pygame.DROPFILE, file=str(local)), 0)
    assert (tree / "sub" / "k.cpp").read_text() == "int main() {}\n", "dropped into the directory open"


def test_a_new_directory_is_made_empty_opened_and_checked_in_with_a_gitkeep(app, saved, github):
    tree, _ = saved
    _right_click_empty_disk_(app, "dir")  # on the disk as it is; the tree's points only after
    _tree_app_(app)
    app.handle(pygame.event.Event(pygame.TEXTINPUT, text="ml/vae"), 0)
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"), 0)
    assert (tree / "ml" / "vae").is_dir() and app.cwd == "ml/vae", "made, its parents too, and opened"
    assert "committed" in app.status and github.here().splitlines()[0] == "hyp: ml/vae/, a new directory"
    assert os.listdir(tree / "ml" / "vae") == [".gitkeep"], "git keeps no empty directory: a hidden file, no point"
    app.make_dir("/ml/vae")
    assert "there already" in app.status
    app.make_dir("../out")
    assert app.cwd == "ml/out", "up from the directory open, and still under --dir: made"
    app.open_dir("")
    app.make_dir("../out")
    assert "no name" in app.status and not (tree.parent / "out").exists(), "above --dir: refused"


def _delete_menu_(app, i):
    """Point *i*'s right click, then its picker's delete row: the menu asking again, as its lines."""
    app.__context_point__(i, (100, 100))
    picker = app.popup
    app.draw(0)
    picker.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=picker.delete_row().center))
    return [t for t, _ in app.popup.current()]


def _point_of_(app, path):
    return next(k for k, p in enumerate(app.snap.points) if p.get("path") == str(path))


def test_a_committed_file_deleted_after_a_warning_its_deletion_pushed_and_how_to_bring_it_back_said(app, saved, github):
    tree, _ = saved
    (tree / "solver.py").write_text("x = 1\n")
    claude.push_files(str(tree), ["solver.py"], "solver")
    app.snap = NS(points=[{"kind": "text", "path": str(tree / "solver.py"), "rel": "solver.py"}],
                  positions=np.zeros(1, dtype=complex), summaries=["solver.py"], texts=[""], neighbors=[[]])
    app.reshow()
    lines = _delete_menu_(app, 0)
    assert lines[0] == "Delete solver.py?" and "git can bring it back" in lines[1] and lines[-2:] == ["Delete it", "Cancel: keep it"]
    app.popup.select(None)  # Cancel
    assert (tree / "solver.py").exists(), "cancelled: kept"
    _delete_menu_(app, 0)
    app.popup.select("delete")
    assert not (tree / "solver.py").exists() and github.here().splitlines()[0] == "hyp: deleted solver.py"
    assert "to bring it back: git -C" in app.status and "~1 -- solver.py" in app.status
    restore = app.status.split("to bring it back: ")[1].split()
    subprocess.run(restore, check=True, capture_output=True)
    assert (tree / "solver.py").read_text() == "x = 1\n", "and it does"


def test_a_file_git_does_not_keep_is_deleted_only_after_a_louder_warning(app, saved, github):
    tree, _ = saved
    (tree / "scratch.md").write_text("# not committed\n")
    app.snap = NS(points=[{"kind": "markdown", "path": str(tree / "scratch.md"), "rel": "scratch.md"}],
                  positions=np.zeros(1, dtype=complex), summaries=["scratch.md"], texts=[""], neighbors=[[]])
    app.reshow()
    assert any("CANNOT be brought back" in t for t in _delete_menu_(app, 0))
    app.popup.select("delete")
    assert not (tree / "scratch.md").exists() and "gone for good" in app.status


def test_a_conversation_is_deleted_with_its_branches_and_refused_while_in_the_cloud(app, three, tree):
    branch = claude.Session.load(three.md_url, str(tree)).branch(1)
    branch.send("date")
    burl = branch.save()
    pts = [{"kind": think.TURN, "path": three.md_url, "turn": 0},
           {"kind": think.TURN, "path": burl, "turn": 0, "above": three.md_url}]
    app.snap = NS(points=pts, positions=np.zeros(2, dtype=complex), summaries=["a", "b"], texts=["", ""], neighbors=[[], []])
    app.reshow()
    pts[0]["away"] = True
    app.ask_delete(0, (10, 10))
    assert "in the cloud" in app.status and os.path.exists(three.md_url)
    pts[0]["away"] = False
    lines = _delete_menu_(app, 0)
    assert lines[0].startswith("Delete the conversation") and "1 branch going on from it" in lines[1]
    app.popup.select("delete")
    assert not os.path.exists(three.md_url) and not os.path.exists(burl), "it, and the branch that went on from it"


def test_a_file_is_edited_from_its_right_click_saved_and_checked_in_as_it_closes_only_if_changed(app, saved, github):
    tree, _ = saved
    (tree / "proof.agda").write_text("module proof where\n")
    claude.push_files(str(tree), ["proof.agda"], "proof")
    app.snap = NS(points=[{"kind": "text", "path": str(tree / "proof.agda"), "rel": "proof.agda"}],
                  positions=np.zeros(1, dtype=complex), summaries=["proof.agda"], texts=[""], neighbors=[[]])
    app.reshow()
    app.__context_point__(0, (100, 100))
    picker = app.popup
    app.draw(0)
    assert [t for t, _, _ in picker.rows] == ["edit it", "ask Claude about it", "delete …"]
    app.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=(5, 5), rel=(0, 0), buttons=(0, 0, 0)), 0)  # no vdrag on a picker: no crash
    picker.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=picker.edit_row().center))
    window = app.center
    assert isinstance(window, notes.NoteWindow) and window.edit.text == "module proof where\n"
    app._close_(window)
    assert github.here().splitlines()[0] == "proof", "closed unchanged: nothing to check in"
    app.edit(0)
    app.center.edit.text += "open import Data.Nat\n"
    app._close_(app.center)
    assert (tree / "proof.agda").read_text().endswith("open import Data.Nat\n")
    assert github.here().splitlines()[0] == "hyp: proof.agda", "changed: committed and pushed as it closes"


def test_a_file_changed_on_disk_is_not_saved_over_without_asking_twice_and_reload_takes_it(app, saved):
    tree, _ = saved
    (tree / "proof.agda").write_text("v1\n")
    app.snap = NS(points=[{"kind": "text", "path": str(tree / "proof.agda"), "rel": "proof.agda"}],
                  positions=np.zeros(1, dtype=complex), summaries=["proof.agda"], texts=[""], neighbors=[[]])
    app.reshow()
    app.edit(0)
    w = app.center
    w.edit.set_text("mine\n")
    (tree / "proof.agda").write_text("theirs\n")  # another editor, a take-back
    _key_(w, pygame.K_s, pygame.KMOD_META)
    assert (tree / "proof.agda").read_text() == "theirs\n" and w.note.conflict and "not saved" in app.status
    app.draw(0)
    assert w.problem == w.CONFLICT and w.reload_button.width
    _key_(w, pygame.K_s, pygame.KMOD_META)
    assert (tree / "proof.agda").read_text() == "mine\n" and not w.note.conflict, "Cmd+S again: written over, as asked"
    app.draw(0)
    assert w.problem is None


def test_reload_discards_changes_on_a_second_click_and_a_close_in_conflict_sets_them_aside(app, saved):
    tree, _ = saved
    (tree / "a.py").write_text("x = 1\n")
    app.snap = NS(points=[{"kind": "text", "path": str(tree / "a.py"), "rel": "a.py"}],
                  positions=np.zeros(1, dtype=complex), summaries=["a.py"], texts=[""], neighbors=[[]])
    app.reshow()
    app.edit(0)
    w = app.center
    w.edit.set_text("x = 2\n")
    (tree / "a.py").write_text("x = 3\n")
    app.draw(0)
    click = lambda: w.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=w.reload_button.center))
    click()
    assert w.discarding and w.edit.text == "x = 2\n", "changes not saved: asked first"
    app.draw(0)
    click()
    assert not w.discarding and w.edit.text == "x = 3\n" and not w.dirty(), "a second click: the file as it is"
    w.edit.set_text("x = 4\n")
    (tree / "a.py").write_text("x = 5\n")
    app._close_(w)
    assert (tree / "a.py").read_text() == "x = 5\n" and (tree / "_a.py").read_text() == "x = 4\n"
    assert "_a.py" in app.status, "closed in conflict: neither written over nor lost"
    app.edit(0)
    w = app.center
    w.edit.set_text("x = 6\n")
    (tree / "a.py").write_text("x = 7\n")
    app._close_(w)
    assert (tree / "__a.py").read_text() == "x = 6\n", "_a.py taken: an underscore more"


def test_commit_commits_all_of_dir_with_a_message_said_of_what_changed_or_ones_own(app, saved, github):
    tree, _ = saved
    (tree / "a.md").write_text("# Alpha, changed\n")
    (tree / "new.py").write_text("y = 2\n")
    found = claude.changes(str(tree))
    assert ("changed", "a.md") in found and ("added", "new.py") in found
    app.ask_commit()
    assert app.box is not None and app.box.text.startswith("hyp: ") and "1 added (new.py)" in app.box.text
    app.box.text = "my own words"
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r"), 0)
    assert github.here().splitlines()[0] == "my own words" and "committed" in app.status
    assert github.log().splitlines()[0] != "my own words", "committed, not pushed"
    app.push()
    assert github.log().splitlines()[0] == "my own words" and "pushed 1 commit" in app.status
    app.push()
    assert "nothing to push" in app.status
    assert claude.changes(str(tree)) == []
    app.ask_commit()
    assert app.box is None and "nothing changed" in app.status
    (tree / "new.py").unlink()
    app.commit("")
    assert github.here().splitlines()[0] == "hyp: 1 deleted (new.py)", "a blank message: what changed, said"


def test_a_hand_off_with_more_to_push_than_the_conversation_warns_then_commits_and_pushes_it_all(app, saved, github):
    tree, _ = saved
    went = []
    app._to_cloud_(lambda: went.append(1), "it", (10, 10))
    assert went == [1] and app.popup is None, "nothing else to push: handed off at once"
    (tree / "draft.py").write_text("z = 3\n")
    app._to_cloud_(lambda: went.append(2), "it", (10, 10))
    lines = [t for t, _ in app.popup.current()]
    assert went == [1] and "1 added (draft.py)" in " ".join(lines) and "committed and pushed" in lines[1]
    app.popup.select(None)
    assert went == [1] and "draft.py" in " ".join(f for _, f in claude.changes(str(tree))), "cancelled: nothing done"
    app._to_cloud_(lambda: went.append(2), "it", (10, 10))
    app.popup.select("go")
    assert went == [1, 2] and claude.changes(str(tree)) == [] and github.log().splitlines()[0].startswith("hyp: 1 added")


def _key_(window, key, mod=0, text=None):
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=key, mod=mod, unicode=""))
    if text:
        window.handle(pygame.event.Event(pygame.TEXTINPUT, text=text))


def test_find_in_a_file_being_edited_selects_each_match_in_turn(app, saved):
    app.open_file("notes.py")
    w = app.center
    w.edit.set_text("alpha beta\nALPHA gamma\nalphabet")
    _key_(w, pygame.K_f, pygame.KMOD_META)
    _key_(w, 0, text="alpha")
    assert w.finding == "alpha" and len(w.found) == 3 and w.edit.selection() == (0, 5), "the first, as typed"
    _key_(w, pygame.K_RETURN)
    assert w.edit.selection() == (11, 16), "Enter: the next, case aside"
    _key_(w, pygame.K_RETURN, pygame.KMOD_SHIFT)
    assert w.edit.selection() == (0, 5), "Shift+Enter: the one before"
    app.draw(0)
    assert w.find_rect.width and app.__wants_text__()
    _key_(w, pygame.K_ESCAPE)
    assert w.finding is None and app.center is w, "Esc closes the find bar, not the window"


def test_find_in_a_document_viewed_scrolls_to_and_selects_each_match(app):
    from hyp.thinkview import DocWindow, MarkdownDoc

    w = DocWindow("long")
    w.set_doc(MarkdownDoc("\n\n".join(f"Paragraph {n} of the story." + (" needle" if n in (5, 80) else "") for n in range(100))))
    app.center = w
    app.draw(0)
    _key_(w, pygame.K_f, pygame.KMOD_META)
    _key_(w, 0, text="NEEDLE")
    assert len(w.found) == 2 and w.selection_text() == "needle"
    first = w.sy
    _key_(w, pygame.K_g, pygame.KMOD_META)
    app.draw(0)
    assert w.selection_text() == "needle" and w.sy > first + 500, "the next: far down, scrolled to"
    _key_(w, 0, text="zzz")
    app.draw(0)
    assert w.finding == "NEEDLEzzz" and not w.found and w.found_at == -1, "typed on: found no more"


def test_the_repository_is_spelled_as_dir_is_on_a_disk_that_ignores_case(tree, github):
    other = str(tree).swapcase()
    if not os.path.isdir(other):
        pytest.skip("this disk tells names by their case")
    top, remote, branch = claude.repository(other)
    assert (top, remote, branch) == (os.path.normpath(other), "origin", "main"), \
        "the files' paths, spelled from --dir, are under it: no git add of ../think/... outside the repository"


def test_a_conversation_taken_back_from_the_cloud_has_its_turns_and_its_changes_and_goes_on_here(cli, tree, github, monkeypatch):
    monkeypatch.setenv("FAKE_RECORD", "1")
    monkeypatch.setenv("FAKE_REPLY", "seen:{seen}")
    s = claude.Session(str(tree))
    s.send("apple")
    s.save()
    h = claude.CloudHandoff(s)
    h.start()
    assert _until_(lambda: s.cloud is not None)
    first = s.id
    (tree / "mine.md").write_text("not committed\n")  # set aside while the cloud's branch is checked out, and put back
    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["banana", "From the cloud."], ["cherry", "Again."]]))
    monkeypatch.setenv("FAKE_CLOUD_FILE", "cloud.md")
    assert h.take_back() == (2, None)
    assert s.path()[-2:] == [("banana", "From the cloud."), ("cherry", "Again.")]
    assert (s.cloud, s.away, s.cloud_seen, s.cloud_upto) == ("session_01FAKEcloud", False, 2, 3), "kept, to go on in again"
    assert s.id != first and s.start == 1 and s.earlier == [(first, 0, 1)], "turn 1 held by the first conversation, the rest by this"
    assert _sh_(tree, "git", "branch", "--show-current") == "main" and (tree / "cloud.md").exists() and (tree / "mine.md").exists()
    assert "from the cloud" in github.log(), "the cloud's change merged, and pushed"
    typed = next(r for r in cli.runs() if "typed" in r)
    assert typed == {"typed": claude.HYP_MARK + claude.TAKE_BACK, "then": "/exit"}
    assert s.held(1)[0] == first and s.held(2)[0] == s.id and s.held(3)[0] == s.id, "a branch forks whichever holds its turn"
    s.save()
    again = claude.Session.load(s.md_url, str(tree))
    assert (again.start, again.earlier, again.cloud, again.away) == (1, [(first, 0, 1)], "session_01FAKEcloud", False)
    assert len(again.path()) == 3
    assert again.send("date") == "seen:banana|cherry|date", "it goes on here from the conversation taken back"


@pytest.mark.parametrize("setup, said", [
    ("no file", "write the GitHub repository"),
    ("no repository", "is not a git repository"),
    ("another remote", "no remote of"),
    ("claude code inside", "is in the repository and not ignored: add .claude/"),
])
def test_a_cloud_handoff_says_what_is_missing(cli, tree, monkeypatch, setup, said):
    monkeypatch.setenv("FAKE_RECORD", "1")
    s = claude.Session(str(tree))
    s.send("What is alpha?")
    s.save()
    if setup != "no file":
        (tree / claude.GITHUB_FILE).write_text("me/notes\n")
    if setup == "another remote":
        _sh_(tree, "git", "init", "-q", "-b", "main")
        _sh_(tree, "git", "remote", "add", "origin", "git@github.com:someone/else.git")
    if setup == "claude code inside":  # hyp's own login in --dir, not ignored: a take-back would stash it
        _sh_(tree, "git", "init", "-q", "-b", "main")
        _sh_(tree, "git", "remote", "add", "origin", "git@github.com:me/notes.git")
        (tree / ".claude").mkdir()
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tree / ".claude"))
    h = claude.CloudHandoff(s)
    h.start()
    assert _until_(lambda: h.problem is not None) and said in h.problem and s.cloud is None


def test_docs_hands_off_to_the_cloud_by_default_and_takes_it_back_when_reopened_after_a_restart(app, saved, github, monkeypatch):
    tree, url = saved
    assert think.HypThink.KEPT["hand off to the cloud"] is True
    app.settings.update({"hand off to the cloud": True, "sessions on remote": True})
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    app._close_(window)
    assert isinstance(window.handoff, claude.CloudHandoff) and "in the cloud" in app.status
    assert _until_(lambda: window.session.cloud is not None)

    restarted = think.HypThink(engine=None, worker=Worker(), args=app.args)  # hyp started again: what it held, gone
    restarted.run_async = lambda fn, then, *failed: then(fn())
    restarted.engine, restarted.snap = app.engine, app.snap
    restarted.settings.update({"sessions on remote": False, "hand off to the cloud": True})
    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["And from the phone?", "Answered in the cloud."]]))
    restarted.__click_point__(_turn_(restarted, url, 0), 0.0)
    back = restarted.center
    assert back.handoff is None and back.note == "1 turn from the cloud", "taken back, as its file said where it was"
    assert back.session.turns[-1] == ("And from the phone?", "Answered in the cloud.")
    assert back.session.cloud == "session_01FAKEcloud" and not back.session.away, "back, its cloud session kept"
    fields = thinkview.front_matter(open(url).read())[0]
    assert (fields["cloud"], fields["away"], fields["cloud_seen"]) == ("session_01FAKEcloud", False, 1)
    assert "Answered in the cloud." in open(url).read()


def test_a_window_closed_hands_off_its_conversation_alone_asking_nothing_however_much_else_changed(app, saved, github):
    tree, url = saved
    app.settings.update({"hand off to the cloud": True, "sessions on remote": True})
    (tree / "draft.py").write_text("z = 3\n")
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    app._close_(window)
    assert app.popup is None, "closing asks nothing"
    assert isinstance(window.handoff, claude.CloudHandoff) and window.session.id in app.handoffs and "in the cloud" in app.status
    assert _until_(lambda: window.session.cloud is not None)
    assert "draft.py" in " ".join(f for _, f in claude.changes(str(tree))), "the rest left as it was: not committed"


def _click_(window, pos):
    return window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))


def test_the_left_x_closes_a_session_here_and_the_right_one_red_where_it_hands_it_off(app, saved, github, monkeypatch):
    tree, url = saved
    app.settings.update({"hand off to the cloud": True, "sessions on remote": True})
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    surf = pygame.Surface((900, 700))
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (0, 0))
    window.draw(surf, pygame.Rect(0, 0, 900, 700), pygame.font.Font(None, 20), pygame.font.Font(None, 16))
    assert window.close_here.x < window.title_rect.x and window.close_here.right < window.close.x
    ring = [surf.get_at((window.close.centerx + dx, window.close.centery))[:3] for dx in range(-11, 12)]
    assert claude.CLOSE_RED in ring, "the right ×, red: closing it hands the session off"
    assert _click_(window, window.close_here.center) == "close here" and _click_(window, window.close.center) == "close"
    app._close_(window, hand_off=False)
    assert window.handoff is None and window.session.id not in app.handoffs and not window.session.away
    assert claude.owner(str(tree), url) is None, "closed here: given up, sent nowhere"


def test_a_conversation_back_from_the_cloud_reopens_at_once_without_a_teleport(app, saved, cli):
    tree, url = saved
    s = claude.Session.load(url, str(tree))
    s.cloud, s.away = "session_01KEPTthere", False  # taken back before: its cloud session kept, to go on in again
    s.save()
    teleports = lambda: len([r for r in cli.runs() if r.get("argv", [""])[0] == "--teleport"])  # noqa: E731
    before = teleports()
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    assert window.handoff is None and teleports() == before and window.session.cloud == "session_01KEPTthere"


def test_remote_conversations_are_faint_on_the_disk_and_one_open_here_bright(app, saved):
    tree, url = saved
    i = _turn_(app, url, 0)
    assert app.__points_emphasis__() == {}, "here, and closed: as ever"
    app.snap.points[i]["away"] = True  # in the cloud, as its file says
    assert app.__points_emphasis__() == {i: "faint"}
    app.snap.points[i]["away"] = False
    app.handoffs["the-phone"] = NS(session=NS(id=app.snap.points[i]["session"]))  # on the phone, by Remote Control
    assert app.__points_emphasis__() == {i: "faint"}
    app.handoffs.clear()
    app.__click_point__(i, 0.0)
    assert app.__points_emphasis__() == {i: "bright"}, "open here"
    app.center.handoff = NS(cloud=True, problem=None)  # handed off from its open window
    assert app.__points_emphasis__() == {i: "faint"}
    app.center.handoff = None
    app.snap.points[i]["away"] = True  # the disk not yet told it came back: the open window says where it is
    assert app.__points_emphasis__() == {i: "bright"}
    files = [k for k, p in enumerate(app.snap.points) if p.get("kind") != think.TURN]
    assert files and not set(files) & set(app.__points_emphasis__()), "a file is no conversation: as ever"


def test_the_disk_draws_faint_and_bright_points(app, saved, monkeypatch):
    tree, url = saved
    i = _turn_(app, url, 0)
    app.screen = pygame.Surface((800, 600))
    app.snap.points[i]["away"] = True
    app.draw_disk(0.0)
    monkeypatch.setattr(app, "__points_emphasis__", lambda: {i: "bright"})
    app.draw_disk(0.0)


def test_the_points_menu_marks_conversations_here_and_away_apart(app, saved, monkeypatch):
    tree, url = saved
    i = _turn_(app, url, 0)
    files = [k for k, p in enumerate(app.snap.points) if p.get("kind") != think.TURN]
    assert app.__points_styles__() == {i: "here"} and files, "a file: unmarked"
    app.snap.points[i]["away"] = True
    assert app.__points_styles__() == {i: "faint"}
    app.screen = surf = pygame.Surface((900, 700))
    menu = app.points_menu
    menu.button = pygame.Rect(400, 20, 80, 20)
    menu.open = True
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (0, 0))
    font = pygame.font.Font(None, 18)
    menu.draw_list(surf, font)
    row = next(k for k, (_, v) in enumerate(menu.current()) if v == i)
    y = menu.list.y + 4 + row * menu.row_h + menu.row_h // 2
    x = menu.list.x + 1 + 10 + 4
    assert surf.get_at((x, y))[:3] != app_mod.STATUS, "faint: hollow, its middle not filled"
    assert app_mod.STATUS in {surf.get_at((x + dx, y))[:3] for dx in (-4, -3, 3, 4)}, "its outline, dim"
    app.snap.points[i]["away"] = False
    menu.draw_list(surf, font)
    assert surf.get_at((x, y))[:3] == app_mod.LABEL, "here: solid"


def _loading_now_(app):
    """*app*'s jobs the window waits on, run there and then: their bar's reports kept, `app.reports`."""
    app.reports = []

    def run_loading(fn, then, failed=None, title=""):
        try:
            result = fn(lambda msg, done=None, total=None: app.reports.append((msg, done, total)))
        except Exception as e:
            if failed is not None:
                failed(f"{type(e).__name__}: {e}")
            return
        then(result)

    app.run_loading = run_loading


def test_closing_hyp_hands_off_every_conversation_here_with_a_bar(app, saved, github, cli):
    tree, url = saved
    _loading_now_(app)
    assert not app.__before_quit__(), "sessions on remote off: nothing to do first"
    app.settings.update({"hand off to the cloud": True, "sessions on remote": True})
    assert app.__before_quit__()
    s = claude.Session.load(url, str(tree))
    assert s.away and s.cloud == "session_01FAKEcloud", "handed off, as its file says"
    rel = os.path.relpath(url, str(tree))
    assert rel in _sh_(tree, "git", "--git-dir", str(github.bare), "ls-tree", "--name-only", "main"), "on GitHub, for the cloud"
    assert app.reports[-1] == ("handed off: quitting", 1, 1) and any("handing off before quitting: " in m for m, _, _ in app.reports)


def test_closing_hyp_leaves_alone_what_is_away_and_quits_at_once(app, saved, github):
    tree, url = saved
    _loading_now_(app)
    app.settings.update({"hand off to the cloud": True, "sessions on remote": True})
    app.snap.points[_turn_(app, url, 0)]["away"] = True
    assert not app.__before_quit__()


def test_a_hand_off_on_quitting_that_fails_keeps_hyp_open_saying_why_and_closing_again_quits(app, saved, github, other):
    tree, url = saved
    _loading_now_(app)
    app.settings.update({"hand off to the cloud": True, "sessions on remote": True})
    rel = os.path.relpath(url, str(tree))
    (other / rel).write_text("theirs\n")  # the same file, changed on another computer: the push cannot go
    claude.commit_files(str(other), [rel], "theirs")
    claude.push(str(other))
    with open(url, "a") as f:
        f.write("\nmine\n")
    app.quitting = True
    assert app.__before_quit__()
    assert not app.quitting and "close hyp again to quit as it is" in app.status and "not handed off" in app.status
    assert not app.__before_quit__(), "closed again: quits as it is"


def test_the_right_x_is_a_plain_ring_where_closing_hands_nothing_off(app, saved, monkeypatch):
    tree, url = saved
    app.settings["sessions on remote"] = False
    app.__click_point__(_turn_(app, url, 0), 0.0)
    window = app.center
    surf = pygame.Surface((900, 700))
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (0, 0))
    window.draw(surf, pygame.Rect(0, 0, 900, 700), pygame.font.Font(None, 20), pygame.font.Font(None, 16))
    pixels = {surf.get_at((x, y))[:3] for x in range(window.close.left, window.close.right)
              for y in range(window.close.top, window.close.bottom)}
    assert claude.CLOSE_RED not in pixels
    r = window.close.width // 2
    edge = {surf.get_at((window.close.centerx + dx, window.close.centery))[:3] for dx in (-r, -r + 1, r - 2, r - 1)}
    assert thinkview.TEXT in edge, "in its ring all the same, plain"


def test_a_message_queued_while_claude_answered_is_a_turn_of_its_own(cli):
    events = [{"type": "user", "uuid": "h", "message": {"content": claude.HYP_MARK + "read the files"}},
              {"type": "assistant", "uuid": "a0", "message": {"content": [{"type": "tool_use"}]}},
              {"type": "attachment", "uuid": "q", "attachment": {"type": "queued_command", "prompt": "And cherry?"}},
              {"type": "assistant", "uuid": "a1", "message": {"content": [{"type": "text", "text": "Read. Cherry too."}]}},
              {"type": "user", "uuid": "u2", "message": {"content": "And date?"}},
              {"type": "assistant", "uuid": "a2", "message": {"content": [{"type": "text", "text": "Date."}]}}]
    home = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "here")
    os.makedirs(home, exist_ok=True)
    path = os.path.join(home, "queued.jsonl")
    with open(path, "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    assert claude.exchanges(path) == [("And cherry?", "Read. Cherry too."), ("And date?", "Date.")]
    assert [claude.anchor("queued", k) for k in (1, 2)] == ["a1", "a2"]


def test_all_to_the_cloud_sends_every_branch_whole_named_from_its_first_turn_to_its_last(app, saved, github, cli, tmp_path, monkeypatch):
    tree, url = saved
    monkeypatch.setenv("FAKE_RECORD", "1")
    s = claude.Session.load(url, str(tree), "sessions")
    s.send("And beta?")
    s.save()
    b = s.branch(1)  # a branch after the first turn
    b.send("Or gamma?")
    b.save()
    app.settings["hand off to the cloud"] = True
    app.snap = _snap_of_(tree)
    app.all_to_cloud()
    _settle_(app)
    named = sorted(r["argv"][r["argv"].index("-n") + 1] for r in cli.runs() if "cloud" in r)
    assert named == ["What is alpha? › Or gamma?", "What is alpha? › What is alpha? → And beta?"], \
        "a session a branch: its first turn's label, then its last turn's name"
    told = {r["argv"][r["argv"].index("-n") + 1]: r["cloud"] for r in cli.runs() if "cloud" in r}
    branch = told["What is alpha? › Or gamma?"]
    assert "(turn 1):\n\nWhat is alpha?" in branch and "(turn 2):\n\nOr gamma?" in branch and "And beta?" not in branch, \
        "a branch: its parent's turns up to where it goes on from, then its own"
    for f in (url, b.md_url):
        fields = thinkview.front_matter(open(f).read())[0]
        assert fields["cloud"] == "session_01FAKEcloud" and fields["away"] is True
    app.snap = _snap_of_(tree)
    assert "its branch is in the cloud" in app.__point_tooltip__(_turn_(app, url, 0)), "every turn of it says so"
    app.all_to_cloud()
    assert app.status == "every branch is in the cloud already"

    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["What of delta?", "Delta, from the phone."]]))
    app.__click_point__(_turn_(app, url, 1), 0.0)
    window = app._claude_window_()
    assert window.note == "1 turn from the cloud" and window.session.path()[-1] == ("What of delta?", "Delta, from the phone.")
    assert window.session.cloud == "session_01FAKEcloud" and not window.session.away, "back, its cloud session kept"
    app._close_(window)
    app.snap = _snap_of_(tree)
    begun = len([r for r in cli.runs() if "cloud" in r])
    app.all_to_cloud()
    _settle_(app)
    assert len([r for r in cli.runs() if "cloud" in r]) == begun, "sent again: it goes on in its cloud session"
    assert thinkview.front_matter(open(url).read())[0]["away"] is True


def test_a_turn_cut_short_is_no_turn_of_its_own_in_the_file_or_claude_codes_record(cli):
    body = "\n".join(["# Claude · t", "", "## You", "", "one?", "", "## Claude", "", "partly", "",
                      "## You", "", "[Request interrupted by user]", "", "## Claude", "", "the rest", "",
                      "## You", "", "two?", "", "## Claude", "", "second", ""])
    assert claude.turns(body) == [("one?", "partly\n\nthe rest"), ("two?", "second")]
    events = [{"type": "user", "uuid": "u1", "message": {"content": "one?"}},
              {"type": "assistant", "uuid": "a1", "message": {"content": [{"type": "text", "text": "partly"}]}},
              {"type": "user", "uuid": "x", "message": {"content": [{"type": "text", "text": "[Request interrupted by user]"}]}},
              {"type": "assistant", "uuid": "a1b", "message": {"content": [{"type": "text", "text": "the rest"}]}},
              {"type": "user", "uuid": "u2", "message": {"content": "two?"}},
              {"type": "assistant", "uuid": "a2", "message": {"content": [{"type": "text", "text": "second"}]}}]
    home = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "here")
    os.makedirs(home, exist_ok=True)
    path = os.path.join(home, "cut.jsonl")
    with open(path, "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    assert claude.exchanges(path) == [("one?", "partly\n\nthe rest"), ("two?", "second")]
    assert [claude.anchor("cut", k) for k in (1, 2)] == ["a1b", "a2"], "counted as the file counts them"


@pytest.mark.parametrize("title, short", [
    ("QM: MEAS", "QM: MEAS"),
    ("QM: MEAS: QBism: arXiv:1311.5253", "QM: MEAS: QBism…"),
    ("Supercalifragilisticexpialidocious, again", "Supercalifragilisticex…"),
])
def test_a_long_conversation_title_is_cut_at_a_word_before_its_turns_names(title, short):
    assert think._short_title_(title) == short


@pytest.fixture
def remembered(cli, tree, github, monkeypatch):
    """A conversation of one turn handed off to the cloud and taken back, nothing said there: its cloud session kept."""
    monkeypatch.setenv("FAKE_RECORD", "1")
    monkeypatch.setenv("FAKE_REPLY", "seen:{seen}")
    s = claude.Session(str(tree))
    s.send("apple")
    s.save()
    h = claude.CloudHandoff(s)
    h.begin()
    assert h.take_back() == (0, None) and s.cloud == "session_01FAKEcloud" and (s.cloud_seen, s.cloud_upto) == (0, 1)
    return s


def test_handed_off_again_after_the_mac_went_on_the_cloud_session_is_told_of_its_turns_not_begun_anew(remembered, cli, tree):
    s = remembered
    s.send("banana")
    s.save()
    before = len([r for r in cli.runs() if "cloud" in r])
    h = claude.CloudHandoff(s)
    h.begin()
    assert h.problem is None and s.cloud == "session_01FAKEcloud" and s.away and s.cloud_upto == 2
    assert len([r for r in cli.runs() if "cloud" in r]) == before, "no cloud session begun: the old one goes on"
    (posted,) = [r for r in cli.runs() if "posted" in r]
    assert posted["to"] == "session_01FAKEcloud" and posted["posted"].startswith(claude.HYP_MARK)
    assert "**You** (turn 2):\n\nbanana" in posted["posted"] and "(turn 1)" not in posted["posted"], "the Mac's turns since, as said"


def test_renamed_here_the_cloud_session_is_asked_to_follow_once_as_it_is_handed_off_again(remembered, cli, tree):
    s = remembered
    assert s.cloud_title == s.title(), "as it went: what the cloud knows it by"
    s.rename("Fruit")
    s.save()
    h = claude.CloudHandoff(s)
    h.begin()
    (posted,) = [r["posted"] for r in cli.runs() if "posted" in r]
    assert posted == claude.HYP_MARK + claude.RENAMED.format(title="Fruit") + " Reply only: OK."
    assert claude.Session.load(s.md_url, str(tree)).cloud_title == "Fruit", "told: kept so in its file"
    claude.CloudHandoff(s).take_back()
    claude.CloudHandoff(s).begin()
    assert len([r for r in cli.runs() if "posted" in r]) == 1, "not renamed since: nothing told"


def test_renamed_and_gone_on_here_the_cloud_is_told_both_in_one_message_the_name_first(remembered, cli, tree):
    s = remembered
    s.send("banana")
    s.rename("Fruit")
    s.save()
    claude.CloudHandoff(s).begin()
    (posted,) = [r["posted"] for r in cli.runs() if "posted" in r]
    assert posted.startswith(claude.HYP_MARK + claude.RENAMED.format(title="Fruit") + "\n\nMeanwhile the conversation")
    assert "**You** (turn 2):\n\nbanana" in posted and posted.count("Reply only") == 1


def test_turns_made_in_the_cloud_since_it_was_back_come_home_as_it_opens_and_go_on_there(remembered, cli, tree, monkeypatch):
    s = remembered
    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["cherry", "From the phone, later."]]))
    assert claude.CloudHandoff(s).sync() == (1, None), "the phone went on, the Mac not: its turn, this one's"
    assert s.path()[-1] == ("cherry", "From the phone, later.") and (s.cloud_seen, s.cloud_upto) == (1, 2)
    h = claude.CloudHandoff(s)
    h.begin()
    assert not [r for r in cli.runs() if "posted" in r], "the cloud has every turn: nothing to tell it"
    assert s.away and s.cloud == "session_01FAKEcloud"


def test_both_going_on_the_cloud_turns_come_as_a_branch_which_keeps_the_cloud_session(remembered, cli, tree, monkeypatch):
    s = remembered
    s.send("banana")  # the Mac went on...
    s.save()
    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["cherry", "From the phone, meanwhile."]]))  # ...and the phone did too
    n, branch = claude.CloudHandoff(s).sync()
    assert n == 1 and branch is not None and branch.above.md_url == s.md_url and branch.fork == 1
    assert branch.path() == [("apple", "seen:apple"), ("cherry", "From the phone, meanwhile.")], "going on from where they parted"
    assert branch.cloud == "session_01FAKEcloud" and s.cloud is None, "the cloud session the branch's now"
    assert thinkview.front_matter(open(branch.md_url).read())[0]["cloud"] == "session_01FAKEcloud", "and in its file"
    assert s.path() == [("apple", "seen:apple"), ("banana", "seen:apple|banana")], "the Mac's line as it was"
    begun = len([r for r in cli.runs() if "cloud" in r])
    h = claude.CloudHandoff(s)
    h.begin()
    assert len([r for r in cli.runs() if "cloud" in r]) == begun + 1 and s.cloud == "session_01FAKEcloud" and s.away, \
        "the Mac's line: a cloud session of its own, begun anew"


def test_a_conversation_too_long_to_write_out_is_given_the_cloud_by_its_files(cli, tree, github, monkeypatch):
    monkeypatch.setenv("FAKE_RECORD", "1")
    monkeypatch.setattr(claude, "CLOUD_TEXT_CHARS", 10)
    s = claude.Session(str(tree))
    s.send("What is alpha?")
    s.save()
    claude.CloudHandoff(s).begin()
    told = next(r["cloud"] for r in cli.runs() if "cloud" in r)
    assert f"{os.path.basename(s.md_url)} (all of its turns)" in told and "**You**" not in told


def test_two_take_backs_at_once_teleport_once(remembered, cli, monkeypatch):
    import threading

    s = remembered
    s.away = True
    monkeypatch.setenv("FAKE_CLOUD", json.dumps([["cherry", "From the phone."]]))
    teleports = lambda: len([r for r in cli.runs() if r.get("argv", [""])[0] == "--teleport"])  # noqa: E731
    before, h, got = teleports(), claude.CloudHandoff(s), []
    threads = [threading.Thread(target=lambda: got.append(h.take_back())) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert sorted(got) == [(0, None), (1, None)], "the second waits for the first, and finds it back"
    assert teleports() == before + 1
    assert s.path()[-1] == ("cherry", "From the phone.") and not s.away


def test_why_a_teleport_failed_is_what_claude_code_said_not_its_status_bar():
    screen = "Teleporting session\nError: session not found\n────────\n❯ \n◐ medium · /effort\n5-hour limit: 12% used · usage\n"
    assert claude._said_(screen) == "Teleporting session · Error: session not found"
