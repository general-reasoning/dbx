"""hyp's `view`: a DATADIR's pictures and videos found, one picked, and shown in a window of its own."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

pygame = pytest.importorskip("pygame", reason="hyp is the [hyp] extra")

from dbx.datablocks import DATADICT, DATADIR, DATAFILE, Datablock
from hyp import mediaview

pygame.init()


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


def _picture_(path, color=(200, 60, 40), size=(8, 6)):
    surf = pygame.Surface(size)
    surf.fill(color)
    pygame.image.save(surf, path)


class Shown(Datablock):
    TOPICS = {'config': DATADICT('config.yaml', n='int'),
              'images': DATADIR(DATAFILE('{case}.png'), over={'case': "the cases, by name"}),
              'viz': DATADIR(DATAFILE('{case}.mp4'), over={'case': "the cases, by name"}),
              'logs': DATADIR(DATAFILE('{case}.txt'), over={'case': "the cases, by name"})}

    def __build__(self):
        with open(self.path('config', ensure_dirpath=True), 'w') as f:
            f.write('n: 1\n')
        images = self.path('images', ensure_dirpath=True)
        os.makedirs(images, exist_ok=True)
        _picture_(os.path.join(images, 'second.png'), (40, 160, 90))
        _picture_(os.path.join(images, 'first.png'))
        viz = self.path('viz', ensure_dirpath=True)
        os.makedirs(viz, exist_ok=True)
        with open(os.path.join(viz, 'first.mp4'), 'wb') as f:
            f.write(b'not a real video, and never decoded here')
        logs = self.path('logs', ensure_dirpath=True)
        os.makedirs(logs, exist_ok=True)
        with open(os.path.join(logs, 'first.txt'), 'w') as f:
            f.write('nothing to look at')


@pytest.fixture
def entry(tmp_path):
    dblk = Shown(datalake=str(tmp_path))
    dblk.build()
    return dblk.buildjournal(event='build:end').get(0)


def test_what_a_file_is_viewed_as_is_read_from_its_suffix():
    assert mediaview.kind('a/b/c.JPG') == 'picture' and mediaview.kind('x.png') == 'picture'
    assert mediaview.kind('x.mp4') == 'video' and mediaview.kind('a/x.mov') == 'video'
    assert mediaview.kind('x.yaml') == 'data' and mediaview.kind('a/x.json') == 'data'
    assert mediaview.kind('x.txt') is None and mediaview.kind('x') is None


def test_the_datadirs_offered_are_those_declaring_a_picture_or_a_video(entry):
    """Read from the TOPICS, off no filesystem: a DATADIR of texts is no use to this window."""
    assert [name for name, _ in mediaview.topics(entry)] == ['images', 'viz']


def test_each_datadirs_files_are_listed_by_name_at_their_recorded_paths(entry):
    found = mediaview.files(entry)
    assert sorted(found) == ['images', 'viz']
    assert [name for name, _ in found['images']] == ['first.png', 'second.png'], "by name"
    assert all(os.path.isfile(path) for _, path in found['images'])
    assert [name for name, _ in found['viz']] == ['first.mp4']
    assert list(mediaview.files(entry, ['viz'])) == ['viz'], "only the topic asked for"


def test_a_picture_is_read_as_its_bytes_and_a_video_as_a_local_file(entry):
    found = mediaview.files(entry)
    how, data = mediaview.read(entry, found['images'][0][1])
    assert how == 'picture' and isinstance(data, bytes) and data[:4] == b'\x89PNG'
    how, local = mediaview.read(entry, found['viz'][0][1])
    assert how == 'video' and os.path.isfile(local) and local.endswith('.mp4')
    assert open(local, 'rb').read() == b'not a real video, and never decoded here', "copied whole, for ffmpeg to open"
    os.unlink(local)


def test_a_picture_window_shows_it_scaled_into_the_window_and_closes_on_escape(entry):
    found = mediaview.files(entry)
    _, data = mediaview.read(entry, found['images'][0][1])
    window = mediaview.MediaViewer("first.png")
    assert window.message is not None, "reading, until it is given what was read"
    window.set_picture(data)
    assert window.message is None and window.picture.get_size() == (8, 6)
    assert window.animating() is False, "a picture is still"
    surf = pygame.Surface((900, 700))
    window.draw(surf, pygame.font.Font(None, 16), pygame.font.Font(None, 16))
    assert window.header_bottom > 0 and window.rect.width > 0
    shown = window._scaled_[1]
    assert shown.get_width() > 8 and shown.get_height() / shown.get_width() == pytest.approx(6 / 8, abs=0.01), \
        "scaled into the window, its shape kept"
    assert shown.get_width() <= window.rect.width and shown.get_height() <= window.rect.height
    assert window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)) == "close"


def test_a_picture_that_cannot_be_read_is_said_rather_than_raised():
    window = mediaview.MediaViewer("broken.png")
    window.set_picture(b'not a picture')
    assert window.picture is None and "not shown" in window.message
    surf = pygame.Surface((400, 300))
    window.draw(surf, pygame.font.Font(None, 16), pygame.font.Font(None, 16))


def test_a_video_window_plays_pauses_steps_and_scrubs(monkeypatch):
    """Its decoder stubbed: ffmpeg is not run in the suite, and the window's own play is what is under test."""

    class Fake:
        def __init__(self, path):
            self.path, self.fps, self.n, self.closed = path, 10.0, 50, False
            self.asked = []

        def frame(self, i):
            self.asked.append(i)
            return pygame.Surface((16, 9))

        def close(self):
            self.closed = True

    monkeypatch.setattr(mediaview, "Video", Fake)
    now = [100.0]
    monkeypatch.setattr(mediaview.time, "monotonic", lambda: now[0])
    window = mediaview.MediaViewer("first.mp4")
    window.set_video("/tmp/none.mp4")
    assert window.playing and window.animating(), "it plays as it opens"

    surf, font = pygame.Surface((900, 700)), pygame.font.Font(None, 16)
    now[0] += 0.5                                     # half a second at 10 fps: five frames on
    window.draw(surf, font, font)
    assert window.video.asked[-1] == 5 and window.bar.width > 0

    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
    assert not window.playing and not window.animating()
    now[0] += 10
    window.draw(surf, font, font)
    assert window.video.asked[-1] == 5, "paused: the same frame, however long it is left"

    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
    window.draw(surf, font, font)
    assert window.video.asked[-1] == 6
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_HOME))
    window.draw(surf, font, font)
    assert window.video.asked[-1] == 0

    # The bar under it, dragged: the frame at that fraction of the whole.
    middle = (window.bar.x + window.bar.width // 2, window.bar.centery)
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=middle))
    window.draw(surf, font, font)
    assert window.video.asked[-1] == pytest.approx(24, abs=1) and not window.playing
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=middle))
    assert not window.scrubbing

    assert window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)) == "close"
    assert window.video.closed, "its decoder closes with the window"


def test_a_video_with_no_decoder_installed_says_what_to_install(monkeypatch):
    def missing(path):
        raise ImportError("No module named 'imageio'")

    monkeypatch.setattr(mediaview, "Video", missing)
    window = mediaview.MediaViewer("first.mp4")
    window.set_video("/tmp/none.mp4")
    assert window.video is None and "imageio-ffmpeg" in window.message


def test_the_video_file_it_read_from_is_deleted_with_the_window(tmp_path, monkeypatch):
    local = tmp_path / "copy.mp4"
    local.write_bytes(b'x')
    monkeypatch.setattr(mediaview, "Video", lambda path: None)
    window = mediaview.MediaViewer("copy.mp4")
    window.set_video(str(local))
    window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert not local.exists()


def test_the_view_menu_offers_each_datadir_and_a_pick_opens_the_file_in_a_window(tmp_path, monkeypatch):
    """The whole way through, as the window asks it: the menu's items, the files of the one picked, and the picture shown."""
    from types import SimpleNamespace

    from hyp import dbxpipelines
    from hyp.app import Worker

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    dblk = Shown(datalake=str(tmp_path))
    dblk.build()
    row = dict(dblk.buildjournal(event='build:end').iloc[0])

    # Nothing read as it opens -- the pipeline journal is no part of this -- and what the window asks, read inline.
    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker())
    app.run_async = lambda fn, then, failed=None: then(fn())
    app.run_loading = lambda fn, then, failed=None, title=None: then(fn(lambda *a, **k: None))
    window = SimpleNamespace(row=row)
    items = app._view_items_(window)
    assert ('config', ('config',)) in items, "the DATADICTs are still there"
    assert [v for text, v in items if v[0] == dbxpipelines.MEDIA] == [(dbxpipelines.MEDIA, 'images'), (dbxpipelines.MEDIA, 'viz')]

    app._view_(row, (dbxpipelines.MEDIA, 'images'))
    assert [text for text, _ in app.popup.current()] == ['first.png', 'second.png'], "a menu of its files, at the mouse"

    app.popup.select(app.popup.current()[0][1])
    shown = app.viewers[-1]
    assert isinstance(shown, mediaview.MediaViewer) and shown.picture.get_size() == (8, 6)
    assert shown.title.startswith("first.png")

    # The list stays up, to look at one file after another; the next takes the open window's place.
    assert app.popup.pinned and app.popup.open
    app.popup.select(app.popup.current()[1][1])
    assert app.viewers[-1] is not shown and app.viewers[-1].title.startswith("second.png")
    assert len([v for v in app.viewers if isinstance(v, mediaview.MediaViewer)]) == 1, "one window, not a pile"


class Summarized(Datablock):
    """One whose topic is a json file of its own, in no DATADIR, beside one that holds text."""
    VERSION = '0'
    TOPICS = {'summary': DATAFILE('summary.json'),
              'notes': DATAFILE('notes.txt')}

    def __build__(self):
        with open(self.path('summary', ensure_dirpath=True), 'w') as f:
            f.write('{"left": {"n": 112}}')
        with open(self.path('notes', ensure_dirpath=True), 'w') as f:
            f.write('none')


def test_the_view_menu_opens_a_topic_that_is_one_file_with_no_list_between(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hyp import dbxpipelines
    from hyp.app import Worker

    monkeypatch.setenv("DBX_DATALAKE", str(tmp_path))
    dblk = Summarized(datalake=str(tmp_path))
    dblk.build()
    row = dict(dblk.buildjournal(event='build:end').iloc[0])
    monkeypatch.setattr(dbxpipelines.HypDbxJournal, "run_async", lambda self, fn, then, failed=None: None)
    app = dbxpipelines.HypDbxJournal(engine=None, worker=Worker())
    got = []
    app.run_async = lambda fn, then, failed=None: (got.append(fn()), then(got[-1]))

    items = app._view_items_(SimpleNamespace(row=row))
    assert [text for text, _ in items] == ["summary   summary.json"], "named by its file; a text is not viewed"
    app._view_(row, items[0][1])
    assert app.popup is None, "no list of one file"
    assert isinstance(app.viewers[-1], dbxpipelines._DataViewer_)
    assert "| left.n | 112 |" in got[0][0]


def _mp4_(path, frames=30, size=(64, 48), fps=10):
    """A video of *frames* frames, the *i*th redder than the one before: ffmpeg's own writer."""
    import numpy as np

    iio = pytest.importorskip("imageio_ffmpeg", reason="videos are decoded by the hyp extra's imageio-ffmpeg")
    width, height = size
    writer = iio.write_frames(str(path), size, fps=fps)
    writer.send(None)
    for i in range(frames):
        frame = np.zeros((height, width, 3), np.uint8)
        frame[:, :, 0] = i * 8
        writer.send(frame.tobytes())
    writer.close()


def test_a_real_video_is_read_frame_by_frame_forward_and_seeked_backward(tmp_path):
    """The decoder itself, over a file ffmpeg wrote: each frame is redder than the one before, so which one it is shows."""
    _mp4_(tmp_path / "t.mp4")
    video = mediaview.Video(str(tmp_path / "t.mp4"))
    assert video.fps == 10 and video.size == (64, 48) and video.n == 30

    def red(i):
        return video.frame(i).get_at((0, 0))[0]

    assert red(0) == pytest.approx(0, abs=4)
    assert red(1) == pytest.approx(8, abs=4), "the next frame, read forward"
    assert red(20) == pytest.approx(160, abs=8), "a jump: the file opened again at that second"
    assert red(5) == pytest.approx(40, abs=8), "backward, which ffmpeg cannot do but a new reader can"
    assert video.frame(29) is not None and video.frame(100) is video.frame(29), "past its end: its last frame"
    video.close()
    assert video.frames is None


def test_a_real_video_plays_in_a_window(tmp_path, monkeypatch):
    _mp4_(tmp_path / "t.mp4")
    now = [100.0]
    monkeypatch.setattr(mediaview.time, "monotonic", lambda: now[0])
    window = mediaview.MediaViewer("t.mp4")
    window.set_video(str(tmp_path / "t.mp4"))
    assert window.video is not None and window.message is None
    surf, font = pygame.Surface((900, 700)), pygame.font.Font(None, 16)
    window.draw(surf, font, font)
    now[0] += 1.0                                    # a second at 10 fps
    window.draw(surf, font, font)
    assert window.video.at == 10
    assert window.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)) == "close"
    assert not os.path.exists(str(tmp_path / "t.mp4")), "the window deletes the file it was given, its own copy"


def _video_window_(monkeypatch, now):
    """A window over a stubbed decoder of 50 frames at 10 fps, drawn once so that its controls are placed."""

    class Fake:
        def __init__(self, path):
            self.path, self.fps, self.n, self.closed = path, 10.0, 50, False
            self.asked = []

        def frame(self, i):
            self.asked.append(i)
            return pygame.Surface((16, 9))

        def close(self):
            self.closed = True

    monkeypatch.setattr(mediaview, "Video", Fake)
    monkeypatch.setattr(mediaview.time, "monotonic", lambda: now[0])
    window = mediaview.MediaViewer("first.mp4")
    window.set_video("/tmp/none.mp4")
    surf, font = pygame.Surface((900, 700)), pygame.font.Font(None, 16)
    window.draw(surf, font, font)
    return window, (lambda: window.draw(surf, font, font))


def test_a_video_has_a_button_per_control_under_it(monkeypatch):
    now = [100.0]
    window, redraw = _video_window_(monkeypatch, now)
    assert [name for name, _ in window.buttons] == list(mediaview.CONTROLS)
    boxes = [box for _, box in window.buttons]
    assert all(box.width == mediaview.BUTTON for box in boxes), "a square each"
    assert [b.x for b in boxes] == sorted(b.x for b in boxes), "left to right, in CONTROLS' order"
    assert window.bar.x > boxes[-1].right, "the scrub bar runs on from them"
    assert window.bar.right <= window.rect.right


def test_clicking_the_play_button_pauses_it_and_clicking_it_again_plays_it(monkeypatch):
    now = [100.0]
    window, redraw = _video_window_(monkeypatch, now)
    play = dict(window.buttons)["play"]
    assert window.playing

    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=play.center))
    assert not window.playing and not window.animating()
    now[0] += 2
    redraw()
    assert window.video.asked[-1] == 0, "paused where it was"

    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=play.center))
    assert window.playing
    now[0] += 1
    redraw()
    assert window.video.asked[-1] == 10, "a second on at ten frames a second"


def test_the_step_and_start_buttons_pause_it_where_they_land(monkeypatch):
    now = [100.0]
    window, redraw = _video_window_(monkeypatch, now)
    boxes = dict(window.buttons)

    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=boxes["on"].center))
    redraw()
    assert not window.playing and window.video.asked[-1] == 1
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=boxes["on"].center))
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=boxes["back"].center))
    redraw()
    assert window.video.asked[-1] == 1
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=boxes["start"].center))
    redraw()
    assert window.video.asked[-1] == 0 and not window.playing


def test_a_click_on_a_control_is_not_taken_for_a_scrub(monkeypatch):
    """The buttons sit on the same row as the bar: a click on one works it, and does not seek."""
    now = [100.0]
    window, redraw = _video_window_(monkeypatch, now)
    window.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=dict(window.buttons)["play"].center))
    assert not window.scrubbing and window.at == 0.0


def test_the_window_draws_with_the_mouse_over_its_x(monkeypatch):
    """What crashed on 2026-12-09: the x's rect, renamed when `close` became the method that lets go of the decoder."""
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (0, 0))
    window = mediaview.MediaViewer("first.png")
    surf, font = pygame.Surface((900, 700)), pygame.font.Font(None, 16)
    window.draw(surf, font, font)
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: window.closer.center)
    window.draw(surf, font, font)                    # hot: the fill behind the x, which took the method before
    assert window.closer.width == 24


def test_a_read_the_window_waits_on_veils_it_and_esc_interrupts_it(monkeypatch):
    """`run_loading`: the window loads while it runs, as on an engine job, and Esc stops it where it reports."""
    import threading
    import time
    from types import SimpleNamespace

    from hyp.app import Hyp, Interrupted

    app = Hyp.__new__(Hyp)
    app.worker = SimpleNamespace(pending=0, events=__import__("queue").Queue(), cancel=lambda: None,
                                 status=lambda *a: None)
    app.foreground, app.foreground_cancels, app.error = 0, 0, None
    started, stopped = threading.Event(), []

    def slow(progress):
        started.set()
        while True:
            try:
                progress("working")
            except Interrupted:
                stopped.append(True)
                raise
            time.sleep(0.01)

    app.run_loading(slow, lambda r: None)
    started.wait(5)
    assert app.loading()
    app.interrupt()
    for _ in range(500):
        if stopped:
            break
        time.sleep(0.01)
    assert stopped
