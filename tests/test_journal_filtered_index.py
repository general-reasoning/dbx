"""A filtered BuildJournalFrame must be renumbered 0..N-1, not keep its old labels.

`Datablock.BuildJournal` sorts the concatenated journal newest-first and resets the
index, so a label is also a position. But `BuildJournalFrame.__init__` applied its
`filter_kwargs` *after* that reset without renumbering, so a filtered journal
kept the labels its rows had in the full journal -- while `loc=` and
`BuildJournalFrame.get` still index by label.

The result: `lastbuilt()` (`journal(event='build:end').get(0)`) raised
`KeyError: 0` for any datablock whose newest journal entry was some *other* event.
That is the normal state for a datablock whose artifact was copied in rather than
built -- its newest entry is an `UNSAFE_copy_from:END`.

The failure was always loud (label 0 is label 0, so no wrong row was ever
returned silently) but it made `lastbuilt()` unusable exactly when it matters.
"""
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock, BuildJournalFrame, BuildJournalEntry


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Built(Datablock):
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('data')


@pytest.fixture
def newest_is_another_event(tmp_path):
    """Build, then write a NEWER entry of a different event.

    One journal file per instance, so the second entry has to come from a second
    instance -- writing again from the first would overwrite its build:end.
    """
    dblk = Built(datalake=str(tmp_path), spec={'x': 1})
    dblk.build()
    Built(datalake=str(tmp_path), spec={'x': 1}).write_journal_entry(
        event='UNSAFE_copy_from:END')
    return dblk


class TestFilteredIndexIsRenumbered:

    def test_unfiltered_journal_is_still_zero_based(self, newest_is_another_event):
        j = newest_is_another_event.buildjournal()
        assert list(j.index) == list(range(len(j)))

    def test_filtered_journal_is_renumbered(self, newest_is_another_event):
        j = newest_is_another_event.buildjournal(event='build:end')
        assert len(j) == 1
        assert list(j.index) == [0], "filtered journal kept its old labels"

    def test_filtered_journal_is_still_newest_first(self, tmp_path):
        # Distinct specs: build() is idempotent, so rebuilding the same identity
        # returns early and writes no second build:end.
        for x in (1, 2, 3):
            Built(datalake=str(tmp_path), spec={'x': x}).build()
        j = Built(datalake=str(tmp_path), spec={'x': 1}).buildjournal(event='build:end')
        assert len(j) == 3
        times = list(j['datetime'])
        assert times == sorted(times, reverse=True)

    def test_get_and_loc_agree_with_position(self, newest_is_another_event):
        j = newest_is_another_event.buildjournal(event='build:end')
        assert j.get(0).get('event') == 'build:end'
        assert j.iloc[0]['event'] == 'build:end'


class TestLastbuilt:

    def test_returns_the_build_end_when_a_newer_event_exists(self, newest_is_another_event):
        """The repro: this raised KeyError: 0."""
        entry = newest_is_another_event.lastbuilt()
        assert isinstance(entry, BuildJournalEntry)
        assert entry.get('event') == 'build:end'

    def test_returns_its_own_build_not_the_classs_newest(self, tmp_path):
        for x in (1, 2, 3):
            Built(datalake=str(tmp_path), spec={'x': x}).build()
        dblk = Built(datalake=str(tmp_path), spec={'x': 1})
        entry = dblk.lastbuilt()
        assert entry.get('hash') == dblk.hash
        assert entry.get('datetime') == dblk.buildjournal(event='build:end', hash=dblk.hash)['datetime'].max()

    def test_returns_the_newest_of_its_own_builds(self, tmp_path):
        Built(datalake=str(tmp_path), spec={'x': 1}).build()
        rebuilt = Built(datalake=str(tmp_path), spec={'x': 1})
        newer = rebuilt.write_journal_entry(event='build:end')
        assert rebuilt.lastbuilt().get('id') == newer

    def test_returns_none_when_nothing_was_built(self, tmp_path):
        Built(datalake=str(tmp_path), spec={'x': 1}).write_journal_entry(event='note')
        assert Built(datalake=str(tmp_path), spec={'x': 1}).lastbuilt() is None


class TestLocSelectorWithFilters:
    """`journal(event=..., loc=0)` was broken the same way `lastbuilt` was."""

    def test_loc_zero_selects_the_first_filtered_row(self, newest_is_another_event):
        entry = newest_is_another_event.buildjournal(event='build:end', loc=0)
        assert entry.get('event') == 'build:end'

    def test_loc_and_iloc_agree_on_a_filtered_journal(self, newest_is_another_event):
        dblk = newest_is_another_event
        by_loc = dblk.buildjournal(event='build:end', loc=0)
        by_iloc = dblk.buildjournal(event='build:end', iloc=0)
        assert by_loc.get('datetime') == by_iloc.get('datetime')


class TestUserSlicingKeepsPandasSemantics:
    """The renumbering is guarded on filter_kwargs, so it must not leak.

    `running()` slices with boolean masks and then indexes with `.iloc`; if
    renumbering fired on every construction, a caller relating a slice back to
    the full journal by label would silently get the wrong row.
    """

    def test_boolean_slice_keeps_original_labels(self, newest_is_another_event):
        j = newest_is_another_event.buildjournal()
        sliced = j[j['event'] == 'build:end']
        assert list(sliced.index) == [1], "a user slice was renumbered"

    def test_running_still_works(self, newest_is_another_event):
        # No build:start outstanding here, so None is the correct answer -- the
        # point is that it resolves rather than raising on the sliced frame.
        assert newest_is_another_event.running() is None

    def test_buildjournal_built_from_a_frame_without_filters_is_untouched(
            self, newest_is_another_event):
        j = newest_is_another_event.buildjournal()
        raw = j[j['event'] == 'build:end']
        assert list(BuildJournalFrame(raw).index) == [1]


class TestRunning:
    """`running()` is this datablock's own newest build, still without its `build:end`."""

    def test_another_datablocks_build_is_not_this_ones(self, tmp_path):
        Built(datalake=str(tmp_path), spec={'x': 2}).write_journal_entry(event='build:start')
        assert Built(datalake=str(tmp_path), spec={'x': 1}).running() is None

    def test_a_build_started_and_not_ended_is_running(self, tmp_path):
        dblk = Built(datalake=str(tmp_path), spec={'x': 1})
        dblk.write_journal_entry(event='build:start')
        entry = dblk.running()
        assert entry.get('event') == 'build:start' and entry.get('hash') == dblk.hash

    def test_a_rebuild_is_running_though_the_datablock_was_built_before(self, tmp_path):
        Built(datalake=str(tmp_path), spec={'x': 1}).build()
        dblk = Built(datalake=str(tmp_path), spec={'x': 1})
        dblk.write_journal_entry(event='build:start')
        assert dblk.running() is not None

    def test_a_start_that_never_ended_is_over_once_a_later_build_ended(self, tmp_path):
        Built(datalake=str(tmp_path), spec={'x': 1}).write_journal_entry(event='build:start')
        Built(datalake=str(tmp_path), spec={'x': 1}).build()
        assert Built(datalake=str(tmp_path), spec={'x': 1}).running() is None
