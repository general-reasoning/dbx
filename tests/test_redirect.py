"""A redirected datablock reads somewhere else, through its own `path()`.

`UNSAFE_redirect()` records, in the journal and nowhere else, where this
datablock's topics live instead: a `filter` selecting a journal entry whose paths
become this datablock's (optionally re-keyed by a `topic_map`), or `paths`
naming them outright. `Datablock.path` then answers with those, so
everything that resolves through it — `read`, `valid`, `ls`, `list`,
`size` — describes the data actually being read, with no knowledge of
redirection anywhere in the way.
"""
import os

import pandas as pd
import pytest
from dataclasses import dataclass
from unittest.mock import patch

from dbx.datablocks import DIRTOPIC, Datablock, BuildJournalEntry, LogVolume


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
            f.write(f"data-{self.var.x}")

    def __read__(self, topic):
        with open(self.path(topic)) as f:
            return f.read()


class TwoTopics(Built):
    TOPICS = {'output': 'output.txt', 'notes': 'notes.txt'}

    def __build__(self):
        super().__build__()
        with open(self.path('notes', ensure_dirpath=True), 'w') as f:
            f.write(f"notes-{self.var.x}")


class Renamed(Built):
    """The same data under a different topic name."""
    TOPICS = {'result': 'output.txt'}

    def __build__(self):
        with open(self.path('result', ensure_dirpath=True), 'w') as f:
            f.write(f"data-{self.var.x}")


def dblk(tmp_path, x=1, cls=Built, **kwargs):
    return cls(datalake=str(tmp_path), spec={'x': x}, **kwargs)


@pytest.fixture
def source(tmp_path):
    """A built datablock, and the entry_code of the entry recording that build."""
    b = dblk(tmp_path, x=1)
    b.build()
    return b, b.buildjournal(loc=0).pretty.id


@pytest.fixture
def broken(tmp_path):
    """A datablock of its own hash whose data was never written."""
    return dblk(tmp_path, x=2)


class TestTheRecordedRedirection:

    def test_a_filter_records_the_entry_id(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.buildjournal(loc=0).pretty.redirection == code

    def test_a_topic_map_travels_with_it(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code},
                               topic_map={'output': 'result'}, OVERRIDE=True)
        assert broken.buildjournal(loc=0).pretty.redirection == code

    def test_paths_are_recorded_as_a_dict(self, broken):
        broken.UNSAFE_redirect(paths={'output': '/data/out.txt'}, OVERRIDE=True)
        assert broken.buildjournal(loc=0).pretty.redirection == {'output': '/data/out.txt'}

    def test_it_lives_in_the_journal_not_in_a_file(self, broken):
        broken.UNSAFE_redirect(paths={'output': '/data/out.txt'}, OVERRIDE=True)
        assert broken.buildjournal()['redirection'].iloc[0] == str({'output': '/data/out.txt'})

    def test_an_ordinary_entry_records_none(self, tmp_path):
        dblk(tmp_path).write_journal_entry(event='note')
        assert dblk(tmp_path).buildjournal(loc=0).pretty.redirection is None

    def test_it_returns_true_on_success(self, broken):
        res = broken.UNSAFE_redirect(paths={'output': '/x'}, OVERRIDE=True)
        assert res is True
        assert broken.buildjournal(loc=0).get('event') == 'UNSAFE_redirect'

    def test_it_does_not_overwrite_an_earlier_entry_of_the_same_instance(self, broken):
        broken.write_journal_entry(event='build:end')
        broken.UNSAFE_redirect(paths={'output': '/x'}, OVERRIDE=True)
        assert set(broken.buildjournal()['event']) == {'build:end', 'UNSAFE_redirect'}


@pytest.mark.pinned
class TestRedirectedAgreesWithGetRedirection:
    """`redirected()` is the cheap question, `get_redirection()` the full one.

    They must not disagree. A caller branches on the cheap one and then resolves
    through the full one, so a datablock that answers True here and None there takes
    the redirected path and finds no paths to read -- and the disagreement is
    invisible, because neither call errors.
    """

    def test_an_empty_redirection_dir_is_not_a_redirection(self, broken):
        """`paths.yaml` is the record. A `.redirection/` holding nothing is what a
        cleared redirection, or a write that failed after the directory was made,
        leaves behind."""
        os.makedirs(os.path.join(broken.anchorkeypath, '.redirection'), exist_ok=True)
        assert broken.get_redirection() is None
        assert broken.redirected() is False

    def test_both_see_a_recorded_redirection(self, broken):
        broken.UNSAFE_redirect(paths={'output': '/data/out.txt'}, OVERRIDE=True)
        assert broken.redirected() is True
        assert broken.get_redirection() is not None


class TestTheArguments:

    def test_no_arguments_does_no_redirection(self, broken):
        assert broken.UNSAFE_redirect(OVERRIDE=True) is False

    def test_filter_takes_precedence_over_paths_if_matched(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, paths={'output': '/fallback/x'}, OVERRIDE=True)
        assert broken.path('output') == src.path('output')

    def test_an_empty_filter_is_rejected(self, broken):
        """It would match every entry, and so redirect to whatever was last written."""
        with pytest.raises(ValueError):
            broken.UNSAFE_redirect(filter={}, OVERRIDE=True)

    def test_an_empty_paths_is_rejected(self, broken):
        with pytest.raises(ValueError):
            broken.UNSAFE_redirect(paths={}, OVERRIDE=True)

    def test_topic_map_is_warning_logged_if_paths_used(self, broken, capsys):
        capsys.readouterr()
        broken.UNSAFE_redirect(paths={'output': '/x'}, topic_map={'a': 'b'}, OVERRIDE=True)
        assert broken.buildjournal(loc=0).pretty.redirection == {'output': '/x'}
        assert 'ignoring it' in capsys.readouterr().out

    def test_it_asks_before_writing(self, broken):
        broken.write_journal_entry(event='note')     # so there is a journal to inspect
        with patch('builtins.input', return_value='n') as ask:
            assert broken.UNSAFE_redirect(paths={'output': '/x'}) is False
        ask.assert_called()
        assert list(broken.buildjournal()['event']) == ['note']

    def test_override_does_not_ask(self, broken):
        with patch('builtins.input') as ask:
            broken.UNSAFE_redirect(paths={'output': '/x'}, OVERRIDE=True)
        ask.assert_not_called()


class TestPathIsWhatRedirects:
    """Everything else follows from this one."""

    def test_path_answers_with_the_redirected_location(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.path('output') == src.path('output')

    def test_paths_given_outright_are_answered_verbatim(self, broken, tmp_path):
        target = tmp_path / 'elsewhere' / 'thing.txt'
        broken.UNSAFE_redirect(paths={'output': str(target)}, OVERRIDE=True)
        assert broken.path('output') == str(target)

    def test_an_unredirected_datablock_answers_with_its_own(self, tmp_path):
        b = dblk(tmp_path)
        assert b.path('output').startswith(b.anchorkeypath)

    def test_the_local_path_is_never_redirected(self, source, broken):
        """The local cache is this datablock's own, wherever it reads from."""
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.path('output', local=True).startswith(broken.localanchorkeypath)

    def test_a_redirected_path_is_not_ensured(self, broken, tmp_path):
        """Creating directories inside another datablock's data is not this datablock's business.

        Refused rather than quietly skipped: ensure_dirpath=True is how this
        codebase asks for somewhere to WRITE, and not creating the directory
        does not stop the write when the other datablock's directory is already
        there -- which, it having been built, it is.
        """
        target = tmp_path / 'elsewhere' / 'thing.txt'
        broken.UNSAFE_redirect(paths={'output': str(target)}, OVERRIDE=True)
        with pytest.raises(ValueError, match='REDIRECTED'):
            broken.path('output', ensure_dirpath=True)
        assert not target.parent.exists()

    def test_dirpath_follows_a_file_topic_to_its_parent(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.dirpath('output') == os.path.dirname(src.path('output'))

    def test_dirpath_of_a_directory_topic_is_the_path_itself(self, tmp_path):
        class Dir(Built):
            TOPICS = {'output': DIRTOPIC}

        target = tmp_path / 'elsewhere'
        b = dblk(tmp_path, x=2, cls=Dir)
        b.UNSAFE_redirect(paths={'output': str(target)}, OVERRIDE=True)
        assert b.dirpath('output') == str(target)

    def test_an_unmapped_topic_keeps_its_own_path(self, tmp_path):
        """A partial redirection redirects only what it names."""
        b = dblk(tmp_path, x=2, cls=TwoTopics)
        b.UNSAFE_redirect(paths={'output': '/elsewhere/out.txt'}, OVERRIDE=True)
        assert b.path('output') == '/elsewhere/out.txt'
        assert b.path('notes').startswith(b.anchorkeypath)


class TestReadingFollows:

    def test_by_filter(self, source, broken):
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.read('output') == 'data-1'

    def test_by_a_filter_matching_many_entries(self, tmp_path):
        """A filter names a set on purpose; the newest member answers."""
        dblk(tmp_path, x=1).build()
        dblk(tmp_path, x=3).build()
        broken = dblk(tmp_path, x=2)
        broken.UNSAFE_redirect(filter={'event': 'build:end'}, OVERRIDE=True)
        assert broken.read('output') == 'data-3'

    def test_by_paths(self, source, broken):
        src, _ = source
        broken.UNSAFE_redirect(paths={'output': src.path('output')}, OVERRIDE=True)
        assert broken.read('output') == 'data-1'

    def test_a_filter_follows_a_rebuild_where_an_entry_code_does_not(self, tmp_path):
        src = dblk(tmp_path, x=1)
        src.build()
        broken = dblk(tmp_path, x=2)
        broken.UNSAFE_redirect(filter={'hash': src.hash, 'event': 'build:end'}, OVERRIDE=True)
        assert broken.read('output') == 'data-1'

        rebuilt = Built(datalake=str(tmp_path), spec={'x': 1})
        with open(rebuilt.path('output', ensure_dirpath=True), 'w') as f:
            f.write('data-1-rebuilt')
        rebuilt.write_journal_entry(event='build:end')
        assert dblk(tmp_path, x=2).read('output') == 'data-1-rebuilt'

    def test_the_reader_needs_no_knowledge_of_it(self, source, broken):
        """__read__ resolves self.path(topic), which is where this happens."""
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert type(broken).__read__ is Built.__read__
        assert broken.read('output') == 'data-1'

    def test_the_topic_is_still_validated_first(self, source, broken):
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        with pytest.raises(KeyError):
            broken.read('nosuchtopic')


class TestTopicMap:
    """`{'mine': 'theirs'}`: my topic is that entry's."""

    @pytest.fixture
    def renamed_source(self, tmp_path):
        """Under Built's anchor: a filter selects from the journal of the datablock
        doing the redirecting, and a journal is per anchor."""
        src = Renamed(datalake=str(tmp_path), spec={'x': 1}, anchor=Built(datalake=str(tmp_path)).anchor)
        src.build()
        return src, src.buildjournal(loc=0).pretty.id

    def test_a_topic_reads_from_the_mapped_one(self, renamed_source, broken):
        src, code = renamed_source
        broken.UNSAFE_redirect(filter={'entry_code': code},
                               topic_map={'output': 'result'}, OVERRIDE=True)
        assert broken.path('output') == src.path('result')
        assert broken.read('output') == 'data-1'

    def test_without_it_the_name_does_not_line_up(self, renamed_source, broken):
        _, code = renamed_source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.path('output').startswith(broken.anchorkeypath)

    def test_an_unmentioned_topic_keeps_its_name(self, tmp_path):
        """Topics line up by name to begin with; the map only adds to that."""
        src = TwoTopics(datalake=str(tmp_path), spec={'x': 1})
        src.build()
        code = src.buildjournal(loc=0).pretty.id
        b = dblk(tmp_path, x=2, cls=TwoTopics)
        b.UNSAFE_redirect(filter={'entry_code': code},
                          topic_map={'output': 'notes'}, OVERRIDE=True)
        assert b.read('output') == 'notes-1'    # mapped
        assert b.read('notes') == 'notes-1'     # its own name, still the entry's

    def test_a_mapping_the_other_side_lacks_leaves_its_topic_alone(self, source, broken, capsys):
        """Asked for `nosuchtopic` and given `output` instead is the one answer
        that is certainly wrong, so the topic is left unredirected."""
        _, code = source
        capsys.readouterr()
        broken.UNSAFE_redirect(filter={'entry_code': code},
                               topic_map={'output': 'nosuchtopic'}, OVERRIDE=True)
        out = capsys.readouterr().out
        assert broken.path('output').startswith(broken.anchorkeypath)
        assert 'left unredirected' in out


class TestValidity:

    def test_a_redirected_datablock_is_valid_when_the_data_it_reads_is(self, source, broken):
        _, code = source
        assert not broken.valid()
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.valid()

    def test_it_is_invalid_when_the_redirected_to_data_is_gone(self, broken, tmp_path):
        broken.UNSAFE_redirect(paths={'output': str(tmp_path / 'nothing.txt')}, OVERRIDE=True)
        assert not broken.valid()

    def test_valid_goes_through_the_hook(self, tmp_path):
        class Fussy(Built):
            def __valid__(self, path=None):
                return False

        assert not Fussy(datalake=str(tmp_path), spec={'x': 1}).build().valid()

    def test_the_hook_is_given_no_path_without_a_redirection(self, tmp_path):
        seen = []

        class Watching(Built):
            def __valid__(self, path=None):
                seen.append(path)
                return super().__valid__(path=path)

        Watching(datalake=str(tmp_path), spec={'x': 1}).valid()
        assert seen == [None]

    def test_the_hook_is_given_the_redirected_to_datablock_dir(self, source, tmp_path):
        src, code = source
        seen = []

        class Watching(Built):
            def __valid__(self, path=None):
                seen.append(path)
                return super().__valid__(path=path)

        b = Watching(datalake=str(tmp_path), spec={'x': 2}, anchor=src.anchor)
        b.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        b.valid()
        assert seen == [src.anchorkeypath]

    def test_paths_name_no_datablock_dir_so_the_hook_gets_none(self, broken, tmp_path):
        seen = []

        class Watching(Built):
            def __valid__(self, path=None):
                seen.append(path)
                return super().__valid__(path=path)

        b = Watching(datalake=str(tmp_path), spec={'x': 2})
        b.UNSAFE_redirect(paths={'output': str(tmp_path / 'x.txt')}, OVERRIDE=True)
        b.valid()
        assert seen == [None]


class TestListingsFollow:

    def test_ls_lists_the_redirected_to_directory(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.ls('output') == src.ls('output')

    def test_size_measures_the_data_it_reads(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.size('output') == src.size('output') > 0

    def test_list_describes_the_data_it_reads(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert [e['name'] for e in broken.list('output')] == [e['name'] for e in src.list('output')]


class TestBuildDeclines:
    """Its reads answer from elsewhere, so nothing would read what it built."""

    def test_it_does_not_build(self, source, broken):
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        broken.build()
        assert not os.path.exists(os.path.join(broken.anchorkeypath, 'output', 'output.txt'))

    def test_it_is_announced_in_verbose_only(self, source, broken, capsys, monkeypatch):
        """VERBOSE, not INFO: a tree adopting thousands of tablets said so a line each."""
        from dbx.journals import Datalog
        monkeypatch.delenv('DBX_LOG_VERBOSE', raising=False)
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        capsys.readouterr()
        broken.build()
        assert 'BUILD ELIDED' not in capsys.readouterr().out
        with Datalog(verbose=True):
            broken.build()
        out = capsys.readouterr().out
        assert 'BUILD ELIDED' in out and 'VERBOSE' in out

    def test_it_journals_no_build(self, source, broken):
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        broken.build()
        assert set(broken.buildjournal(hash=broken.hash)['event']) == {'UNSAFE_redirect'}

    def test_build_tree_does_not_rebuild_it(self, source, tmp_path):
        _, code = source
        broken = dblk(tmp_path, x=2)
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        broken.build_tree()
        assert dblk(tmp_path, x=2).read('output') == 'data-1'

    def test_redirect_off_builds_and_reads_its_own(self, source, tmp_path):
        _, code = source
        dblk(tmp_path, x=2).UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        b = dblk(tmp_path, x=2, redirect=False)
        b.build()
        assert b.read('output') == 'data-2'

    def test_an_unredirected_datablock_builds(self, tmp_path):
        b = dblk(tmp_path, x=5)
        b.build()
        assert b.valid() and b.read('output') == 'data-5'


class TestResolution:

    def test_the_latest_redirection_wins(self, tmp_path):
        """A redirection is a correction: the newest is the one still meant."""
        dblk(tmp_path, x=1).build()
        dblk(tmp_path, x=3).build()
        first = dblk(tmp_path, x=1).buildjournal(hash=dblk(tmp_path, x=1).hash, loc=0).pretty.id
        second = dblk(tmp_path, x=3).buildjournal(hash=dblk(tmp_path, x=3).hash, loc=0).pretty.id
        dblk(tmp_path, x=2).UNSAFE_redirect(filter={'entry_code': first}, OVERRIDE=True)
        dblk(tmp_path, x=2).UNSAFE_redirect(filter={'entry_code': second}, OVERRIDE=True)
        assert dblk(tmp_path, x=2).read('output') == 'data-3'

    def test_it_is_resolved_once(self, source, tmp_path):
        _, code = source
        b = dblk(tmp_path, x=2)
        b.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        fresh = dblk(tmp_path, x=2)
        with patch.object(fresh, 'buildjournal', wraps=fresh.buildjournal) as reads:
            fresh.path('output')
            assert reads.call_count == 0
            _ = fresh.redirection
            resolving = reads.call_count
            assert resolving > 0
            _ = fresh.redirection
            assert reads.call_count == resolving

    def test_an_unredirected_datablock_does_not_read_the_anchors_journal(self, source, tmp_path):
        """path() asks on first use, and a table of a thousand tablets asks a
        thousand times: the question has to be answerable from this datablock's own
        journal directory, not by globbing every entry under the anchor."""
        b = dblk(tmp_path, x=7)
        with patch.object(b, 'buildjournal', wraps=b.buildjournal) as whole_journal:
            b.path('output')
            assert b.redirection is None
        whole_journal.assert_not_called()

    def test_a_redirected_datablock_reads_it_once_to_resolve_the_filter(self, source, tmp_path):
        _, code = source
        b = dblk(tmp_path, x=2)
        b.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        fresh = dblk(tmp_path, x=2)
        with patch.object(fresh, 'buildjournal', wraps=fresh.buildjournal) as whole_journal:
            _ = fresh.redirection
            _ = fresh.redirection
        assert whole_journal.call_count == 1

    def test_the_journal_is_not_kept_alive_by_the_cache(self, source, broken):
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        broken.read('output')
        assert not any(isinstance(v, pd.DataFrame) for v in vars(broken).values())

    def test_it_is_announced_when_it_resolves(self, source, tmp_path, capsys):
        _, code = source
        b = dblk(tmp_path, x=2)
        b.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        fresh = dblk(tmp_path, x=2, verbose=True)
        capsys.readouterr()
        _ = fresh.redirection
        out = capsys.readouterr().out
        assert 'REDIRECTION' in out and 'VERBOSE' in out

    def test_a_later_redirection_is_not_seen_by_an_instance_that_looked(self, tmp_path):
        dblk(tmp_path, x=1).build()
        dblk(tmp_path, x=3).build()
        first = dblk(tmp_path, x=1).buildjournal(hash=dblk(tmp_path, x=1).hash, loc=0).pretty.id
        second = dblk(tmp_path, x=3).buildjournal(hash=dblk(tmp_path, x=3).hash, loc=0).pretty.id

        broken = dblk(tmp_path, x=2)
        broken.UNSAFE_redirect(filter={'entry_code': first}, OVERRIDE=True)
        assert broken.read('output') == 'data-1'
        dblk(tmp_path, x=2).UNSAFE_redirect(filter={'entry_code': second}, OVERRIDE=True)
        assert broken.read('output') == 'data-1'                 # cached
        assert dblk(tmp_path, x=2).read('output') == 'data-3'    # a fresh instance looks again

    def test_the_cache_can_be_dropped(self, source, broken):
        _, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert broken.redirection is not None
        del broken.redirection
        assert broken.redirection.entry.pretty.id == code

    def test_the_resolution_names_its_parts(self, source, broken):
        _, code = source
        broken.UNSAFE_redirect(filter={'id': code},
                               topic_map={'output': 'output'}, OVERRIDE=True)
        r = broken.redirection
        assert r.filter == {'id': code}
        assert r.entry.pretty.id == code
        assert 'output' in r.paths

    def test_paths_resolve_without_an_entry(self, broken):
        broken.UNSAFE_redirect(paths={'output': '/x/y.txt'}, OVERRIDE=True)
        r = broken.redirection
        assert r.entry is None and r.paths == {'output': '/x/y.txt'}

    def test_none_when_redirect_is_off(self, source, tmp_path):
        _, code = source
        dblk(tmp_path, x=2).UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert dblk(tmp_path, x=2, redirect=False).redirection is None

    def test_none_when_nothing_is_recorded(self, source, broken):
        assert broken.redirection is None

    def test_none_when_the_filter_matches_nothing(self, source, broken):
        broken.UNSAFE_redirect(filter={'entry_code': 'no-such-code'}, OVERRIDE=True)
        assert broken.redirection is None
        assert broken.path('output').startswith(broken.anchorkeypath)

    def test_none_when_the_filter_names_no_such_column(self, source, broken):
        broken.UNSAFE_redirect(filter={'nosuchcolumn': 'x'}, OVERRIDE=True)
        assert broken.redirection is None

    def test_no_journal_at_all(self, tmp_path):
        assert dblk(tmp_path).redirection is None


class TestLegacyRedirections:
    """A bare entry_code, from before a redirection was a dict."""

    def test_it_reads_as_a_filter_on_the_code(self, source, broken):
        _, code = source
        broken.write_journal_entry(event='UNSAFE_redirect', redirection=code,
                                   journal_prefix='redirect-')
        fresh = Built(datalake=broken._url_, spec={'x': 2})
        assert fresh.redirection.entry.pretty.id == code
        assert fresh.read('output') == 'data-1'


class TestTheRedirectParameter:

    def test_it_defaults_to_on(self, tmp_path):
        assert dblk(tmp_path).redirect is True

    def test_off_reads_its_own_path(self, source, tmp_path):
        _, code = source
        dblk(tmp_path, x=2).UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        b = dblk(tmp_path, x=2, redirect=False)
        assert b.path('output').startswith(b.anchorkeypath)

    def test_off_says_nothing(self, source, tmp_path, capsys):
        _, code = source
        dblk(tmp_path, x=2).UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        b = dblk(tmp_path, x=2, redirect=False)
        capsys.readouterr()
        b.path('output')
        assert 'REDIRECT' not in capsys.readouterr().out

    def test_it_survives_a_round_trip_through_dfn(self, tmp_path):
        b = dblk(tmp_path, redirect=False)
        assert b.dfn['redirect'] is False
        assert Built(**b.dfn).redirect is False

    def test_it_does_not_move_the_hash(self, tmp_path):
        """Identity is norm-borne: where a datablock reads is not what it is."""
        assert dblk(tmp_path, redirect=False).hash == dblk(tmp_path, redirect=True).hash

    def test_a_datablock_from_before_the_parameter_redirects(self, tmp_path):
        b = dblk(tmp_path)
        state = b.__getstate__()
        del state['redirect']
        assert Built(**state).redirect is True


class TestDeprecatedValidAliases:
    """`valid_paths` and friends; the old spellings still answer."""

    def test_valid_topics(self, tmp_path):
        b = dblk(tmp_path)
        b.build()
        assert b.valid_topics(reduce=True) is b.validtopics(reduce=True) is True

    def test_valid_paths(self, tmp_path):
        b = dblk(tmp_path)
        b.build()
        assert b.valid_paths(reduce=True) is b.validpaths(reduce=True) is True

    def test_valid_path(self, tmp_path):
        b = dblk(tmp_path)
        b.build()
        assert b.valid_path(b.path('output')) is b.validpath(b.path('output')) is True

    def test_valid_topic(self, tmp_path):
        b = dblk(tmp_path)
        b.build()
        assert b.valid_topic('output') is b.validtopic('output') is True


class TestRestructuredRedirect:
    def test_redirect_dict_validation(self, tmp_path):
        # Multiple non-None
        with pytest.raises(ValueError, match="exactly one"):
            Built(datalake=str(tmp_path), redirect={'code': 'c1', 'paths': {'output': '/x'}})

        # Zero non-None
        with pytest.raises(ValueError, match="exactly one"):
            Built(datalake=str(tmp_path), redirect={'code': None, 'filter': None, 'paths': None})

    def test_redirect_to_paths(self, tmp_path):
        p = {'output': '/custom/output.txt'}
        b = Built(datalake=str(tmp_path), redirect={'paths': p})
        assert b._paths_ == p
        assert b.path('output') == '/custom/output.txt'
        # Neither: a redirection says where this datablock's data is READ from, and
        # a datablock does not become a different datablock by being read elsewhere.
        assert '_paths_' not in b.typestr()
        assert '_paths_' not in b.signaturestr()
        assert b.hash == Built(datalake=str(tmp_path)).hash

    def test_redirect_to_code(self, tmp_path, source):
        src_datablock, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2}, redirect={'code': code})
        assert b._paths_ == src_datablock.paths()
        assert b.path('output') == src_datablock.path('output')

        # Check source journal entry
        j_source = b.buildjournal(event='redirect:target', loc=0)
        assert j_source.read('message') == code

        # Check target journal entry
        j_target = src_datablock.buildjournal(event='redirection:target', loc=0)
        assert j_target.read('message') == j_source.pretty.id

        # Check the signature does NOT include _paths_ when redirecting to code
        assert '_paths_' not in b.signaturestr()

    def test_redirect_to_filter(self, tmp_path, source):
        src_datablock, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2}, redirect={'filter': {'event': 'build:end'}})
        assert b._paths_ == src_datablock.paths()
        assert b.path('output') == src_datablock.path('output')

        j_source = b.buildjournal(event='redirect:target', loc=0)
        assert j_source.read('message') == code

        j_target = src_datablock.buildjournal(event='redirection:target', loc=0)
        assert j_target.read('message') == j_source.pretty.id

    def test_redirect_code_not_found(self, tmp_path):
        with pytest.raises(ValueError, match="no journal entry found"):
            Built(datalake=str(tmp_path), redirect={'code': 'nonexistent_code'})

    def test_redirect_filter_not_found(self, tmp_path):
        with pytest.raises(ValueError, match="matches no journal entry"):
            Built(datalake=str(tmp_path), redirect={'filter': {'event': 'nonexistent_event'}})

    def test_custom_path_hook_specialization(self, tmp_path):
        class SpecialDatablock(Built):
            def __path__(self, topic, **kwargs):
                return f"/special/{topic}.dat"

        # Without redirect, uses __path__ hook
        b_normal = SpecialDatablock(datalake=str(tmp_path))
        assert b_normal.path('output') == "/special/output.dat"

        # With redirect, uses self._paths_
        b_redirected = SpecialDatablock(datalake=str(tmp_path), redirect={'paths': {'output': '/override.dat'}})
        assert b_redirected.path('output') == "/override.dat"


class TestNewRedirectFeatures:

    def test_unsafe_redirect_paths_parameter(self, tmp_path):
        b = Built(datalake=str(tmp_path))
        b.UNSAFE_redirect(paths={'output': '/custom/path.txt'}, OVERRIDE=True)
        assert b.path('output') == '/custom/path.txt'
        assert b._paths_ == {'output': '/custom/path.txt'}
        assert '_paths_' not in b.signaturestr()
        assert '_paths_' not in b.typestr()

    def test_hidden_topic_redirection_and_clear(self, tmp_path):
        b = Built(datalake=str(tmp_path))
        b.UNSAFE_redirect(paths={'output': '/custom/path.txt'}, OVERRIDE=True)
        assert b.redirection is not None
        assert b.redirection.paths == {'output': '/custom/path.txt'}

        # Verify clear removes .redirection file and cache
        b.UNSAFE_clear(OVERRIDE=True)
        assert b._paths_ is None
        assert b.path('output').startswith(b.anchorkeypath)

    def test_datastack_unsafe_redirect_datablocks(self, tmp_path):
        from dbx.datablocks import Datastack

        class DummyStack(Datastack):
            DATABLOCK = Built
            def datablocks(self):
                return [Built(datalake=str(tmp_path), spec={'x': i}) for i in range(3)]

        stack = DummyStack(datalake=str(tmp_path))
        results = stack.UNSAFE_redirect_datablocks(
            redirector=lambda blk, stack, idx, journal=None: {'paths': {'output': f"/redirected/{blk.spec['x']}.txt"}},
            OVERRIDE=True
        )
        assert results == [True] * 3

        for blk in stack.datablocks():
            assert blk.path('output').startswith("/redirected/")

    def test_datastack_unsafe_redirect_datablocks_with_journal_and_filter(self, tmp_path):
        from dbx.datablocks import Datastack

        # Build one instance so there is a journal entry for the child datablock anchor
        src = Built(datalake=str(tmp_path), spec={'x': 100}).build()
        src_code = src.buildjournal(loc=0).pretty.id

        class DummyStack(Datastack):
            DATABLOCK = Built
            def datablocks(self):
                return [Built(datalake=str(tmp_path), spec={'x': i}) for i in range(2)]

        stack = DummyStack(datalake=str(tmp_path))
        passed_journals = []

        def redirect_fn(blk, stack, idx, journal=None):
            passed_journals.append(journal)
            return {'filter': {'entry_code': src_code}}

        results = stack.UNSAFE_redirect_datablocks(
            redirector=redirect_fn,
            filter={'event': 'build:end'},
            n_workers=2,
            OVERRIDE=True
        )
        assert results == [True] * 2
        assert len(passed_journals) == 2
        assert passed_journals[0] is not None
        assert all(passed_journals[0]['event'] == 'build:end')
        for blk in stack.datablocks():
            assert blk.buildjournal(loc=0).pretty.redirection == src_code
            assert blk.path('output') == src.path('output')

    def test_unsafe_redirect_filter_records_entry_id(self, source, tmp_path):
        src, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        ret = b.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert ret is True
        assert b.buildjournal(loc=0).pretty.redirection == code
        assert b._paths_ == src.paths()
        assert b.path('output') == src.path('output')

    def test_unsafe_redirect_topic_map_remapped_paths(self, tmp_path):
        src = Renamed(datalake=str(tmp_path), spec={'x': 1}, anchor=Built(datalake=str(tmp_path)).anchor)
        src.build()
        code = src.buildjournal(loc=0).pretty.id

        b = Built(datalake=str(tmp_path), spec={'x': 2})
        assert b.UNSAFE_redirect(filter={'entry_code': code}, topic_map={'output': 'result'}, OVERRIDE=True) is True
        assert b._paths_ == {'output': src.path('result')}
        assert b.path('output') == src.path('result')
        assert b.buildjournal(loc=0).pretty.redirection == code

        # Verify .redirection directory and paths.yaml exist
        red_yaml = os.path.join(b.dirpath('.redirection'), 'paths.yaml')
        assert b.fs.exists(red_yaml)

        # Verify UNSAFE_clear removes .redirection directory and resets _paths_
        b.UNSAFE_clear(OVERRIDE=True)
        assert not b.fs.exists(red_yaml)
        assert not b.fs.exists(b.dirpath('.redirection'))
        assert b._paths_ is None

    def test_unsafe_redirect_filter_fallback_to_paths(self, tmp_path):
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        b.UNSAFE_redirect(filter={'entry_code': 'nonexistent'}, paths={'output': '/custom/fallback.txt'}, OVERRIDE=True)
        assert b._paths_ == {'output': '/custom/fallback.txt'}
        assert b.path('output') == '/custom/fallback.txt'
        assert b.buildjournal(loc=0).pretty.redirection == {'output': '/custom/fallback.txt'}

    def test_unsafe_redirect_drops_redirect_kwarg(self, tmp_path):
        b = Built(datalake=str(tmp_path))
        with pytest.raises(TypeError, match="unexpected keyword argument 'redirect'"):
            b.UNSAFE_redirect(redirect={'paths': {'output': '/x'}}, OVERRIDE=True)

    def test_unsafe_redirect_with_provided_journal_and_filter(self, source, tmp_path):
        src, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        j = src.buildjournal()
        
        # Patch b.journal to ensure it's not called
        with patch.object(b, 'buildjournal', side_effect=AssertionError("b.buildjournal should not be called")):
            b.UNSAFE_redirect(filter={'entry_code': code}, journal=j, OVERRIDE=True)

        assert b._paths_ == src.paths()
        assert b.path('output') == src.path('output')
        assert b.buildjournal(loc=0).pretty.redirection == code

    def test_unsafe_redirect_with_provided_journal_no_filter(self, source, tmp_path):
        src, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        j = src.buildjournal(entry_code=code)
        
        with patch.object(b, 'buildjournal', side_effect=AssertionError("b.buildjournal should not be called")):
            b.UNSAFE_redirect(journal=j, OVERRIDE=True)

        assert b._paths_ == src.paths()
        assert b.path('output') == src.path('output')
        assert b.buildjournal(loc=0).pretty.redirection == code

    def test_unsafe_redirect_remote_instantiation(self, source, tmp_path):
        src, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        j = src.buildjournal(entry_code=code)

        # Simulate a journal entry that doesn't have .paths stored directly
        from unittest.mock import MagicMock
        mock_entry = MagicMock()
        mock_entry.pretty.paths.return_value = None
        mock_entry.pretty.id = code
        mock_inst = MagicMock()
        mock_inst.paths.return_value = src.paths()
        mock_entry.inst.return_value = mock_inst

        with patch.object(j, 'get', return_value=mock_entry):
            b.UNSAFE_redirect(journal=j, remote=True, OVERRIDE=True)
            mock_entry.inst.assert_called_once_with(remote=True)

        assert b._paths_ == src.paths()
        assert b.path('output') == src.path('output')

    def test_unsafe_redirect_with_redirector_filter(self, source, tmp_path):
        src, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        ret = b.UNSAFE_redirect(redirector=lambda blk, journal=None: {'filter': {'entry_code': code}}, OVERRIDE=True)
        assert ret is True
        assert b.buildjournal(loc=0).pretty.redirection == code
        assert b._paths_ == src.paths()
        assert b.path('output') == src.path('output')

    def test_unsafe_redirect_with_redirector_paths(self, tmp_path):
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        ret = b.UNSAFE_redirect(redirector=lambda blk, journal=None: {'paths': {'output': '/custom/path.txt'}}, OVERRIDE=True)
        assert ret is True
        assert b.buildjournal(loc=0).pretty.redirection == {'output': '/custom/path.txt'}
        assert b._paths_ == {'output': '/custom/path.txt'}
        assert b.path('output') == '/custom/path.txt'

    def test_unsafe_redirect_with_redirector_overrides_params(self, source, tmp_path):
        src, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        # Explicit filter is 'wrong_code', but redirector returns the correct code
        ret = b.UNSAFE_redirect(
            redirector=lambda blk, journal=None: {'filter': {'entry_code': code}},
            filter={'entry_code': 'wrong_code'},
            OVERRIDE=True
        )
        assert ret is True
        assert b.buildjournal(loc=0).pretty.redirection == code
        assert b._paths_ == src.paths()

    def test_unsafe_redirect_with_redirector_returning_none(self, tmp_path):
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        ret = b.UNSAFE_redirect(redirector=lambda blk, journal=None: None, OVERRIDE=True)
        assert ret is False

    def test_unsafe_redirect_with_redirector_returning_none_falls_back(self, source, tmp_path):
        src, code = source
        b = Built(datalake=str(tmp_path), spec={'x': 2})
        # Redirector returns None, but explicit filter is provided -> falls back to filter
        ret = b.UNSAFE_redirect(redirector=lambda blk, journal=None: None, filter={'entry_code': code}, OVERRIDE=True)
        assert ret is True
        assert b.buildjournal(loc=0).pretty.redirection == code
        assert b._paths_ == src.paths()

    def test_unsafe_redirect_validate_parameter(self, source, tmp_path):
        src, code = source
        b_valid = Built(datalake=str(tmp_path), spec={'x': 2})
        # Redirect to valid source with validate=True -> succeeds
        ret_valid = b_valid.UNSAFE_redirect(filter={'entry_code': code}, validate=True, OVERRIDE=True)
        assert ret_valid is True

        b_invalid = Built(datalake=str(tmp_path), spec={'x': 3})
        # Redirect to non-existent file with validate=True -> fails (returns False)
        ret_invalid = b_invalid.UNSAFE_redirect(paths={'output': str(tmp_path / 'nonexistent.txt')}, validate=True, OVERRIDE=True)
        assert ret_invalid is False

        b_invalid_no_validate = Built(datalake=str(tmp_path), spec={'x': 4})
        # Same non-existent redirect with validate=False -> returns True
        ret_no_val = b_invalid_no_validate.UNSAFE_redirect(paths={'output': str(tmp_path / 'nonexistent.txt')}, validate=False, OVERRIDE=True)
        assert ret_no_val is True

    def test_datastack_unsafe_redirect_datablocks_validate_parameter(self, source, tmp_path):
        from dbx.datablocks import Datastack
        src, code = source

        class DummyStack(Datastack):
            DATABLOCK = Built
            def datablocks(self):
                return [Built(datalake=str(tmp_path), spec={'x': i}) for i in range(2)]

        stack = DummyStack(datalake=str(tmp_path))
        # Valid redirection with validate=True
        results = stack.UNSAFE_redirect_datablocks(
            redirector=lambda blk, stack, idx, journal=None: {'filter': {'entry_code': code}},
            validate=True,
            OVERRIDE=True
        )
        assert results == [True] * 2

        # Invalid redirection with validate=True -> every datablock reports False
        results = stack.UNSAFE_redirect_datablocks(
            redirector=lambda blk, stack, idx, journal=None: {'paths': {'output': str(tmp_path / f'nonexistent_{idx}.txt')}},
            validate=True,
            OVERRIDE=True
        )
        assert results == [False] * 2

    def test_unsafe_clear_redirected_datablock_preserves_source_data(self, source, tmp_path):
        """UNSAFE_clear on a redirected datablock should only remove redirection, not the source files."""
        src, code = source
        assert src.valid()
        assert src.read('output') == 'data-1'

        b = Built(datalake=str(tmp_path), spec={'x': 2})
        b.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        assert b.valid()
        assert b.read('output') == 'data-1'

        # Clear the redirected datablock
        b.UNSAFE_clear(OVERRIDE=True)

        # b is no longer redirected and has no data
        assert not b.valid()
        assert b._paths_ is None

        # src datablock and files MUST remain fully intact and valid
        assert src.valid()
        assert src.read('output') == 'data-1'
        assert src.fs.exists(src.path('output'))

    def test_unsafe_redirect_chaining(self, tmp_path):
        """Datablock A is built. Datablock B redirects to A. Datablock C redirects to B."""
        a = Built(datalake=str(tmp_path), spec={'x': 1}).build()
        code_a = a.buildjournal(loc=0).pretty.id

        b = Built(datalake=str(tmp_path), spec={'x': 2})
        b.UNSAFE_redirect(filter={'entry_code': code_a}, OVERRIDE=True)
        code_b = b.buildjournal(loc=0).pretty.id

        # C redirects to B's journal entry
        c = Built(datalake=str(tmp_path), spec={'x': 3})
        c.UNSAFE_redirect(filter={'entry_code': code_b}, OVERRIDE=True)

        assert c.valid()
        assert c.read('output') == 'data-1'
        assert c.path('output') == a.path('output')

    def test_datastack_multiblock_redirect_and_clear_datablocks(self, tmp_path):
        """Test redirecting and clearing all child datablocks in a Datastack."""
        from dbx.datablocks import Datastack

        # Build source datablocks
        src_datablocks = [Built(datalake=str(tmp_path), spec={'x': 10 + i}).build() for i in range(3)]

        class DummyStack(Datastack):
            DATABLOCK = Built
            def datablocks(self):
                return [Built(datalake=str(tmp_path), spec={'x': i}) for i in range(3)]

        stack = DummyStack(datalake=str(tmp_path))

        # Redirect stack child datablocks to corresponding source datablocks
        results = stack.UNSAFE_redirect_datablocks(
            redirector=lambda blk, stack, idx, journal=None: {'paths': src_datablocks[idx].paths()},
            validate=True,
            OVERRIDE=True
        )
        assert results == [True] * 3

        for i, blk in enumerate(stack.datablocks()):
            assert blk.valid()
            assert blk.read('output') == f'data-{10 + i}'

        # Clear stack datablocks
        stack.UNSAFE_clear_datablocks(OVERRIDE=True)

        for blk in stack.datablocks():
            assert not blk.valid()
            assert blk._paths_ is None

        # Source datablocks must remain intact
        for i, src in enumerate(src_datablocks):
            assert src.valid()
            assert src.read('output') == f'data-{10 + i}'


class TestDryValidate:
    """`dry_run` says what it WOULD record; `dry_validate` says whether the data
    it would then read is THERE.

    A resolution reports the paths its target RECORDED, so a build whose data
    has since been cleared resolves exactly as cleanly as one whose data is
    intact. That is the gap this closes, and the reason it is worth asking for
    before dropping `dry_run`.
    """

    def test_a_bare_dry_run_is_still_a_lone_proposal(self, source, broken):
        src, code = source
        res = broken.UNSAFE_redirect(filter={'entry_code': code}, dry_run=True, OVERRIDE=True)
        assert res.paths == {'output': src.path('output')}

    def test_dry_validate_makes_it_a_pair(self, source, broken):
        src, code = source
        proposal, valid = broken.UNSAFE_redirect(filter={'entry_code': code},
                                                 dry_run=True, dry_validate=True, OVERRIDE=True)
        assert proposal.paths == {'output': src.path('output')}
        assert valid == {'output': True}
        assert valid and valid.missing() == []

    def test_it_sees_a_path_that_holds_nothing(self, broken, tmp_path):
        proposal, valid = broken.UNSAFE_redirect(paths={'output': str(tmp_path / 'absent.txt')},
                                                 dry_run=True, dry_validate=True, OVERRIDE=True)
        assert proposal.paths is not None        # it RESOLVED
        assert not valid                          # and there is nothing there
        assert valid.missing() == ['output']

    def test_a_validation_is_false_as_a_whole_when_any_topic_is(self, tmp_path, source):
        src, code = source
        two = dblk(tmp_path, x=9, cls=TwoTopics)
        proposal, valid = two.UNSAFE_redirect(
            paths={'output': src.path('output'), 'notes': str(tmp_path / 'absent.txt')},
            dry_run=True, dry_validate=True, OVERRIDE=True)
        assert valid == {'output': True, 'notes': False}
        assert not valid
        assert valid.missing() == ['notes']

    def test_the_in_memory_install_is_undone(self, source, broken):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code},
                               dry_run=True, dry_validate=True, OVERRIDE=True)
        assert broken.redirected_topics() == []
        assert broken._redirected_paths_ is None
        assert not broken.valid()
        # The anchor's journal holds the source's own build:end; what a dry run
        # must not have added to it is an entry of its own.
        assert len(broken.buildjournal(event='UNSAFE_redirect')) == 0

    def test_it_leaves_an_already_installed_redirection_alone(self, source, broken, tmp_path):
        """The restore puts back what was there, not 'nothing'."""
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code}, OVERRIDE=True)
        broken.UNSAFE_redirect(paths={'output': str(tmp_path / 'absent.txt')},
                               dry_run=True, dry_validate=True, OVERRIDE=True)
        assert broken.path('output') == src.path('output')
        assert broken.valid()

    def test_it_wants_a_dry_run_to_be_dry_about(self, source, broken):
        src, code = source
        with pytest.raises(ValueError, match='dry_run=True'):
            broken.UNSAFE_redirect(filter={'entry_code': code}, dry_validate=True, OVERRIDE=True)

    def test_the_printed_report_names_what_is_missing(self, broken, tmp_path, capsys):
        broken.UNSAFE_redirect(paths={'output': str(tmp_path / 'absent.txt')},
                               dry_run=True, dry_validate=True, OVERRIDE=True)
        out = capsys.readouterr().out
        assert 'are MISSING' in out and "'output'" in out

    def test_the_printed_report_says_so_when_it_is_all_there(self, source, broken, capsys):
        src, code = source
        broken.UNSAFE_redirect(filter={'entry_code': code},
                               dry_run=True, dry_validate=True, OVERRIDE=True)
        assert 'topics are THERE' in capsys.readouterr().out


class TestDryValidateOverDatablocks:

    def test_report_pairs_each_datablock_and_counts_only_what_is_there(self, tmp_path):
        from dbx.datablocks import Datastack

        src = dblk(tmp_path, x=100)
        src.build()
        there, absent = src.path('output'), str(tmp_path / 'absent.txt')

        class DummyStack(Datastack):
            DATABLOCK = Built
            def datablocks(self):
                return [dblk(tmp_path, x=i) for i in range(3)]

        stack = DummyStack(datalake=str(tmp_path))
        results = stack.UNSAFE_redirect_datablocks(
            redirector=lambda blk, stack, idx, journal=None: dict(
                paths={'output': there if idx < 2 else absent},
                dry_run=True, dry_validate=True),
            OVERRIDE=True,
        )
        # The third resolved as cleanly as the others and has nothing to read.
        assert [bool(valid) for _, valid in results] == [True, True, False]
        assert all(proposal.paths is not None for proposal, _ in results)
        assert results[2][1].missing() == ['output']
        assert all(blk.redirected_topics() == [] for blk in stack.datablocks())

    def test_a_real_run_is_a_list_of_what_each_datablock_returned(self, tmp_path):
        from dbx.datablocks import Datastack

        class DummyStack(Datastack):
            DATABLOCK = Built
            def datablocks(self):
                return [dblk(tmp_path, x=i) for i in range(2)]

        results = DummyStack(datalake=str(tmp_path)).UNSAFE_redirect_datablocks(
            redirector=lambda blk, stack, idx, journal=None: {'paths': {'output': '/redirected/x.txt'}},
            OVERRIDE=True)
        assert results == [True, True]
