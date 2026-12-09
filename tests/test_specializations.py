"""A datablock reads a narrower, already-built datablock's data instead of rebuilding it.

A class grows a VAR field and a topic. Every datablock of it re-keys, and the topics
that did not change are rebuilt for nothing. A `Datablock.Specialization`
says that at a given value of the new field, the topics it names ARE the topics
of the datablock this class used to be -- whose identity is this one's with that
field dropped and those topics alone, and whose hash is therefore reconstructible
from here. The build is found in the journal by that hash and read in place.

The evolution is modelled as two classes sharing one `anchor`, because a test
cannot redefine a class in the middle of itself. A real class keeps its anchor
by keeping its name, which is the same thing.
"""
import os
import pickle
import shutil

import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock
from dbx.datatables import DIRTOPIC, Datatablet, Datatable

ANCHOR = 'Spectra'


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class V1(Datablock):
    """The class before it grew."""
    TOPICS = {'spectra': 'spectra.npy'}

    @dataclass
    class VAR(Datablock.VAR):
        sr: int = 16000

    def __build__(self):
        with open(self.path('spectra', ensure_dirpath=True), 'w') as f:
            f.write(f"spectra-{self.var.sr}")

    def __read__(self, topic):
        with open(self.path(topic)) as f:
            return f.read()


class V2(V1):
    """The same class, grown a `window` field and a `phases` topic."""
    TOPICS = {'spectra': 'spectra.npy', 'phases': 'phases.npy'}

    @dataclass
    class VAR(V1.VAR):
        window: str = 'hann'

    SPECIALIZATIONS = [
        Datablock.Specialization(
            spec=dict(window='hann'),
            topics={'spectra': 'spectra.npy'},
            note="hann was the only window there was before the field existed",
        ),
    ]

    def __build__(self):
        for topic in self.ownedtopics():
            with open(self.path(topic, ensure_dirpath=True), 'w') as f:
                f.write(f"{topic}-{self.var.sr}")


class V3(V2):
    """The same class once more, with VERSION bumped because `phases` changed.

    `spectra` did not, and neither did the computation behind it -- which is a
    claim only a specialization that names the OLDER version can make. V1
    declared no VERSION at all, so the value to name is `None`, which is why
    the field's "inherit" default has to be a sentinel rather than None.
    """

    VERSION = 2

    SPECIALIZATIONS = [
        Datablock.Specialization(
            spec=dict(window='hann'),
            topics={'spectra': 'spectra.npy'},
            version=None,
            note="the bump was for `phases`; `spectra` is what it always was",
        ),
    ]


def v1(url, **kw):
    return V1(datalake=str(url), anchor=ANCHOR, spec={'sr': 16000}, **kw)


def v2(url, **kw):
    spec = kw.pop('spec', {'sr': 16000})
    return V2(datalake=str(url), anchor=ANCHOR, spec=spec, **kw)


def v3(url, **kw):
    spec = kw.pop('spec', {'sr': 16000})
    return V3(datalake=str(url), anchor=ANCHOR, spec=spec, **kw)


def adopted(block):
    """*datablock*, its specialization installed -- which construction never does.

    What `build()` does first, before building what it does not cover; this is
    that half alone, for looking at a datablock that has adopted an older build but
    not yet built the rest.
    """
    return block.specialize()


@pytest.fixture
def built(tmp_path):
    """The narrower datablock, built."""
    b = v1(tmp_path)
    b.build()
    return b


class TestTheReconstructedIdentity:
    """The hash of the narrower datablock, computed from the wider one."""

    def test_it_is_the_narrower_datablocks_hash(self, tmp_path):
        assert v2(tmp_path).get_hash(V2.SPECIALIZATIONS[0]) == v1(tmp_path).hash

    def test_it_is_not_this_datablocks_own_hash(self, tmp_path):
        block = v2(tmp_path)
        assert block.get_hash(V2.SPECIALIZATIONS[0]) != block.hash

    def test_the_type_drops_the_field_and_the_topic(self, tmp_path):
        t = v2(tmp_path).typestr(specialization=V2.SPECIALIZATIONS[0])
        assert 'window' not in t
        assert 'phases' not in t
        assert t == v1(tmp_path).typestr()

    def test_hash_is_cached_apart_from_the_datablocks_own(self, tmp_path):
        block = v2(tmp_path)
        own, specialized = block.hash, block.get_hash(V2.SPECIALIZATIONS[0])
        assert block.hash == own            # not clobbered by the specialized one
        assert block.get_hash(V2.SPECIALIZATIONS[0]) == specialized

    def test_a_pin_on_an_unknown_field_raises(self, tmp_path):
        block = v2(tmp_path)
        with pytest.raises(ValueError, match='does not declare'):
            block._specialization_mismatch_(
                Datablock.Specialization(spec=dict(nosuch=1), topics={'spectra': 'spectra.npy'}))

    def test_an_unknown_topic_raises(self, tmp_path):
        block = v2(tmp_path)
        with pytest.raises(KeyError):
            block._specialization_mismatch_(
                Datablock.Specialization(spec=dict(window='hann'), topics={'nosuch': 'nosuch.npy'}))


class TestMatching:

    def test_a_field_left_at_its_default_matches(self, tmp_path):
        """The case the feature exists for: the new field was never mentioned."""
        assert v2(tmp_path).matching_specializations() == V2.SPECIALIZATIONS

    def test_the_pinned_value_given_explicitly_matches(self, tmp_path):
        block = v2(tmp_path, spec={'sr': 16000, 'window': 'hann'})
        assert block.matching_specializations() == V2.SPECIALIZATIONS

    def test_another_value_does_not(self, tmp_path):
        block = v2(tmp_path, spec={'sr': 16000, 'window': 'hamming'})
        assert block.matching_specializations() == []
        why = block.specializations()[0]['why']
        assert "window='hann'" in why          # what the specialization is for
        assert "window='hamming'" in why       # what this datablock is

    def test_a_specialization_that_drops_nothing_is_refused(self, tmp_path):
        """It reconstructs this datablock's own identity, so there is no other datablock."""
        block = v2(tmp_path)
        why = block._specialization_mismatch_(
            Datablock.Specialization(spec={}, topics={'spectra': 'spectra.npy', 'phases': 'phases.npy'}))
        assert 'own identity' in why


class TestReadingThroughIt:

    def test_the_topic_resolves_to_the_narrower_datablocks_path(self, tmp_path, built):
        assert adopted(v2(tmp_path)).path('spectra') == built.path('spectra')

    def test_and_reads_its_data(self, tmp_path, built):
        assert adopted(v2(tmp_path)).read('spectra') == 'spectra-16000'

    def test_the_grown_topic_stays_this_datablocks_own(self, tmp_path, built):
        block = v2(tmp_path)
        assert block.path('phases').startswith(block.anchorkeypath)

    def test_it_reports_which_specialization(self, tmp_path, built):
        assert adopted(v2(tmp_path)).specialization == V2.SPECIALIZATIONS[0]

    def test_nothing_is_installed_when_there_is_no_build_to_find(self, tmp_path):
        block = v2(tmp_path)
        assert block.specialization is None
        assert block.redirected_topics() == []

    def test_nothing_is_installed_when_the_datablock_has_its_own_data(self, tmp_path, built):
        """A datablock built on its own terms has nothing to borrow."""
        v2(tmp_path, use_specializations=False).build()
        assert v2(tmp_path).specialization is None

    def test_a_partial_build_does_not_undo_it(self, tmp_path, built):
        """The built half is `phases`; `spectra` is still the narrower datablock's."""
        v2(tmp_path).build()
        later = v2(tmp_path)
        assert later.path('spectra') == built.path('spectra')
        assert later.valid() is True

    def test_use_specializations_False_declines(self, tmp_path, built):
        assert v2(tmp_path, use_specializations=False).specialization is None

    def test_redirect_False_declines(self, tmp_path, built):
        assert v2(tmp_path, redirect=False).specialization is None


class TestBuildingTheRest:

    def test_the_topics_divide(self, tmp_path, built):
        block = adopted(v2(tmp_path))
        assert block.redirected_topics() == ['spectra']
        assert block.ownedtopics() == ['phases']

    def test_invalid_until_the_rest_is_built(self, tmp_path, built):
        assert v2(tmp_path).valid() is False

    def test_build_produces_only_the_rest(self, tmp_path, built):
        block = v2(tmp_path)
        block.build()
        assert block.valid() is True
        assert block.read('phases') == 'phases-16000'
        assert block.path('spectra') == built.path('spectra')

    def test_a_total_redirection_still_declines_to_build(self, tmp_path, built):
        block = v2(tmp_path)
        block.UNSAFE_redirect(paths={'spectra': built.path('spectra'),
                                     'phases': built.path('spectra')}, OVERRIDE=True)
        assert block.ownedtopics() == []
        block.build()   # declines, loudly, and does not raise
        assert block.read('phases') == 'spectra-16000'

    def test_writing_to_a_redirected_topic_is_refused(self, tmp_path, built):
        """A __build__ that ignores ownedtopics() must not clobber the source."""
        block = adopted(v2(tmp_path))
        with pytest.raises(ValueError, match='REDIRECTED'):
            block.path('spectra', ensure_dirpath=True)
        assert built.read('spectra') == 'spectra-16000'

    def test_reading_a_redirected_topic_is_not(self, tmp_path, built):
        assert v2(tmp_path).path('spectra') is not None


class TestItTravelsWithTheDatablock:
    """Resolving costs a journal scan, so it is resolved once."""

    def test_pickle(self, tmp_path, built):
        block = v2(tmp_path)
        back = pickle.loads(pickle.dumps(block))
        assert back.path('spectra') == block.path('spectra')

    def test_set_of_an_operational_parameter(self, tmp_path, built):
        block = adopted(v2(tmp_path))
        # verbose= moves nothing; a tag= would -- tag is in the key -- and a moved
        # datablock installs for itself, in its own build.
        assert block.set(verbose=True).path('spectra') == block.path('spectra')

    def test_a_relocation_resolves_again(self, tmp_path, built):
        """The carried paths are absolute, so a new url is a new question."""
        block = v2(tmp_path)
        moved = block.set(datalake=str(tmp_path / 'elsewhere'))
        assert moved.redirected_topics() == []

    def test_it_stays_out_of_quote(self, tmp_path, built):
        """A quote carrying absolute paths would not relocate."""
        q = v2(tmp_path).quote()
        assert '__redirected_paths__' not in q
        assert 'use_specializations' not in q

    def test_a_datablock_that_never_heard_of_them_keeps_its_quote(self, tmp_path):
        assert 'use_specializations' not in v1(tmp_path).quote()


class TestRecordingIt:

    def test_installing_one_records_it(self, tmp_path, built):
        adopted(v2(tmp_path))
        later = v2(tmp_path, use_specializations=False)
        assert later.redirected_topics() == ['spectra']
        assert later.redirection.specialization == V2.SPECIALIZATIONS[0]

    def test_memory_mode_writes_nothing(self, tmp_path, built):
        block = adopted(v2(tmp_path, use_specializations='memory'))
        assert block.redirected_topics() == ['spectra']
        assert v2(tmp_path, use_specializations=False).redirected_topics() == []

    def test_the_record_is_what_later_constructions_read(self, tmp_path, built):
        """So the journal is scanned once per datablock, not once per construction."""
        adopted(v2(tmp_path))
        later = v2(tmp_path)
        assert later.redirected_topics() == ['spectra']
        # It came off the recorded redirection, not off a fresh resolution.
        assert later.__dict__.get('__specialization__') is None

    def test_unsafe_specialize_is_the_explicit_form(self, tmp_path, built):
        block = v2(tmp_path, use_specializations='memory')
        assert block.UNSAFE_specialize(OVERRIDE=True) == V2.SPECIALIZATIONS[0]
        later = v2(tmp_path, use_specializations=False)
        assert later.redirection.topics == ['spectra']

    def test_dry_run_reports_without_writing(self, tmp_path, built, capsys):
        block = v2(tmp_path, use_specializations=False)
        proposal = block.UNSAFE_specialize(dry_run=True, OVERRIDE=True)
        assert proposal.specialization == V2.SPECIALIZATIONS[0]
        assert proposal.paths == {'spectra': built.path('spectra')}
        out = capsys.readouterr().out
        assert 'DRY RUN -- nothing below has been done' in out
        assert 'would record' in out
        assert block.redirected_topics() == []                    # not installed
        assert v2(tmp_path, use_specializations=False).redirected_topics() == []   # not recorded

    def test_a_dry_run_redirection_is_a_proposal_not_a_True(self, tmp_path, built):
        block = v2(tmp_path, use_specializations=False)
        assert block.UNSAFE_redirect(paths={'spectra': built.path('spectra')},
                                     dry_run=True, OVERRIDE=True).paths is not None
        assert block.redirected_topics() == []

    def test_unsafe_specialize_reports_when_there_is_nothing(self, tmp_path):
        assert v2(tmp_path).UNSAFE_specialize(OVERRIDE=True) is None

    def test_it_reports_which_specialization_in_memory_mode_too(self, tmp_path, built):
        assert adopted(v2(tmp_path, use_specializations='memory')).specialization == V2.SPECIALIZATIONS[0]


class TestTheReport:
    """A miss is never silent."""

    def test_it_names_the_hash_it_looked_for(self, tmp_path):
        row = v2(tmp_path).specializations()[0]
        assert row['matches'] is True
        assert row['hash'] == v1(tmp_path).hash
        assert row['hash'] in row['why']

    def test_it_reports_a_resolved_one(self, tmp_path, built):
        row = v2(tmp_path).specializations()[0]
        assert row['why'] is None
        assert row['paths'] == {'spectra': built.path('spectra')}
        assert row['entry'] is not None

    def test_it_reports_a_pin_that_no_longer_matches(self, tmp_path, built):
        row = v2(tmp_path, spec={'sr': 16000, 'window': 'hamming'}).specializations()[0]
        assert row['matches'] is False
        assert 'hamming' in row['why']


class TestPartialRedirectionOnItsOwn:
    """`topics=` restricts any redirection, specialization or not."""

    def test_it_redirects_only_what_it_names(self, tmp_path, built):
        block = v2(tmp_path, use_specializations=False)
        block.UNSAFE_redirect(paths={'spectra': built.path('spectra'),
                                     'phases': built.path('spectra')},
                              topics=['spectra'], OVERRIDE=True)
        assert block.redirected_topics() == ['spectra']
        assert block.ownedtopics() == ['phases']

    def test_the_restriction_is_recorded(self, tmp_path, built):
        block = v2(tmp_path, use_specializations=False)
        block.UNSAFE_redirect(paths={'spectra': built.path('spectra'),
                                     'phases': built.path('spectra')},
                              topics=['spectra'], OVERRIDE=True)
        later = v2(tmp_path, use_specializations=False)
        assert later.redirected_topics() == ['spectra']

    def test_naming_no_topic_of_this_datablock_redirects_nothing(self, tmp_path, built):
        block = v2(tmp_path, use_specializations=False)
        assert block.UNSAFE_redirect(paths={'spectra': built.path('spectra')},
                                     topics=['nosuch'], OVERRIDE=True) is False


class TestTheIdentityIsNotTheRedirection:
    """Installing a redirection must not move the datablock it is installed on."""

    def test_hash_is_the_same_before_and_after(self, tmp_path, built):
        block = v2(tmp_path, keyby='tag', tag='t', use_specializations=False)
        before, path_before = block.hash, block.anchorkeypath
        block.UNSAFE_redirect(paths={'spectra': built.path('spectra')}, OVERRIDE=True)
        assert block.hash == before
        assert block.anchorkeypath == path_before

    def test_hash_does_not_depend_on_when_it_is_first_asked(self, tmp_path, built):
        """The bug this replaced: _hash cached before or after moved the answer."""
        cold = v2(tmp_path, keyby='tag', tag='t')       # resolves on construction
        warm = v2(tmp_path, keyby='tag', tag='t', use_specializations=False)
        assert cold.hash == warm.hash


# ---------------------------------------------------------------------------
# A TABLE, which is where the two assumptions above stop holding
# ---------------------------------------------------------------------------
#
# Everything above is a plain Datablock, whose `valid()` is `valid_topics()`
# and which writes nowhere but its own topics. A Datatable is neither:
# its `valid()` is the `done` MARKER, and its split ensures the `tab_paths`
# directory before it does anything else. Both are reasonable on their own and
# both break under a partial redirection, so this is the shape a specialization
# has to survive to be usable by the classes that most want one -- a table
# whose tablets hold terabytes and whose own topics are a few kilobytes derived
# from them.

TABLE_ANCHOR = 'Rows'


class RowTablet(Datatablet):
    """One tablet, one file. No slices: this is about the TABLE's topics."""

    VERSION = 1
    TOPICS = {'rows': 'rows.txt'}

    @dataclass
    class VAR(Datatablet.VAR):
        tablet_idx: int = 0

    def __build__(self):
        for topic in self.ownedtopics():
            with open(self.path(topic, ensure_dirpath=True), 'w') as f:
                f.write(f"{topic}-{self.var.tablet_idx}\n")

    def __read__(self, *topicpath):
        with open(self.path(*self._normtopic_(topicpath))) as f:
            return f.read()


class RowTableV1(Datatable):
    """The table before it grew a topic."""

    VERSION = 1
    TABLET = RowTablet
    TOPICS = {'summary': 'summary.txt', 'tab_paths': DIRTOPIC, 'done': 'done'}

    @dataclass
    class VAR(Datatable.VAR):
        n: int = 2

    @property
    def n_tablets(self):
        return self.var.n

    def __tablet__(self, idx, **spec):
        return super().__tablet__(idx, tablet_idx=idx, **spec)

    def __stack__(self, results=None):
        if not self.valid_topic('summary'):
            with open(self.path('summary', ensure_dirpath=True), 'w') as f:
                f.write(''.join(self.tablet(i).read('rows')
                                for i in range(self.n_tablets)))
        return super().__stack__(results)       # writes `done`

    def __read__(self, *topicpath):
        topicpath = self._normtopic_(topicpath)
        if topicpath and topicpath[0] in ('summary', 'report'):
            with open(self.path(*topicpath)) as f:
                return f.read()
        return super().__read__(*topicpath)


class RowTableV2(RowTableV1):
    """The same table, grown a `report` topic derived from what the tablets hold.

    No VAR field was added and the TABLET did not move, so the specialization pins
    nothing and names the three topics the older table declared.
    """

    TOPICS = {'summary': 'summary.txt', 'report': 'report.txt',
              'tab_paths': DIRTOPIC, 'done': 'done'}

    SPECIALIZATIONS = [
        Datablock.Specialization(
            spec={},
            topics={'summary': 'summary.txt', 'tab_paths': DIRTOPIC, 'done': 'done'},
            note="`report` is derived from the tablets, which did not re-key",
        ),
    ]

    def __stack__(self, results=None):
        if not self.valid_topic('report'):
            with open(self.path('report', ensure_dirpath=True), 'w') as f:
                f.write(f"report over {self.n_tablets} tablets\n")
        return super().__stack__(results)       # summary, then `done`


def v1table(url, **kw):
    spec = kw.pop('spec', {'n': 2})
    return RowTableV1(datalake=str(url), anchor=TABLE_ANCHOR, spec=spec, **kw)


def v2table(url, **kw):
    return RowTableV2(datalake=str(url), anchor=TABLE_ANCHOR, spec={'n': 2}, **kw)


@pytest.fixture
def built_table(tmp_path):
    """The narrower TABLE, built: two tablets, a summary, a done marker."""
    t = v1table(tmp_path)
    t.build()
    assert t.valid()
    return t


class TestASpecializedTable:
    """A table reads its older self's topics and builds only the new one."""

    def test_the_reconstruction_is_the_older_tables_hash(self, tmp_path):
        assert v2table(tmp_path).get_hash(RowTableV2.SPECIALIZATIONS[0]) == \
            v1table(tmp_path).hash

    def test_it_resolves_to_the_older_build(self, tmp_path, built_table):
        table = adopted(v2table(tmp_path))
        assert table.specialization == RowTableV2.SPECIALIZATIONS[0]
        assert table.redirected_topics() == ['summary', 'tab_paths', 'done']
        assert table.ownedtopics() == ['report']

    def test_a_marker_valid_does_not_skip_the_build(self, tmp_path, built_table):
        """The failure this exists to stop, and it was SILENT.

        `Datatable.valid()` is `valid_topic('done')`, and `done` is one of
        the topics the specialization redirects -- so the table reports itself
        built, off another build's marker, before `report` exists. `build()`
        used to ask `valid()` and nothing else, skip, and return a table that
        raises the first time anything reads the topic it was grown for. No
        error, no warning, and a topic that never gets made however many times
        you rebuild.
        """
        table = adopted(v2table(tmp_path))
        assert table.valid()                       # `done`, through the redirection
        assert not table.valid_topic('report')     # ... and yet
        assert table.owedtopics() == ['report']    # which is what build() asks
        table.build()
        assert table.valid_topic('report')
        assert table.read('report') == "report over 2 tablets\n"

    def test_the_split_does_not_ensure_a_redirected_directory(self,
                                                              tmp_path,
                                                              built_table):
        """The second failure, which was loud but total.

        `path(ensure_dirpath=True)` on a redirected topic raises -- correctly,
        since it would be creating a directory inside another datablock's data --
        and `Datatable.__split__` called exactly that on `tab_paths`
        before doing anything else. The tablet machinery was therefore not merely
        unnecessary for a specialized table, it was unreachable.
        """
        table = adopted(v2table(tmp_path))
        with pytest.raises(Exception):
            table.path('tab_paths', ensure_dirpath=True)
        table.build()                              # the split no longer calls it
        assert table.valid_topic('report')

    def test_no_sentinel_is_written_into_the_other_datablocks_tab_paths(
            self, tmp_path, built_table):
        """A redirection covering `tab_paths` can only be one that left the TABLET
        alone, so the sentinels already there name the same tablets. Ours would be
        a write into its data."""
        sentinels = sorted(os.listdir(built_table.path('tab_paths')))
        v2table(tmp_path).build()
        assert sorted(os.listdir(built_table.path('tab_paths'))) == sentinels

    def test_the_older_topics_are_not_rebuilt(self, tmp_path, built_table):
        table = v2table(tmp_path)
        table.build()
        assert table.path('summary') == built_table.path('summary')
        assert table.path('report').startswith(table.anchorkeypath)
        assert table.read('summary') == built_table.read('summary')

    def test_a_second_build_owes_nothing(self, tmp_path, built_table):
        v2table(tmp_path).build()
        again = v2table(tmp_path)
        assert again.owedtopics() == []
        again.build()
        assert again.valid_topic('report')

    def test_an_unspecialized_table_still_builds_whole(self, tmp_path):
        """Nothing above may change what an ordinary table does."""
        table = v2table(tmp_path, use_specializations=False)
        assert table.owedtopics() == []            # not redirected: owes nothing
        table.build()
        assert table.valid()
        for topic in ('summary', 'report', 'done'):
            assert table.valid_topic(topic)


class TestOwedTopics:
    """`owedtopics()` is empty for anything that is not partially redirected."""

    def test_an_ordinary_unbuilt_datablock_owes_nothing(self, tmp_path):
        assert v2(tmp_path).owedtopics() == []

    def test_an_ordinary_built_datablock_owes_nothing(self, tmp_path):
        block = v2(tmp_path, use_specializations=False)
        block.build()
        assert block.owedtopics() == []

    def test_a_specialized_datablock_owes_what_it_did_not_redirect(self,
                                                               tmp_path,
                                                               built):
        block = adopted(v2(tmp_path))
        assert block.redirected_topics() == ['spectra']
        assert block.owedtopics() == ['phases']
        block.build()
        assert block.owedtopics() == []


class TestASpecializationAcrossAVersionBump:
    """`version=` completes the reconstruction.

    `type()` is the spec, the version and the topics and nothing else, and a
    specialization used to name only two of the three -- the version came from
    the class, so a bump moved the reconstruction onto an identity nobody had
    ever built and the only way to keep a specialization working was never to
    bump. Naming all three describes the narrower datablock completely.
    """

    SP = V3.SPECIALIZATIONS[0]

    def test_it_reconstructs_the_older_versions_hash(self, tmp_path):
        assert v3(tmp_path).get_hash(self.SP) == v1(tmp_path).hash

    def test_the_bump_did_move_this_datablocks_own_hash(self, tmp_path):
        assert v3(tmp_path).hash != v2(tmp_path).hash

    def test_without_the_version_it_would_reconstruct_nothing_built(self, tmp_path):
        """What the field is for: the same specialization without it names
        (this spec, version=2, spectra), which no build ever had."""
        unversioned = Datablock.Specialization(
            spec=dict(window='hann'), topics={'spectra': 'spectra.npy'})
        block = v3(tmp_path)
        assert block.get_hash(unversioned) != block.get_hash(self.SP)
        assert block.get_hash(unversioned) != v1(tmp_path).hash

    def test_the_version_is_in_the_rendered_type(self, tmp_path):
        block = v3(tmp_path)
        assert 'version=2' in block.typestr()
        assert 'version=None' in block.typestr(specialization=self.SP)

    def test_it_resolves_and_builds_only_what_it_did_not_cover(self,
                                                               tmp_path,
                                                               built):
        block = adopted(v3(tmp_path))
        assert block.specialization == self.SP
        assert block.redirected_topics() == ['spectra']
        assert block.ownedtopics() == ['phases']
        block.build()
        assert block.read('spectra') == 'spectra-16000'     # V1's bytes
        assert block.read('phases') == 'phases-16000'       # freshly built

    def test_the_version_survives_the_journal_record(self, tmp_path, built):
        """The record is literal, so `version` has to round-trip through it --
        a redirection read back must say which specialization installed it, and
        two alike but for the version are two different claims."""
        v3(tmp_path).build()
        later = v3(tmp_path, use_specializations=False)
        assert later.redirection.specialization == self.SP
        assert later.redirection.specialization.version is None

    def test_a_version_is_not_matched_against_this_datablock(self, tmp_path):
        """It states what the OTHER datablock was; it is not a condition on this
        one, so it can never be the reason a specialization does not apply."""
        assert v3(tmp_path)._specialization_mismatch_(self.SP) is None


class TestTheOwnedOwedPair:
    """Two names one letter apart, so what separates them is worth pinning."""

    def test_owned_is_what_this_datablock_must_produce(self, tmp_path, built):
        block = adopted(v2(tmp_path))
        assert block.ownedtopics() == ['phases']

    def test_owed_is_the_subset_not_yet_there(self, tmp_path, built):
        block = adopted(v2(tmp_path))
        assert block.owedtopics() == ['phases']
        block.build()
        assert block.ownedtopics() == ['phases']   # ownership does not change
        assert block.owedtopics() == []            # owing does

    def test_owed_is_always_a_subset_of_owned(self, tmp_path, built):
        block = v2(tmp_path)
        assert set(block.owedtopics()) <= set(block.ownedtopics())

    def test_buildtopics_is_the_old_name(self, tmp_path):
        """Kept so a caller written against it still resolves."""
        assert Datablock.buildtopics is Datablock.ownedtopics
        block = v2(tmp_path)
        assert block.buildtopics() == block.ownedtopics()


class TestOneJournalReadForAWholeTable:
    """A specialized TABLET resolves as it is CONSTRUCTED, not as it is built.

    `_install_specialization_` runs in `__setstate__`, and resolving means
    reading the journal -- so a table that constructs N tablets paid N journal
    reads, each a glob over `**/*.parquet` plus a parquet read against whatever
    storage the lake is on. That is what made per-tablet specializations
    impractical rather than merely expensive, and it is why a `journal=` kwarg
    on `__build__` could not have fixed it: by then every read has happened.
    """

    N = 12

    @staticmethod
    def _counting(monkeypatch):
        """Every Datablock.buildjournal() call, in order."""
        seen = []
        original = Datablock.buildjournal

        def counting(self, *args, **kwargs):
            seen.append(self.anchor)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Datablock, 'buildjournal', counting)
        return seen

    @staticmethod
    def _grow_the_tablet(monkeypatch):
        """RowTablet grows a topic IN PLACE, which is what a real class does.

        Two differently-named classes would not do: a tablet's anchor is its
        fqcn, so the narrower hash would be looked for in a journal directory
        it was never written to, and nothing would resolve.
        """
        monkeypatch.setattr(RowTablet, 'TOPICS',
                            {'rows': 'rows.txt', 'extra': 'extra.txt'})
        monkeypatch.setattr(RowTablet, 'SPECIALIZATIONS', [
            Datablock.Specialization(spec={}, topics={'rows': 'rows.txt'},
                                     note='extra is derived from rows')])

    def test_the_reads_do_not_scale_with_the_tablets(self, tmp_path, monkeypatch):
        v1table(tmp_path, spec={'n': self.N}).build()
        self._grow_the_tablet(monkeypatch)
        seen = self._counting(monkeypatch)

        table = v1table(tmp_path, spec={'n': self.N})
        [table.tablet(i) for i in range(self.N)]
        assert seen == [], "forming the tablets resolves nothing, so reads nothing"

        # A table not yet built -- another tag -- so its build builds every tablet:
        # the one that was built is valid() still, since its own identity did
        # not move when its TABLET grew, and a build of it skips.
        fresh = v1table(tmp_path, spec={'n': self.N}, tag='again')
        fresh.build()                                      # installs, tablet by tablet
        # One read, in the parent, handed to every tablet-building callable --
        # O(1), against O(N) before.
        assert len(seen) <= 1, seen
        tablets = [v1table(tmp_path, spec={'n': self.N}, tag='again').tablet(i) for i in range(self.N)]
        assert tablets[0].redirected_topics() == ['rows']     # they did resolve
        assert tablets[-1].redirected_topics() == ['rows']
        assert tablets[-1].ownedtopics() == ['extra']

    def test_a_table_whose_tablets_declare_none_reads_no_journal(self,
                                                                 tmp_path,
                                                                 monkeypatch):
        """The gate: a journal nobody has a use for must not be read."""
        assert not RowTablet.SPECIALIZATIONS
        seen = self._counting(monkeypatch)
        table = v1table(tmp_path, spec={'n': self.N})
        [table.tablet(i) for i in range(self.N)]
        assert seen == []

    def test_the_journal_is_not_part_of_the_datablock(self, tmp_path, monkeypatch):
        """It is transient: a frame of every build this anchor ever had has no
        business in `parameters`, in a specline, or in a pickle."""
        import pickle
        v1table(tmp_path, spec={'n': 2}).build()          # narrow, first
        self._grow_the_tablet(monkeypatch)

        tablet = adopted(v1table(tmp_path, spec={'n': 2}).tablet(0))
        assert tablet.redirected_topics() == ['rows']        # it really resolved
        assert 'specialization_journal' not in tablet.parameters
        assert '__specialization_journal__' not in tablet.parameters
        assert 'specialization_journal' not in tablet.quote()
        assert '__specialization_journal__' not in tablet.__getstate__()

        # And what DOES travel is the resolution, so a worker re-reads nothing.
        revived = pickle.loads(pickle.dumps(tablet))
        assert revived.redirected_topics() == ['rows']
        seen = self._counting(monkeypatch)
        pickle.loads(pickle.dumps(tablet))
        assert seen == []

    def test_a_handed_journal_resolves_the_same_specialization(self,
                                                               tmp_path,
                                                               monkeypatch):
        """The shortcut has to reach the same answer as the long way round."""
        v1table(tmp_path, spec={'n': 2}).build()          # narrow, first
        self._grow_the_tablet(monkeypatch)

        table = v1table(tmp_path, spec={'n': 2})
        shared = table.child_specialization_buildjournal()
        assert shared is not None

        # In memory, so the first to install records nothing the second reads.
        alone = adopted(RowTablet(datalake=str(tmp_path), spec={'tablet_idx': 0},
                               use_specializations='memory'))
        handed = adopted(RowTablet(datalake=str(tmp_path), spec={'tablet_idx': 0},
                                use_specializations='memory', specialization_journal=shared))
        assert alone.specialization is not None           # not vacuous
        assert handed.specialization == alone.specialization
        assert handed.redirected_topics() == alone.redirected_topics()
        assert handed.path('rows') == alone.path('rows')

    def test_the_reentrant_call_is_answered_rather_than_looping(self,
                                                                tmp_path,
                                                                monkeypatch):
        """Reading the child journal constructs child 0, which is itself a
        child construction. It gets None and resolves the old way, once."""
        v1table(tmp_path, spec={'n': 2}).build()          # narrow, first
        self._grow_the_tablet(monkeypatch)
        table = v1table(tmp_path, spec={'n': 2})
        assert table.child_specialization_buildjournal() is not None
        assert table.child_specialization_buildjournal() is \
            table.child_specialization_buildjournal()          # read once, kept


class TestTheSpecializationRow:
    """`specializations()` answers with a type that can explain itself."""

    def test_it_is_still_a_mapping(self, tmp_path, built):
        """A dict, like Validation, so readers written against the keys keep
        working -- the type is in addition to the mapping, not instead of it."""
        row = v2(tmp_path, use_specializations=False).specializations()[0]
        assert isinstance(row, dict)
        assert row['matches'] is True
        assert row['hash'] == v1(tmp_path).hash
        assert sorted(row) == ['builds', 'entry', 'hash', 'matches', 'paths',
                               'specialization', 'topics', 'why']

    def test_it_is_truthy_exactly_when_it_resolved(self, tmp_path, built):
        resolved = v2(tmp_path, use_specializations=False).specializations()[0]
        assert resolved and resolved.resolved and resolved['paths'] is not None

        missed = v2(tmp_path / 'elsewhere').specializations()[0]
        assert not missed and not missed.resolved and missed['paths'] is None

    def test_topics_and_builds_are_complements(self, tmp_path):
        row = v2(tmp_path).specializations()[0]
        assert row['topics'] == ['spectra']
        assert row['builds'] == ['phases']
        block = v2(tmp_path)
        assert row['topics'] + row['builds'] == block.topics()

    def test_builds_is_this_rows_answer_not_the_installed_one(self, tmp_path):
        """`ownedtopics()` answers for the redirection a datablock HAS; a row is
        about one it may not have, so it computes its own complement."""
        block = v2(tmp_path, use_specializations=False)
        assert block.ownedtopics() == block.topics()      # nothing installed
        assert block.specializations()[0]['builds'] == ['phases']

    @pytest.mark.parametrize('verdict,make', [
        ('RESOLVED', lambda p: v2(p, use_specializations=False)),
        ('DOES NOT APPLY', lambda p: v2(p, spec={'sr': 16000, 'window': 'x'})),
    ])
    def test_the_report_names_the_outcome(self, tmp_path, built, verdict, make):
        assert verdict in str(make(tmp_path).specializations()[0])

    def test_the_report_carries_the_note(self, tmp_path):
        """The note is the only record of WHY the coincidence holds, so the
        report that says a specialization applied has to show it."""
        assert 'hann was the only window' in str(
            v2(tmp_path).specializations()[0])


class TestWhyItDidNotResolve:
    """Four ways to come back with nothing, and four things to do about it."""

    def test_a_pin_that_does_not_fit_names_both_values(self, tmp_path):
        why = v2(tmp_path, spec={'sr': 16000, 'window': 'hamming'}
                 ).specializations()[0]['why']
        assert "window='hann'" in why        # what it is for
        assert "window='hamming'" in why     # what this datablock is

    def test_never_built_here_says_so(self, tmp_path, built):
        """Distinct from "built and then cleared": one means the hash is wrong
        or the lake is, the other means the data went away."""
        block = v2(tmp_path, spec={'sr': 22050})
        assert block.matching_specializations()          # it applies
        why = block.specializations()[0]['why']
        assert 'never built here' in why or 'no journal' in why, why

    def test_a_cleared_build_says_the_data_is_gone(self, tmp_path, built):
        """The case that used to read identically to never having been built,
        and calls for the opposite response."""
        os.remove(built.path('spectra'))
        row = v2(tmp_path).specializations()[0]
        assert not row
        assert 'not there any more' in row['why']
        assert 'cleared' in row['why']

    def test_the_reason_is_one_line(self, tmp_path):
        """It is joined into `why` and printed in a field-per-line report, and
        an exception's own message may carry newlines."""
        why = v2(tmp_path / 'nowhere').specializations()[0]['why']
        assert '\n' not in why


class Moved(V1):
    """V1 moved to another anchor unchanged: its past is V1's, under V1's anchor."""

    SPECIALIZATIONS = [
        Datablock.Specialization(spec={}, topics='SAME', anchor=ANCHOR, note="moved unchanged"),
    ]


class TestACopyIsAdoptedLikeABuild:
    """A build brought from another lake with `UNSAFE_copy_from` lands in the
    dbx layout under its own anchor and key, journaled `UNSAFE_copy_from:END`:
    it is that datablock's data, and a specialization adopts it as it would the
    build itself."""

    @pytest.fixture
    def copied(self, tmp_path):
        there = v1(tmp_path / 'there')
        there.build()
        here = v1(tmp_path / 'here')
        here.UNSAFE_copy_from(there.anchorkeypath, OVERRIDE=True)
        assert here.valid() is True
        return here

    def test_the_grown_class_adopts_it(self, tmp_path, copied):
        block = adopted(v2(tmp_path / 'here'))
        assert block.specialization == V2.SPECIALIZATIONS[0]
        assert block.path('spectra') == copied.path('spectra')
        assert block.read('spectra') == 'spectra-16000'

    def test_a_moved_class_adopts_it_under_the_old_anchor(self, tmp_path, copied):
        block = adopted(Moved(datalake=str(tmp_path / 'here'), spec={'sr': 16000}))
        assert block.anchor != copied.anchor
        assert block.path('spectra') == copied.path('spectra')
        assert block.valid() is True

    def test_only_a_finished_copy_counts(self):
        assert 'UNSAFE_copy_from:END' in Datablock.SPECIALIZATION_EVENTS
        assert 'UNSAFE_copy_from:BEGIN' not in Datablock.SPECIALIZATION_EVENTS
        assert 'UNSAFE_copy_from:ERROR' not in Datablock.SPECIALIZATION_EVENTS


# ═══════════════════════════════════════════════════════════════════════
#  What a specialization is gated on
# ═══════════════════════════════════════════════════════════════════════

class TestTheGateIsPerSpecialization:
    """A partial specialization has to survive losing its memo.

    `spectra` comes from the narrower datablock and `phases` is this datablock's own.
    Once it builds `phases`, the datablock no longer "has nothing" -- and asking
    that question over ALL its topics is what makes the next construction
    decline the specialization it had been living on, go invalid for want of
    `spectra`, and rebuild what it had been reading.

    Normally the `.redirection` topic hides this: it is written when the
    specialization resolves, and read in place of resolving again. But that is
    a CACHE. Delete it, or write it somewhere else -- which is what happens
    when a pipeline resolves on an untagged instance and then tags it -- and
    the gate is the only thing left, and it gives the wrong answer.

    The question it has to ask is narrower: none of the topics THIS
    specialization covers. Whatever else is there is this datablock's own build of
    its own topics, which is what it is supposed to have.
    """

    def _partially_built(self, tmp_path, forget_the_memo=True):
        """A V2 living on the specialization, with its own topic built."""
        v1(tmp_path).build()
        first = adopted(v2(tmp_path))
        assert first.ownedtopics() == ['phases'], first.ownedtopics()
        first.build()
        own = sorted(x for x in os.listdir(first.anchorkeypath) if x != '.journal')
        assert own == ['.redirection', 'phases'], own
        if forget_the_memo:
            shutil.rmtree(os.path.join(first.anchorkeypath, '.redirection'))
        return first

    def test_the_memo_intact_keeps_it(self, tmp_path):
        """The easy half, and the reason this went unnoticed."""
        self._partially_built(tmp_path, forget_the_memo=False)
        assert adopted(v2(tmp_path)).redirected_topics() == ['spectra']

    def test_the_memo_is_a_cache_and_not_the_answer(self, tmp_path):
        """Resolving again has to reach the same conclusion as reading it."""
        self._partially_built(tmp_path)
        again = adopted(v2(tmp_path))
        assert again.redirected_topics() == ['spectra']
        assert again.ownedtopics() == ['phases']
        assert again.valid()

    def test_without_it_the_datablock_would_rebuild_what_it_reads(self, tmp_path):
        """What going invalid here costs: the whole narrower build, again."""
        self._partially_built(tmp_path)
        assert adopted(v2(tmp_path)).read('spectra') == 'spectra-16000'

    def test_half_of_a_specializations_topics_present_declines_it(self, tmp_path):
        """The mixing case the all-or-nothing rule was written for.

        `spectra` present at this datablock's OWN path means a build wrote it
        here. Reading the specialization's copy for the rest would put two
        computations' output under one hash, so the specialization is off.
        """
        v1(tmp_path).build()
        block = v2(tmp_path, use_specializations=False)
        block.build()                               # writes both topics itself
        assert 'spectra' in os.listdir(block.anchorkeypath)
        fresh = v2(tmp_path)
        assert fresh._redirected_paths_ is None
        assert fresh.ownedtopics() == ['spectra', 'phases']


class TestAFailedSpecializationIsNotRemembered:
    """Deliberately not memoized: the target may yet be built.

    A resolution that succeeds writes `.redirection` and is never resolved
    again. A failure writes nothing, because the only thing that would make it
    permanent is a promise nobody can make -- that no later build will put the
    narrower datablock in the journal.
    """

    def test_the_datablock_is_invalid_and_build_builds_it(self, tmp_path):
        """Claim one: nothing to specialize onto means an ordinary build."""
        block = v2(tmp_path)                       # V1 was never built
        assert block.matching_specializations()    # it applied
        assert block._redirected_paths_ is None    # and did not resolve
        assert not block.valid()
        block.build()
        assert block.valid()
        assert block.read('spectra') == 'spectra-16000'   # its own, not V1's

    def test_a_later_construction_picks_up_a_target_built_since(self, tmp_path):
        """Claim two, and the reason a failure must not be memoized."""
        missed = v2(tmp_path)
        assert adopted(missed)._redirected_paths_ is None
        assert missed._redirected_paths_ is None
        v1(tmp_path).build()                       # the target arrives late
        assert adopted(v2(tmp_path)).redirected_topics() == ['spectra']

    def test_the_instance_that_missed_does_not_pick_it_up(self, tmp_path):
        """The limit of that: resolution happens at construction, not at build.

        An instance that already missed goes on to build for itself. Nothing
        is wrong with the data it writes -- it is the same computation -- it
        is simply not the reuse the specialization was for.
        """
        missed = v2(tmp_path)
        v1(tmp_path).build()
        assert missed._redirected_paths_ is None
        assert missed.ownedtopics() == ['spectra', 'phases']

    def test_nothing_is_written_when_it_fails(self, tmp_path):
        """No `.redirection`, so the next construction asks again."""
        block = v2(tmp_path)
        assert block._redirected_paths_ is None
        assert not os.path.exists(os.path.join(block.anchorkeypath, '.redirection'))


class TestSetIsAnOrdinaryConstruction:
    """`.set()` keeps a resolved redirection -- except where it must not.

    Nothing is carried in the state: a `.set()` of an operational parameter,
    a deepcopy or an unpickle in a worker recovers the redirection from the
    `.redirection` marker at its path, which costs no journal scan. But the
    decision to redirect at all is made by asking what is at THIS datablock's own
    path, so a `.set()` that MOVES the datablock has to ask again. Carrying there
    is how a reel came to live on paths resolved for a path nothing was ever
    built at, with its `.redirection` memo written where no later construction
    would look.
    """

    def _redirected(self, tmp_path):
        v1(tmp_path).build()
        b = adopted(v2(tmp_path))
        assert b.redirected_topics() == ['spectra']
        return b

    def test_an_operational_parameter_carries_it(self, tmp_path):
        """The case the carry exists for: same datablock, same path, no rescan."""
        carried = self._redirected(tmp_path).set(verbose=True)
        assert carried._redirected_paths_ is not None       # off the .redirection marker

    def test_a_deepcopy_carries_it(self, tmp_path):
        import copy as _copy
        assert _copy.deepcopy(self._redirected(tmp_path))._redirected_paths_ is not None

    @pytest.mark.pinned
    def test_a_move_onto_built_data_is_not_redirected_over(self, tmp_path):
        """The teeth. The block is redirected at its own path; the path it
        moves TO already holds the topics the specialization covers, built
        there. Carrying the old decision would have it read another block's
        `spectra` while its own sat beside it -- a decision made about a path
        where that topic was absent, applied to one where it is not.
        """
        v1(tmp_path).build()
        moving = self._redirected(tmp_path)
        # A tag moves a block only where its keyby puts the tag in the path.
        elsewhere = v2(tmp_path, tag='mine', keyby='tag_version_shorthash', use_specializations=False)
        elsewhere.build()                      # builds both topics for itself
        assert 'spectra' in os.listdir(elsewhere.anchorkeypath)

        moved = moving.set(tag='mine', keyby='tag_version_shorthash')
        assert moved.anchorkeypath == elsewhere.anchorkeypath
        assert moved._redirected_paths_ is None
        assert moved.ownedtopics() == ['spectra', 'phases']
        assert moved.read('spectra') == 'spectra-16000'   # its own copy

    def test_a_move_to_empty_storage_comes_back_with_nothing(self, tmp_path):
        """No journal there, so nothing to resolve against -- rather than the
        old datablock's absolute paths, which describe another lake entirely."""
        moved = self._redirected(tmp_path).set(datalake=str(tmp_path / 'elsewhere'))
        assert moved._redirected_paths_ is None

    def test_a_move_that_still_qualifies_resolves_for_itself(self, tmp_path):
        """Asking again is the point, not getting a different answer.

        The narrower datablock's hash is reconstructed from the SPEC, so a datablock
        that moved but still has nothing of its own at the new path resolves
        to the same build -- by its own reasoning, not by inheritance.
        """
        moved = adopted(self._redirected(tmp_path).set(tag='nowhere-near'))
        assert moved.redirected_topics() == ['spectra']


def test_specialization_reconstructs_legacy_build():
    """A modern class (no LEGACY flags) can specialize back to a datablock built with legacy typing/signature."""
    from dataclasses import dataclass
    from dbx.datablocks import Datablock, DATAFILE

    class LegacyDatablock(Datablock):
        LEGACY_TYPING = True
        LEGACY_SIGNATURE = True
        TOPICS = {'data': 'data.txt'}

        @dataclass
        class VAR(Datablock.VAR):
            x: int = 1

    class ModernDatablock(Datablock):
        TOPICS = {'data': DATAFILE('data.txt')}
        SPECIALIZATIONS = [
            Datablock.Specialization(spec={}, topics={'data': 'data.txt'}, legacy=True)
        ]

        @dataclass
        class VAR(Datablock.VAR):
            x: int = 1

    old = LegacyDatablock(datalake='/tmp/dummy')
    new = ModernDatablock(datalake='/tmp/dummy')
    assert new.hash != old.hash
    assert old.hash in new.specialization_hashes()


def test_specialization_unsafe_redirect_all_topics(tmp_path):
    """UNSAFE_redirect_all_topics redirects all topics recorded in the matched build."""
    from dbx.datablocks import Datablock, DATAFILE

    class HistoricalDatablock(Datablock):
        ANCHOR = 'TestDatablock'
        TOPICS = {'a': 'a.txt'}

        def __build__(self):
            # Simulates historical build writing/recording an undeclared topic 'b'
            self.TOPICS = {'a': 'a.txt', 'b': 'b.txt'}
            with open(self.path('a', ensure_dirpath=True), 'w') as f:
                f.write('A')
            with open(self.path('b', ensure_dirpath=True), 'w') as f:
                f.write('B')
            return self

    class ModernDatablock(Datablock):
        ANCHOR = 'TestDatablock'
        TOPICS = {'a': DATAFILE('a.txt'), 'b': DATAFILE('b.txt')}
        SPECIALIZATIONS = [
            Datablock.Specialization(spec={}, topics={'a': 'a.txt'}, UNSAFE_redirect_all_topics=True)
        ]

    hist = HistoricalDatablock(datalake=str(tmp_path)).build()
    assert hist.valid_path(hist.path('a'))

    modern = ModernDatablock(datalake=str(tmp_path))
    assert not modern.valid(), "constructing it adopts nothing"
    modern.build()
    assert modern.valid()
    assert set(modern.redirected_topics()) == {'a', 'b'}


def test_specialization_reconstructs_legacy_list_topics():
    """A Specialization can declare topics as a list to reconstruct legacy list-form TOPICS."""
    from dbx.datablocks import Datablock, DATADIR

    class LegacyListDatablock(Datablock):
        VERSION = 6
        LEGACY_NORM = True
        TOPICS = ['shards']

    class ModernListDatablock(Datablock):
        VERSION = 6
        TOPICS = {'shards': DATADIR}
        SPECIALIZATIONS = [
            Datablock.Specialization(
                spec={},
                topics=['shards'],
                legacy=True,
                note='Legacy pre-marker build with list TOPICS',
            )
        ]

    old = LegacyListDatablock()
    new = ModernListDatablock()
    assert old.hash == new.get_hash(ModernListDatablock.SPECIALIZATIONS[0])
    assert old.hash in new.specialization_hashes()



class Three(Datablock):
    """A class of three topics, as built before its VERSION 2."""

    ANCHOR = 'Three'
    TOPICS = {'a': 'a.txt', 'b': 'b.txt', 'c': 'c.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 1

    def __build__(self):
        for topic in self.ownedtopics():
            with open(self.path(topic, ensure_dirpath=True), 'w') as f:
                f.write(f"{topic}-{self.var.n}-v{getattr(self, 'VERSION', None)}")

    def __read__(self, topic):
        with open(self.path(topic)) as f:
            return f.read()


class ThreeTwoOf(Three):
    """VERSION 2, whose `a` and `b` are VERSION 1's: those two adopted, `c` built afresh."""

    VERSION = 2
    SPECIALIZATIONS = [Datablock.Specialization(spec={}, topics=Three.TOPICS, version=None, redirect_topics=('a', 'b'))]


class ThreeAll(Three):
    """VERSION 2, whose every topic is VERSION 1's."""

    VERSION = 2
    SPECIALIZATIONS = [Datablock.Specialization(spec={}, topics=Three.TOPICS, version=None)]


class TestAPartialCopyIsAdoptedForWhatItCopied:
    """A build copied in only in part -- stopped where it ran before its last topic -- is journaled
    `UNSAFE_copy_from:PARTIAL`, naming the topics it brought. A specialization naming only those adopts them from it;
    one naming a topic it did not bring does not."""

    @pytest.fixture
    def partial(self, tmp_path):
        there = Three(datalake=str(tmp_path / 'there'))
        there.build()
        os.remove(there.path('c'))
        here = Three(datalake=str(tmp_path / 'here'))
        here.UNSAFE_copy_from(there.anchorkeypath, OVERRIDE=True, validate=False)
        assert not here.valid()
        return here

    def test_its_entry_names_what_it_copied(self, partial):
        j = partial.buildjournal(event='UNSAFE_copy_from:PARTIAL')
        assert j.get(0)['copied'] == 'a, b'

    def test_a_specialization_naming_only_what_it_copied_adopts_it(self, tmp_path, partial):
        dblk = ThreeTwoOf(datalake=str(tmp_path / 'here'))
        assert dblk.hash != partial.hash
        assert dblk.find_specialization() is not None
        dblk.build()
        assert dblk.valid()
        assert dblk.path('a') == partial.path('a') and dblk.read('a') == 'a-1-vNone'
        assert dblk.read('c') == 'c-1-v2', "the topic it did not copy is built afresh"

    def test_a_specialization_naming_a_topic_it_did_not_copy_does_not(self, tmp_path, partial):
        dblk = ThreeAll(datalake=str(tmp_path / 'here'))
        assert dblk.find_specialization() is None
        assert 'partial copy' in dblk.specializations()[0]['why']

    def test_a_partial_copy_from_before_entries_named_it_is_read_by_its_note(self, tmp_path):
        entry = {'event': 'UNSAFE_copy_from:PARTIAL', 'note': '/there/x; skipped, not at the source: c',
                 'paths': str({'a': '/here/a.txt', 'b': '/here/b.txt', 'c': '/here/c.txt'})}
        from dbx.journals import BuildJournalEntry
        assert ThreeAll(datalake=str(tmp_path))._copied_topics_(BuildJournalEntry(entry)) == {'a', 'b'}
