"""Topic markers -- a topic declared by what it IS, not by a sentinel value.

`DIRTOPIC` is `None` and `SYNTOPIC` is `()`: values chosen so they
cannot collide with a filename, which a reader still has to know by heart.
`DIR` and `SYNTHETIC` say the same things as themselves, and `DATASLICE` says
the one thing no sentinel could -- what columns the slice has, which is the
reason the markers exist at all.  Under `SLICETOPIC` a slice's columns lived
in whatever dict `__build__` happened to hand the writers: they reached no
hash, so a datablock could change shape and go on claiming to be the same datablock.

A declaration holding a marker IS a marker declaration -- nothing announces it,
and a declaration mixing the two spellings is refused rather than rendered half
each way.  The spellings differ: a marker renders as itself where the sentinel
renders as its value, and a filename renders quoted where the older spelling
renders it bare.  So adopting the markers re-keys a datablock, and every datablock
spelled the older way keeps its rendering, and its hashes, exactly.

The other half: a `Datatable` spelled with the markers stops carrying its
TABLET's slice topics in its own signature.  Another datablock's topics were never its
identity to hold, and the TABLET is already part of the table.
"""
import json
import os
import pathlib
from dataclasses import dataclass

import pytest

import dbx
from dbx.datablocks import (
    DATADICT,
    DATADIR,
    DATAFILE,
    DIR,
    DIRTOPIC,
    SYNTHETIC,
    SYNTOPIC,
    Datablock,
    literal_topics,
)

pytest.importorskip("streaming", reason="mosaicml-streaming is an optional dependency")

from dbx.datatables import DATASLICE, SLICETOPIC, Datatablet, Datatable


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Marked(Datablock):
    """One of each marker, beside an ordinary file topic."""

    VERSION = 1
    TOPICS = {'data': 'data.txt', 'masks': DIR, 'cache': SYNTHETIC}

    def __build__(self):
        with open(self.path('data', ensure_dirpath=True), 'w') as f:
            f.write('data')
        os.makedirs(self.dirpath('masks'), exist_ok=True)
        with open(os.path.join(self.dirpath('masks'), 'm.bin'), 'wb') as f:
            f.write(b'\x00')


class Sentinels(Datablock):
    """The same datablock in the spelling the markers replace."""

    VERSION = 1
    TOPICS = {'data': 'data.txt', 'masks': DIRTOPIC, 'cache': SYNTOPIC}

    def __build__(self):
        pass


class MarkedTablet(Datatablet):
    VERSION = 1
    TOPICS = {'numbers': DATASLICE(idx='int', square='int'), 'note': 'note.txt'}

    @dataclass
    class VAR(Datatablet.VAR):
        n: int = 3
        index: int = 0     # its place in its table: two tablets alike in all else are two datablocks

    def __build__(self):
        with self.slice_writers() as writers:
            for i in range(self.var.n):
                writers['numbers'].write({'idx': i, 'square': i * i})
        with self.fs.open(self.path('note', ensure_dirpath=True), 'w') as f:
            f.write("tablet note")


class MarkedTable(Datatable):
    VERSION = 1
    TABLET = MarkedTablet
    TOPICS = {'tab_paths': DIR, 'done': 'done'}

    @dataclass
    class VAR(Datatable.VAR):
        n_tablets_: int = 2

    @property
    def n_tablets(self):
        return self.var.n_tablets_

    def __tablet__(self, idx, **kw):
        return super().__tablet__(idx, index=idx, **kw)


def block(cls, tmp_path, **kwargs):
    return cls(datalake=str(tmp_path), **kwargs)


# ---------------------------------------------------------------------------
# The declaration decides the era
# ---------------------------------------------------------------------------

class TestTheDeclarationDecidesTheEra:
    """Nothing announces the era: holding a marker is what makes one."""

    def test_a_declaration_holding_a_marker_quotes_its_filenames(self, tmp_path):
        assert block(Marked, tmp_path)._topics_signature_() == (
            "topic:data='data.txt'", 'topic:masks=DIR', 'topic:cache=SYNTHETIC',
        )

    def test_a_declaration_holding_none_renders_as_it_always_has(self, tmp_path):
        assert block(Sentinels, tmp_path)._topics_signature_() == (
            'topic:data=data.txt', 'topic:masks=None', 'topic:cache=()',
        )

    def test_a_filename_belongs_to_neither_spelling(self, tmp_path):
        """Only filenames means nothing to detect, so it renders the older way
        -- which is what keeps every datablock that has one addressable."""
        class Files(Datablock):
            TOPICS = {'data': 'data.txt', 'more': 'more.txt'}

            def __build__(self):
                pass

        assert block(Files, tmp_path)._topics_signature_() == (
            'topic:data=data.txt', 'topic:more=more.txt',
        )

    def test_a_marker_beside_a_sentinel_is_refused(self, tmp_path):
        class Mixed(Datablock):
            TOPICS = {'masks': DIR, 'cache': SYNTOPIC}

            def __build__(self):
                pass

        with pytest.raises(ValueError, match="mixes the topic markers"):
            block(Mixed, tmp_path).typestr()

    def test_the_error_names_both_sides(self, tmp_path):
        class Mixed(Datablock):
            TOPICS = {'masks': DIR, 'old': DIRTOPIC}

            def __build__(self):
                pass

        with pytest.raises(ValueError, match=r"\['masks'\].*\['old'\]"):
            block(Mixed, tmp_path).typestr()

    def test_a_nested_mixture_is_refused(self, tmp_path):
        class Mixed(Datablock):
            TOPICS = {'data': {'frames': DIR, 'masks': DIRTOPIC}}

            def __build__(self):
                pass

        with pytest.raises(ValueError, match=r"data/frames.*data/masks"):
            block(Mixed, tmp_path).path('data', 'frames')

    def test_the_two_slice_spellings_are_a_mixture_too(self, tmp_path):
        class Mixed(Datatablet):
            TOPICS = {'a': DATASLICE(idx='int'), 'b': SLICETOPIC}

            def __build__(self):
                pass

        with pytest.raises(ValueError, match="mixes the topic markers"):
            block(Mixed, tmp_path).typestr()

    def test_an_inherited_sentinel_is_a_mixture(self, tmp_path):
        """A subclass adding a marker to a base's sentinels has to respell them,
        and re-keys by doing so. Which is the whole of what adopting them costs."""
        class Extended(Sentinels):
            TOPICS = {'extra': DIR, **Sentinels.TOPICS}

            def __build__(self):
                pass

        with pytest.raises(ValueError, match="mixes the topic markers"):
            block(Extended, tmp_path).typestr()


class TestMarkersRenderAsThemselves:

    def test_a_slice_renders_with_its_columns(self, tmp_path):
        assert "topic:numbers=DATASLICE(idx='int', square='int')" in block(MarkedTablet, tmp_path).typestr()

    def test_a_bare_slice_renders_as_the_bare_marker(self, tmp_path):
        class Bare(Datatablet):
            TOPICS = {'numbers': DATASLICE}

            def __build__(self):
                pass

        assert 'topic:numbers=DATASLICE' in block(Bare, tmp_path).typestr()

    def test_a_markers_own_arguments_keep_their_quotes(self, tmp_path):
        assert "DATASLICE(idx='int', square='int')" in block(MarkedTablet, tmp_path).typestr()

    def test_the_markers_are_exported_from_the_package(self):
        assert (dbx.DIR, dbx.SYNTHETIC, dbx.DATASLICE) == (DIR, SYNTHETIC, DATASLICE)


class TestAMarkerBehavesAsTheSentinelItReplaces:

    def test_dir_is_a_directory_topic(self, tmp_path):
        b = block(Marked, tmp_path)
        assert b.path('masks') == b.dirpath('masks')

    def test_synthetic_has_no_location(self, tmp_path):
        assert block(Marked, tmp_path).path('cache') is None

    def test_a_synthetic_topic_cannot_hold_a_datablock_back(self, tmp_path):
        b = block(Marked, tmp_path)
        b.build()
        assert b.valid()

    def test_a_slice_is_a_directory_topic(self, tmp_path):
        t = block(MarkedTablet, tmp_path)
        assert t.path('numbers') == t.dirpath('numbers')

    def test_a_built_slice_reads_back(self, tmp_path):
        t = block(MarkedTablet, tmp_path)
        t.build()
        assert t.data('numbers') == {'numbers': {'idx': [0, 1, 2], 'square': [0, 1, 4]}}


@pytest.mark.pinned
class TestAMarkerIsNotItsName:
    """Within one declaration, a marker and a file named for it stay apart.

    `{'masks': DIR, 'x': 'DIR'}` is a directory topic beside a topic stored in
    a file called `DIR`.  A leaf renders into the type string as its own text,
    so left bare the two would both render `=DIR` and one block's two topics
    would collide onto one segment while meaning different things.  Quoting the
    filename is what keeps them apart -- in the journal, where both are only ever
    text in a column, as much as in the hash.

    Across declarations they can still collide: a sentinel-spelled block renders
    its filenames bare, so its `{'masks': 'DIR'}` renders as a marker-spelled
    block's `{'masks': DIR}` does.  Closing that would mean re-rendering every
    block that predates the markers, which is the one thing the era exists to
    avoid.  Hence *within*: what one declaration says must be unambiguous.
    """

    def test_a_marker_and_a_file_named_for_it_render_apart(self, tmp_path):
        class Both(Datablock):
            TOPICS = {'masks': DIR, 'x': 'DIR'}

            def __build__(self):
                pass

        assert block(Both, tmp_path)._topics_signature_() == (
            'topic:masks=DIR', "topic:x='DIR'",
        )

    def test_a_parameterised_marker_and_the_string_of_its_call(self, tmp_path):
        class Both(Datatablet):
            TOPICS = {'numbers': DATASLICE(idx='int'), 'x': "DATASLICE(idx='int')"}

            def __build__(self):
                pass

        marker, filename = block(Both, tmp_path)._topics_signature_()
        assert marker == "topic:numbers=DATASLICE(idx='int')"
        assert filename != marker.replace('numbers', 'x')

    def test_a_recorded_marker_reads_back_as_the_marker(self):
        assert literal_topics(str({'masks': DIR, 'cache': SYNTHETIC})) == {
            'masks': DIR, 'cache': SYNTHETIC,
        }

    def test_a_recorded_filename_reads_back_as_a_filename(self):
        read = literal_topics(str({'masks': 'DIR'}))
        assert read == {'masks': 'DIR'} and read['masks'] is not DIR

    def test_a_recorded_slice_keeps_its_columns(self):
        read = literal_topics(str({'numbers': DATASLICE(idx='int', square='int')}))
        assert read['numbers'].columns == {'idx': 'int', 'square': 'int'}

    def test_an_unknown_name_is_not_evaluated(self):
        with pytest.raises(ValueError, match="not a topic marker"):
            literal_topics("{'masks': shutil}")


@pytest.mark.pinned
class TestASlicesColumnsAreItsIdentity:
    """A slice's columns are its shape, and its shape belongs in its hash.

    Two slices that differ in what they hold must not address one directory:
    the second build would read the first's shards and find columns it never
    wrote.  Order counts with the rest -- MDS reads a row back in the order it
    was written, so a permutation is a different slice too.
    """

    def _tab(self, tmp_path, columns):
        class Tab(Datatablet):
            TOPICS = {'numbers': DATASLICE(**columns)}

            def __build__(self):
                pass

        return block(Tab, tmp_path)

    def test_the_declared_columns_are_in_the_hash(self, tmp_path):
        a = self._tab(tmp_path, {'idx': 'int'})
        b = self._tab(tmp_path, {'idx': 'int', 'square': 'int'})
        assert a.hash != b.hash

    def test_retyping_a_column_re_keys(self, tmp_path):
        a = self._tab(tmp_path, {'idx': 'int'})
        b = self._tab(tmp_path, {'idx': 'str'})
        assert a.hash != b.hash

    def test_reordering_re_keys(self, tmp_path):
        a = self._tab(tmp_path, {'idx': 'int', 'square': 'int'})
        b = self._tab(tmp_path, {'square': 'int', 'idx': 'int'})
        assert a.hash != b.hash

    def test_the_same_columns_agree(self, tmp_path):
        """The guard: without it every assertion above could pass by everything
        differing from everything."""
        a = self._tab(tmp_path, {'idx': 'int', 'square': 'int'})
        b = self._tab(tmp_path, {'idx': 'int', 'square': 'int'})
        assert a.hash == b.hash


@pytest.mark.pinned
class TestTheDeclarationIsWhatGetsWritten:
    """What a block declares and what it writes may not differ.

    The declaration is in the hash.  A build that wrote other columns would
    leave the hash asserting a shape the data does not have -- which is worse
    than not declaring the columns at all, because it looks checked.
    """

    def test_columns_that_disagree_are_refused(self, tmp_path):
        class Disagreeing(Datatablet):
            TOPICS = {'numbers': DATASLICE(idx='int')}

            def __build__(self):
                with self.slice_writers({'numbers': {'idx': 'str'}}):
                    pass

        with pytest.raises(ValueError, match="declared"):
            block(Disagreeing, tmp_path).build()

    def test_a_reordering_is_a_disagreement(self, tmp_path):
        class Reordered(Datatablet):
            TOPICS = {'numbers': DATASLICE(idx='int', square='int')}

            def __build__(self):
                with self.slice_writers({'numbers': {'square': 'int', 'idx': 'int'}}):
                    pass

        with pytest.raises(ValueError, match="declared"):
            block(Reordered, tmp_path).build()

    def test_a_restatement_is_allowed(self, tmp_path):
        class Restated(Datatablet):
            TOPICS = {'numbers': DATASLICE(idx='int')}

            def __build__(self):
                with self.slice_writers({'numbers': {'idx': 'int'}}) as writers:
                    writers['numbers'].write({'idx': 0})

        b = block(Restated, tmp_path)
        b.build()
        assert b.data('numbers') == {'numbers': {'idx': [0]}}


class TestSliceWritersTakesTheDeclaration:

    def test_no_argument_is_needed(self, tmp_path):
        t = block(MarkedTablet, tmp_path)
        t.build()
        assert t.slice_columns('numbers') == {'idx': 'int', 'square': 'int'}
        assert t.data('numbers')['numbers']['square'] == [0, 1, 4]

    def test_the_old_names_are_aliases(self, tmp_path):
        t = block(MarkedTablet, tmp_path)
        assert t.declared_columns('numbers') == t.slice_columns('numbers')
        assert t.declared_schema('numbers') == t.slice_schema('numbers')

    def test_a_bare_slice_still_needs_its_columns_passed(self, tmp_path):
        class Bare(Datatablet):
            TOPICS = {'numbers': DATASLICE}

            def __build__(self):
                with self.slice_writers():
                    pass

        with pytest.raises(ValueError, match="no columns"):
            block(Bare, tmp_path).build()

    def test_the_sentinel_is_unaffected(self, tmp_path):
        class Sentinel(Datatablet):
            TOPICS = {'numbers': SLICETOPIC}

            def __build__(self):
                with self.slice_writers({'numbers': {'idx': 'int'}}) as writers:
                    writers['numbers'].write({'idx': 0})

        b = block(Sentinel, tmp_path)
        b.build()
        assert b.slice_columns('numbers') is None
        assert b.data('numbers') == {'numbers': {'idx': [0]}}

    def test_a_missing_slice_is_still_refused(self, tmp_path):
        class TwoSlices(Datatablet):
            TOPICS = {'numbers': SLICETOPIC, 'letters': SLICETOPIC}

            def __build__(self):
                with self.slice_writers({'numbers': {'idx': 'int'}}):
                    pass

        with pytest.raises(ValueError, match="letters"):
            block(TwoSlices, tmp_path).build()


class TestSliceColumnsAreChecked:

    def test_a_column_name_with_a_slash_is_refused(self):
        with pytest.raises(ValueError, match="may not contain"):
            DATASLICE(**{'a/b': 'int'})

    def test_a_column_type_with_a_slash_is_refused(self):
        with pytest.raises(ValueError, match="may not contain"):
            DATASLICE(idx='ndarray/int8')

    def test_a_column_type_must_be_a_string(self):
        with pytest.raises(TypeError, match="must be a string"):
            DATASLICE(idx=int)

    def test_a_name_that_is_not_an_identifier_uses_the_mapping_form(self):
        marker = DATASLICE({'my col': 'int'})
        assert marker.columns == {'my col': 'int'}
        assert str(marker) == "DATASLICE({'my col': 'int'})"
        assert literal_topics(str({'s': marker}))['s'].columns == {'my col': 'int'}

    def test_a_mapping_and_keywords_together_are_refused(self):
        with pytest.raises(TypeError, match="as keywords"):
            DATASLICE({'a': 'int'}, b='int')


# ---------------------------------------------------------------------------
# A table stops carrying the TABLET's topics
# ---------------------------------------------------------------------------

class TestAMarkedTableCarriesOnlyItsOwnTopics:

    def test_the_tablets_slices_are_not_in_the_tables_signature(self, tmp_path):
        segments = block(MarkedTable, tmp_path)._topics_signature_()
        assert not any('numbers' in segment for segment in segments)

    def test_a_table_spelled_the_older_way_still_carries_them(self, tmp_path):
        class LegacyTablet(Datatablet):
            TOPICS = {'numbers': SLICETOPIC}

            def __build__(self):
                pass

        class LegacyTable(Datatable):
            TABLET = LegacyTablet
            # Spelled as the base was before it took the markers.
            TOPICS = {'tab_paths': DIRTOPIC, 'done': 'done'}

            @property
            def n_tablets(self):
                return 1

        assert 'topic:numbers=SLICETOPIC' in block(LegacyTable, tmp_path)._topics_signature_()

    def test_the_table_still_routes_the_tablets_slices(self, tmp_path):
        """Identity is what stops carrying them; routing never did."""
        assert block(MarkedTable, tmp_path).slices() == ('numbers',)

    def test_the_table_reads_its_tablets_slices(self, tmp_path):
        table = block(MarkedTable, tmp_path)
        table.build()
        assert table.data('numbers')['numbers']['idx'] == [0, 1, 2, 0, 1, 2]


# ---------------------------------------------------------------------------
# The journal
# ---------------------------------------------------------------------------

class TestTheJournalRecordsMarkers:

    def test_the_recorded_topics_are_markers(self, tmp_path):
        b = block(Marked, tmp_path)
        b.build()
        assert b.buildjournal(loc=0).pretty.TOPICS == {
            'data': 'data.txt', 'masks': DIR, 'cache': SYNTHETIC,
        }

    def test_the_entry_answers_what_kind_each_topic_is(self, tmp_path):
        b = block(Marked, tmp_path)
        b.build()
        recorded = b.buildjournal(loc=0).pretty
        assert recorded._is_dir_topic_('masks') and not recorded._is_dir_topic_('data')
        assert recorded._is_syntopic_('cache') and not recorded._is_syntopic_('masks')

    def test_a_recorded_slice_keeps_its_columns(self, tmp_path):
        t = block(MarkedTablet, tmp_path)
        t.build()
        recorded = t.buildjournal(loc=0).pretty.TOPICS
        assert recorded['numbers'].columns == {'idx': 'int', 'square': 'int'}

    def test_a_datablock_does_not_differ_from_its_own_entry(self, tmp_path):
        b = block(Marked, tmp_path)
        b.build()
        assert b.difftopics(str(b.TOPICS)) == {}

    def test_a_marker_differs_from_the_sentinel_it_replaces(self, tmp_path):
        assert block(Marked, tmp_path).difftopics(str(Sentinels.TOPICS)) == {
            'data': ("'data.txt'", 'data.txt'),
            'masks': ('DIR', 'None'),
            'cache': ('SYNTHETIC', '()'),
        }


# ---------------------------------------------------------------------------
# DATADICT says what is IN the file
# ---------------------------------------------------------------------------

class Dicted(Datablock):
    """A file topic whose shape is declared, beside one whose is not."""

    VERSION = 1
    TOPICS = {'meta': DATADICT('meta.json', rows='int', run=dict(id='str', started='str')),
              'note': 'note.txt'}

    def __build__(self):
        with open(self.path('meta', ensure_dirpath=True), 'w') as f:
            json.dump({'rows': 3, 'run': {'id': 'abc', 'started': 'today'}}, f)
        with open(self.path('note', ensure_dirpath=True), 'w') as f:
            f.write('note')


class TestADatadictIsAFileTopic:
    """The filename is the marker's first argument, and is where the data goes."""

    def test_the_path_is_the_declared_filename(self, tmp_path):
        assert os.path.basename(block(Dicted, tmp_path).path('meta')) == 'meta.json'

    def test_it_is_not_a_directory_topic(self, tmp_path):
        b = block(Dicted, tmp_path)
        assert b._is_dir_topic_('meta') is False
        assert b._is_dir_topic_('note') is False

    def test_it_locates_the_same_file_a_bare_filename_would(self, tmp_path):
        class Bare(Datablock):
            VERSION = 1
            TOPICS = {'meta': 'meta.json'}

        marked, bare = block(Dicted, tmp_path), block(Bare, tmp_path)
        assert os.path.basename(marked.path('meta')) == os.path.basename(bare.path('meta'))

    def test_it_builds_and_reads_back(self, tmp_path):
        b = block(Dicted, tmp_path, tag='d')
        b.build()
        assert b.valid() is True
        with open(b.path('meta')) as f:
            assert json.load(f) == {'rows': 3, 'run': {'id': 'abc', 'started': 'today'}}

    def test_a_bare_datadict_locates_nothing_and_says_so(self, tmp_path):
        class Bare(Datablock):
            VERSION = 1
            TOPICS = {'meta': DATADICT}

        with pytest.raises(ValueError, match="names no file"):
            block(Bare, tmp_path).path('meta')


class TestADatadictSchemaIsItsIdentity:
    """The whole point: the shape is in the hash, as DATASLICE's columns are."""

    def _hash(self, tmp_path, topic):
        class Block(Datablock):
            VERSION = 1
            TOPICS = {'meta': topic}
        return block(Block, tmp_path, tag='h').hash

    def test_the_schema_renders_into_the_type_string(self, tmp_path):
        assert ("topic:meta=DATADICT('meta.json', rows='int', "
                "run=dict(id='str', started='str'))") in block(Dicted, tmp_path).typestr()

    def test_adding_a_key_re_keys(self, tmp_path):
        assert (self._hash(tmp_path, DATADICT('m.json', a='int'))
                != self._hash(tmp_path, DATADICT('m.json', a='int', b='int')))

    def test_retyping_a_key_re_keys(self, tmp_path):
        assert (self._hash(tmp_path, DATADICT('m.json', a='int'))
                != self._hash(tmp_path, DATADICT('m.json', a='str')))

    def test_retyping_a_NESTED_key_re_keys(self, tmp_path):
        assert (self._hash(tmp_path, DATADICT('m.json', n=dict(x='int')))
                != self._hash(tmp_path, DATADICT('m.json', n=dict(x='str'))))

    def test_reordering_keys_re_keys(self, tmp_path):
        assert (self._hash(tmp_path, DATADICT('m.json', a='int', b='int'))
                != self._hash(tmp_path, DATADICT('m.json', b='int', a='int')))

    def test_a_declared_schema_differs_from_the_bare_filename(self, tmp_path):
        assert (self._hash(tmp_path, DATADICT('m.json', a='int'))
                != self._hash(tmp_path, 'm.json'))


class TestADatadictRoundTrips:
    """A recorded str(TOPICS) reads back as the very marker that wrote it."""

    def test_the_nested_form_reads_back(self):
        marker = DATADICT('m.json', rows='int', run=dict(id='str'))
        read = literal_topics(str({'meta': marker}))['meta']
        assert read.filename == 'm.json'
        assert read.schema == {'rows': 'int', 'run': {'id': 'str'}}
        assert str(read) == str(marker)

    def test_a_key_that_is_not_an_identifier_uses_the_mapping_form(self):
        marker = DATADICT('m.json', {'my key': 'int', 'n': {'x': 'str'}})
        assert str(marker) == "DATADICT('m.json', {'my key': 'int', 'n': {'x': 'str'}})"
        assert literal_topics(str({'m': marker}))['m'].schema == marker.schema

    def test_an_empty_schema_renders_as_the_filename_alone(self):
        assert str(DATADICT('m.json')) == "DATADICT('m.json')"
        assert literal_topics(str({'m': DATADICT('m.json')}))['m'].filename == 'm.json'

    def test_the_bare_marker_is_still_a_name(self):
        assert str(DATADICT) == 'DATADICT'
        assert literal_topics(str({'m': DATADICT}))['m'] is DATADICT

    def test_it_is_exported_from_the_package(self):
        assert dbx.DATADICT is DATADICT


class TestDatadictArgumentsAreChecked:

    def test_a_filename_is_required(self):
        with pytest.raises(TypeError):
            DATADICT()

    def test_a_filename_with_a_slash_is_refused(self):
        with pytest.raises(ValueError, match="may not contain"):
            DATADICT('a/b.json')

    def test_a_filename_must_be_a_non_empty_string(self):
        for bad in ('', None, 3):
            with pytest.raises(TypeError, match="non-empty string"):
                DATADICT(bad)

    def test_a_key_with_a_slash_is_refused(self):
        with pytest.raises(ValueError, match="may not contain"):
            DATADICT('m.json', **{'a/b': 'int'})

    def test_a_dtype_with_a_slash_is_refused(self):
        with pytest.raises(ValueError, match="may not contain"):
            DATADICT('m.json', idx='ndarray/int8')

    def test_a_dtype_must_be_a_string_or_a_nested_dict(self):
        with pytest.raises(TypeError, match="must be a string or a nested"):
            DATADICT('m.json', idx=int)

    def test_a_nested_dtype_is_checked_too(self):
        with pytest.raises(TypeError, match="must be a string or a nested"):
            DATADICT('m.json', n=dict(x=int))

    def test_a_mapping_and_keywords_together_are_refused(self):
        with pytest.raises(TypeError, match="as keywords"):
            DATADICT('m.json', {'a': 'int'}, b='int')


# ---------------------------------------------------------------------------
# DATAFILE and DATADIR -- a third spelling that costs the old ones nothing
# ---------------------------------------------------------------------------

class TestAdoptingASpellingIsWhatMovesAHash:
    """The invariant the whole design rests on.

    A marker that is not parameterised renders as its bare NAME, so adding an
    optional note to SYNTHETIC, or a DATADIR beside DIR, cannot move a hash
    that exists. Only a declaration that writes the new spelling re-keys, and
    only itself.
    """

    @pytest.mark.pinned
    def test_every_bare_marker_renders_as_its_own_name(self):
        """`SYNTHETIC()` would be a new rendering of an old declaration."""
        for marker in (DIR, DATADIR, SYNTHETIC, DATAFILE, DATADICT, DATASLICE):
            assert str(marker) == marker.__name__

    @pytest.mark.pinned
    def test_the_marker_spelling_renders_exactly_as_it_did(self, tmp_path):
        assert [t for t in block(Marked, tmp_path).typestr().split('/') if 'topic:' in t] == [
            "topic:data='data.txt'", 'topic:masks=DIR', 'topic:cache=SYNTHETIC',
        ]

    @pytest.mark.pinned
    def test_the_sentinel_spelling_renders_exactly_as_it_did(self, tmp_path):
        assert [t for t in block(Sentinels, tmp_path).typestr().split('/') if 'topic:' in t] == [
            'topic:data=data.txt', 'topic:masks=None', 'topic:cache=()',
        ]

    def test_a_note_free_call_is_the_bare_marker_itself(self):
        assert DATADIR() is DATADIR
        assert SYNTHETIC() is SYNTHETIC

    def test_datadir_is_not_an_alias_of_dir(self):
        """Aliasing them would re-key every datablock that ever declared DIR."""
        assert DATADIR is not DIR
        assert str(DIR) == 'DIR' and str(DATADIR) == 'DATADIR'


class TestADatadirIsADirectory:

    def test_it_is_a_dir_so_every_directory_test_answers_for_it(self, tmp_path):
        class B(Datablock):
            VERSION = 1
            TOPICS = {'masks': DATADIR(note='per-frame masks')}

        assert issubclass(DIR, DATADIR), "DIR is the deprecated DATADIR, still rendering 'DIR'"
        assert block(B, tmp_path)._is_dir_topic_('masks') is True

    def test_the_note_renders(self):
        assert str(DATADIR(note='per-frame masks')) == "DATADIR('per-frame masks')"

    def test_the_note_is_in_the_identity(self, tmp_path):
        def h(topic):
            class B(Datablock):
                VERSION = 1
                TOPICS = {'masks': topic}
            return block(B, tmp_path, tag='h').hash

        assert h(DATADIR) != h(DATADIR('masks')) != h(DATADIR('other'))
        assert h(DATADIR) != h(DIR)


class TestADatafileIsAFileTopic:

    def test_it_names_the_same_file_a_bare_string_does(self, tmp_path):
        class Marker(Datablock):
            VERSION = 1
            TOPICS = {'rows': DATAFILE('rows.csv')}

        class Bare(Datablock):
            VERSION = 1
            TOPICS = {'rows': 'rows.csv'}

        assert (os.path.basename(block(Marker, tmp_path).path('rows'))
                == os.path.basename(block(Bare, tmp_path).path('rows')))

    def test_it_is_not_a_directory_topic(self, tmp_path):
        class B(Datablock):
            VERSION = 1
            TOPICS = {'rows': DATAFILE('rows.csv')}

        assert block(B, tmp_path)._is_dir_topic_('rows') is False

    def test_the_note_is_optional_in_the_rendering(self):
        assert str(DATAFILE('rows.csv')) == "DATAFILE('rows.csv')"
        assert (str(DATAFILE('rows.csv', note='one row per frame'))
                == "DATAFILE('rows.csv', 'one row per frame')")

    def test_adopting_it_re_keys_and_the_note_re_keys_again(self, tmp_path):
        def h(topic):
            class B(Datablock):
                VERSION = 1
                TOPICS = {'rows': topic}
            return block(B, tmp_path, tag='h').hash

        assert h('rows.csv') != h(DATAFILE('rows.csv')) != h(DATAFILE('rows.csv', note='note'))

    def test_a_bare_datafile_locates_nothing_and_says_so(self, tmp_path):
        class B(Datablock):
            VERSION = 1
            TOPICS = {'rows': DATAFILE}

        with pytest.raises(ValueError, match="names no file"):
            block(B, tmp_path).path('rows')

    def test_a_datadict_is_a_datafile(self):
        """So one test recognises every marker that carries a filename."""
        assert issubclass(DATADICT, DATAFILE)

    def test_a_datadicts_rendering_is_unchanged_by_that(self):
        assert str(DATADICT('m.json', a='int')) == "DATADICT('m.json', a='int')"


class TestASyntheticMayCarryANote:

    def test_the_note_renders_and_the_bare_form_does_not(self):
        assert str(SYNTHETIC) == 'SYNTHETIC'
        assert str(SYNTHETIC(note='derived on read')) == "SYNTHETIC('derived on read')"

    def test_it_is_still_synthetic(self, tmp_path):
        class B(Datablock):
            VERSION = 1
            TOPICS = {'cache': SYNTHETIC(note='derived on read')}

        b = block(B, tmp_path)
        assert b.path('cache') is None
        assert b.dirpath('cache') is None


class TestTheNewSpellingsRoundTrip:

    @pytest.mark.parametrize('marker', [
        DATAFILE('rows.csv'),
        DATAFILE('rows.csv', note='one row per frame'),
        DATADIR(note='per-frame masks'),
        SYNTHETIC(note='derived on read'),
    ])
    def test_a_recorded_declaration_reads_back_as_the_same_marker(self, marker):
        read = literal_topics(str({'x': marker}))['x']
        assert str(read) == str(marker)

    def test_they_are_exported_from_the_package(self):
        assert (dbx.DATAFILE, dbx.DATADIR) == (DATAFILE, DATADIR)


class TestTheNewMarkersArgumentsAreChecked:

    def test_a_datafile_needs_a_filename(self):
        with pytest.raises(TypeError):
            DATAFILE()

    def test_a_filename_with_a_slash_is_refused(self):
        with pytest.raises(ValueError, match="may not contain"):
            DATAFILE('a/b.csv')

    def test_a_note_with_a_slash_is_refused(self):
        for make in (lambda n: DATAFILE('r.csv', note=n), lambda n: DATADIR(note=n), lambda n: SYNTHETIC(note=n)):
            with pytest.raises(ValueError, match="may not contain"):
                make('a/b')

    def test_a_note_must_be_a_non_empty_string(self):
        for make in (lambda n: DATAFILE('r.csv', note=n), lambda n: DATADIR(note=n), lambda n: SYNTHETIC(note=n)):
            for bad in ('', 3):
                with pytest.raises(TypeError, match="non-empty string"):
                    make(bad)


# --- DATADIR('a', 'b'): a directory that declares what is under it --------

def test_a_declared_subdir_tree_canonicalises(tmp_path):
    """A sequence and a dict of the same tree reach one rendering, so one hash."""
    assert repr(DATADIR('meta', 'data')) == repr(DATADIR({'meta': None, 'data': None}))
    assert repr(DATADIR('meta', note='a lerobot dataset')) == \
        "DATADIR('meta', note='a lerobot dataset')"


def test_declaring_subdirs_keeps_it_one_directory_topic(tmp_path):
    """Unlike a nested TOPICS dict, which makes a group whose root is no topic at all."""
    class D(Datablock):
        TOPICS = {'data': DATADIR('meta', 'data', 'videos', note='a lerobot dataset')}

    b = D(datalake=str(tmp_path))
    assert b._is_dir_topic_('data') is True
    assert b.is_topicgroup('data') is False
    assert isinstance(b.path('data'), str)


def test_validity_wants_every_declared_subdir(tmp_path):
    """The point: a directory that exists says nothing about a build that died after
    writing the first of three subtrees."""
    class D(Datablock):
        TOPICS = {'data': DATADIR('meta', 'data', 'videos')}

    b = D(datalake=str(tmp_path))
    root = pathlib.Path(b.path('data', local=True))
    root.mkdir(parents=True)
    assert b.valid_topic('data') is False
    (root / 'meta').mkdir()
    assert b.valid_topic('data') is False
    (root / 'data').mkdir(); (root / 'videos').mkdir()
    assert b.valid_topic('data') is True


def test_subdirs_nest(tmp_path):
    class D(Datablock):
        TOPICS = {'data': DATADIR({'videos': ('chunk-000',)})}

    b = D(datalake=str(tmp_path))
    root = pathlib.Path(b.path('data', local=True))
    (root / 'videos').mkdir(parents=True)
    assert b.valid_topic('data') is False
    (root / 'videos' / 'chunk-000').mkdir()
    assert b.valid_topic('data') is True


def test_only_a_directory_takes_subdirs():
    """SYNTHETIC keeps its positional NOTE: it has no location, so it has nothing to
    declare, and reading its note as a directory name would be nonsense."""
    assert repr(SYNTHETIC(note='derived on read')) == "SYNTHETIC('derived on read')"
    with pytest.raises(TypeError):
        SYNTHETIC(note='derived on read', subdirs=('a',))


def test_a_subdir_name_may_not_be_a_path():
    with pytest.raises(ValueError, match="may not contain"):
        DATADIR('videos/chunk-000')


def test_prose_is_never_positional_and_a_recorded_note_still_reads_back():
    """`DATADIR('one PNG per frame')` meant a note before subdirs existed. Prose is a
    keyword now -- `doc=`, or `note=` for an old identity -- in every marker, and a
    positional one is refused rather than read as a name. The rendering is the identity
    and does not change, so a note RECORDED positionally reads back as the note it was."""
    for call in (lambda: DATADIR('one PNG per frame'), lambda: DATADIR('meta', 'one PNG per frame'),
                 lambda: DATAFILE('rows.csv', 'one row per frame'), lambda: SYNTHETIC('derived on read')):
        with pytest.raises(TypeError, match="never positional"):
            call()
    noted = {'masks': DATADIR(note='one PNG per frame'), 'rows': DATAFILE('rows.csv', note='one row per frame'),
             'derived': SYNTHETIC(note='derived on read')}
    assert str(noted) == ("{'masks': DATADIR('one PNG per frame'), 'rows': DATAFILE('rows.csv', 'one row per "
                          "frame'), 'derived': SYNTHETIC('derived on read')}")
    back = literal_topics(str(noted))
    assert {k: (v.note, str(v)) for k, v in back.items()} == {k: (v.note, str(v)) for k, v in noted.items()}


@pytest.mark.pinned
def test_declaring_subdirs_moves_the_hash_and_a_bare_marker_does_not(tmp_path):
    """Subdirs render into the type string, so declaring them re-keys -- while every
    declaration that does NOT use them renders exactly as before."""
    class Bare(Datablock):
        TOPICS = {'data': DATADIR}

    class Noted(Datablock):
        TOPICS = {'data': DATADIR(note='a lerobot dataset')}

    class Declared(Datablock):
        TOPICS = {'data': DATADIR('meta', note='a lerobot dataset')}

    hashes = {c.__name__: c(datalake=str(tmp_path)).hash for c in (Bare, Noted, Declared)}
    assert len(set(hashes.values())) == 3, hashes
    assert repr(DATADIR) == 'DATADIR' and repr(DATADIR()) == 'DATADIR'


def test_a_datadict_nested_key_with_keys_no_identifier_round_trips_through_recorded_topics():
    """`dict({'GO STRAIGHT': ...})`, as a nested key renders where a key is no identifier, reads back as that mapping."""
    marker = DATADICT('s.json', log={'all': dict(n='int'), 'GO STRAIGHT': dict(n='int')})
    assert "dict({" in repr(marker)
    read = literal_topics(str({'summary': marker}))
    assert repr(read['summary']) == repr(marker)
