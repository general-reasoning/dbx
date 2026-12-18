"""A redirected datablock's data made its own: `UNSAFE_consolidate_redirection`, and the lake-wide crawl.

A redirection -- by hand or by a specialization -- leaves a datablock reading
another's data. Consolidating copies that data in (hard links within one
filesystem), clears the redirection, and with *clear* removes the data where it
was, sparing what any other redirection in the lake reads; *redirect_back*
redirects the datablock it was taken from to where it went first, so that
identity still reads it. Every outcome is journaled, and
`BuildJournal.consolidation_reports` reads them back.
"""
import os

import pytest
from dataclasses import dataclass

from dbx.datablocks import DATAFILE, Datablock
import dbx
from dbx.journals import BuildJournal


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Built(Datablock):
    TOPICS = {'output': DATAFILE('output.txt'), 'notes': DATAFILE('notes.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1

    def __build__(self):
        for topic in self.ownedtopics():
            with open(self.path(topic, ensure_dirpath=True), 'w') as f:
                f.write(f"{topic}-{self.var.x}")

    def __read__(self, topic):
        with open(self.path(topic)) as f:
            return f.read()


class Old(Datablock):
    """Before a VAR rename: `layer`."""
    TOPICS = {'features': DATAFILE('features.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        layer: str = 'final'

    def __build__(self):
        with open(self.path('features', ensure_dirpath=True), 'w') as f:
            f.write(f"features-{self.var.layer}")

    def __read__(self, topic):
        with open(self.path(topic)) as f:
            return f.read()


class New(Old):
    """After it: `feature`, the builds under `layer` adopted by specialization."""

    @dataclass
    class VAR(Datablock.VAR):
        feature: str = 'final'

    SPECIALIZATIONS = [Datablock.Specialization(spec={}, topics={'features': DATAFILE('features.txt')},
                                                redirect_vars={'feature': 'layer'})]

    def __build__(self):
        raise AssertionError("a specialized New adopts Old's build and never builds")


ANCHOR = 'Renamed'


def built(lake, x=1):
    dblk = Built(datalake=str(lake), spec={'x': x})
    dblk.build()
    return dblk


def redirected(lake, source, x=2, topics=('output', 'notes')):
    """A datablock of its own hash, its *topics* redirected by hand to *source*'s."""
    dblk = Built(datalake=str(lake), spec={'x': x})
    paths = {t: source.path(t) for t in topics}
    assert dblk.UNSAFE_redirect(paths=paths, topics=list(topics), OVERRIDE=True)
    return dblk


def own(dblk, topic):
    return dblk.__path__(topic)


def events(dblk):
    return list(dblk.buildjournal(hash=dblk.hash)['event'])


class TestConsolidating:

    def test_the_data_becomes_its_own_and_the_redirection_goes(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        report = dblk.UNSAFE_consolidate_redirection(OVERRIDE=True)
        assert report['status'] == 'consolidated'
        fresh = Built(datalake=str(tmp_path), spec={'x': 2})
        assert not fresh.redirected()
        assert fresh.valid()
        assert fresh.path('output') == own(fresh, 'output')
        assert fresh.read('output') == 'output-1'

    def test_within_one_filesystem_it_is_hard_links(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        report = dblk.UNSAFE_consolidate_redirection(OVERRIDE=True)
        assert report['topics']['output']['how'] == 'link'
        assert os.stat(own(dblk, 'output')).st_ino == os.stat(source.path('output')).st_ino

    def test_link_false_copies(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        report = dblk.UNSAFE_consolidate_redirection(link=False, OVERRIDE=True)
        assert report['topics']['output']['how'] == 'copy'
        assert os.stat(own(dblk, 'output')).st_ino != os.stat(source.path('output')).st_ino

    def test_without_clear_the_source_stays(self, tmp_path):
        source = built(tmp_path)
        redirected(tmp_path, source).UNSAFE_consolidate_redirection(OVERRIDE=True)
        assert source.valid()

    def test_a_partial_redirection_moves_only_what_it_redirects(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source, topics=('output',))
        dblk.build()
        report = dblk.UNSAFE_consolidate_redirection(OVERRIDE=True)
        assert list(report['topics']) == ['output']
        assert Built(datalake=str(tmp_path), spec={'x': 2}).read('notes') == 'notes-2'

    def test_it_is_journaled_with_its_report(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        dblk.UNSAFE_consolidate_redirection(OVERRIDE=True)
        assert 'UNSAFE_consolidate_redirection' in events(dblk)
        assert 'UNSAFE_clear_redirection' in events(dblk)

    def test_a_datablock_not_redirected_is_left_alone(self, tmp_path):
        dblk = built(tmp_path)
        assert dblk.UNSAFE_consolidate_redirection(OVERRIDE=True)['status'] == 'not redirected'
        assert 'UNSAFE_consolidate_redirection' not in events(dblk)


class TestNothingIsWrittenUnlessItCanAllBeTaken:

    def test_a_dry_run_writes_nothing(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        report = dblk.UNSAFE_consolidate_redirection(dry_run=True)
        assert report['status'] == 'dry run'
        assert not os.path.exists(own(dblk, 'output'))
        assert Built(datalake=str(tmp_path), spec={'x': 2}).redirected()
        assert not any(e.startswith('UNSAFE_consolidate') for e in events(dblk))

    def test_data_not_there_skips_it_and_says_so(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        os.remove(source.path('notes'))
        report = dblk.UNSAFE_consolidate_redirection(OVERRIDE=True)
        assert report['status'] == 'skipped'
        assert 'not there' in report['why']
        assert not os.path.exists(own(dblk, 'output'))
        assert Built(datalake=str(tmp_path), spec={'x': 2}).redirected()
        assert 'UNSAFE_consolidate_redirection:SKIPPED' in events(dblk)

    def test_its_own_path_in_the_way_skips_it_unless_overwrite(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        os.makedirs(os.path.dirname(own(dblk, 'output')), exist_ok=True)
        with open(own(dblk, 'output'), 'w') as f:
            f.write('stale')
        assert dblk.UNSAFE_consolidate_redirection(OVERRIDE=True)['status'] == 'skipped'
        assert dblk.UNSAFE_consolidate_redirection(overwrite=True, OVERRIDE=True)['status'] == 'consolidated'
        assert Built(datalake=str(tmp_path), spec={'x': 2}).read('output') == 'output-1'


class TestClear:

    def test_clear_removes_the_source_no_one_else_reads(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        report = dblk.UNSAFE_consolidate_redirection(clear=True, OVERRIDE=True)
        assert sorted(report['cleared']) == sorted([source.path('output'), source.path('notes')])
        assert not os.path.exists(source.path('output'))
        assert Built(datalake=str(tmp_path), spec={'x': 2}).read('output') == 'output-1'

    @pytest.mark.pinned
    def test_clear_spares_what_another_redirection_reads(self, tmp_path):
        """Data another datablock is redirected to is never removed: it would read nothing."""
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        other = redirected(tmp_path, source, x=3)
        report = dblk.UNSAFE_consolidate_redirection(clear=True, OVERRIDE=True)
        assert report['cleared'] == []
        assert set(report['kept']) == {source.path('output'), source.path('notes')}
        assert Built(datalake=str(tmp_path), spec={'x': 3}).read('output') == 'output-1'
        assert other.valid()

    def test_redirect_back_needs_clear(self, tmp_path):
        source = built(tmp_path)
        with pytest.raises(ValueError):
            redirected(tmp_path, source).UNSAFE_consolidate_redirection(redirect_back=True, OVERRIDE=True)

    @pytest.mark.pinned
    def test_redirect_back_keeps_the_old_identity_reading_the_data(self, tmp_path):
        """With *redirect_back*, the datablock the data was taken from still reads it, from where it went."""
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        report = dblk.UNSAFE_consolidate_redirection(clear=True, redirect_back=True, OVERRIDE=True)
        assert set(report['redirected_back'].values()) == {source.anchorkeypath}
        assert not os.path.exists(source.__path__('output'))
        again = Built(datalake=str(tmp_path), spec={'x': 1})
        assert again.valid()
        assert again.path('output') == own(dblk, 'output')
        assert again.read('output') == 'output-1'


class TestASpecialization:
    """Consolidated, a specialized datablock no longer needs its specialization; redirected back, nor does the old."""

    def test_it_is_valid_without_its_specialization(self, tmp_path):
        Old(datalake=str(tmp_path), anchor=ANCHOR, spec={'layer': 'final'}).build()
        dblk = New(datalake=str(tmp_path), anchor=ANCHOR, spec={'feature': 'final'})
        dblk.build()
        assert dblk.redirected()
        report = dblk.UNSAFE_consolidate_redirection(clear=True, redirect_back=True, OVERRIDE=True)
        assert report['status'] == 'consolidated'
        alone = New(datalake=str(tmp_path), anchor=ANCHOR, spec={'feature': 'final'}, use_specializations=False)
        assert alone.valid() and not alone.redirected()
        assert alone.read('features') == 'features-final'
        old = Old(datalake=str(tmp_path), anchor=ANCHOR, spec={'layer': 'final'})
        assert old.read('features') == 'features-final'


class TestTheCrawl:

    def test_references_name_every_redirected_datablock(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        references = BuildJournal.redirection_references(datalake=str(tmp_path))
        assert set(references) == {dblk.anchorkeypath}
        assert references[dblk.anchorkeypath] == {'output': source.path('output'), 'notes': source.path('notes')}

    def test_references_are_found_in_a_compacted_anchor(self, tmp_path):
        """The compacted journal is a `.journal` in the anchor's own directory, which is still walked."""
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        BuildJournal.UNSAFE_compact(dblk.anchor, datalake=str(tmp_path), OVERRIDE=True, allow_unlocked=True)
        assert set(BuildJournal.redirection_references(datalake=str(tmp_path))) == {dblk.anchorkeypath}

    def test_the_owner_of_a_path_is_found_by_its_journal(self, tmp_path):
        source = built(tmp_path)
        entry = BuildJournal.owner_entry(source.path('output'), datalake=str(tmp_path))
        assert entry['hash'] == source.hash

    def test_the_owner_of_a_path_is_found_in_a_compacted_journal(self, tmp_path):
        source = built(tmp_path)
        BuildJournal.UNSAFE_compact(source.anchor, datalake=str(tmp_path), OVERRIDE=True, allow_unlocked=True)
        entry = BuildJournal.owner_entry(source.path('output'), datalake=str(tmp_path))
        assert entry['hash'] == source.hash

    def test_a_dry_run_reports_and_writes_nothing(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        rows = BuildJournal.UNSAFE_consolidate_redirections(datalake=str(tmp_path))
        assert list(rows['status']) == ['dry run']
        assert Built(datalake=str(tmp_path), spec={'x': 2}).redirected()
        assert len(BuildJournal.consolidation_reports(datalake=str(tmp_path))) == 0

    def test_it_consolidates_and_the_reports_read_back(self, tmp_path):
        source = built(tmp_path)
        redirected(tmp_path, source)
        redirected(tmp_path, source, x=3)
        rows = BuildJournal.UNSAFE_consolidate_redirections(clear=True, redirect_back=True, dry_run=False,
                                                           datalake=str(tmp_path), OVERRIDE=True)
        assert list(rows['status']) == ['consolidated', 'consolidated']
        # The first spares what the second still reads; the second, the last reader, clears it.
        assert sum(len(c) for c in rows['cleared']) == 2
        assert Built(datalake=str(tmp_path), spec={'x': 1}).read('output') == 'output-1'
        reports = BuildJournal.consolidation_reports(datalake=str(tmp_path))
        assert set(reports['event']) == {'UNSAFE_consolidate_redirection', 'UNSAFE_redirect'}
        back = reports.loc[reports['event'] == 'UNSAFE_redirect', 'consolidated_into']
        assert set(back) <= set(rows['anchorkeypath'])

    def test_dbx_dispatches_to_the_build_journal(self, tmp_path):
        source = built(tmp_path)
        redirected(tmp_path, source)
        rows = dbx.UNSAFE_consolidate_redirections(datalake=str(tmp_path))
        assert list(rows['status']) == ['dry run']

    def test_dbx_reads_the_reports_back(self, tmp_path):
        source = built(tmp_path)
        dblk = redirected(tmp_path, source)
        dbx.UNSAFE_consolidate_redirections(dry_run=False, datalake=str(tmp_path), OVERRIDE=True)
        reports = dbx.consolidation_reports(datalake=str(tmp_path))
        assert list(reports['anchorkeypath']) == [dblk.anchorkeypath]
        assert list(reports['status']) == ['consolidated']
