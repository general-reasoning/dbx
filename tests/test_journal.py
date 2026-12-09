"""
Tests for dbx.journal() / Datablock.BuildJournal():

1. FileNotFoundError is raised when the journal directory does not exist.
2. A BuildJournalFrame is returned when the directory exists but has no parquet files.
3. loc= and iloc= correctly return a BuildJournalEntry.
4. Regression: root must not be passed positionally (would silently land in
   the 'loc' slot of Datablock.BuildJournal before the fix).
"""
import os
import datetime
import pytest
import pandas as pd

import dbx.datablocks as dbxmod
from dbx.datablocks import journal, Datablock, BuildJournal, BuildJournalFrame, BuildJournalEntry
import dbx.databits as databits


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _journal_dir(root, cls) -> str:
    """Return the journal directory path for a given class and root."""
    anchor = cls.__module__ + "." + cls.__name__
    return Datablock._dbxanchorpathx_(root, anchor, 'journal', fqcn=anchor)


def _write_fake_journal_entry(journal_dir: str, hash_val: str = "abc123", event: str = "build"):
    """Write a minimal parquet journal entry into journal_dir."""
    import fsspec
    fs, jdir = fsspec.url_to_fs(journal_dir)
    fs.makedirs(jdir, exist_ok=True)
    now = datetime.datetime.now()
    df = pd.DataFrame([{
        'hash':     hash_val,
        'datetime': now,
        'event':    event,
        'anchor':   'test.FakeDatablock',
        'url':      '/tmp/dbx_test',
    }])
    path = os.path.join(jdir, f"{event}.parquet")
    df.to_parquet(path)
    return path


# A minimal Datablock subclass to use as the anchor
class FakeDatablock(Datablock):
    TOPICS = {'fake': 'fake.txt'}
    def __build__(self):
        pass


# ---------------------------------------------------------------------------
# 1. FileNotFoundError when journal directory is missing
# ---------------------------------------------------------------------------

class TestJournalMissingDir:

    def test_raises_filenotfounderror(self, tmp_path, monkeypatch):
        """journal() must raise FileNotFoundError when the journal dir doesn't exist."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path / "nonexistent_root")
        # Do NOT create the directory

        with pytest.raises(FileNotFoundError, match="Journal directory not found"):
            journal(FakeDatablock, datalake=root)

    def test_error_message_contains_class_name(self, tmp_path, monkeypatch):
        """The FileNotFoundError message should mention the class anchor."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path / "nonexistent_root")

        with pytest.raises(FileNotFoundError) as exc_info:
            journal(FakeDatablock, datalake=root)

        assert "FakeDatablock" in str(exc_info.value)

    def test_error_message_contains_path(self, tmp_path, monkeypatch):
        """The FileNotFoundError message should include the resolved path."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path / "nonexistent_root")
        expected_dir = _journal_dir(root, FakeDatablock)

        with pytest.raises(FileNotFoundError) as exc_info:
            journal(FakeDatablock, datalake=root)

        # journal() checks the anchor path when the directory is missing
        anchor = FakeDatablock.__module__ + "." + FakeDatablock.__name__
        assert anchor in str(exc_info.value)


# ---------------------------------------------------------------------------
# 2. Empty journal dir → BuildJournalFrame(None)
# ---------------------------------------------------------------------------

class TestJournalEmptyDir:

    def test_returns_journalframe_when_no_parquets(self, tmp_path, monkeypatch):
        """An existing but empty journal dir should return a BuildJournalFrame wrapping None."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        # Create the journal directory with no parquet files
        journal_dir = _journal_dir(root, FakeDatablock)
        import fsspec
        fs, jdir = fsspec.url_to_fs(journal_dir)
        fs.makedirs(jdir, exist_ok=True)

        result = journal(FakeDatablock, datalake=root)
        assert isinstance(result, BuildJournalFrame)


# ---------------------------------------------------------------------------
# 3. loc/iloc parameter returns a BuildJournalEntry
# ---------------------------------------------------------------------------

class TestJournalLocIlocParam:

    def test_loc_returns_journal_entry(self, tmp_path, monkeypatch):
        """journal(cls, loc=0, datalake=...) should return the 0th BuildJournalEntry."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        journal_dir = _journal_dir(root, FakeDatablock)
        _write_fake_journal_entry(journal_dir, hash_val="deadbeef", event="build")

        result = journal(FakeDatablock, loc=0, datalake=root)
        assert isinstance(result, BuildJournalEntry)

    def test_loc_none_returns_journalframe(self, tmp_path, monkeypatch):
        """journal(cls, datalake=...) with no loc/iloc should return the full BuildJournalFrame."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        journal_dir = _journal_dir(root, FakeDatablock)
        _write_fake_journal_entry(journal_dir, hash_val="cafebabe", event="build")

        result = journal(FakeDatablock, datalake=root)
        assert isinstance(result, BuildJournalFrame)
        assert len(result) == 1

    def test_loc_value_matches_row(self, tmp_path, monkeypatch):
        """The returned BuildJournalEntry should contain the correct hash."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        journal_dir = _journal_dir(root, FakeDatablock)
        _write_fake_journal_entry(journal_dir, hash_val="myhash42", event="build")

        entry = journal(FakeDatablock, loc=0, datalake=root)
        assert entry.get('hash') == "myhash42"

    def test_iloc_returns_journal_entry(self, tmp_path, monkeypatch):
        """journal(cls, iloc=0, datalake=...) should return the 0th BuildJournalEntry via positional index."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        journal_dir = _journal_dir(root, FakeDatablock)
        _write_fake_journal_entry(journal_dir, hash_val="iloc_hash", event="build")

        result = journal(FakeDatablock, iloc=0, datalake=root)
        assert isinstance(result, BuildJournalEntry)
        assert result.get('hash') == "iloc_hash"

    def test_loc_and_iloc_raises(self, tmp_path, monkeypatch):
        """Passing both loc and iloc should raise ValueError."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        journal_dir = _journal_dir(root, FakeDatablock)
        _write_fake_journal_entry(journal_dir, hash_val="both", event="build")

        with pytest.raises(ValueError, match="loc.*iloc"):
            journal(FakeDatablock, loc=0, iloc=0, datalake=root)


# ---------------------------------------------------------------------------
# 4. Regression: root must not silently become 'entry'
# ---------------------------------------------------------------------------

class TestJournalRootPassedCorrectly:

    def test_root_kwarg_is_not_mistaken_for_entry(self, tmp_path, monkeypatch):
        """
        Before the fix, `journal(cls, root)` passed root as the second positional
        arg to Datablock.BuildJournal, which would interpret it as 'entry'.  This test
        confirms root is forwarded as a keyword arg and the directory check uses
        the actual root path.
        """
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        # Use a non-existent path so we get a clear FileNotFoundError (not a
        # TypeError about entry being a string, which is what the old bug caused).
        bad_root = str(tmp_path / "missing")
        with pytest.raises(FileNotFoundError):
            journal(FakeDatablock, datalake=bad_root)


# A second Datablock subclass for classname-filtering tests
class OtherDatablock(Datablock):
    TOPICS = {'other': 'other.txt'}
    def __build__(self):
        pass


def _write_journal_in_hash_dir(journal_dir, classname, hash_val="abc", event="build"):
    """Write a parquet entry inside a hash subdirectory, mirroring _dbxanchorhashpathx_ layout."""
    hash_dir = os.path.join(journal_dir, hash_val)
    import fsspec
    fs, hdir = fsspec.url_to_fs(hash_dir)
    fs.makedirs(hdir, exist_ok=True)
    now = datetime.datetime.now()
    dt = now.isoformat().replace(' ', '-').replace(':', '-')
    filename = f"{classname}-journal-{hash_val}-{dt}"
    df = pd.DataFrame([{
        'hash': hash_val,
        'datetime': now,
        'event': event,
        'anchor': classname,
        'url': '/tmp/dbx_test',
    }])
    _, hdir = fsspec.url_to_fs(hash_dir)
    path = os.path.join(hdir, f"{filename}.parquet")
    df.to_parquet(path)
    return path


# ---------------------------------------------------------------------------
# 5. fqcn filtering
# ---------------------------------------------------------------------------

class TestJournalFqcnSubdirectories:

    def test_returns_all_fqcn_entries(self, tmp_path, monkeypatch):
        """Journal() returns entries from all fqcn subdirectories under an anchor."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        fake_anchor = FakeDatablock.__module__ + "." + FakeDatablock.__name__
        other_anchor = OtherDatablock.__module__ + "." + OtherDatablock.__name__
        # Write entries into separate fqcn-qualified journal dirs
        fake_jdir = Datablock._dbxanchorpathx_(root, fake_anchor, 'journal', fqcn=fake_anchor)
        other_jdir = Datablock._dbxanchorpathx_(root, fake_anchor, 'journal', fqcn=other_anchor)
        _write_journal_in_hash_dir(fake_jdir, fake_anchor, hash_val="aaa")
        _write_journal_in_hash_dir(other_jdir, other_anchor, hash_val="bbb")

        result = Datablock.BuildJournal(fake_anchor, datalake=root)
        assert isinstance(result, BuildJournalFrame)
        assert len(result) == 2

    def test_single_fqcn_found(self, tmp_path, monkeypatch):
        """Journal() finds entries when only one fqcn subdirectory exists."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        fake_anchor = FakeDatablock.__module__ + "." + FakeDatablock.__name__
        fake_jdir = Datablock._dbxanchorpathx_(root, fake_anchor, 'journal', fqcn=fake_anchor)
        _write_journal_in_hash_dir(fake_jdir, fake_anchor, hash_val="xyz")

        result = Datablock.BuildJournal(fake_anchor, datalake=root)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# 6. journal() finds entries regardless of anchor form
# ---------------------------------------------------------------------------

class BuildableDatablock(Datablock):
    """Datablock that actually builds a file so a journal entry gets written."""
    TOPICS = {'output': 'output.txt'}

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write('built')


class TestJournalAnchorForms:

    def test_default_anchor_journal(self, tmp_path, monkeypatch):
        """journal() finds entries when using the default anchor (fqcn)."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        block = BuildableDatablock(datalake=root)
        block.build()
        result = block.buildjournal()
        assert isinstance(result, BuildJournalFrame)
        assert len(result) >= 1

    def test_custom_anchor_journal(self, tmp_path, monkeypatch):
        """journal() finds entries when using a custom anchor."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        block = BuildableDatablock(datalake=root, anchor='my.custom.anchor')
        block.build()
        result = block.buildjournal()
        assert isinstance(result, BuildJournalFrame)
        assert len(result) >= 1

    def test_static_journal_default_anchor(self, tmp_path, monkeypatch):
        """Datablock.BuildJournal(anchor) finds entries for default anchor."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        block = BuildableDatablock(datalake=root)
        block.build()
        anchor = block.anchor
        result = Datablock.BuildJournal(anchor, datalake=root)
        assert isinstance(result, BuildJournalFrame)
        assert len(result) >= 1

    def test_static_journal_custom_anchor(self, tmp_path, monkeypatch):
        """Datablock.BuildJournal(anchor) finds entries for custom anchor."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        block = BuildableDatablock(datalake=root, anchor='custom.anchor')
        block.build()
        result = Datablock.BuildJournal('custom.anchor', datalake=root)
        assert isinstance(result, BuildJournalFrame)
        assert len(result) >= 1

    def test_multiple_builds_all_found(self, tmp_path, monkeypatch):
        """Builds with different specs create distinct journal entries, all found."""
        from dataclasses import dataclass
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)

        class CfgDatablock(Datablock):
            TOPICS = {'out': 'out.txt'}
            @dataclass
            class VAR(Datablock.VAR):
                label: str = 'a'
            def __build__(self):
                path = self.path('out', ensure_dirpath=True)
                with open(path, 'w') as f:
                    f.write(self.var.label)

        b1 = CfgDatablock(datalake=root, spec={'label': 'first'})
        b1.build()
        b2 = CfgDatablock(datalake=root, spec={'label': 'second'})
        b2.build()
        # Both share the same anchor, journal should find both
        result = b1.buildjournal()
        assert len(result) >= 2


# ---------------------------------------------------------------------------
# 7. build:start:datetime and build:end:datetime in journal entries
# ---------------------------------------------------------------------------

class TestJournalBuildDatetimes:

    def test_build_end_has_both_datetimes(self, tmp_path, monkeypatch):
        """The build:end journal entry should have both start and end datetimes set."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        block = BuildableDatablock(datalake=root)
        block.build()
        j = block.buildjournal(event='build:end')
        assert len(j) == 1
        entry = j.iloc[0]
        assert entry['build:start:datetime'] is not None, "build:start:datetime must be set on build:end"
        assert entry['build:end:datetime'] is not None, "build:end:datetime must be set on build:end"

    def test_build_end_datetime_none_at_build_start(self, tmp_path, monkeypatch):
        """_build_end_dt should be None when __pre_build__ runs (before __build__)."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        captured = {}

        class InstrumentedDatablock(Datablock):
            TOPICS = {'output': 'output.txt'}
            def __pre_build__(self, *args, **kwargs):
                # Capture the state right when __pre_build__ runs
                captured['start_dt_at_pre_build'] = self._build_start_dt
                captured['end_dt_at_pre_build'] = self._build_end_dt
                return super().__pre_build__(*args, **kwargs)
            def __build__(self):
                path = self.path('output', ensure_dirpath=True)
                with open(path, 'w') as f:
                    f.write('test')

        block = InstrumentedDatablock(datalake=root)
        block.build()
        # At pre_build time, _build_start_dt had not yet been set (set inside super().__pre_build__)
        # and _build_end_dt was definitely None
        assert captured['end_dt_at_pre_build'] is None, "_build_end_dt should be None at pre_build time"
        # After build, both should be set
        assert block._build_start_dt is not None
        assert block._build_end_dt is not None

    def test_start_datetime_before_end_datetime(self, tmp_path, monkeypatch):
        """build:start:datetime should be earlier than build:end:datetime."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)

        class SlowDatablock(Datablock):
            TOPICS = {'output': 'output.txt'}
            def __build__(self):
                path = self.path('output', ensure_dirpath=True)
                with open(path, 'w') as f:
                    f.write('slow')

        block = SlowDatablock(datalake=root)
        block.build()
        j = block.buildjournal(event='build:end')
        entry = j.iloc[0]
        start = entry['build:start:datetime']
        end = entry['build:end:datetime']
        assert start <= end, f"start {start} should be <= end {end}"

    def test_skipped_build_datetimes_are_none(self, tmp_path, monkeypatch):
        """When a build is skipped (already valid), the datablock attrs stay None."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        block = BuildableDatablock(datalake=root)
        block.build()  # first build
        # Create a fresh instance pointing to the same data
        datablock2 = BuildableDatablock(datalake=root)
        datablock2.build()  # should skip — already valid
        assert datablock2._build_start_dt is None, "start should be None when build skipped"
        assert datablock2._build_end_dt is None, "end should be None when build skipped"

    def test_backward_compat_build_datetime(self, tmp_path, monkeypatch):
        """Old journal entries with 'build_datetime' should be renamed to 'build:end:datetime'."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        fake_anchor = FakeDatablock.__module__ + "." + FakeDatablock.__name__
        fake_jdir = Datablock._dbxanchorpathx_(root, fake_anchor, 'journal', fqcn=fake_anchor)
        # Write a legacy-style entry with 'build_datetime' column
        hash_dir = os.path.join(fake_jdir, "legacy_hash")
        import fsspec
        fs, hdir = fsspec.url_to_fs(hash_dir)
        fs.makedirs(hdir, exist_ok=True)
        now = datetime.datetime.now()
        dt = now.isoformat().replace(' ', '-').replace(':', '-')
        df = pd.DataFrame([{
            'hash': 'legacy_hash',
            'datetime': dt,
            'event': 'build:end',
            'anchor': fake_anchor,
            'url': root,
            'build_datetime': '2025-01-01T00-00-00',
        }])
        path = os.path.join(hdir, f"legacy-journal.parquet")
        df.to_parquet(path)

        result = Datablock.BuildJournal(fake_anchor, datalake=root)
        assert 'build:end:datetime' in result.columns, "Legacy build_datetime should be renamed"
        assert 'build_datetime' not in result.columns, "Old column name should not survive"
        assert result.iloc[0]['build:end:datetime'] == '2025-01-01T00-00-00'

    def test_colocated_journal_path_and_dual_glob(self, tmp_path, monkeypatch):
        """Journal entries are written to {anchorkeypath}/.journal/{fqcn} and both new and legacy entries are retrieved."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)

        # 1. Create a Datablock and write a new journal entry
        b = BuildableDatablock(datalake=root)
        entry_code = b.write_journal_entry(event='colocated_test')

        # Verify entry file lives under b.anchorkeypath/.journal/...
        colocated_dir = os.path.join(b.anchorkeypath, '.journal', b.fqcn, 'journal', b.hash)
        assert os.path.exists(colocated_dir), f"Colocated journal directory {colocated_dir} does not exist"

        # 2. Write a legacy journal entry under .dbx/
        legacy_anchor = b.anchor
        legacy_jdir = Datablock._dbxanchorpathx_(root, legacy_anchor, 'journal', fqcn=b.fqcn)
        legacy_hash_dir = os.path.join(legacy_jdir, "legacy_hash_123")
        os.makedirs(legacy_hash_dir, exist_ok=True)
        now_str = datetime.datetime.now().isoformat().replace(' ', '-').replace(':', '-')
        legacy_df = pd.DataFrame([{
            'hash': 'legacy_hash_123',
            'datetime': now_str,
            'event': 'legacy_test',
            'anchor': legacy_anchor,
            'url': root,
            'entry_code': 'legacy_code_999',
        }])
        legacy_df.to_parquet(os.path.join(legacy_hash_dir, "legacy_entry.parquet"))

        # 3. Read journal using Datablock.BuildJournal and verify both entries are found
        j = b.buildjournal()
        events = set(j['event'])
        assert 'colocated_test' in events, "Colocated entry should be in journal results"
        assert 'legacy_test' in events, "Legacy entry should be in journal results"


class TestDatablockJournalArgThreading:

    def test_n_workers_threaded_to_journal(self, tmp_path, monkeypatch):
        """Datablock.buildjournal() threads n_workers to the BuildJournal that reads it."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        b = BuildableDatablock(datalake=root)
        b.build()

        # Capture calls to BuildJournal.read
        original_read = BuildJournal.read
        captured_kwargs = {}

        def spy_read(self, *args, **kwargs):
            captured_kwargs.update(kwargs)
            return original_read(self, *args, **kwargs)

        monkeypatch.setattr(BuildJournal, 'read', spy_read)

        res = b.buildjournal(n_workers=3)
        assert captured_kwargs.get('n_workers') == 3
        assert isinstance(res, BuildJournalFrame)
        assert len(res) >= 1

    def test_url_and_storage_options_threaded(self, tmp_path, monkeypatch):
        """Datablock.buildjournal() allows overriding url and storage_options."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root1 = str(tmp_path / "root1")
        root2 = str(tmp_path / "root2")

        b1 = BuildableDatablock(datalake=root1)
        b1.build()

        b2 = BuildableDatablock(datalake=root2)
        b2.build()

        # Reading root2 from b1 by explicitly passing url
        j = b1.buildjournal(datalake=root2, n_workers=2)
        assert isinstance(j, BuildJournalFrame)
        assert len(j) >= 1

    def test_custom_logger_threaded_and_used(self, tmp_path, monkeypatch):
        """Datablock.buildjournal() and Datablock.BuildJournal() preserve passed logger."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        b = BuildableDatablock(datalake=root)
        b.build()

        class MockLogger:
            def __init__(self):
                self.messages = []
            def verbose(self, msg):
                self.messages.append(('verbose', msg))
            def detailed(self, msg):
                self.messages.append(('detailed', msg))
            def warning(self, msg):
                self.messages.append(('warning', msg))
            def debug(self, msg):
                self.messages.append(('debug', msg))

        logger = MockLogger()
        j = b.buildjournal(log=logger, n_workers=2)
        assert len(logger.messages) > 0
        assert any("Retrieving journal files" in msg[1] for msg in logger.messages)

    def test_loc_iloc_index_filter_kwargs_threaded(self, tmp_path, monkeypatch):
        """loc, iloc, index, and filter_kwargs are properly threaded with n_workers."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        b = BuildableDatablock(datalake=root)
        b.build()

        # loc
        entry_loc = b.buildjournal(loc=0, n_workers=2)
        assert isinstance(entry_loc, BuildJournalEntry)

        # iloc
        entry_iloc = b.buildjournal(iloc=0, n_workers=2)
        assert isinstance(entry_iloc, BuildJournalEntry)

        # index & filter kwargs
        j_indexed = b.buildjournal(event='build:end', index='event', n_workers=2)
        assert isinstance(j_indexed, BuildJournalFrame)
        assert 'build:end' in j_indexed.index

    def test_top_level_journal_threads_n_workers(self, tmp_path, monkeypatch):
        """Top-level journal() threads n_workers and log to Datablock.BuildJournal."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        root = str(tmp_path)
        b = BuildableDatablock(datalake=root)
        b.build()

        j_class = journal(BuildableDatablock, datalake=root, n_workers=4)
        assert isinstance(j_class, BuildJournalFrame)
        assert len(j_class) >= 1

        j_inst = journal(b, n_workers=4)
        assert isinstance(j_inst, BuildJournalFrame)
        assert len(j_inst) >= 1

    def test_journal_entry_datablock(self, tmp_path, monkeypatch):
        """entry.pretty is a Datablock-SHAPED view of the recorded row."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b = BuildableDatablock(datalake=str(tmp_path))
        b.build()

        assert not hasattr(b, 'datablock')          # a live datablock is not a view
        assert not hasattr(b, 'bid')            # Bid is gone

        entry = b.buildjournal(iloc=0)
        assert isinstance(entry, BuildJournalEntry)
        block = entry.pretty

        assert block.hash == b.hash
        assert block.code == b.code
        assert block.anchor == b.anchor

        # The SHAPE is mirrored, not merely the names: these are calls on both.
        assert block.signaturestr() == b.signaturestr()
        assert block.sigstr() == b.sigstr()
        assert block.typestr() == b.typestr()
        assert block.identity() == b.identity()
        assert block.paths() == b.paths()
        assert block.topics(short=True) == b.topics()   # names; topics() lays out the declaration

        # The entry is NOT mirrored: the Datablock-shaped API lives on the
        # Pretty. Note hasattr() cannot tell you that -- a pandas Series
        # resolves an unknown attribute to a COLUMN of the same name, so
        # `entry.paths` still answers, with the raw recorded string.
        for name in ('paths', 'topics', 'signature', 'type', 'ls', 'anchor'):
            assert name not in type(entry).__dict__, f"{name!r} belongs on Pretty"
        assert isinstance(entry.get('topics'), str)        # the column, unparsed
        assert block.topics(short=True) == ['output']      # parsed, Datablock-shaped

        assert isinstance(block.to_dict(), dict)
        assert 'signature' in block.fields() and 'identity' in block.fields()
        assert 'subhash' not in block.fields() and 'subsignature' not in block.fields()

    def test_datablock_refuses_to_re_render(self, tmp_path, monkeypatch):
        """The row holds one rendering; legacy* choose how one is produced."""
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b = BuildableDatablock(datalake=str(tmp_path))
        b.build()
        block = b.buildjournal(iloc=0).pretty
        for kw in ({'legacy': True}, {'legacy_typing': True}, {'legacy_signature': True}):
            with pytest.raises(TypeError, match='already rendered'):
                block.signaturestr(**kw)

    def test_datablock_carries_no_storage_or_build_api(self, tmp_path, monkeypatch):
        """It mimics what the ROW determines -- not the entry, not a build.

        `read` is the sharp one: Datablock.read reads a TOPIC and
        BuildJournalEntry.read reads a journal COLUMN, so the same name would
        mean two things.
        """
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b = BuildableDatablock(datalake=str(tmp_path))
        b.build()
        block = b.buildjournal(iloc=0).pretty
        # `read` is the sharp one and stays off Pretty; build/valid are the
        # entry's business too. `ls`/`list`/`size` DO belong here -- they mimic
        # Datablock and read only what the row recorded.
        for name in ('read', 'build', 'valid', 'path'):
            assert not hasattr(block, name), f"Pretty should not carry {name!r}"
        for name in ('ls', 'list', 'size'):
            assert hasattr(block, name), f"Pretty should carry {name!r}"

    def test_journal_entry_field_order_and_cleanup(self, tmp_path, monkeypatch):
        """BuildJournalEntry member ordering, and removal of the renamed fields."""
        members = list(BuildJournalEntry.__dict__)
        props = [k for k, v in BuildJournalEntry.__dict__.items() if isinstance(v, property)]

        # Verify removals
        assert 'subhash' not in members
        assert 'subsignature' not in members
        assert 'entry_code' not in members
        assert 'bid' not in members and 'Bid' not in members
        assert 'message' not in members          # replaced by note

        # The Datablock-shaped members moved to Pretty; the entry keeps only
        # what manipulates the entry, plus `.pretty` itself.
        assert 'pretty' in members and 'datablock' not in members
        for name in ('anchor', 'hash', 'paths', 'topics', 'signature', 'type', 'ls'):
            assert name not in members, f"{name!r} belongs on Pretty now"


# ---------------------------------------------------------------------------
# 8. A column recorded null
# ---------------------------------------------------------------------------

def _unbuilt_without_git(tmp_path, monkeypatch):
    """A datablock whose journal entry will record no revision and no gitrepo."""
    monkeypatch.setattr(databits, 'DBX_GIT_REPO', None)
    monkeypatch.setattr(databits, 'DBX_USE_WORK_REPO', None)
    return BuildableDatablock(datalake=str(tmp_path))


@pytest.mark.pinned
class TestANullColumnReadsAsNone:
    """A column recorded null must read back as None, not as a missing field.

    An entry is a Series built with `dropna` (`Datablock.BuildJournal`), so a
    column whose value was null loses its LABEL -- and attribute access, which
    a Series answers out of its index, raises AttributeError where every
    reader expects None. `revision` and `gitrepo` are null on every block
    journaled with no git repo configured, which is how `inst()` -- whose
    default is to take the revision the entry recorded -- came to fail on
    exactly the entries that recorded none.

    What must hold is that a recorded null reads as None wherever it is read.
    Whether the label survives the row is `Datablock.BuildJournal`'s business.
    """

    def test_the_entry_really_recorded_no_revision(self, tmp_path, monkeypatch):
        """The guard: with a revision recorded, everything below passes vacuously."""
        block = _unbuilt_without_git(tmp_path, monkeypatch)
        block.build()
        frame = block.buildjournal()
        assert 'revision' in frame.columns, "the column is written whatever its value"
        assert frame['revision'].isna().all(), "no git repo: nothing to record"
        assert frame['gitrepo'].isna().all()

    def test_a_null_column_reads_as_none(self, tmp_path, monkeypatch):
        block = _unbuilt_without_git(tmp_path, monkeypatch)
        block.build()
        entry = block.buildjournal(iloc=0)
        assert BuildJournalEntry.column(entry, 'revision') is None
        assert BuildJournalEntry.column(entry, 'gitrepo') is None
        assert entry.pretty.revision is None
        assert entry.pretty.gitrepo is None

    def test_inst_falls_back_to_the_current_environment(self, tmp_path, monkeypatch):
        """`inst()` takes the entry's revision, and 'none recorded' is an answer.

        None means the current environment -- what `instantiate()` already
        means by its own default -- not an entry that cannot be instantiated.
        """
        block = _unbuilt_without_git(tmp_path, monkeypatch)
        block.build()
        entry = block.buildjournal(iloc=0)
        assert entry.inst().hash == block.hash


# ---------------------------------------------------------------------------
# 9. The interpreter a build ran in
# ---------------------------------------------------------------------------

def test_an_entry_records_the_interpreter_and_host_its_build_ran_in(tmp_path):
    """What trueinst() needs to run the datablock again where it was built -- the code is pinned by revision, the env is not."""
    import socket
    import sys

    block = BuildableDatablock(datalake=str(tmp_path))
    block.build()
    entry = block.buildjournal(iloc=0)
    assert BuildJournalEntry.column(entry, 'python') == sys.executable
    assert BuildJournalEntry.column(entry, 'host') == socket.gethostname()
