"""
`hashstr` -> `signature` and `superhashstr` -> `supersignature`.

The property is the string that `Datablock.hash` is the sha256 of, so
the rename must be pure: same bytes, same hash, same key.  It is also a
recorded field -- `signature.txt`, a journal column, and a `Bid` field --
and journals written before the rename recorded those columns under the old
names, so reading them has to keep working.
"""
import hashlib

import pandas as pd
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock, BuildJournalEntry
from dbx.journals import normalize_journal_frame


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Solo(Datablock):
    """Actually writes its topic, so build() gets past the validity check."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = 'solo'

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('data')


@pytest.fixture
def dblk(tmp_path):
    return Solo(datalake=str(tmp_path))


@pytest.fixture
def built(tmp_path):
    b = Solo(datalake=str(tmp_path), spec=dict(label='solo')).set(tag='solo')
    b.build()
    return b


# ---------------------------------------------------------------------------
# The method itself
# ---------------------------------------------------------------------------

class TestSignatureMethod:

    def test_type_is_what_hash_hashes(self, dblk):
        assert dblk.hash == hashlib.sha256(dblk.manifeststr().encode()).hexdigest()

    def test_signature_is_what_code_hashes(self, dblk):
        assert dblk.code == hashlib.sha256(dblk.signaturestr().encode()).hexdigest()

    def test_type_is_built_from_signature(self, dblk):
        assert dblk.signaturestr() in dblk.manifeststr()
        assert f"version={dblk.version}" in dblk.manifeststr()

    def test_deslash_parameter(self, dblk):
        assert '\\' not in dblk.manifeststr(deslash=True)
        assert '\\' not in dblk.signaturestr(deslash=True)

    def test_the_old_names_are_gone(self, dblk):
        assert not hasattr(dblk, 'hashstr')
        assert not hasattr(dblk, 'superhashstr')
        assert not hasattr(dblk, 'superhash')
        assert not hasattr(dblk, 'supersignature')
        assert not hasattr(dblk, 'bid')
        assert not hasattr(Datablock, 'Bid')


# ---------------------------------------------------------------------------
# The journal
# ---------------------------------------------------------------------------

class TestSignatureInJournal:

    def test_build_records_the_type(self, built):
        entry = built.buildjournal(iloc=-1)
        # The COLUMN is the manifest TEXT, since 2026-11-03 -- before, the path of
        # a type .txt -- and read() answers with it either way; `manifest` since 2026-12-08, `type` before.
        assert entry.get('manifest') is not None, "journal has no manifest column"
        assert entry.get('manifest') == built.manifeststr()
        assert entry.read('manifest') == built.manifeststr()

    def test_build_writes_signature_txt(self, built):
        entry = built.buildjournal(iloc=-1)
        assert entry.pretty.signaturestr() is not None
        assert entry.read('signature') == built.signaturestr()


# ---------------------------------------------------------------------------
# Journals written before the rename
# ---------------------------------------------------------------------------

class TestPreRenameJournals:

    def _entry(self, **columns):
        return BuildJournalEntry(pd.Series({'hash': 'abc', 'anchor': 'a.B', **columns}))

    def test_legacy_hashstr_column_is_read_as_manifest(self):
        entry = self._entry(hashstr='/j/x-hashstr-1.txt',
                            norm='/j/x-norm-1.txt')
        assert entry.pretty.manifeststr() == '/j/x-hashstr-1.txt'
        assert entry.pretty.signaturestr() == '/j/x-norm-1.txt'

    def test_new_column_wins_when_both_are_present(self):
        entry = self._entry(type='/j/new.txt', signature='/j/old.txt')
        assert entry.pretty.manifeststr() == '/j/new.txt'

    def test_nan_in_the_new_column_still_falls_back(self):
        entry = self._entry(type=float('nan'), signature='/j/old.txt')
        assert entry.pretty.manifeststr() == '/j/old.txt'

    def test_absent_in_both_degrades_to_none(self):
        entry = self._entry()
        assert entry.pretty.manifeststr() is None
        assert entry.pretty.signaturestr() is None
        assert entry.read('manifest') is None
        assert entry.read('signature') is None

    def test_the_manifest_column_wins_over_type(self):
        entry = self._entry(manifest='(spec=x)version=1', type='/j/old.txt')
        assert entry.pretty.manifeststr() == '(spec=x)version=1'

    def test_a_manifest_recorded_on_2026_12_07_is_its_passport(self):
        """Entries of 2026-12-07 recorded the passport as `manifest`, and the manifest as `type`."""
        passport = "anchor: a.B\nhash: abc\nspec: {}\n"
        entry = self._entry(manifest=passport, type='(spec=x)version=1')
        assert entry.pretty.manifeststr() == '(spec=x)version=1'
        assert entry.pretty.passport == {'anchor': 'a.B', 'hash': 'abc', 'spec': {}}
        frame = normalize_journal_frame(pd.DataFrame([dict(entry)]))
        assert frame['manifest'].iloc[0] == '(spec=x)version=1' and frame['passport'].iloc[0] == passport

    def test_nan_in_both_degrades_to_none(self):
        entry = self._entry(type=float('nan'), signature=float('nan'))
        assert entry.pretty.manifeststr() is None

    def test_a_real_mixed_era_journal_reads_both_rows(self, built):
        """End to end: an old row and a new row concatenated into one frame."""
        new_row = built.buildjournal(iloc=-1)
        old_row = pd.Series({**dict(new_row), 'manifest': None, 'type': None,
                             'signature': None,
                             'subsignature': None,
                             'hashstr': '/j/legacy-hashstr.txt',
                             'norm': '/j/legacy-norm.txt'})
        frame = pd.DataFrame([old_row, pd.Series(dict(new_row))])

        assert BuildJournalEntry.column(BuildJournalEntry(frame.iloc[0]), 'manifest') == '/j/legacy-hashstr.txt'
        assert BuildJournalEntry.column(BuildJournalEntry(frame.iloc[0]), 'signature') == '/j/legacy-norm.txt'
        assert BuildJournalEntry.column(BuildJournalEntry(frame.iloc[1]), 'manifest') == new_row.manifest
        assert BuildJournalEntry.column(BuildJournalEntry(frame.iloc[1]), 'signature') == new_row.signature


# ---------------------------------------------------------------------------
# signature/type are the structured forms, *str the renderings
# ---------------------------------------------------------------------------

class TestStrAndStructuredForms:
    """`signature()`/`type()` answer with dicts, `signaturestr()`/`manifeststr()`
    with the text -- on a live datablock and on the `Datablock` a journal entry holds."""

    def test_live_datablock(self, dblk):
        assert isinstance(dblk.signaturestr(), str) and isinstance(dblk.manifeststr(), str)
        assert dblk.signature() == {'spec': {'label': 'solo'}}
        assert dblk.manifest()['signature'] == dblk.signature()
        assert dblk.sig() == dblk.signature() and dblk.tp() == dblk.manifest()

    def test_journal_datablock_matches_the_live_one(self, built):
        recorded = built.buildjournal(event='build:end', loc=0).pretty
        assert recorded.signaturestr() == built.signaturestr()
        assert recorded.manifeststr() == built.manifeststr()
        assert recorded.signature() == built.signature()
        assert recorded.manifest()['signature'] == built.manifest()['signature']
        assert recorded.to_dict()['manifest'] == built.manifeststr()
