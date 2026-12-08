import hashlib
from dataclasses import dataclass
import pandas as pd
import pytest

from dbx.datablocks import Datablock, BuildJournalFrame, journal, BuildJournalEntry


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class SampleDatablock(Datablock):
    VERSION = 1
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        param: str = 'value'

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write('hello')


def test_signature_and_norm_alias(tmp_path):
    dblk = SampleDatablock(datalake=str(tmp_path))
    assert dblk.signaturestr() == dblk.normstr()
    assert "(spec={'param': 'value'})" in dblk.signaturestr()


def test_signature_and_hashes(tmp_path):
    dblk = SampleDatablock(datalake=str(tmp_path))
    sig = dblk.signaturestr()
    tp = dblk.typestr()

    assert sig in tp
    assert f"version={dblk.version}" in tp
    assert "topic:output=output.txt" in tp

    expected_hash = hashlib.sha256(tp.encode()).hexdigest()
    expected_code = hashlib.sha256(sig.encode()).hexdigest()

    assert dblk.hash == expected_hash
    assert dblk.code == expected_code
    assert dblk.subhash == expected_code


def test_super_properties_removed(tmp_path):
    dblk = SampleDatablock(datalake=str(tmp_path))
    assert not hasattr(dblk, 'superhash')
    assert not hasattr(dblk, 'supernorm')
    assert not hasattr(dblk, 'supersignature')
    assert not hasattr(dblk, 'bid')


def test_journal_writing_and_indexing(tmp_path):
    dblk = SampleDatablock(datalake=str(tmp_path))
    dblk.build()

    # Test standard journal call without index
    j_default = dblk.buildjournal()
    assert isinstance(j_default, BuildJournalFrame)
    assert 'code' in j_default.columns
    assert 'signature' in j_default.columns
    assert 'superhash' not in j_default.columns

    # Test journal with index='hash'
    j_indexed_hash = dblk.buildjournal(index='hash')
    assert j_indexed_hash.index.name == 'hash'
    assert dblk.hash in j_indexed_hash.index

    # Test standalone journal function with index='code'
    j_indexed_code = journal(SampleDatablock, datalake=str(tmp_path), index='code')
    assert j_indexed_code.index.name == 'code'
    assert dblk.code in j_indexed_code.index


def test_invalid_index_raises_keyerror(tmp_path):
    dblk = SampleDatablock(datalake=str(tmp_path))
    dblk.build()

    with pytest.raises(KeyError):
        dblk.buildjournal(index='non_existent_column')
