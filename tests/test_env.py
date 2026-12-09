"""
Tests for the env() specline factory and getenv() function.

Verifies:
1. env() basics: returns a specline string, idempotent.
2. getenv() resolves environment variables.
3. Datablock with datalake=env('X'): norm/signature contain the specline, which
   is what _url_ holds; url holds what it resolved to.
4. Relocatability: changing the env var does not change the hash.
5. Spec fields with env(): specline kept in norm, resolved in var.
6. Quote round-trip via eval.
"""
import os
import pytest
from dataclasses import dataclass

from dbx.databits import env, getenv, eval as dbx_eval
from dbx.datablocks import Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DATALAKE', '/tmp/dbx_test_env')
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
    monkeypatch.setenv('TEST_ROOT', '/tmp/test_root_value')


# ---------------------------------------------------------------------------
# Sample Datablock subclasses
# ---------------------------------------------------------------------------

class EnvDatablock(Datablock):
    """Minimal datablock for testing env in root."""
    LEGACY_NORM = True
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = "'hello'"

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"built:{self.var.label}")


class EnvSpecDatablock(Datablock):
    """Datablock with an env-valued spec field."""
    LEGACY_NORM = True
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        data_path: str = "'/default'"

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"path:{self.var.data_path}")


# ---------------------------------------------------------------------------
# 1. env() and getenv() basics
# ---------------------------------------------------------------------------

class TestEnvBasics:

    def test_env_returns_specline(self):
        result = env('MY_VAR')
        assert result == "$dbx.getenv('MY_VAR')"

    def test_env_starts_with_dollar(self):
        assert env('X').startswith('$')

    def test_env_idempotent(self):
        """env(env('X')) should return the same specline."""
        inner = env('MY_VAR')
        outer = env(inner)
        assert outer == inner

    def test_env_idempotent_triple(self):
        e = env(env(env('MY_VAR')))
        assert e == "$dbx.getenv('MY_VAR')"

    def test_getenv_resolves(self):
        assert getenv('TEST_ROOT') == '/tmp/test_root_value'

    def test_getenv_missing_raises(self):
        with pytest.raises(EnvironmentError, match="Required environment variable 'NONEXISTENT_VAR_12345' is not set"):
            getenv('NONEXISTENT_VAR_12345')

    def test_dbx_eval_resolves_specline(self):
        """dbx.eval should resolve the specline to the env var value."""
        result = dbx_eval(env('TEST_ROOT'))
        assert result == '/tmp/test_root_value'

    def test_dbx_eval_passes_plain_string(self):
        """dbx.eval should return a plain string as-is."""
        assert dbx_eval('/some/path') == '/some/path'


# ---------------------------------------------------------------------------
# 2. Datablock with datalake=env('X')
# ---------------------------------------------------------------------------

class TestEnvInRoot:

    def test_root_resolves_to_actual_path(self):
        dblk = EnvDatablock(datalake=env('TEST_ROOT'))
        assert dblk.root == '/tmp/test_root_value'

    def test_url_underscore_is_specline(self):
        dblk = EnvDatablock(datalake=env('TEST_ROOT'))
        assert dblk._url_ == "$dbx.getenv('TEST_ROOT')"

    def test_handle_contains_specline(self):
        dblk = EnvDatablock(datalake=env('TEST_ROOT'))
        handle = dblk.normstr()
        assert "$dbx.getenv('TEST_ROOT')" in handle
        assert '/tmp/test_root_value' not in handle

    def test_signature_contains_specline(self):
        dblk = EnvDatablock(datalake=env('TEST_ROOT'))
        assert "$dbx.getenv('TEST_ROOT')" in dblk.signaturestr()
        assert '/tmp/test_root_value' not in dblk.signaturestr()

    def test_anchorkeypath_uses_resolved_path(self):
        dblk = EnvDatablock(datalake=env('TEST_ROOT'))
        assert dblk.anchorkeypath.startswith('/tmp/test_root_value')

    def test_build_with_env_root(self, tmp_path, monkeypatch):
        monkeypatch.setenv('TEST_BUILD_ROOT', str(tmp_path))
        dblk = EnvDatablock(datalake=env('TEST_BUILD_ROOT'))
        assert dblk.valid() is False
        dblk.build()
        assert dblk.valid() is True


# ---------------------------------------------------------------------------
# 3. Relocatability: hash stable across env changes
# ---------------------------------------------------------------------------

class TestEnvRelocatability:

    def test_hash_stable_across_env_values(self, monkeypatch):
        monkeypatch.setenv('RELOCATE_ROOT', '/path/a')
        datablock_a = EnvDatablock(datalake=env('RELOCATE_ROOT'))
        hash_a = datablock_a.hash

        monkeypatch.setenv('RELOCATE_ROOT', '/path/b')
        datablock_b = EnvDatablock(datalake=env('RELOCATE_ROOT'))
        hash_b = datablock_b.hash

        assert hash_a == hash_b

    def test_hash_differs_for_different_env_keys(self, monkeypatch):
        monkeypatch.setenv('ROOT_X', '/same/path')
        monkeypatch.setenv('ROOT_Y', '/same/path')
        datablock_x = EnvDatablock(datalake=env('ROOT_X'))
        datablock_y = EnvDatablock(datalake=env('ROOT_Y'))
        assert datablock_x.hash != datablock_y.hash

    def test_hash_differs_from_literal_root(self):
        datablock_env = EnvDatablock(datalake=env('TEST_ROOT'))
        datablock_lit = EnvDatablock(datalake='/tmp/test_root_value')
        assert datablock_env.hash != datablock_lit.hash


# ---------------------------------------------------------------------------
# 4. Env in spec fields
# ---------------------------------------------------------------------------

class TestEnvInSpec:

    def test_var_resolves_to_real_path(self, monkeypatch):
        monkeypatch.setenv('SPEC_PATH', '/data/resolved')
        dblk = EnvSpecDatablock(datalake='/tmp/dbx_test_env',
                             spec=dict(data_path=env('SPEC_PATH')))
        assert dblk.var.data_path == '/data/resolved'

    def test_spec_stores_specline(self, monkeypatch):
        monkeypatch.setenv('SPEC_PATH', '/data/resolved')
        dblk = EnvSpecDatablock(datalake='/tmp/dbx_test_env',
                             spec=dict(data_path=env('SPEC_PATH')))
        assert dblk.spec['data_path'] == "$dbx.getenv('SPEC_PATH')"

    def test_handle_contains_specline(self, monkeypatch):
        monkeypatch.setenv('SPEC_PATH', '/data/resolved')
        dblk = EnvSpecDatablock(datalake='/tmp/dbx_test_env',
                             spec=dict(data_path=env('SPEC_PATH')))
        handle = dblk.normstr()
        assert "$dbx.getenv('SPEC_PATH')" in handle
        assert '/data/resolved' not in handle

    def test_hash_stable_across_env_values(self, monkeypatch):
        monkeypatch.setenv('SPEC_PATH', '/path/a')
        datablock_a = EnvSpecDatablock(datalake='/tmp/dbx_test_env',
                               spec=dict(data_path=env('SPEC_PATH')))
        hash_a = datablock_a.hash

        monkeypatch.setenv('SPEC_PATH', '/path/b')
        datablock_b = EnvSpecDatablock(datalake='/tmp/dbx_test_env',
                               spec=dict(data_path=env('SPEC_PATH')))
        assert datablock_a.hash == datablock_b.hash

    def test_build_with_env_spec(self, tmp_path, monkeypatch):
        monkeypatch.setenv('SPEC_PATH', '/data/build_test')
        dblk = EnvSpecDatablock(datalake=str(tmp_path),
                             spec=dict(data_path=env('SPEC_PATH')))
        dblk.build()
        assert dblk.valid() is True
        with open(dblk.path('output'), 'r') as f:
            assert f.read() == 'path:/data/build_test'

    def test_combined_env_root_and_spec(self, monkeypatch):
        monkeypatch.setenv('MY_ROOT', '/tmp/combined')
        monkeypatch.setenv('MY_DATA', '/data/combined')
        dblk = EnvSpecDatablock(datalake=env('MY_ROOT'),
                             spec=dict(data_path=env('MY_DATA')))
        assert dblk.root == '/tmp/combined'
        assert dblk.var.data_path == '/data/combined'
        assert "$dbx.getenv('MY_ROOT')" in dblk.normstr()
        assert "$dbx.getenv('MY_DATA')" in dblk.normstr()


# ---------------------------------------------------------------------------
# 5. Quote round-trip
# ---------------------------------------------------------------------------

class TestEnvQuoteRoundtrip:

    def test_quote_roundtrip_with_env_root(self, monkeypatch):
        monkeypatch.setenv('RT_ROOT', '/tmp/roundtrip')
        dblk = EnvDatablock(datalake=env('RT_ROOT'))
        quote = dblk.quote()
        assert quote.startswith('$')
        restored = dbx_eval(quote)
        assert isinstance(restored, EnvDatablock)
        assert restored._url_ == "$dbx.getenv('RT_ROOT')"
        assert restored.root == '/tmp/roundtrip'
        assert restored.hash == dblk.hash


class TestEnvInJournalUrl:
    """`journal(datalake=...)` takes a url like everything else does: as a specline.

    A datablock's `_url_` IS one whenever it was constructed with env(...), and
    fsspec would read "$dbx.getenv('X')" as a protocol-less relative path and
    root the journal at the CWD -- a directory that cannot exist, reported as a
    journal that is merely missing.
    """

    def test_a_specline_url_names_the_same_journal_as_the_resolved_one(self, tmp_path, monkeypatch):
        import dbx
        monkeypatch.setenv('JOURNAL_ROOT', str(tmp_path))
        built = EnvDatablock(datalake=env('JOURNAL_ROOT'), spec=dict(label="'x'"))
        built.build()
        anchor = built.anchor
        assert len(dbx.journal(anchor, datalake=str(tmp_path))) == len(dbx.journal(anchor, datalake=env('JOURNAL_ROOT')))
        assert len(dbx.journal(anchor, datalake=env('JOURNAL_ROOT'))) > 0

    def test_a_datablock_finds_its_own_journal_through_either_spelling(self, tmp_path, monkeypatch):
        import dbx
        monkeypatch.setenv('JOURNAL_ROOT', str(tmp_path))
        built = EnvDatablock(datalake=env('JOURNAL_ROOT'), spec=dict(label="'y'"))
        built.build()
        assert len(dbx.journal(built.anchor, datalake=built._url_)) == len(built.buildjournal())
