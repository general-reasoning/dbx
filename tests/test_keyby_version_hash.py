"""Tests for keyby='version_hash', 'tag_hash', and 'tag_version_hash' on Datablock.

- version_hash:      "version={version}/{hash[:8]}", falls back to hash
- tag_hash:          alias for 'taghash' — "{tag}/{hash[:8]}", falls back to hash
- tag_version_hash:  "{tag}/version={version}/{hash[:8]}", skipping None parts,
                     falls back to hash when both tag and version are None
"""
import copy
import pickle
import pytest
from dataclasses import dataclass
from dbx.datablocks import Datablock


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

class VersionedDatablock(Datablock):
    """Datablock with a VERSION class attribute."""
    VERSION = "v3"
    TOPICS = {'out': 'out.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1

    def __build__(self):
        path = self.path('out', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"x={self.var.x}")

    def __read__(self, topic):
        with open(self.path('out'), 'r') as f:
            return f.read()


class UnversionedDatablock(Datablock):
    """Datablock without a VERSION — version property returns None."""
    TOPICS = {'out': 'out.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        y: int = 2

    def __build__(self):
        path = self.path('out', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"y={self.var.y}")

    def __read__(self, topic):
        with open(self.path('out'), 'r') as f:
            return f.read()


@pytest.fixture(autouse=True)
def _allow_dirty(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


# ===========================================================================
# version_hash
# ===========================================================================

class TestKeybyVersionHash:

    def test_versioned_key_format(self, tmp_path):
        """When VERSION is set, key should be 'version={version}/{hash[:8]}'."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='version_hash')
        assert dblk.key == f"version={dblk.version}/{dblk.hash[:8]}"
        assert dblk.key.startswith("version=v3/")

    def test_unversioned_falls_back_to_hash(self, tmp_path):
        """When VERSION is absent, key should be just the hash."""
        dblk = UnversionedDatablock(datalake=str(tmp_path), keyby='version_hash')
        assert dblk.version is None
        assert dblk.key == dblk.hash

    def test_key_changes_with_version(self, tmp_path):
        """Two subclasses with different VERSIONs produce different key prefixes."""
        class V1(Datablock):
            VERSION = "1"
            TOPICS = {'a': 'a.txt'}
        class V2(Datablock):
            VERSION = "2"
            TOPICS = {'a': 'a.txt'}

        b1 = V1(datalake=str(tmp_path), keyby='version_hash')
        b2 = V2(datalake=str(tmp_path), keyby='version_hash')
        assert b1.key.startswith("version=1/")
        assert b2.key.startswith("version=2/")

    def test_construction_succeeds(self, tmp_path):
        """keyby='version_hash' must not raise at construction time."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='version_hash')
        assert dblk.keyby == 'version_hash'

    def test_invalid_keyby_still_rejected(self, tmp_path):
        """Unknown keyby values must still raise ValueError."""
        with pytest.raises(ValueError, match="keyby must be"):
            Datablock(datalake=str(tmp_path), keyby='nonexistent')

    def test_build_and_read(self, tmp_path):
        """A version_hash datablock can be built and read normally."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='version_hash', spec=dict(x=42))
        dblk.build()
        assert dblk.valid()
        assert dblk.read('out') == "x=42"

    def test_pickle_roundtrip(self, tmp_path):
        """keyby='version_hash' survives pickle serialization."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='version_hash')
        restored = pickle.loads(pickle.dumps(dblk))
        assert restored.keyby == 'version_hash'
        assert restored.key == dblk.key

    def test_deepcopy_roundtrip(self, tmp_path):
        """keyby='version_hash' survives deepcopy."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='version_hash')
        restored = copy.deepcopy(dblk)
        assert restored.keyby == 'version_hash'
        assert restored.key == dblk.key
        assert restored.hash == dblk.hash


# ===========================================================================
# tag_hash (alias for taghash)
# ===========================================================================

class TestKeybyTagHash:

    def test_tag_hash_matches_taghash(self, tmp_path):
        """tag_hash and taghash must produce identical keys."""
        a = VersionedDatablock(datalake=str(tmp_path), keyby='taghash', tag='mytag')
        b = VersionedDatablock(datalake=str(tmp_path), keyby='tag_hash', tag='mytag')
        assert a.key == b.key

    def test_tag_hash_without_tag_falls_back(self, tmp_path):
        """tag_hash without tag= falls back to hash, just like taghash."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='tag_hash')
        assert dblk.key == dblk.hash

    def test_tag_hash_with_tag(self, tmp_path):
        """tag_hash with tag= produces '{tag}/{hash[:8]}'."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='tag_hash', tag='run1')
        assert dblk.key == f"run1/{dblk.hash[:8]}"

    def test_tag_hash_pickle_roundtrip(self, tmp_path):
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='tag_hash', tag='t')
        restored = pickle.loads(pickle.dumps(dblk))
        assert restored.keyby == 'tag_hash'
        assert restored.key == dblk.key


# ===========================================================================
# tag_version_hash
# ===========================================================================

class TestKeybyTagVersionHash:

    def test_tag_and_version(self, tmp_path):
        """Both tag and version present: '{tag}/version={version}/{hash}'."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='tag_version_hash', tag='exp1')
        expected = f"exp1/version=v3/{dblk.hash}"
        assert dblk.key == expected

    def test_tag_only(self, tmp_path):
        """Tag present, no version: '{tag}/{hash}'."""
        dblk = UnversionedDatablock(datalake=str(tmp_path), keyby='tag_version_hash', tag='exp2')
        assert dblk.version is None
        expected = f"exp2/{dblk.hash}"
        assert dblk.key == expected

    def test_version_only(self, tmp_path):
        """No tag, version present: 'version={version}/{hash}'."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='tag_version_hash')
        expected = f"version=v3/{dblk.hash}"
        assert dblk.key == expected

    def test_neither_tag_nor_version(self, tmp_path):
        """Neither tag nor version: falls back to full hash."""
        dblk = UnversionedDatablock(datalake=str(tmp_path), keyby='tag_version_hash')
        assert dblk.version is None
        assert dblk.key == dblk.hash

    def test_build_and_read(self, tmp_path):
        """tag_version_hash datablock can build and read."""
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='tag_version_hash', tag='b', spec=dict(x=7))
        dblk.build()
        assert dblk.valid()
        assert dblk.read('out') == "x=7"

    def test_pickle_roundtrip(self, tmp_path):
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='tag_version_hash', tag='t')
        restored = pickle.loads(pickle.dumps(dblk))
        assert restored.keyby == 'tag_version_hash'
        assert restored.key == dblk.key

    def test_deepcopy_roundtrip(self, tmp_path):
        dblk = VersionedDatablock(datalake=str(tmp_path), keyby='tag_version_hash', tag='t')
        restored = copy.deepcopy(dblk)
        assert restored.key == dblk.key
