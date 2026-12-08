"""
Backward compatibility for the CONFIG -> VAR rename.

`Datablock.CONFIG` used to be the name of the spec dataclass and `.cfg` /
`.config` the name of the instantiated-and-resolved property.  They are now
`Datablock.VAR` and `.var`.  A subclass written against the old names must
keep working unchanged:

    * `class CONFIG(Datablock.CONFIG)` still resolves, and `__setstate__`
      binds it to `self.VAR` so the rest of the machinery sees it;
    * `.cfg` and `.config` remain aliases of `.var`;
    * neither alias changes the datablock's identity (spec/hash/key).

The `validate_cfg` -> `validate_vars` rename keeps no alias, but state
serialized under the old key is still read.  `VALIDATE_CFG_EXEMPTIONS` is
retired outright in favour of `TREE_SKIP_VALIDATION`: silently ignoring it
would re-enable the very validation it was suppressing, so it raises.
"""
import copy
import os
import pickle
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


@pytest.fixture
def url(tmp_path):
    return str(tmp_path)


class LegacyDatablock(Datablock):
    """A subclass still written in terms of the deprecated CONFIG name."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class CONFIG(Datablock.CONFIG):
        label: str = "'legacy'"
        n: int = 3

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"built:{self.cfg.label}:{self.config.n}")

    def __read__(self, topic):
        with open(self.path('output'), 'r') as f:
            return f.read()


class ModernDatablock(Datablock):
    """The same datablock written in terms of VAR."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = "'legacy'"
        n: int = 3

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"built:{self.var.label}:{self.var.n}")

    def __read__(self, topic):
        with open(self.path('output'), 'r') as f:
            return f.read()


class ParentDatablock(Datablock):
    """A datablock whose spec holds another Datablock, so validation descends."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        child: object = None

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write('parent')


class DerivedLegacyDatablock(LegacyDatablock):
    """A subclass of a legacy datablock that does not redeclare the spec."""
    pass


class OverridingDatablock(LegacyDatablock):
    """A modern VAR override on top of a legacy CONFIG base must win."""

    @dataclass
    class VAR(Datablock.VAR):
        label: str = "'overridden'"
        n: int = 7


def test_legacy_CONFIG_is_bound_to_VAR(url):
    b = LegacyDatablock(datalake=url)
    assert b.VAR is LegacyDatablock.CONFIG
    assert b.var.label == "'legacy'"
    assert b.var.n == 3


def test_cfg_and_config_alias_var(url):
    b = LegacyDatablock(datalake=url)
    assert b.cfg is b.var
    assert b.config is b.var


def test_modern_VAR_is_not_shadowed_by_the_alias(url):
    b = ModernDatablock(datalake=url)
    assert b.VAR is ModernDatablock.VAR
    assert b.var.label == "'legacy'"


def test_legacy_and_modern_specs_agree(url):
    legacy = LegacyDatablock(datalake=url)
    modern = ModernDatablock(datalake=url)
    assert legacy.spec == modern.spec


def test_legacy_CONFIG_inherited_through_a_subclass(url):
    b = DerivedLegacyDatablock(datalake=url)
    assert b.VAR is LegacyDatablock.CONFIG
    assert b.var.n == 3


def test_VAR_override_beats_an_inherited_legacy_CONFIG(url):
    b = OverridingDatablock(datalake=url)
    assert b.VAR is OverridingDatablock.VAR
    assert b.var.label == "'overridden'"
    assert b.var.n == 7


@pytest.mark.parametrize('roundtrip', [
    copy.deepcopy,
    lambda b: pickle.loads(pickle.dumps(b)),
    lambda b: type(b)(**b.__getstate__()),
])
def test_legacy_datablock_survives_serialization(url, roundtrip):
    original = LegacyDatablock(datalake=url, spec=dict(label="'x'", n=5))
    restored = roundtrip(original)
    assert restored.VAR is LegacyDatablock.CONFIG
    assert restored.var.label == "'x'"
    assert restored.var.n == 5
    assert restored.hash == original.hash
    assert restored.key == original.key


def test_legacy_datablock_builds(url):
    b = LegacyDatablock(datalake=url)
    b.build()
    assert b.valid()
    assert b.read('output') == "built:'legacy':3"


# ---------------------------------------------------------------------------
# validate_cfg -> validate_vars
# ---------------------------------------------------------------------------

def _legacy_state(url):
    """A dfn/state dict as it was recorded before the rename."""
    state = ModernDatablock(datalake=url).__getstate__()
    assert state.pop('validate_vars') is True
    state['validate_cfg'] = False
    return state


def test_legacy_validate_cfg_is_honored_by_init(url):
    """Reconstructing from a dfn recorded before the rename still works."""
    restored = ModernDatablock(**_legacy_state(url))
    assert restored.validate_vars is False
    # The legacy key must not survive as a dynamic kwarg: it does not reach
    # norm(), but it would be re-serialized forever and drift quote()/cite()
    # -- and hence the journal -- from an otherwise identical datablock.
    assert 'validate_cfg' not in restored.__getstate__()
    assert 'validate_cfg' not in restored.ops
    assert restored.__getstate__()['validate_vars'] is False
    assert 'validate_cfg=' not in restored.quote()  # NB: tmp_path contains the test name
    assert restored.hash == ModernDatablock(datalake=url).hash


def test_legacy_validate_cfg_is_honored_by_setstate(url):
    """Unpickling bypasses __init__ and hands the old key straight to state."""
    restored = ModernDatablock.__new__(ModernDatablock)
    restored.__setstate__(_legacy_state(url))
    assert restored.validate_vars is False
    assert 'validate_cfg' not in restored.__getstate__()


def test_validate_vars_is_not_part_of_identity(url):
    """It changes what build() checks, not what the datablock *is*.

    norm() is built from url/anchor/hash and spec only, so neither the
    explicit params nor any dynamic kwarg reaches the hash.
    """
    checked = ModernDatablock(datalake=url)
    unchecked = ModernDatablock(datalake=url, validate_vars=False)
    assert checked.normstr() == unchecked.normstr()
    assert checked.hash == unchecked.hash
    assert checked.key == unchecked.key


def test_TREE_SKIP_VALIDATION_replaces_it(url):
    class Skipping(ParentDatablock):
        TREE_SKIP_VALIDATION = ('child',)

    spec = dict(child=ModernDatablock(datalake=url))
    # The child is never built, so without the exemption it reports invalid.
    assert ParentDatablock(datalake=url, spec=spec).valid_var() == {'child': False}
    assert Skipping(datalake=url, spec=spec).valid_var() == {}
    assert Skipping(datalake=url, spec=spec).valid_tree() == {}
